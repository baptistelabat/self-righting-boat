# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Topology optimization: the least buoyant material that makes a boat self-right.

Space round the hull is cut in cells, each more or less filled. At a given
attitude and draft, weight, buoyancy and their moments are all linear in the
fillings, so the righting arm's gradient, the draft and the trim following, is
known exactly for the price of a 2x2 system (:func:`righting_arm_gradient`).
Nothing is simulated twice, however many cells there are.

With everything linear but the draft's and the trim's moves, which are small,
the optimizer solves a succession of linear programs (SciPy's HiGHS), each
trusted over steps that lengthen or shorten as it proves right or wrong. Fillings are smoothed then sharpened, the usual "filter
and projection", so that shapes do not depend on the cells' size and end up
either full or empty.

Material can be held to the hull (:class:`Support`), and attitudes other than the
ones of the righting arm curve, where a design would stay capsized, are looked for
on the way.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Optional

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, generate_binary_structure, maximum_filter
from scipy.optimize import linprog, root_scalar
from scipy.sparse import coo_array
from scipy.sparse.linalg import spsolve
from skimage.measure import marching_cubes

from hydrostatic.flotation import (
    Array,
    Assembly,
    Flotation,
    GridBody,
    MeshBody,
    float_at_heel,
    righting_arm_curve,
)
from hydrostatic.stability import EnergyMap, Rest

# Cells filled less than this are left out of the computation, and of volumes.
NEGLIGIBLE_FILLING = 1e-6
# Successive sharpnesses of the projection: nearly none, then nearly a step.
# Going from one to the next gently keeps thin links from breaking.
SHARPNESSES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
# A cell filled more than this is material in the final shape.
THRESHOLD = 0.5
# Precision of the filling at which the surface is drawn.
LEVEL_TOLERANCE = 1e-4
# Smaller pieces, in cells, are crumbs that cutting the hull out left; and a
# piece that overlaps the hull by less does not hold to it.
LEAST_PIECE = 0.5

# Nearest to upright and to upside down that the boat is checked [°].
END_HEEL_DEG = 1.0

# A boat can have several stable trims, above all upside down: its righting arm
# followed from upright is not enough. Attitudes where a design rests, but should
# not, are found on the way, and the heels this far from them checked as well [°].
WATCHED_HEELS_DEG = 45.0
# Two such attitudes nearer than this, in heel and in trim, are one [°].
SAME_REST_DEG = 10.0
# Times the search is resumed, at the end, for a design that still rests capsized.
MAX_RESUMPTIONS = 4

# Most that a filling changes in a step: at first, at most, and when to stop.
FIRST_STEP, MAX_STEP, MIN_STEP = 0.2, 0.3, 1e-3
# A step is taken if it gains this part of what was foretold; the next is
# longer above GOOD_GAIN, shorter below POOR_GAIN.
ACCEPTED_GAIN, POOR_GAIN, GOOD_GAIN = 0.05, 0.3, 0.7
LENGTHEN, SHORTEN = 1.5, 0.4
# SciPy's linear solvers, the second when the first gives up.
LINEAR_METHODS = ("highs-ds", "highs-ipm")
# Part of the design space that is worth a meter too much in the height of the
# center of gravity at a heel: more than material could save.
PENALTY_PER_METER = 10.0
# What a material detached from the hull still conducts, relative to full cells.
VOID_CONDUCTION = 1e-4
# Cells half full hold on badly: conduction goes as filling to this power.
CONDUCTION_POWER = 3.0
# Height of the center of gravity that is worth holding the material e times worse than wanted [m].
HOLD_WEIGHT = 0.1
# The search ends when a step is foretold to gain less than this part.
RELATIVE_TOLERANCE = 1e-3


def heels_to_check(step_deg: float) -> Array:
    """Heels from upright to upside down, and very near both [rad].

    Without the latter, a boat can be left with a shallow stable position upside
    down, past the last heel checked. Between heels, the margin is the guard.
    """
    between = np.arange(step_deg, 180, step_deg)
    return np.deg2rad([END_HEEL_DEG, *between, 180 - END_HEEL_DEG])


@dataclass(frozen=True)
class DesignSpace:
    """A box of cubic cells, of which some can receive material.

    Attributes:
        origin: center of the first cell [m]
        cell_size: side of a cell [m]
        allowed: whether each cell (x, y, z) can receive material
        length: length of a cell along x if not ``cell_size`` [m]; for a 2D
            section, one cell long, that of the section
        solid: whether each cell is hull, which material can hold to
    """

    origin: Array
    cell_size: float
    allowed: np.ndarray
    length: Optional[float] = None
    solid: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 1), dtype=bool))

    @classmethod
    def around(
        cls,
        low: Sequence[float],
        high: Sequence[float],
        cell_size: float,
        allowed: Callable[[Array], np.ndarray],
        solid: Optional[Callable[[Array], np.ndarray]] = None,
    ) -> "DesignSpace":
        """Cells filling a box; a section if the box has no length along x.

        Args:
            low: lowest corner (x, y, z) [m]
            high: highest corner [m]
            cell_size: side of a cell [m]
            allowed: says of points, one per row, which can receive material
            solid: says which are in the hull; by default, none: material holds
                to nothing
        """
        size = np.subtract(high, low)
        shape = np.maximum(np.rint(size / cell_size).astype(int), 1)
        # Centered in the box, so that a symmetrical one gives symmetrical cells.
        origin = (np.add(low, high) - (shape - 1) * cell_size) / 2
        space = cls(origin, cell_size, np.ones(shape, dtype=bool))
        points = space.centers
        full = np.zeros(len(points), dtype=bool) if solid is None else solid(points)
        return replace(
            space,
            allowed=np.asarray(allowed(points) & ~full).reshape(shape),
            length=1.0 if size[0] == 0 else None,
            solid=np.asarray(full).reshape(shape),
        )

    @property
    def centers(self) -> Array:
        """Centers of the cells which can receive material, one per row [m]."""
        return self.origin + self.cell_size * np.argwhere(self.allowed)

    @property
    def cell_volume(self) -> float:
        """Volume of a cell [m³]."""
        return self.cell_size**2 * (self.length or self.cell_size)

    @property
    def is_section(self) -> bool:
        """Whether this is a 2D section, which cannot trim."""
        return self.allowed.shape[0] == 1

    def body(self, fillings: Array) -> GridBody:
        """The material, as a floating body."""
        kept = np.where(fillings > NEGLIGIBLE_FILLING, fillings, 0)
        return GridBody(self.centers, kept * self.cell_volume, self.cell_size)

    def grid(self, fillings: Array) -> Array:
        """Fillings in their places, zero where no material is allowed."""
        grid = np.zeros(self.allowed.shape)
        grid[self.allowed] = fillings
        return grid

    def mesh(
        self, fillings: Array, hull: Optional[trimesh.Trimesh] = None
    ) -> trimesh.Trimesh:
        """Surface of the material (marching cubes), to build or to check.

        Its level is such that it holds the material's volume: upside down, a boat
        may need all its float, and the surface at half full cuts corners.

        Args:
            fillings: how full each cell is
            hull: if given, the material goes right up to it, and pieces that do
                not touch it, and crumbs, are left out

        Returns:
            Surface, empty if nothing touches the hull
        """
        grid = self.grid(fillings)
        if grid.max() < NEGLIGIBLE_FILLING:
            return trimesh.Trimesh()
        wanted = grid.sum() * self.cell_size**3
        if hull is not None:
            # Cells stop short of the hull, or overlap it a little: carry the
            # material on into the hull, then cut it there.
            beside = generate_binary_structure(3, 1)
            grid = np.where(self.solid, maximum_filter(grid, footprint=beside), grid)
        grid = np.pad(grid, 1)

        crumb = LEAST_PIECE * self.cell_volume

        def pieces(level: float, held_only: bool) -> list[trimesh.Trimesh]:
            vertices, faces, _, _ = marching_cubes(
                grid, level, gradient_direction="ascent"
            )
            whole = trimesh.Trimesh(
                self.origin + self.cell_size * (vertices - 1), faces
            )
            if hull is None:
                return [whole]
            cut = []
            for piece in whole.split():
                rest = trimesh.boolean.difference([piece, hull])
                # Carried on into the hull, what touches it overlaps it.
                touches = rest.volume < piece.volume - crumb
                if rest.volume > crumb and (touches or not held_only):
                    cut.append(rest)
            return cut

        level = root_scalar(
            lambda level: sum(piece.volume for piece in pieces(level, False)) - wanted,
            bracket=(LEVEL_TOLERANCE, grid.max() - LEVEL_TOLERANCE),
            xtol=LEVEL_TOLERANCE,
        ).root
        found = pieces(level, held_only=True)
        joined = trimesh.util.concatenate(found) if found else trimesh.Trimesh()
        assert isinstance(joined, trimesh.Trimesh)
        return joined


@dataclass(frozen=True)
class Boat:
    """What is given: a hull, its load, and what the material added weighs.

    Attributes:
        hull: watertight hull
        displacement: mass without the material, over density of water [m³]
        center_of_gravity: without the material [m]
        material_density: of the material, relative to water
    """

    hull: MeshBody
    displacement: float
    center_of_gravity: Array
    material_density: float = 0.0

    def loaded(self, material: GridBody) -> tuple[Assembly, float, Array]:
        """Body, displacement and center of gravity, with the material."""
        weights = self.material_density * material.volumes
        displacement = self.displacement + float(weights.sum())
        moment = self.displacement * np.asarray(self.center_of_gravity)
        center = (moment + weights @ material.centers) / displacement
        return Assembly([self.hull, material]), displacement, center


def righting_arm_gradient(
    flotation: Flotation, material: GridBody, density: float, free_trim: bool
) -> Array:
    """Change of the righting arm per volume of material added to each cell.

    The boat's draft, and its trim if free, adapt to what is added. Rather than
    follow them, measure moments with ``lever + a + b fore``, a and b such that
    neither draft nor trim changes their sum (the adjoint method).

    Args:
        flotation: the boat afloat, material included
        material: the cells
        density: of the material, relative to water
        free_trim: whether the boat trims freely

    Returns:
        Gradient [m/m³], one value per cell
    """
    attitude, plane = flotation.attitude, flotation.immersion.waterplane
    displacement = flotation.immersion.volume
    lever = np.array([0.0, *attitude.lever])
    modes = [np.array([1.0, 0.0, 0.0, 0.0])]
    if free_trim:
        modes.append(np.array([0.0, *attitude.fore]))
    basis = np.array(modes)
    stiffness = basis @ plane @ basis.T
    if free_trim:
        stiffness[1, 1] -= displacement * flotation.energy_height
    weights = np.linalg.lstsq(stiffness, -basis @ plane @ lever, rcond=None)[0]
    arm = lever + weights @ basis

    loads = density - material.immersed_fractions(attitude.up, flotation.draft)
    moments = loads * (arm[0] + material.centers @ arm[1:])
    return (moments - density * flotation.righting_arm) / displacement


@dataclass(frozen=True)
class Filter:
    """From the optimizer's variables to fillings: symmetrical, smooth, sharp.

    Attributes:
        space: cells
        radius: radius of smoothing [m], about the least thickness
        sharpness: of the projection
        symmetry_axes: axes (0 for x, 1 for y) across which both sides are alike
    """

    space: DesignSpace
    radius: float
    sharpness: float
    symmetry_axes: tuple[int, ...] = (1,)

    def _smooth(self, values: Array) -> Array:
        """Smooth, all being empty outside: nothing thin sticks to the edges.

        Its own transpose, so that it serves for gradients too.
        """
        grid = self.space.grid(values)
        for axis in self.symmetry_axes:
            grid = (grid + np.flip(grid, axis)) / 2
        return self._blur(grid)

    @cached_property
    def _share(self) -> Array:
        """Part of what is smoothed round each cell that is not hull.

        Smoothed fillings are relative to it: the hull does not count as empty,
        or material next to it, never full, could not hold to it.
        """
        solid = np.broadcast_to(self.space.solid, self.space.allowed.shape)
        return 1 - self._blur(solid.astype(float))

    def _blur(self, grid: Array) -> Array:
        """Gaussian smoothing, at the cells which can receive material."""
        # A Gaussian of this width has the spread of a ball of this radius.
        sigma = self.radius / np.sqrt(5) / self.space.cell_size
        # A section goes on alike along x: nothing to smooth that way.
        sigmas = (0 if self.space.is_section else sigma, sigma, sigma)
        return gaussian_filter(grid, sigmas, mode="constant")[self.space.allowed]

    def __call__(self, variables: Array) -> tuple[Array, Callable[[Array], Array]]:
        """Fillings, and how to bring a gradient on them back to variables."""
        smooth = self._smooth(variables) / self._share
        half = np.tanh(self.sharpness / 2)
        bent = np.tanh(self.sharpness * (smooth - 0.5))
        slope = self.sharpness * (1 - bent**2) / (2 * half)
        return (
            (half + bent) / (2 * half),
            lambda gradient: self._smooth(gradient * slope / self._share),
        )


@dataclass(frozen=True)
class Support:
    """Holds the material to the hull, in as few pieces as touch it.

    The "virtual temperature" method: the material gives off heat and conducts
    it, and only the hull is cold. What is detached gets very hot; what hangs by
    thin or long links, hot. The mean temperature is about, for a float of volume
    V held at a distance H by struts of total section A, V H / A.

    Attributes:
        pairs: neighboring cells, by their indices among those allowed
        anchors: cells next to the hull, once per side that touches it
        cell_size: side of a cell [m]
        limit: highest mean temperature wanted [m²]
    """

    pairs: np.ndarray
    anchors: np.ndarray
    cell_size: float
    limit: float

    @classmethod
    def of(cls, space: DesignSpace, limit: float) -> "Support":
        """Find which cells touch one another, and the hull.

        Raises:
            ValueError: if none touches the hull
        """
        solid = space.solid
        number = np.full(space.allowed.shape, -1)
        number[space.allowed] = np.arange(space.allowed.sum())
        pairs, anchors = [], []
        for axis in range(3):
            ahead = np.moveaxis(number, axis, 0)
            hard = np.moveaxis(solid, axis, 0)
            both = (ahead[:-1] >= 0) & (ahead[1:] >= 0)
            pairs.append(np.column_stack([ahead[:-1][both], ahead[1:][both]]))
            anchors.append(ahead[:-1][(ahead[:-1] >= 0) & hard[1:]])
            anchors.append(ahead[1:][(ahead[1:] >= 0) & hard[:-1]])
        found = np.concatenate(anchors)
        if len(found) == 0:
            raise ValueError(
                "Nothing would hold the material: the space for it must touch the "
                "hull, and overlap it"
            )
        return cls(np.concatenate(pairs), found, space.cell_size, limit)

    def excess(self, fillings: Array) -> tuple[float, Array]:
        """How much better than wanted the material is held, and its gradient.

        Returns:
            Logarithm of the limit over the mean temperature, and its derivative
            with respect to each filling
        """
        # Rounding can leave them just below zero.
        fillings = fillings.clip(0, 1)
        if fillings.max() < NEGLIGIBLE_FILLING:
            # A boat that needs no float: there is nothing to hold.
            return 0.0, np.zeros(len(fillings))
        count, (first, second) = len(fillings), self.pairs.T
        half = CONDUCTION_POWER / 2
        # A link is as good as both its ends are full.
        links = (fillings[first] * fillings[second]) ** half + VOID_CONDUCTION
        holds = fillings[self.anchors] ** CONDUCTION_POWER + VOID_CONDUCTION
        diagonal = (
            np.bincount(first, links, count)
            + np.bincount(second, links, count)
            + np.bincount(self.anchors, holds, count)
        )
        every = np.arange(count)
        matrix = coo_array(
            (
                np.concatenate([diagonal, -links, -links]),
                (
                    np.concatenate([every, first, second]),
                    np.concatenate([every, second, first]),
                ),
            ),
            shape=(count, count),
        ).tocsc()
        # Symmetrical, hence its own adjoint. In units of a cell, then in m².
        heat = spsolve(matrix, fillings, permc_spec="MMD_AT_PLUS_A")
        total, filled = float(heat @ fillings), float(fillings.sum())
        mean = total / filled * self.cell_size**2

        drops = (heat[first] - heat[second]) ** 2 * half
        drops *= (fillings[first] * fillings[second]) ** (half - 1)
        slope = (
            2 * heat
            - np.bincount(first, drops * fillings[second], count)
            - np.bincount(second, drops * fillings[first], count)
            - np.bincount(
                self.anchors,
                CONDUCTION_POWER
                * fillings[self.anchors] ** (CONDUCTION_POWER - 1)
                * heat[self.anchors] ** 2,
                count,
            )
        )
        return float(np.log(self.limit / mean)), 1 / filled - slope / total


@dataclass(frozen=True)
class Design:
    """Material found by :func:`minimize_material`.

    Attributes:
        space: cells
        fillings: how full each is, nearly 0 or 1
        evaluations: how many designs were tried
        missing_height: how much too high the center of gravity is for the margin
            [m], by the optimizer's own count: well above zero, the boat cannot be made
            self-righting in this space (often a heel at which its center of
            gravity is past its hull before any material reaches the water)
    """

    space: DesignSpace
    fillings: Array
    evaluations: int
    missing_height: float

    @property
    def solid(self) -> Array:
        """Fillings, each cell either full or empty."""
        return (self.fillings > THRESHOLD).astype(float)

    @property
    def volume(self) -> float:
        """Volume of the solid design [m³], the area of a 2D section [m²]."""
        return float(self.solid.sum() * self.space.cell_volume)


@dataclass(frozen=True)
class _Evaluation:
    """Part of the space filled (by cost), what exceeds the margins (spare heights
    of the center of gravity, hold on the hull), and their gradients."""

    filled: float
    excess: Array
    filled_gradient: Array
    excess_gradient: Array

    @property
    def merit(self) -> float:
        """To minimize: material, and what is missing."""
        return self.filled - PENALTY_PER_METER * float(self.excess.clip(max=0).sum())


def minimize_material(
    boat: Boat,
    space: DesignSpace,
    heels: Sequence[float] | Array,
    margin: float,
    radius: float,
    cost: Optional[Callable[[Array], Array]] = None,
    symmetry_axes: tuple[int, ...] = (1,),
    max_steps: int = 8,
    support: Optional[Support] = None,
    report: Optional[Callable[[float, Array], None]] = None,
) -> Design:
    """The least, or least costly, material with which a boat rights itself from every heel.

    Args:
        boat: hull and load
        space: where material can go
        heels: heels at which the boat must right itself, within ]0, π[
            (:func:`heels_to_check`) [rad]
        margin: how much higher the center of gravity could be [m]: the righting
            arm must be this times the heel's sine
        radius: radius of smoothing [m], about the least thickness
        cost: relative cost of material at points, one per row; the same
            everywhere by default. Floats being the better the higher, without a
            cost for height (structure, windage) they go to the top of the space
        symmetry_axes: axes (0 for x, 1 for y) across which both sides are alike
        max_steps: most designs tried at each sharpness
        support: holds the material to the hull; by default, nothing does
        report: told how far the search is, from 0 to 1, and the fillings, as it
            goes
    """
    heels = np.asarray(heels, dtype=float)
    free_trim = not space.is_section
    variables = np.full(int(space.allowed.sum()), THRESHOLD)
    costs = np.ones(len(variables)) if cost is None else cost(space.centers)
    costs = costs / costs.sum()
    evaluations = 0
    watched: list[Rest] = []

    def evaluate(variables: Array, fill: Filter) -> _Evaluation:
        nonlocal evaluations
        evaluations += 1
        fillings, pull_back = fill(variables)
        if report is not None:
            report(min(evaluations / (len(SHARPNESSES) * (max_steps + 1)), 1), fillings)
        material = space.body(fillings)
        loaded = boat.loaded(material)
        flotations = righting_arm_curve(*loaded, heels, free_trim=free_trim)
        for rest in watched:
            near = np.abs(heels - np.deg2rad(abs(rest.heel_deg))) <= np.deg2rad(
                WATCHED_HEELS_DEG
            )
            flotations += [
                float_at_heel(*loaded, heel, trim=np.deg2rad(rest.trim_deg))
                for heel in heels[near]
            ]
        # Arms over the heel's sine: how much higher the center of gravity could
        # be. Near upside down, arms are tiny but matter as much as elsewhere.
        excess = [
            float(flotation.righting_arm / np.sin(flotation.heel) - margin)
            for flotation in flotations
        ]
        gradients = [
            space.cell_volume
            / np.sin(flotation.heel)
            * righting_arm_gradient(
                flotation, material, boat.material_density, free_trim
            )
            for flotation in flotations
        ]
        if support is not None:
            held, held_gradient = support.excess(fillings)
            excess.append(HOLD_WEIGHT * held)
            gradients.append(HOLD_WEIGHT * held_gradient)
        return _Evaluation(
            filled=float(costs @ fillings),
            excess=np.array(excess),
            filled_gradient=pull_back(costs),
            excess_gradient=np.array([pull_back(gradient) for gradient in gradients]),
        )

    def improve(variables: Array, fill: Filter) -> tuple[Array, _Evaluation]:
        """Go down from a design, step by step."""
        current = evaluate(variables, fill)
        step = FIRST_STEP
        for _ in range(max_steps):
            change, missing = _best_change(current, variables, step)
            foretold = current.merit - (
                current.filled
                + current.filled_gradient @ change
                + PENALTY_PER_METER * missing
            )
            if foretold <= RELATIVE_TOLERANCE * current.filled or step < MIN_STEP:
                break
            tried = evaluate(variables + change, fill)
            gain = (current.merit - tried.merit) / foretold
            if gain > ACCEPTED_GAIN:
                variables, current = variables + change, tried
            if gain > GOOD_GAIN:
                step = min(step * LENGTHEN, MAX_STEP)
            elif gain < POOR_GAIN:
                step *= SHORTEN
        return variables, current

    def watch(variables: Array, fill: Filter) -> bool:
        """Look for attitudes where a design rests capsized; whether some are new."""
        if not free_trim:
            return False
        before = len(watched)
        loaded = boat.loaded(space.body(fill(variables)[0]))
        for rest in EnergyMap(*loaded).rests(raised=margin):
            known = any(
                abs(abs(rest.heel_deg) - abs(other.heel_deg)) < SAME_REST_DEG
                and abs(rest.trim_deg - other.trim_deg) < SAME_REST_DEG
                for other in watched
            )
            if not rest.is_upright and not known:
                watched.append(rest)
        return len(watched) > before

    for sharpness in SHARPNESSES:
        fill = Filter(space, radius, sharpness, symmetry_axes)
        variables, current = improve(variables, fill)
        found = watch(variables, fill)
    for _ in range(MAX_RESUMPTIONS):
        if not found:
            break
        variables, current = improve(variables, fill)
        found = watch(variables, fill)

    spare = current.excess if support is None else current.excess[:-1]
    missing_height = max(0.0, -float(spare.min()))
    return Design(space, fill(variables)[0], evaluations, missing_height)


def _best_change(
    current: _Evaluation, variables: Array, step: float
) -> tuple[Array, float]:
    """Solve the linear program round a design.

    Returns:
        Change of the variables, and what is still missing after it
    """
    wanted = len(current.excess)
    low = np.maximum(-step, -variables)
    high = np.minimum(step, 1 - variables)
    # Each cell counts for little: all times their number, coefficients are
    # near 1, far from the solver's tolerances.
    scale = len(variables)
    for method in LINEAR_METHODS:
        result = linprog(
            np.append(
                scale * current.filled_gradient, np.full(wanted, PENALTY_PER_METER)
            ),
            A_ub=np.column_stack([-scale * current.excess_gradient, -np.eye(wanted)]),
            b_ub=scale * current.excess,
            bounds=np.column_stack(
                [
                    np.append(low, np.zeros(wanted)),
                    np.append(high, np.full(wanted, np.inf)),
                ]
            ),
            method=method,
        )
        if result.success:
            change = np.clip(result.x[:-wanted], low, high)
            return change, float(result.x[-wanted:].sum()) / scale
    raise RuntimeError(f"Linear program not solved: {result.message}")
