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
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from scipy.optimize import linprog, root_scalar
from skimage.measure import marching_cubes

from hydrostatic.flotation import (
    Array,
    Assembly,
    Flotation,
    GridBody,
    MeshBody,
    righting_arm_curve,
)

# Cells filled less than this are left out of the computation, and of volumes.
NEGLIGIBLE_FILLING = 1e-6
# Successive sharpnesses of the projection: nearly none, then nearly a step.
SHARPNESSES = (1.0, 4.0, 16.0, 64.0)
# A cell filled more than this is material in the final shape.
THRESHOLD = 0.5
# Precision of the filling at which the surface is drawn.
LEVEL_TOLERANCE = 1e-4

# Nearest to upright and to upside down that the boat is checked [°].
END_HEEL_DEG = 1.0

# Most that a filling changes in a step: at first, at most, and when to stop.
FIRST_STEP, MAX_STEP, MIN_STEP = 0.3, 0.5, 1e-3
# A step is taken if it gains this part of what was foretold; the next is
# longer above GOOD_GAIN, shorter below POOR_GAIN.
ACCEPTED_GAIN, POOR_GAIN, GOOD_GAIN = 0.05, 0.3, 0.7
LENGTHEN, SHORTEN = 1.5, 0.4
# SciPy's linear solvers, the second when the first gives up.
LINEAR_METHODS = ("highs-ds", "highs-ipm")
# Part of the design space that is worth a meter of righting arm missing at a
# heel: more than material could save, so that arms are had first.
PENALTY_PER_METER = 10.0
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
    """

    origin: Array
    cell_size: float
    allowed: np.ndarray
    length: Optional[float] = None

    @classmethod
    def around(
        cls,
        low: Sequence[float],
        high: Sequence[float],
        cell_size: float,
        allowed: Callable[[Array], np.ndarray],
    ) -> "DesignSpace":
        """Cells filling a box; a section if the box has no length along x.

        Args:
            low: lowest corner (x, y, z) [m]
            high: highest corner [m]
            cell_size: side of a cell [m]
            allowed: says of points, one per row, which can receive material
        """
        size = np.subtract(high, low)
        shape = np.maximum(np.rint(size / cell_size).astype(int), 1)
        # Centered in the box, so that a symmetrical one gives symmetrical cells.
        origin = (np.add(low, high) - (shape - 1) * cell_size) / 2
        space = cls(origin, cell_size, np.ones(shape, dtype=bool))
        mask = np.asarray(allowed(space.centers)).reshape(space.allowed.shape)
        return replace(space, allowed=mask, length=1.0 if size[0] == 0 else None)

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

    def mesh(self, fillings: Array) -> trimesh.Trimesh:
        """Surface of the material (marching cubes), to print or to check.

        Its level is such that it holds the material's volume: upside down, a boat
        may need all its float, and the surface at half full cuts corners.
        """
        grid = np.pad(self.grid(fillings), 1)

        def surface(level: float) -> trimesh.Trimesh:
            vertices, faces, _, _ = marching_cubes(
                grid, level, gradient_direction="ascent"
            )
            return trimesh.Trimesh(vertices, faces)

        level = root_scalar(
            lambda level: surface(level).volume - grid.sum(),
            bracket=(LEVEL_TOLERANCE, grid.max() - LEVEL_TOLERANCE),
            xtol=LEVEL_TOLERANCE,
        ).root
        mesh = surface(level)
        mesh.apply_scale(self.cell_size)
        mesh.apply_translation(self.origin - self.cell_size)
        return mesh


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
        # A Gaussian of this width has the spread of a ball of this radius.
        sigma = self.radius / np.sqrt(5) / self.space.cell_size
        # A section goes on alike along x: nothing to smooth that way.
        sigmas = (0 if self.space.is_section else sigma, sigma, sigma)
        return gaussian_filter(grid, sigmas, mode="constant")[self.space.allowed]

    def __call__(self, variables: Array) -> tuple[Array, Callable[[Array], Array]]:
        """Fillings, and how to bring a gradient on them back to variables."""
        smooth = self._smooth(variables)
        half = np.tanh(self.sharpness / 2)
        bent = np.tanh(self.sharpness * (smooth - 0.5))
        slope = self.sharpness * (1 - bent**2) / (2 * half)
        return (
            (half + bent) / (2 * half),
            lambda gradient: self._smooth(gradient * slope),
        )


@dataclass(frozen=True)
class Design:
    """Material found by :func:`minimize_material`.

    Attributes:
        space: cells
        fillings: how full each is, nearly 0 or 1
        evaluations: how many designs were tried
        missing_arm: most that a righting arm falls short of the margin [m], by
            the optimizer's own count: well above zero, the boat cannot be made
            self-righting in this space (often a heel at which its center of
            gravity is past its hull before any material reaches the water)
    """

    space: DesignSpace
    fillings: Array
    evaluations: int
    missing_arm: float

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
    """Part of the space filled (by cost), arms beyond those needed, and their gradients."""

    filled: float
    excess: Array
    filled_gradient: Array
    excess_gradient: Array

    @property
    def merit(self) -> float:
        """To minimize: material, and the arms missing."""
        return self.filled - PENALTY_PER_METER * float(self.excess.clip(max=0).sum())


def minimize_material(
    boat: Boat,
    space: DesignSpace,
    heels: Sequence[float] | Array,
    margin: float,
    radius: float,
    cost: Optional[Callable[[Array], Array]] = None,
    symmetry_axes: tuple[int, ...] = (1,),
    max_steps: int = 40,
) -> Design:
    """The least, or least costly, material with which a boat rights itself from every heel.

    Args:
        boat: hull and load
        space: where material can go
        heels: heels at which the boat must right itself, within ]0, π[
            (:func:`heels_to_check`) [rad]
        margin: the righting arm must be this times the heel's sine [m]: the
            center of gravity could be higher by as much
        radius: radius of smoothing [m], about the least thickness
        cost: relative cost of material at points, one per row; the same
            everywhere by default. Floats being the better the higher, without a
            cost for height (structure, windage) they go to the top of the space
        symmetry_axes: axes (0 for x, 1 for y) across which both sides are alike
        max_steps: most designs tried at each sharpness
    """
    heels = np.asarray(heels)
    free_trim = not space.is_section
    variables = np.full(int(space.allowed.sum()), THRESHOLD)
    costs = np.ones(len(variables)) if cost is None else cost(space.centers)
    costs = costs / costs.sum()
    evaluations = 0

    def evaluate(variables: Array, fill: Filter) -> _Evaluation:
        nonlocal evaluations
        evaluations += 1
        fillings, pull_back = fill(variables)
        material = space.body(fillings)
        flotations = righting_arm_curve(
            *boat.loaded(material), heels, free_trim=free_trim
        )
        return _Evaluation(
            filled=float(costs @ fillings),
            excess=np.array([flotation.righting_arm for flotation in flotations])
            - margin * np.sin(heels),
            filled_gradient=pull_back(costs),
            excess_gradient=space.cell_volume
            * np.array(
                [
                    pull_back(
                        righting_arm_gradient(
                            flotation, material, boat.material_density, free_trim
                        )
                    )
                    for flotation in flotations
                ]
            ),
        )

    for sharpness in SHARPNESSES:
        fill = Filter(space, radius, sharpness, symmetry_axes)
        current = evaluate(variables, fill)
        step = FIRST_STEP
        for _ in range(max_steps):
            change, missing = _best_change(current, variables, step)
            foretold = current.merit - (
                current.filled
                + current.filled_gradient @ change
                + PENALTY_PER_METER * missing
            )
            if foretold < RELATIVE_TOLERANCE * current.filled or step < MIN_STEP:
                break
            tried = evaluate(variables + change, fill)
            gain = (current.merit - tried.merit) / foretold
            if gain > ACCEPTED_GAIN:
                variables, current = variables + change, tried
            if gain > GOOD_GAIN:
                step = min(step * LENGTHEN, MAX_STEP)
            elif gain < POOR_GAIN:
                step *= SHORTEN

    missing_arm = max(0.0, -float(current.excess.min()))
    return Design(space, fill(variables)[0], evaluations, missing_arm)


def _best_change(
    current: _Evaluation, variables: Array, step: float
) -> tuple[Array, float]:
    """Solve the linear program round a design.

    Returns:
        Change of the variables, and the arms still missing after it [m]
    """
    heels = len(current.excess)
    low = np.maximum(-step, -variables)
    high = np.minimum(step, 1 - variables)
    # Each cell counts for little: all times their number, coefficients are
    # near 1, far from the solver's tolerances.
    scale = len(variables)
    for method in LINEAR_METHODS:
        result = linprog(
            np.append(
                scale * current.filled_gradient, np.full(heels, PENALTY_PER_METER)
            ),
            A_ub=np.column_stack([-scale * current.excess_gradient, -np.eye(heels)]),
            b_ub=scale * current.excess,
            bounds=np.column_stack(
                [
                    np.append(low, np.zeros(heels)),
                    np.append(high, np.full(heels, np.inf)),
                ]
            ),
            method=method,
        )
        if result.success:
            change = np.clip(result.x[:-heels], low, high)
            return change, float(result.x[-heels:].sum()) / scale
    raise RuntimeError(f"Linear program not solved: {result.message}")
