# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Flotation of 3D bodies: equilibrium and righting arm (GZ) curves.

Axes are the boat's: x forward, y sideways, z up. The boat stays still and the
water turns round it: an attitude is the direction of "up" seen from the boat,
and the draft is the height of the water along it.

A body is anything that can say what part of it lies under a plane
(:class:`Body`): a closed mesh (exact), a grid of cells of varying density
(for optimization), or several of them together. A 2D section is a body one
unit long (:func:`extrude_section`).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Optional, Protocol

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray
from shapely.geometry.base import BaseGeometry

Array = NDArray[np.float64]

# Trim is found to this angle [rad], in steps no longer than MAX_TRIM_STEP.
TRIM_TOLERANCE = 1e-7
MAX_TRIM_STEP = 0.2
MAX_TRIM_ITERATIONS = 100
# Newton's method ends with a step of the draft smaller than this, relative to the
# body's height. The error left is about its square.
DRAFT_TOLERANCE = 1e-7


@dataclass(frozen=True)
class Immersion:
    """What lies under a water plane.

    Attributes:
        volume: immersed volume [m³]
        moment: integral of position over the immersed volume [m⁴]
        waterplane: integral over the waterplane of the products of (1, x, y, z),
            a 4x4 matrix: its area, first and second moments
    """

    volume: float
    moment: Array
    waterplane: Array

    def __add__(self, other: "Immersion") -> "Immersion":
        return Immersion(
            self.volume + other.volume,
            self.moment + other.moment,
            self.waterplane + other.waterplane,
        )


class Body(Protocol):
    """A watertight body that water can rise along."""

    def immersion(self, up: Array, draft: float) -> Immersion:
        """What lies where ``position · up < draft``."""

    def extent(self, up: Array) -> tuple[float, float]:
        """Lowest and highest drafts that matter: fully out, fully under."""


def _face_integrals(corners: Array) -> Array:
    """What triangles add to the integrals over a volume they enclose.

    Args:
        corners: of each triangle (triangle, corner, xyz) [m]

    Returns:
        One row per triangle: volume V of the tetrahedron to the origin, area
        vector S, V s with s the sum of its corners, S s, and S times the mean
        over the triangle of the products of (1, x, y, z): 1 + 3 + 3 + 9 + 48.
    """
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    areas = np.cross(b - a, c - a) / 2
    volumes = np.einsum("ij,ij->i", areas, a)[:, None] / 3
    sums = a + b + c
    # The middles of its sides integrate a quadratic exactly over a triangle.
    points = np.ones((len(corners), 3, 4))
    points[:, :, 1:] = (sums[:, None] - corners) / 2
    products = np.einsum("fpi,fpj->fij", points, points) / 3
    return np.hstack(
        [
            volumes,
            areas,
            volumes * sums,
            np.einsum("fi,fj->fij", areas, sums).reshape(-1, 9),
            np.einsum("fk,fij->fkij", areas, products).reshape(-1, 48),
        ]
    )


@dataclass(frozen=True)
class MeshBody:
    """A closed surface mesh; its immersion is exact."""

    mesh: trimesh.Trimesh

    def __post_init__(self) -> None:
        if not self.mesh.is_volume:
            raise ValueError(
                "The mesh must be watertight, with its faces turned outwards"
            )

    @cached_property
    def _faces(self) -> tuple[Array, Array]:
        """Corners of every face, and what each adds to the integrals."""
        corners = np.array(self.mesh.vertices, dtype=float)[self.mesh.faces]
        return corners, _face_integrals(corners)

    def immersion(self, up: Array, draft: float) -> Immersion:
        corners, integrals = self._faces
        # Most faces are all under or all above water. In the others, a corner is
        # alone on its side: the water cuts off a triangle, its tip.
        depths = draft - corners @ up
        under = depths > 0
        count = under.sum(axis=1)
        total = (count >= 2).astype(float) @ integrals
        cut = np.flatnonzero((count == 1) | (count == 2))
        if len(cut):
            lone_is_under = count[cut] == 1
            lone = np.argmax(under[cut] == lone_is_under[:, None], axis=1)
            # Starting from it, in the same order: faces stay turned outwards.
            order = (lone[:, None] + np.arange(3)) % 3
            tips = np.take_along_axis(corners[cut], order[:, :, None], axis=1)
            depth = np.take_along_axis(depths[cut], order, axis=1)
            along = depth[:, :1] / (depth[:, :1] - depth[:, 1:])
            tips[:, 1:] = tips[:, :1] + along[:, :, None] * (tips[:, 1:] - tips[:, :1])
            total += np.where(lone_is_under, 1.0, -1.0) @ _face_integrals(tips)

        # Tetrahedra from a point of the water plane: the waterplane itself,
        # which closes the immersed part, has none, so needs no triangulating.
        apex = up * draft
        volumes, areas, moments, lever, products = np.split(
            total, np.cumsum([1, 3, 3, 9])
        )
        volume = float(volumes[0] - areas @ apex / 3)
        moment = (moments - apex @ lever.reshape(3, 3) / 3 + volume * apex) / 4
        # The immersed faces, projected on the water plane, cover it.
        facing = np.tensordot(-up, products.reshape(3, 4, 4), axes=1)
        project = np.eye(4)
        project[1:, 1:] -= np.outer(up, up)
        project[1:, 0] = apex
        return Immersion(volume, moment, project @ facing @ project.T)

    def contains(self, points: Array) -> np.ndarray:
        """Whether each point, one per row, is inside (its winding number)."""
        corners = self._faces[0]
        inside = np.empty(len(points), dtype=bool)
        for index, point in enumerate(points):
            a, b, c = np.moveaxis(corners - point, 1, 0)
            la, lb, lc = (np.sqrt(np.einsum("ij,ij->i", v, v)) for v in (a, b, c))
            # Solid angles of the faces (Van Oosterom and Strackee, 1983): 4 pi
            # in all seen from inside, none from outside.
            volume = np.einsum("ij,ij->i", a, np.cross(b, c))
            around = (
                la * lb * lc
                + np.einsum("ij,ij->i", a, b) * lc
                + np.einsum("ij,ij->i", b, c) * la
                + np.einsum("ij,ij->i", c, a) * lb
            )
            inside[index] = 2 * np.arctan2(volume, around).sum() > 2 * np.pi
        return inside

    def extent(self, up: Array) -> tuple[float, float]:
        heights = self.mesh.vertices @ up
        return float(heights.min()), float(heights.max())


@dataclass(frozen=True)
class GridBody:
    """Cells of equal size, each filled to some extent.

    A cell goes under progressively, as the water rises by ``cell_size``
    round its center: volumes and moments vary smoothly with attitude.

    Attributes:
        centers: centers of the cells, one per row [m]
        volumes: volume of material in each cell [m³]
        cell_size: side of a cell [m]
    """

    centers: Array
    volumes: Array
    cell_size: float

    @cached_property
    def _filled(self) -> tuple[Array, Array]:
        filled = self.volumes > 0
        return self.centers[filled], self.volumes[filled]

    def immersed_fractions(self, up: Array, draft: float) -> Array:
        """Part of every cell that is under water, empty cells included."""
        return np.clip((draft - self.centers @ up) / self.cell_size + 0.5, 0, 1)

    def immersion(self, up: Array, draft: float) -> Immersion:
        centers, volumes = self._filled
        fractions = (draft - centers @ up) / self.cell_size + 0.5
        crossed = (fractions > 0) & (fractions < 1)
        immersed = np.clip(fractions, 0, 1) * volumes
        points = np.column_stack([np.ones(crossed.sum()), centers[crossed]])
        areas = volumes[crossed] / self.cell_size
        return Immersion(
            float(immersed.sum()), immersed @ centers, (points.T * areas) @ points
        )

    def extent(self, up: Array) -> tuple[float, float]:
        heights = self._filled[0] @ up
        if len(heights) == 0:
            return np.inf, -np.inf
        half = self.cell_size / 2
        return float(heights.min()) - half, float(heights.max()) + half


@dataclass(frozen=True)
class Assembly:
    """Bodies fixed together, not overlapping."""

    bodies: Sequence[Body]

    def immersion(self, up: Array, draft: float) -> Immersion:
        first, *others = (body.immersion(up, draft) for body in self.bodies)
        return sum(others, start=first)

    def extent(self, up: Array) -> tuple[float, float]:
        lows, highs = zip(*(body.extent(up) for body in self.bodies))
        return min(lows), max(highs)


def extrude_section(section: BaseGeometry, length: float = 1.0) -> MeshBody:
    """A 2D section (y, z) as a body of constant section, centered on x = 0.

    Args:
        section: shapely polygon, or several apart from one another
        length: length along x [m]
    """
    polygons = getattr(section, "geoms", [section])
    mesh = trimesh.util.concatenate(
        [trimesh.creation.extrude_polygon(polygon, length) for polygon in polygons]
    )
    assert isinstance(mesh, trimesh.Trimesh)
    # Extrusion is along z: turn (y, z, x) into (x, y, z).
    mesh.vertices = np.roll(mesh.vertices, 1, axis=1) - [length / 2, 0, 0]
    return MeshBody(mesh)


@dataclass(frozen=True)
class Attitude:
    """Heel and trim as the three directions that matter, seen from the boat.

    Attributes:
        up: upwards
        lever: horizontal, across: the righting arm is measured along it
        fore: the way ``up`` moves as trim increases
    """

    up: Array
    lever: Array
    fore: Array

    @classmethod
    def from_angles(cls, heel: float, trim: float = 0.0) -> "Attitude":
        """Attitude at a heel then a trim [rad]."""
        heeled = np.array([0.0, np.sin(heel), np.cos(heel)])
        forward = np.array([1.0, 0.0, 0.0])
        return cls(
            up=np.cos(trim) * heeled + np.sin(trim) * forward,
            lever=np.array([0.0, np.cos(heel), -np.sin(heel)]),
            fore=np.cos(trim) * forward - np.sin(trim) * heeled,
        )


@dataclass(frozen=True)
class Flotation:
    """A body floating freely at a given heel.

    Attributes:
        heel: imposed heel [rad]
        trim: trim, found or imposed [rad]
        draft: height of the water along ``attitude.up`` [m]
        attitude: directions seen from the boat
        immersion: what is under water
        gravity_to_buoyancy: from the center of buoyancy to that of gravity [m]
    """

    heel: float
    trim: float
    draft: float
    attitude: Attitude
    immersion: Immersion
    gravity_to_buoyancy: Array

    @property
    def righting_arm(self) -> float:
        """GZ [m], positive when the boat comes back towards zero heel."""
        return float(self.gravity_to_buoyancy @ self.attitude.lever)

    @property
    def energy_height(self) -> float:
        """Height of gravity above buoyancy [m]: potential energy per weight."""
        return float(self.gravity_to_buoyancy @ self.attitude.up)

    def draft_towards(self, up: Array) -> Optional[float]:
        """Draft in a nearby attitude, nearly: the boat turns round the center
        of its waterplane. None if it has no waterplane."""
        plane = self.immersion.waterplane
        return float(plane[0, 1:] @ up / plane[0, 0]) if plane[0, 0] > 0 else None

    def metacentric_height(self, direction: Array) -> float:
        """GM [m] for a rotation which moves ``up`` along ``direction``."""
        plane = self.immersion.waterplane
        first = plane[0, 1:] @ direction
        inertia = direction @ plane[1:, 1:] @ direction
        if plane[0, 0] > 0:
            inertia -= first**2 / plane[0, 0]
        return float(inertia / self.immersion.volume - self.energy_height)


def find_draft(
    body: Body, up: Array, displacement: float, guess: Optional[float] = None
) -> float:
    """Draft at which a body displaces a given volume.

    Args:
        body: what floats
        up: upwards, seen from the boat
        displacement: mass over density of water [m³]
        guess: draft to start from, the middle by default [m]

    Raises:
        ValueError: if the body sinks, or weighs nothing
    """
    low, high = body.extent(up)
    if not 0 < displacement < body.immersion(up, high).volume:
        raise ValueError("The boat sinks, or has no weight")

    # Newton's method, the waterplane's area being the slope of the volume,
    # halving the bracket where it would leave it.
    tolerance = DRAFT_TOLERANCE * (high - low)
    draft = (low + high) / 2 if guess is None else float(np.clip(guess, low, high))
    while high - low > tolerance:
        immersion = body.immersion(up, draft)
        excess = immersion.volume - displacement
        if excess > 0:
            high = draft
        else:
            low = draft
        area = immersion.waterplane[0, 0]
        # No waterplane below or above the boat, nor between two of its parts.
        if area > 0:
            following = draft - excess / area
            if abs(following - draft) < tolerance:
                return float(following)
            if low < following < high:
                draft = following
                continue
        draft = (low + high) / 2
    return float(draft)


def float_at_heel(
    body: Body,
    displacement: float,
    center_of_gravity: ArrayLike,
    heel: float,
    start: Optional[Flotation] = None,
    free_trim: bool = True,
    trim: float = 0.0,
) -> Flotation:
    """Let a boat held at a heel find its draft, and its trim.

    Args:
        body: what floats
        displacement: mass over density of water [m³]
        center_of_gravity: in the boat's axes [m]
        heel: heel, held [rad]
        start: flotation nearby, to start from
        free_trim: whether the boat trims until it is stable, or holds its trim
        trim: trim to start from without a flotation nearby, or to hold [rad]

    Raises:
        ValueError: if the boat sinks
        RuntimeError: if no trim is stable
    """
    trim = start.trim if start else trim
    flotation = start
    low, high = -np.inf, np.inf
    for _ in range(MAX_TRIM_ITERATIONS):
        attitude = Attitude.from_angles(heel, trim)
        guess = flotation.draft_towards(attitude.up) if flotation else None
        draft = find_draft(body, attitude.up, displacement, guess)
        immersion = body.immersion(attitude.up, draft)
        offset = np.asarray(center_of_gravity) - immersion.moment / immersion.volume
        flotation = Flotation(heel, trim, draft, attitude, immersion, offset)
        if not free_trim:
            return flotation
        # Newton's method on the energy, going down even where it is concave,
        # and halving the bracket round its minimum where it would leave it.
        slope = offset @ attitude.fore
        if slope > 0:
            high = trim
        else:
            low = trim
        curvature = abs(flotation.metacentric_height(attitude.fore))
        if abs(slope) < curvature * MAX_TRIM_STEP:
            following = trim - slope / curvature
        else:
            following = trim - np.sign(slope) * MAX_TRIM_STEP
        small = abs(following - trim) < TRIM_TOLERANCE
        if not small and not low < following < high:
            following = (low + high) / 2
            small = abs(following - trim) < TRIM_TOLERANCE
        if small:
            return flotation
        trim = float(following)
    raise RuntimeError(f"No stable trim found at a heel of {np.rad2deg(heel):.1f}°")


def righting_arm_curve(
    body: Body,
    displacement: float,
    center_of_gravity: ArrayLike,
    heels: Sequence[float] | Array,
    free_trim: bool = True,
    trim: float = 0.0,
) -> list[Flotation]:
    """Flotation at each heel, the trim followed from one to the next.

    Args:
        body: what floats
        displacement: mass over density of water [m³]
        center_of_gravity: in the boat's axes [m]
        heels: heels, in the order the boat goes through them [rad]
        free_trim: whether the boat trims freely; a 2D section does not
        trim: trim to start from at the first heel, or to hold [rad]
    """
    flotations: list[Flotation] = []
    for heel in heels:
        start = flotations[-1] if flotations else None
        flotations.append(
            float_at_heel(
                body, displacement, center_of_gravity, heel, start, free_trim, trim
            )
        )
    return flotations
