# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""A real boat, described in a TOML file: hull mesh, masses, openings, and where
buoyancy may be added. ``examples/mini650/boat.toml`` shows every entry.

All positions are measured in meters in the boat's own axes, whatever the mesh's:
x forward from the stern, y sideways from the centerline, z up from the lowest
point of the hull.
"""

import tomllib
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal, Optional

import numpy as np
import trimesh
from annotated_types import Gt
from manifold3d import Manifold, Mesh
from pydantic import BaseModel, ConfigDict, Field, model_validator

from hydrostatic.flotation import Array, Assembly, MeshBody
from hydrostatic.topology import Boat, DesignSpace

SEA_WATER_DENSITY = 1025.0  # [kg/m³]
METERS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "in": 0.0254, "ft": 0.3048}
AXES = {
    sign + name: (-1 if sign == "-" else 1) * np.eye(3)[index]
    for index, name in enumerate("xyz")
    for sign in ("+", "-")
}
# A half hull is flat where it was cut: to this part of its length, and over at
# least this part of the rectangle it fits in, seen from the side.
CUT_TOLERANCE = 1e-3
LEAST_CUT_AREA = 0.2
# Thinner than this, in cells, a float loses volume when its surface is drawn.
LEAST_CELLS_THICK = 2
# The optimizer works on a hull simplified to this part of a cell.
HULL_TOLERANCE_CELLS = 0.1

Position = tuple[float, float, float]
Positive = Annotated[float, Gt(0)]
Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]


class _Entry(BaseModel):
    """Misspelled entries are errors, rather than ignored."""

    model_config = ConfigDict(extra="forbid")


class Hull(_Entry):
    """The hull's mesh, and how it is drawn."""

    mesh: Path
    unit: Literal["m", "cm", "mm", "in", "ft"]
    forward: Axis = "+x"
    up: Axis = "+z"
    half: bool = False

    @model_validator(mode="after")
    def _check_axes(self) -> "Hull":
        if AXES[self.forward] @ AXES[self.up] != 0:
            raise ValueError("forward and up must be different axes")
        return self


class Mass(_Entry):
    """Something on board."""

    name: str
    mass: Positive
    position: Position


class Opening(_Entry):
    """Where water would come in: hatch, vent, companionway."""

    name: str
    position: Position


class Box(_Entry):
    """A box between two corners."""

    low: Position
    high: Position

    @model_validator(mode="after")
    def _check_corners(self) -> "Box":
        if not np.all(np.less(self.low, self.high)):
            raise ValueError("low must be below high along x, y and z")
        return self

    def contains(self, points: Array) -> np.ndarray:
        """Whether each point, one per row, is inside."""
        inside = (points >= self.low) & (points <= self.high)
        return np.asarray(inside.all(axis=1))


class Buoyancy(Box):
    """Material that may be added, anywhere in a box but inside the hull."""

    density: Positive
    keep_clear: list[Box] = []
    cell: Positive = 0.1
    thickness: Positive = 0.2
    margin: Positive = 0.05
    cost_doubles_at: Optional[Positive] = None

    @model_validator(mode="after")
    def _check_cell(self) -> "Buoyancy":
        if self.thickness < LEAST_CELLS_THICK * self.cell:
            raise ValueError(
                f"thickness must be at least {LEAST_CELLS_THICK} times cell, or the "
                "float's surface is not that of its cells"
            )
        return self


class BoatFile(_Entry):
    """What the TOML file says."""

    name: str
    water_density: Positive = SEA_WATER_DENSITY
    hull: Hull
    masses: list[Mass] = Field(min_length=1)
    openings: list[Opening] = []
    buoyancy: Optional[Buoyancy] = None


@dataclass(frozen=True)
class RealBoat:
    """A boat as its file describes it, its hull read and turned.

    Attributes:
        file: what the file says
        hull: watertight hull, in the boat's axes [m]
        to_mesh_file: 4x4 matrix, from the boat's axes to those of the mesh file
    """

    file: BoatFile
    hull: MeshBody
    to_mesh_file: Array

    @classmethod
    def read(cls, path: Path) -> "RealBoat":
        """Read a boat's file, and its mesh, found relatively to it.

        Raises:
            ValueError: if something in them is wrong
        """
        file = BoatFile.model_validate(tomllib.loads(path.read_text("utf-8")))
        return cls.of(file, trimesh.load_mesh(path.parent / file.hull.mesh))

    @classmethod
    def of(cls, file: BoatFile, mesh: trimesh.Trimesh) -> "RealBoat":
        """A boat, from what its file says and its hull's mesh, as in its file.

        Raises:
            ValueError: if something in them is wrong
        """
        mesh = mesh.copy()
        if not mesh.is_watertight:
            raise ValueError(
                f"{file.hull.mesh} is not watertight: close its holes first, "
                "for example with MeshLab or CGAL's alpha wrapping"
            )
        # Faces all turned outwards, whatever the program that wrote them.
        trimesh.repair.fix_normals(mesh)

        forward, up = AXES[file.hull.forward], AXES[file.hull.up]
        to_boat: Array = np.eye(4)
        to_boat[:3, :3] = METERS[file.hull.unit] * np.array(
            [forward, np.cross(up, forward), up]
        )
        mesh.apply_transform(to_boat)
        low, high = mesh.bounds
        center = _cut_plane(mesh) if file.hull.half else (low[1] + high[1]) / 2
        origin = np.array([low[0], center, low[2]])
        mesh.apply_translation(-origin)
        to_boat[:3, 3] = -origin
        if file.hull.half:
            mesh = _with_other_half(mesh)
        return cls(file, MeshBody(mesh), np.linalg.inv(to_boat).astype(np.float64))

    @cached_property
    def boat(self) -> Boat:
        """The boat as the optimizer wants it."""
        masses = np.array([item.mass for item in self.file.masses])
        positions = np.array([item.position for item in self.file.masses])
        density = self.file.buoyancy.density if self.file.buoyancy else 0.0
        return Boat(
            self.hull,
            displacement=masses.sum() / self.file.water_density,
            center_of_gravity=masses @ positions / masses.sum(),
            material_density=density / self.file.water_density,
        )

    def simplified(self, tolerance: float) -> Boat:
        """The same, its hull's surface moved by less than a tolerance [m], with
        fewer faces: quicker to float."""
        return replace(self.boat, hull=MeshBody(simplified(self.hull.mesh, tolerance)))

    def with_float(self, mesh: trimesh.Trimesh) -> tuple[Assembly, float, Array]:
        """The boat with a float, from its surface rather than the optimizer's
        cells: the body, its displacement [m³] and its center of gravity [m]."""
        bare = self.boat
        added = mesh.volume * bare.material_density
        displacement = bare.displacement + added
        center: Array = (
            bare.displacement * bare.center_of_gravity + added * mesh.center_mass
        ) / displacement
        return Assembly([self.hull, MeshBody(mesh)]), displacement, center

    def design_space(self, buoyancy: Buoyancy) -> DesignSpace:
        """Cells where material may go: in the box, out of the hull."""

        def allowed(points: Array) -> np.ndarray:
            free = np.ones(len(points), dtype=bool)
            for box in buoyancy.keep_clear:
                free &= ~box.contains(points)
            return free

        space = DesignSpace.around(
            buoyancy.low,
            buoyancy.high,
            buoyancy.cell,
            allowed,
            solid=self.simplified(buoyancy.cell * HULL_TOLERANCE_CELLS).hull.contains,
        )
        if not space.allowed.any():
            raise ValueError("No room for buoyancy: its box is all hull or kept clear")
        return space


def simplified(mesh: trimesh.Trimesh, tolerance: float) -> trimesh.Trimesh:
    """A watertight mesh with fewer faces, its surface moved by less than a
    tolerance [m]."""
    solid = Manifold(
        Mesh(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    )
    surface = solid.simplify(tolerance).to_mesh()
    return trimesh.Trimesh(
        surface.vert_properties[:, :3], surface.tri_verts, process=False
    )


def _cut_plane(half: trimesh.Trimesh) -> float:
    """Where a half hull was cut: its flattest side, port or starboard [m]."""
    length, _, height = half.extents
    sides = half.bounds[:, 1]
    offsets = np.abs(half.triangles[:, :, 1, None] - sides)
    areas = half.area_faces @ (offsets < CUT_TOLERANCE * length).all(axis=1)
    if areas.max() < LEAST_CUT_AREA * length * height:
        raise ValueError("The hull is said to be a half, but has no flat side")
    return float(sides[np.argmax(areas)])


def _with_other_half(half: trimesh.Trimesh) -> trimesh.Trimesh:
    """Whole hull, from a half cut at y = 0."""
    near = np.abs(half.vertices[:, 1]) < CUT_TOLERANCE * half.extents[0]
    half.vertices[near, 1] = 0
    other = half.copy()
    other.apply_transform(np.diag([1, -1, 1, 1]))
    return trimesh.boolean.union([half, other])
