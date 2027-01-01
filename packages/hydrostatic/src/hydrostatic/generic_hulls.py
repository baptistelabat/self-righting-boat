# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Generic hulls to start from, without a mesh of one's own.

They have the proportions of a kind of boat, not the lines of a real one, and THE
MASSES ARE GUESSES: they show what to enter.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import trimesh

from hydrostatic.boat_file import BoatFile, Box, Buoyancy, Hull, Mass, Opening

STATIONS = 41  # sections along a hull
POINTS = 13  # of a section, from the keel to the sheer, and as many to the top
# Half-breadth and height of a stem or a stern that ends in a point, relative to
# the largest: a mesh needs faces of some size.
POINTED = 0.02
# Cells in the box where buoyancy may go, about: few enough for a browser.
CELLS = 3000
CELLS_THICK = 2  # least thickness of the float, in cells
FOAM_DENSITY = 50.0  # [kg/m³], skin included


@dataclass(frozen=True)
class Lines:
    """Shape of a hull, in fractions of its length, breadth and depth.

    Attributes:
        widest: where the hull is the widest, from the stern
        transom: breadth at the stern
        fullness: how long the hull stays wide, 1 for straight sides to a point
        rocker: height of the keel at the stern and at the bow
        sheer: how much higher than amidships the deck is at the stern and the bow
        bilge: exponent of the sections: 1 for a V, 2 for an ellipse, more for a box
        cabins: from, to, and height over the deck
    """

    widest: float
    transom: float
    fullness: float
    rocker: tuple[float, float]
    sheer: tuple[float, float]
    bilge: float
    cabins: tuple[tuple[float, float, float], ...] = ()


DECK_CAMBER = 0.05  # height of the deck amidships over the sheer
CABIN_ROUNDNESS = 4.0  # exponent of a cabin's sections, as ``bilge``
CABIN_END = 0.04  # length over which a cabin rises


def loft(lines: Lines) -> trimesh.Trimesh:
    """Closed mesh, one unit long, and about one wide and deep."""
    stations = np.linspace(0, 1, STATIONS)
    angles = np.linspace(0, np.pi / 2, POINTS)
    rings = []
    for x in stations:
        ahead = x >= lines.widest
        away = (
            (x - lines.widest) / (1 - lines.widest)
            if ahead
            else (lines.widest - x) / lines.widest
        )
        end = POINTED if ahead else lines.transom
        breadth = (1 - (1 - end) * away**lines.fullness) / 2
        keel = lines.rocker[int(ahead)] * away**2
        sheer = 1 + lines.sheer[int(ahead)] * away**2
        top, roundness = DECK_CAMBER, 2.0
        for start, stop, height in lines.cabins:
            inside = min(x - start, stop - x) / CABIN_END
            if inside > 0:
                top, roundness = (
                    DECK_CAMBER + height * min(inside, 1),
                    CABIN_ROUNDNESS,
                )
        sides = [
            (
                breadth * np.sin(angles) ** (2 / lines.bilge),
                sheer - (sheer - keel) * np.cos(angles) ** (2 / lines.bilge),
            ),
            (
                breadth * np.cos(angles[1:]) ** (2 / roundness),
                sheer + top * np.sin(angles[1:]) ** (2 / roundness),
            ),
        ]
        y, z = np.concatenate(sides, axis=1)
        y[-1] = 0  # on the centerline, exactly
        # Up one side, down the other.
        ring = np.column_stack(
            [np.concatenate([y, -y[-2:0:-1]]), np.concatenate([z, z[-2:0:-1]])]
        )
        rings.append(np.column_stack([np.full(len(ring), x), ring]))

    around = len(rings[0])
    here = np.arange(around)
    after = (here + 1) % around
    faces = []
    for station in range(STATIONS - 1):
        a, b = station * around + here, station * around + after
        faces += [
            np.column_stack([a, b, a + around]),
            np.column_stack([b, b + around, a + around]),
        ]
    vertices = np.concatenate(rings)
    for station in (0, STATIONS - 1):
        first = station * around
        faces.append(
            np.column_stack(
                [first + here, first + after, np.full(around, len(vertices))]
            )
        )
        vertices = np.vstack([vertices, rings[station].mean(axis=0)])
    mesh = trimesh.Trimesh(vertices, np.concatenate(faces), process=False)
    trimesh.repair.fix_normals(mesh)
    return mesh


HULL_BREADTH = 0.2  # of each hull of a catamaran, relative to its beam
BRIDGE = ((0.2, 0.72), (0.84, 1.02))  # its bridge deck: along x, and up


def catamaran() -> trimesh.Trimesh:
    """Two slender hulls and a bridge deck."""
    lines = Lines(0.4, 0.5, 2.5, (0.1, 0.25), (0, 0.1), 2.5)
    hulls = []
    for side in (-1, 1):
        hull = loft(lines)
        hull.apply_scale([1, HULL_BREADTH, 1])
        hull.apply_translation([0, side * (1 - HULL_BREADTH) / 2, 0])
        hulls.append(hull)
    (start, stop), (low, high) = BRIDGE
    half = (1 - HULL_BREADTH) / 2
    deck = trimesh.creation.box(bounds=[(start, -half, low), (stop, half, high)])
    return trimesh.boolean.union([*hulls, deck])


Fractions = tuple[float, float, float]


@dataclass(frozen=True)
class GenericHull:
    """A kind of boat.

    Attributes:
        name: what it is called
        description: in a sentence
        size: length, breadth and height [m]
        shape: its mesh, scaled to ``size`` whatever its own
        masses: what is on board, its mass [kg], and where, in fractions of the size
        openings: name, and where, in fractions of the size
        keep_clear: where no buoyancy goes: two corners, in fractions of the size
        room: how high buoyancy may go, in heights of the hull
    """

    name: str
    description: str
    size: tuple[float, float, float]
    shape: Callable[[], trimesh.Trimesh]
    masses: tuple[tuple[str, float, Fractions], ...]
    openings: tuple[tuple[str, Fractions], ...] = ()
    keep_clear: tuple[tuple[Fractions, Fractions], ...] = field(default=())
    room: float = 2.0

    def mesh(self, size: Sequence[float]) -> trimesh.Trimesh:
        """The hull, of a given length, breadth and height [m]."""
        mesh = self.shape()
        mesh.apply_translation(-mesh.bounds[0])
        mesh.apply_scale(np.asarray(size) / mesh.extents)
        return mesh

    def boat_file(self, key: str) -> BoatFile:
        """The boat with its masses and where buoyancy may go."""
        length, breadth, height = self.size

        def at(place: Fractions) -> tuple[float, float, float]:
            x, y, z = (
                round(float(part * whole), 2)
                for part, whole in zip(place, self.size, strict=True)
            )
            return x, y, z

        return BoatFile(
            name=self.name,
            hull=Hull(mesh=f"{key}.stl", unit="m"),  # type: ignore[arg-type]
            masses=[
                Mass(name=name, mass=mass, position=at(place))
                for name, mass, place in self.masses
            ],
            openings=[
                Opening(name=name, position=at(place)) for name, place in self.openings
            ],
            buoyancy=default_buoyancy(
                (length, breadth, height),
                [Box(low=at(low), high=at(high)) for low, high in self.keep_clear],
                self.room,
            ),
        )


LEAST_ROOM = 0.4  # lowest place for buoyancy, relative to the hull's height


def default_buoyancy(
    size: tuple[float, float, float],
    keep_clear: list[Box] | None = None,
    room: float = 2.0,
) -> Buoyancy:
    """Buoyancy anywhere on a hull, from its sides up, within its breadth.

    Args:
        size: the hull's length, breadth and height [m]
        keep_clear: where there is none
        room: how high it may go, in heights of the hull
    """
    length, breadth, height = size
    low, high = LEAST_ROOM * height, room * height
    cell = (length * breadth * (high - low) / CELLS) ** (1 / 3)
    cell = float(f"{cell:.2g}")
    return Buoyancy(
        low=(0, -breadth / 2, round(low, 2)),
        high=(length, breadth / 2, round(high, 2)),
        density=FOAM_DENSITY,
        cell=cell,
        thickness=CELLS_THICK * cell,
        # Of the order of what is asked of a real one, and of what cells can tell.
        margin=round(cell / 4, 3),
        keep_clear=keep_clear or [],
    )


GENERIC_HULLS = {
    "kayak": GenericHull(
        "Sea kayak",
        "Long and narrow, its paddler's weight high above the water.",
        (5.2, 0.58, 0.36),
        lambda: loft(Lines(0.48, POINTED, 1.8, (0.45, 0.5), (0.25, 0.4), 2.6)),
        (("hull", 25, (0.5, 0, 0.4)), ("paddler", 80, (0.47, 0, 0.9))),
        (("cockpit", (0.5, 0, 0.85)),),
        (((0.38, -0.5, 0.0), (0.66, 0.5, 4.0)),),
        room=3.0,
    ),
    "dinghy": GenericHull(
        "Decked dinghy",
        "Wide and flat, stable both ways up.",
        (4.2, 1.5, 0.6),
        lambda: loft(Lines(0.4, 0.8, 2.2, (0.15, 0.6), (0, 0.15), 3.0)),
        (("hull", 80, (0.45, 0, 0.5)), ("crew", 75, (0.35, 0, 1.3))),
        keep_clear=(((0.1, -0.35, 0.5), (0.6, 0.35, 4.0)),),
        room=2.5,
    ),
    "keelboat": GenericHull(
        "Keelboat",
        "A coachroof and ballast in a bulb; the keel itself is not drawn.",
        (9.0, 3.0, 1.9),
        lambda: loft(
            Lines(0.4, 0.7, 2.2, (0.3, 0.65), (0, 0.15), 2.3, cabins=((0.3, 0.7, 0.3),))
        ),
        (
            ("hull, deck and rig", 2400, (0.45, 0, 0.75)),
            ("ballast", 1100, (0.47, 0, -0.7)),
            ("crew and equipment", 500, (0.35, 0, 0.75)),
        ),
        (("companionway", (0.3, 0, 0.85)),),
        (((0.0, -0.3, 0.5), (0.28, 0.3, 4.0)),),
    ),
    "rowing": GenericHull(
        "Ocean rowing boat",
        "A cabin at each end: most right themselves with both closed.",
        (7.2, 1.7, 1.5),
        lambda: loft(
            Lines(
                0.45,
                0.45,
                2.2,
                (0.25, 0.5),
                (0.05, 0.2),
                2.4,
                cabins=((0.03, 0.33, 0.75), (0.72, 0.95, 0.6)),
            )
        ),
        (
            ("hull", 350, (0.5, 0, 0.35)),
            ("food and equipment", 400, (0.5, 0, 0.15)),
            ("crew", 160, (0.45, 0, 0.55)),
        ),
        (("aft hatch", (0.33, 0, 0.75)), ("bow hatch", (0.72, 0, 0.75))),
        (((0.34, -0.5, 0.3), (0.71, 0.5, 4.0)),),
        room=1.4,
    ),
    "rescue": GenericHull(
        "Rescue boat",
        "A heavy motor boat with a closed wheelhouse.",
        (8.5, 2.8, 2.6),
        lambda: loft(
            Lines(
                0.4, 0.85, 2.6, (0.02, 0.55), (0, 0.2), 1.8, cabins=((0.35, 0.68, 0.9),)
            )
        ),
        (
            ("hull and wheelhouse", 2600, (0.45, 0, 0.42)),
            ("engines and fuel", 1400, (0.2, 0, 0.25)),
            ("crew and equipment", 600, (0.48, 0, 0.5)),
        ),
        (("wheelhouse door", (0.35, 0, 0.65)),),
        (((0.69, -0.5, 0.5), (1.0, 0.5, 4.0)),),
        room=1.5,
    ),
    "catamaran": GenericHull(
        "Catamaran",
        "Very stable, upside down too: the float looked for at first is not enough.",
        (5.5, 2.5, 0.8),
        catamaran,
        (("boat", 150, (0.45, 0, 0.7)), ("crew", 150, (0.35, 0, 1.4))),
        keep_clear=(((0.0, -0.5, 1.02), (0.6, -0.1, 2.5)),)
        + (((0.0, 0.1, 1.02), (0.6, 0.5, 2.5)),),
        room=4.0,
    ),
}
