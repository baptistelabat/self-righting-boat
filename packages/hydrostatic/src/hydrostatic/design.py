# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Design a float for a real boat: search, cut it to the hull, check it."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh

from hydrostatic.boat_file import HULL_TOLERANCE_CELLS, Buoyancy, RealBoat
from hydrostatic.flotation import Array
from hydrostatic.stability import Stability
from hydrostatic.topology import (
    DesignSpace,
    Support,
    heels_to_check,
    minimize_material,
)

HEEL_STEP_DEG = 10.0  # between heels that the optimizer checks
# Most that the center of gravity can be off the centerline when optimizing,
# relative to the beam: floats are alike on both sides.
MAX_OFF_CENTER = 1e-3
# How long and thin the links from float to hull can be: the optimizer's limit on
# volume x distance / section, relative to the squared height of the space. Each
# leads to another shape, and the best is not known beforehand: all are tried.
SLENDERNESSES = (0.25, 0.5, 0.75, 1.0)
# Spare height lost from the optimizer's cells and heels to the float's surface and
# to all attitudes, in cells: asked on top of the margin. About what was seen.
SURFACE_ALLOWANCE_CELLS = 0.5


@dataclass(frozen=True)
class Candidate:
    """A float, cut to the hull's shape, and the boat's stability with it.

    Neither exists if nothing that was found touches the hull.
    """

    mesh: Optional[trimesh.Trimesh]
    stability: Optional[Stability]

    def rank(self, margin: float) -> tuple[int, float]:
        """The lower the better: first the floats which give the margin asked [m],
        then those which just work, the lightest first; then the others, the
        nearest to work first."""
        if self.mesh is None or self.stability is None:
            return 3, 0.0
        if not self.stability.is_self_righting:
            return 2, -self.stability.spare_height
        return int(self.stability.spare_height < margin), float(self.mesh.volume)


def find_float(
    boat: RealBoat,
    buoyancy: Buoyancy,
    slenderness: float,
    report: Optional[Callable[[float, DesignSpace, Array], None]] = None,
) -> Candidate:
    """Little buoyancy that makes a boat self-righting, cut to its hull's shape.

    Args:
        boat: the boat
        buoyancy: what may be added
        slenderness: of its links to the hull, see ``SLENDERNESSES``
        report: told how far the search is, from 0 to 1, the space, and how full
            each cell is, as it goes

    Raises:
        ValueError: if the boat is loaded to one side
    """
    beam = boat.hull.mesh.extents[1]
    if abs(boat.boat.center_of_gravity[1]) > MAX_OFF_CENTER * beam:
        raise ValueError(
            "The center of gravity must be on the centerline to look for a float, "
            f"it is at y = {boat.boat.center_of_gravity[1]:.3f} m"
        )
    doubles_at = buoyancy.cost_doubles_at

    def cost(points: Array) -> Array:
        """Relative cost of material, growing with height."""
        if doubles_at is None:
            return np.ones(len(points))
        return np.asarray(1 + (points[:, 2] / doubles_at) ** 2)

    space = boat.design_space(buoyancy)
    height = buoyancy.high[2] - buoyancy.low[2]
    design = minimize_material(
        boat.simplified(buoyancy.cell * HULL_TOLERANCE_CELLS),
        space,
        heels_to_check(HEEL_STEP_DEG),
        buoyancy.margin + SURFACE_ALLOWANCE_CELLS * buoyancy.cell,
        buoyancy.thickness,
        cost,
        support=Support.of(space, slenderness * height**2),
        report=None
        if report is None
        else lambda done, fillings: report(done, space, fillings),
    )
    mesh = space.mesh(design.fillings, boat.hull.mesh)
    if mesh.is_empty:
        return Candidate(None, None)
    return Candidate(mesh, Stability.of(*boat.with_float(mesh)))
