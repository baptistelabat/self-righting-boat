# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The ``self-righting`` command: analyze a boat described in a file, or find the
least buoyancy that makes it right itself."""

import argparse
import os
import sys
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import trimesh
from matplotlib.figure import Figure

from hydrostatic.boat_file import Buoyancy, RealBoat
from hydrostatic.flotation import Array, Assembly, MeshBody
from hydrostatic.stability import HEELS_DEG, Stability, signed_degrees
from hydrostatic.topology import Support, heels_to_check, minimize_material

HEEL_STEP_DEG = 10.0  # between heels that the optimizer checks
# Most that the center of gravity can be off the centerline when optimizing,
# relative to the beam: floats are alike on both sides.
MAX_OFF_CENTER = 1e-3
# How long and thin the links from float to hull can be: the optimizer's limit on
# volume x distance / section, relative to the squared height of the space. Each
# leads to another shape, and the best is not known beforehand: all are tried.
SLENDERNESSES = (0.25, 0.5, 0.75, 1.0)
# The optimizer works on a hull simplified to this part of a cell.
HULL_TOLERANCE_CELLS = 0.1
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


def describe(boat: RealBoat, stability: Stability) -> str:
    """Stability in words."""
    upright, hull = stability.upright, boat.hull.mesh
    length, beam, height = hull.extents
    immersed = upright.draft - float((hull.vertices @ upright.attitude.up).min())
    highest = int(np.argmax(stability.arms))
    lines = [
        f"Hull: {length:.2f} x {beam:.2f} x {height:.2f} m, {hull.volume:.2f} m³",
        f"Displacement: {upright.immersion.volume * boat.file.water_density:.0f} kg, "
        f"{upright.immersion.volume / stability.volume:.0%} of what it can float",
        f"Afloat: draft {immersed:.2f} m, "
        f"bow {'up' if upright.trim > 0 else 'down'} "
        f"{abs(np.rad2deg(upright.trim)):.1f}°, "
        f"GM {upright.metacentric_height(upright.attitude.lever):.2f} m",
        f"Largest righting arm: {stability.arms[highest]:.2f} m "
        f"at {abs(signed_degrees(float(HEELS_DEG[highest]))):.0f}°",
    ]
    for opening in boat.file.openings:
        heel = stability.flooding_heel_deg(opening.position)
        when = "stays dry" if heel is None else f"goes under at {heel:.0f}°"
        lines.append(f"Opening '{opening.name}': {when}")
    if stability.is_self_righting:
        lines.append(
            "SELF-RIGHTING from any attitude; its center of gravity could be "
            f"{stability.spare_height:.2f} m higher"
        )
    else:
        stays = "; ".join(
            f"heel {rest.heel_deg:.0f}°, trim {rest.trim_deg:.0f}°"
            for rest in stability.capsized
        )
        lines.append(
            f"NOT SELF-RIGHTING: it can stay capsized ({stays}); its center of "
            f"gravity is {-stability.spare_height:.2f} m too high"
        )
    heel = stability.vanishing_heel_deg
    if heel is not None:
        lines.append(
            f"MARGINAL: held at {heel:.0f}°, it does not come back by itself"
            if stability.is_self_righting
            else f"Stability is lost past {heel:.0f}°"
        )
    return "\n".join(lines)


def find_float(boat: RealBoat, buoyancy: Buoyancy, slenderness: float) -> Candidate:
    """Little buoyancy that makes a boat self-righting, cut to its hull's shape.

    Args:
        boat: the boat
        buoyancy: what may be added
        slenderness: of its links to the hull, see ``SLENDERNESSES``
    """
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
    )
    mesh = space.mesh(design.fillings, boat.hull.mesh)
    if mesh.is_empty:
        return Candidate(None, None)
    return Candidate(mesh, with_float(boat, mesh, buoyancy.density))


def with_float(boat: RealBoat, mesh: trimesh.Trimesh, density: float) -> Stability:
    """Stability with a float, from its surface rather than the optimizer's cells."""
    bare = boat.boat
    added = mesh.volume * density / boat.file.water_density
    displacement = bare.displacement + added
    center = (
        bare.displacement * bare.center_of_gravity + added * mesh.center_mass
    ) / displacement
    return Stability.of(Assembly([boat.hull, MeshBody(mesh)]), displacement, center)


def write_curves(folder: Path, curves: Mapping[str, Stability]) -> None:
    """Righting arms, as a table and as a picture."""
    table = np.column_stack([HEELS_DEG, *(curve.arms for curve in curves.values())])
    names = [f"righting arm {name} [m]" for name in curves]
    np.savetxt(
        folder / "righting_arm.csv",
        table,
        fmt="%.4f",
        delimiter=",",
        header=",".join(["heel [deg]", *names]),
        comments="",
    )
    figure = Figure(figsize=(8, 5), layout="tight")
    plot = figure.add_subplot()
    for name, curve in curves.items():
        plot.plot(HEELS_DEG, curve.arms, label=name)
    plot.axhline(0, color="black", linewidth=0.8)
    plot.set(
        xlabel="Heel [°]",
        ylabel="Righting arm GZ [m], trim free",
        xlim=(0, 360),
        xticks=range(0, 361, 45),
    )
    plot.grid(alpha=0.3)
    plot.legend()
    figure.savefig(folder / "righting_arm.png", dpi=150)


def write_picture(folder: Path, boat: RealBoat, addition: trimesh.Trimesh) -> None:
    """The hull and its float, seen from two sides."""
    figure = Figure(figsize=(12, 5), layout="tight")
    for index, azimuth in enumerate((-60, 150), start=1):
        view: Any = figure.add_subplot(1, 2, index, projection="3d")
        for mesh, color in ((boat.hull.mesh, "tab:gray"), (addition, "orange")):
            view.plot_trisurf(*mesh.vertices.T, triangles=mesh.faces, color=color)
        view.set_aspect("equal")
        view.view_init(elev=25, azim=azimuth)
    figure.savefig(folder / "float.png", dpi=150)


def analyze(boat: RealBoat, folder: Path) -> bool:
    """Report on a boat as it is; returns whether it rights itself."""
    stability = Stability.of(
        boat.hull, boat.boat.displacement, boat.boat.center_of_gravity
    )
    print(describe(boat, stability))
    write_curves(folder, {"as it is": stability})
    return stability.is_self_righting


def optimize(boat: RealBoat, folder: Path) -> bool:
    """Find a float, check it and write it; returns whether the boat rights itself."""
    buoyancy = boat.file.buoyancy
    if buoyancy is None:
        raise ValueError("The boat's file says nothing of [buoyancy]")
    bare = Stability.of(boat.hull, boat.boat.displacement, boat.boat.center_of_gravity)
    print(describe(boat, bare))
    if bare.is_self_righting and bare.spare_height >= buoyancy.margin:
        print("\nNo float is needed.")
        return True

    beam = boat.hull.mesh.extents[1]
    if abs(boat.boat.center_of_gravity[1]) > MAX_OFF_CENTER * beam:
        raise ValueError(
            "The center of gravity must be on the centerline to look for a float, "
            f"it is at y = {boat.boat.center_of_gravity[1]:.3f} m"
        )
    print("\nLooking for floats, this takes minutes:", flush=True)
    candidates = []
    with ProcessPoolExecutor(min(len(SLENDERNESSES), os.cpu_count() or 1)) as pool:
        tries = [
            pool.submit(find_float, boat, buoyancy, slenderness)
            for slenderness in SLENDERNESSES
        ]
        for attempt in as_completed(tries):
            candidate = attempt.result()
            candidates.append(candidate)
            if candidate.mesh is None or candidate.stability is None:
                print("- nothing that holds to the hull", flush=True)
            else:
                works = candidate.stability.is_self_righting
                print(
                    f"- {candidate.mesh.volume:.2f} m³, "
                    f"{'self-righting' if works else 'not enough'}, "
                    f"spare height {candidate.stability.spare_height:.2f} m",
                    flush=True,
                )
    best = min(candidates, key=lambda candidate: candidate.rank(buoyancy.margin))
    if best.mesh is None or best.stability is None:
        raise ValueError("No float found: give it more room, next to the hull")

    mesh, stability = best.mesh, best.stability
    print(
        f"\nWith a float of {mesh.volume:.2f} m³, "
        f"{mesh.volume * buoyancy.density:.0f} kg, {mesh.body_count} piece(s):"
    )
    print(describe(boat, stability))
    if not stability.is_self_righting:
        print("WARNING: the float is not enough. Give it more room or finer cells.")
    elif stability.spare_height < buoyancy.margin:
        print(f"WARNING: the margin asked is {buoyancy.margin:.2f} m: ask for more.")

    write_curves(folder, {"as it is": bare, "with its float": stability})
    write_picture(folder, boat, mesh)
    # In the hull file's own axes and unit: it opens in its place.
    mesh.copy().apply_transform(boat.to_mesh_file).export(folder / "float.stl")
    return stability.is_self_righting


def main() -> int:
    """Returns 0 if the boat rights itself, 1 if not, 2 if something is wrong."""
    parser = argparse.ArgumentParser(prog="self-righting", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action, text in (
        (analyze, "say whether the boat rights itself"),
        (optimize, "find the least buoyancy that makes it right itself"),
    ):
        command = commands.add_parser(action.__name__, help=text)
        command.add_argument("boat", type=Path, help="the boat's TOML file")
        command.add_argument(
            "--output", type=Path, default=Path("results"), help="folder to write in"
        )
        command.set_defaults(action=action)
    arguments = parser.parse_args()
    try:
        boat = RealBoat.read(arguments.boat)
        arguments.output.mkdir(parents=True, exist_ok=True)
        print(f"== {boat.file.name} ==")
        rights_itself = arguments.action(boat, arguments.output)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(f"Written in {arguments.output}/")
    return 0 if rights_itself else 1


if __name__ == "__main__":
    sys.exit(main())
