"""The lightest float, in 3D, that makes a small catamaran self-righting.

The boat heels and trims freely. Writes the float as a mesh (STL) and checks
it: its righting arm is computed again from its surface, independently of the
grid on which it was found.
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import trimesh

from hydrostatic.flotation import MeshBody, righting_arm_curve
from hydrostatic.topology import Boat, DesignSpace, heels_to_check, minimize_material

LENGTH, BEAM = 5.0, 2.5  # of the boat [m]
HULL_WIDTH, HULL_DEPTH, BOW_LENGTH = 0.5, 0.5, 1.5  # of each hull [m]
DISPLACEMENT = 0.6  # [m³], 600 kg in fresh water
CENTER_OF_GRAVITY = np.array([-0.3, 0.0, -0.2])  # [m], the decks being at z = 0
FOAM_DENSITY = 0.05  # relative to water
CLEARANCE, TOP = 0.3, 2.5  # lowest and highest the float can be [m]
MARGIN = 0.05  # how much higher the center of gravity could be [m]
RADIUS = 0.2  # of smoothing, about the least thickness [m]
COST_DOUBLES_AT = 1.5  # height at which material costs twice what it does at 0 [m]
HEEL_STEP_DEG = 5


def hull() -> trimesh.Trimesh:
    """Two hulls with pointed bows, decks at z = 0."""
    stern, shoulder, bow = -LENGTH / 2, LENGTH / 2 - BOW_LENGTH, LENGTH / 2
    half = HULL_WIDTH / 2
    plan = [
        (stern, -half),
        (stern, half),
        (shoulder, half),
        (shoulder, -half),
        (bow, 0),
    ]
    points = [(x, y, z) for x, y in plan for z in (-HULL_DEPTH, 0)]
    offset = (BEAM - HULL_WIDTH) / 2
    return trimesh.util.concatenate(
        [
            trimesh.convex.convex_hull(np.add(points, (0, side * offset, 0)))
            for side in (-1, 1)
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=float, default=0.1, help="side of a cell [m]")
    parser.add_argument("--output", default="float.stl", help="mesh to write")
    parser.add_argument("--picture", help="picture to write, rather than show")
    arguments = parser.parse_args()

    boat = Boat(MeshBody(hull()), DISPLACEMENT, CENTER_OF_GRAVITY, FOAM_DENSITY)
    space = DesignSpace.around(
        (-LENGTH / 2, -BEAM / 2, CLEARANCE),
        (LENGTH / 2, BEAM / 2, TOP),
        arguments.cell,
        lambda points: np.ones(len(points), dtype=bool),
    )
    start = time.perf_counter()
    design = minimize_material(
        boat,
        space,
        heels_to_check(HEEL_STEP_DEG),
        MARGIN,
        RADIUS,
        cost=lambda points: 1 + (points[:, 2] / COST_DOUBLES_AT) ** 2,
    )
    print(
        f"{space.allowed.sum()} cells, {design.evaluations} designs tried "
        f"in {time.perf_counter() - start:.0f} s, "
        f"center of gravity at most {design.missing_height:.3f} m too high"
    )

    mesh = space.mesh(design.fillings)
    mesh.export(arguments.output)
    parts = len(mesh.split())
    print(f"Float of {mesh.volume:.3f} m³ in {parts} part(s): {arguments.output}")

    # From the surface alone, at heels the optimizer did not look at too.
    surface = MeshBody(mesh)
    weight = FOAM_DENSITY * mesh.volume
    displacement = DISPLACEMENT + weight
    center = (
        DISPLACEMENT * CENTER_OF_GRAVITY + weight * mesh.center_mass
    ) / displacement
    both = MeshBody(trimesh.util.concatenate([boat.hull.mesh, surface.mesh]))
    heels_deg = np.arange(1, 180)
    curves = {
        label: righting_arm_curve(*loaded, np.deg2rad(heels_deg))
        for label, loaded in {
            "hull alone": (boat.hull, DISPLACEMENT, CENTER_OF_GRAVITY),
            "with its float": (both, displacement, center),
        }.items()
    }
    lowest = min(flotation.righting_arm for flotation in curves["with its float"])
    print(f"Lowest righting arm from 1° to 179°: {lowest:.3f} m")

    figure = plt.figure(figsize=(12, 5))
    view = figure.add_subplot(1, 2, 1, projection="3d")
    for part, color in ((boat.hull.mesh, "tab:gray"), (mesh, "tab:orange")):
        view.plot_trisurf(*part.vertices.T, triangles=part.faces, color=color)
    view.set_aspect("equal")
    plot = figure.add_subplot(1, 2, 2)
    for label, curve in curves.items():
        plot.plot(
            heels_deg, [flotation.righting_arm for flotation in curve], label=label
        )
    plot.axhline(0, color="black", linewidth=0.8)
    plot.set(xlabel="Heel [°]", ylabel="Righting arm GZ [m], trim free")
    plot.legend()
    figure.tight_layout()
    if arguments.picture:
        figure.savefig(arguments.picture, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
