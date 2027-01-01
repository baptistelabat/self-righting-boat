"""The least material that makes the section of a catamaran self-righting.

The section is that of ``optimisation.py``, where the arch is given and only its
size is sought. Here nothing is given but the space above the deck.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import MultiPolygon, box

from hydrostatic.flotation import extrude_section, righting_arm_curve
from hydrostatic.topology import Boat, DesignSpace, heels_to_check, minimize_material

HULLS = MultiPolygon([box(-2, -1, -1, 0), box(1, -1, 2, 0)])  # [m]
DISPLACEMENT = 0.9  # [m²]
CENTER_OF_GRAVITY = np.array([0.0, 0.0, -0.2])  # [m]
FOAM_DENSITY = 0.05  # relative to water
HALF_WIDTH, CLEARANCE, TOP = 3.0, 0.1, 4.0  # of the space allowed [m]
MARGIN = 0.1  # how much higher the center of gravity could be [m]
RADIUS = 0.2  # of smoothing, about the least thickness [m]
COST_DOUBLES_AT = 2.0  # height at which material costs twice what it does at 0 [m]
HEEL_STEP_DEG = 5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=float, default=0.05, help="side of a cell [m]")
    parser.add_argument("--picture", help="picture to write, rather than show")
    arguments = parser.parse_args()

    boat = Boat(extrude_section(HULLS), DISPLACEMENT, CENTER_OF_GRAVITY, FOAM_DENSITY)
    space = DesignSpace.around(
        (0, -HALF_WIDTH, 0),
        (0, HALF_WIDTH, TOP),
        arguments.cell,
        lambda points: points[:, 2] > CLEARANCE,
    )
    design = minimize_material(
        boat,
        space,
        heels_to_check(HEEL_STEP_DEG),
        MARGIN,
        RADIUS,
        cost=lambda points: 1 + (points[:, 2] / COST_DOUBLES_AT) ** 2,
    )

    heels_deg = np.arange(1, 180)
    curve = righting_arm_curve(
        *boat.loaded(space.body(design.solid)), np.deg2rad(heels_deg), free_trim=False
    )
    arms = [flotation.righting_arm for flotation in curve]
    print(
        f"{len(design.fillings)} cells, {design.evaluations} designs tried, "
        f"{design.volume:.2f} m² of material, lowest righting arm {min(arms):.4f} m"
    )

    figure, (section, plot) = plt.subplots(1, 2, figsize=(12, 5))
    section.imshow(
        space.grid(design.fillings)[0].T,
        origin="lower",
        extent=(-HALF_WIDTH, HALF_WIDTH, 0, TOP),
        cmap="Oranges",
    )
    for hull in HULLS.geoms:
        section.fill(*hull.exterior.xy, color="tab:gray")
    section.set(xlabel="y [m]", ylabel="z [m]", ylim=(-1.2, TOP))
    plot.plot(heels_deg, arms)
    plot.axhline(0, color="black", linewidth=0.8)
    plot.set(xlabel="Heel [°]", ylabel="Righting arm GZ [m]")
    figure.tight_layout()
    if arguments.picture:
        figure.savefig(arguments.picture, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()
