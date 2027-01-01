import numpy as np
import pytest
import trimesh
from shapely.geometry import MultiPolygon, Polygon, box

from hydrostatic.flotation import (
    Assembly,
    Attitude,
    GridBody,
    MeshBody,
    extrude_section,
    float_at_heel,
    righting_arm_curve,
)
from hydrostatic.hydrostatic_2d import (
    close_curve,
    compute_righting_arm,
    join_polygons,
    rotate,
)

HULLS = [
    [[-1, 0], [-2, 0], [-2, -1], [-1, -1]],
    [[1, 0], [1, -1], [2, -1], [2, 0]],
]
CATAMARAN = extrude_section(MultiPolygon([Polygon(hull) for hull in HULLS]))


def barge(length: float, width: float, height: float) -> MeshBody:
    return MeshBody(trimesh.creation.box(extents=[length, width, height]))


def grid_barge(shape: tuple[int, int, int], cell: float) -> GridBody:
    centers = (np.argwhere(np.ones(shape)) - (np.array(shape) - 1) / 2) * cell
    return GridBody(centers, np.full(len(centers), cell**3), cell)


def test_barge_afloat_has_the_textbook_metacentric_heights():
    length, width, height, draft = 5.0, 2.0, 1.0, 0.4
    flotation = float_at_heel(
        barge(length, width, height), length * width * draft, [0, 0, 0], heel=0
    )
    assert flotation.draft == pytest.approx(draft - height / 2)
    gravity_over_buoyancy = height / 2 - draft / 2
    assert flotation.energy_height == pytest.approx(gravity_over_buoyancy)
    for size, direction in [(width, [0, 1, 0]), (length, [1, 0, 0])]:
        assert flotation.metacentric_height(np.array(direction)) == pytest.approx(
            size**2 / 12 / draft - gravity_over_buoyancy
        )


@pytest.mark.parametrize("heel_deg", [0, 7, 45, 90, 133, 175, -60])
def test_section_agrees_with_2d(heel_deg):
    center_of_gravity = [0.1, -0.2]
    heel = np.deg2rad(heel_deg)
    hulls = close_curve(join_polygons(HULLS))
    arm, metacentric_height = compute_righting_arm(
        curve_points=rotate(hulls, heel),
        target_area=0.9,
        center_of_gravity=rotate([center_of_gravity], heel)[0],
    )
    flotation = float_at_heel(
        CATAMARAN, 0.9, [0, *center_of_gravity], heel, free_trim=False
    )
    assert flotation.righting_arm == pytest.approx(arm, abs=1e-8)
    if heel_deg not in (0, 90):  # A flat side on the water misleads the 2D code.
        assert flotation.metacentric_height(flotation.attitude.lever) == pytest.approx(
            metacentric_height, abs=1e-6
        )


@pytest.mark.parametrize("heel_deg", [10, 80, 170])
def test_righting_arm_is_the_slope_of_energy(heel_deg):
    """Trim being free, and the boat not alike fore and aft."""
    hull = MeshBody(
        trimesh.creation.cone(radius=1, height=4).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        )
    )
    step = 1e-4
    heels = np.deg2rad(heel_deg) + np.array([-step, 0, step])
    low, middle, high = righting_arm_curve(hull, 1.5, [1.2, 0.1, -0.3], heels)
    assert abs(middle.trim) > 1e-2
    assert middle.gravity_to_buoyancy @ middle.attitude.fore == pytest.approx(
        0, abs=1e-6
    )
    slope = (high.energy_height - low.energy_height) / (2 * step)
    assert middle.righting_arm * np.cos(middle.trim) == pytest.approx(slope, abs=1e-5)


def test_grid_is_the_mesh_it_stands_for():
    cell = 0.05
    shape = (40, 20, 10)
    mesh = barge(*(n * cell for n in shape))
    grid = grid_barge(shape, cell)
    for heel_deg in (0, 30, 90, 160):
        exact, approximate = (
            float_at_heel(body, 0.4, [0.05, 0.02, 0.1], np.deg2rad(heel_deg))
            for body in (mesh, grid)
        )
        assert approximate.righting_arm == pytest.approx(
            exact.righting_arm, abs=cell / 20
        )
        assert approximate.trim == pytest.approx(exact.trim, abs=2e-3)


def test_assembly_of_halves_is_the_whole():
    whole = extrude_section(box(-1, 0, 1, 1))
    halves = Assembly(
        [extrude_section(box(-1, 0, 0, 1)), extrude_section(box(0, 0, 1, 1))]
    )
    up = Attitude.from_angles(0.3, 0.1).up
    one, two = whole.immersion(up, 0.4), halves.immersion(up, 0.4)
    assert two.volume == pytest.approx(one.volume)
    np.testing.assert_allclose(two.moment, one.moment, atol=1e-12)
    np.testing.assert_allclose(two.waterplane, one.waterplane, atol=1e-12)


def test_too_heavy_a_boat_sinks():
    with pytest.raises(ValueError, match="sinks"):
        float_at_heel(barge(1, 1, 1), 1.1, [0, 0, 0], heel=0)


def test_an_open_mesh_is_refused():
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(len(mesh.faces)) > 0)
    with pytest.raises(ValueError, match="watertight"):
        MeshBody(mesh)
