import numpy as np
import pytest
import trimesh
from shapely.geometry import MultiPolygon, box

from hydrostatic.flotation import (
    MeshBody,
    extrude_section,
    float_at_heel,
    righting_arm_curve,
)
from hydrostatic.topology import (
    Boat,
    DesignSpace,
    Filter,
    Support,
    heels_to_check,
    minimize_material,
    righting_arm_gradient,
)

CATAMARAN = Boat(
    hull=extrude_section(MultiPolygon([box(-2, -1, -1, 0), box(1, -1, 2, 0)])),
    displacement=0.9,
    center_of_gravity=np.array([0, 0, -0.2]),
)


def above_deck(points):
    return points[:, 2] > 0.1


@pytest.mark.parametrize("heel_deg", [20, 95, 165])
@pytest.mark.parametrize("free_trim", [False, True])
def test_gradient_is_that_of_finite_differences(heel_deg, free_trim):
    random = np.random.default_rng(0)
    density = 0.1
    hull = MeshBody(trimesh.creation.box(extents=[3, 1, 0.5]))
    boat = Boat(hull, 0.6, np.array([0.2, 0.0, 0.1]), density)
    space = DesignSpace.around(
        (-1.5, -0.5, 0.25), (1.0, 0.5, 1.25), 0.25, lambda p: p[:, 2] > 0
    )
    fillings = random.uniform(0.2, 0.8, int(space.allowed.sum()))

    def flotation(fillings):
        return float_at_heel(
            *boat.loaded(space.body(fillings)),
            np.deg2rad(heel_deg),
            free_trim=free_trim,
        )

    gradient = space.cell_volume * righting_arm_gradient(
        flotation(fillings), space.body(fillings), density, free_trim
    )
    direction = random.normal(size=len(fillings))
    step = 1e-5
    difference = (
        flotation(fillings + step * direction).righting_arm
        - flotation(fillings - step * direction).righting_arm
    ) / (2 * step)
    assert gradient @ direction == pytest.approx(difference, rel=1e-4, abs=1e-7)


def test_filter_gradient_is_that_of_finite_differences():
    random = np.random.default_rng(0)
    space = DesignSpace.around((0, -1, 0), (0, 1, 1), 0.1, lambda p: p[:, 2] > 0.3)
    fill = Filter(space, radius=0.2, sharpness=4)
    variables, direction, weights = random.uniform(size=(3, int(space.allowed.sum())))
    _, pull_back = fill(variables)
    step = 1e-6
    difference = (
        fill(variables + step * direction)[0] - fill(variables - step * direction)[0]
    ) / (2 * step)
    assert pull_back(weights) @ direction == pytest.approx(weights @ difference)


def test_mesh_holds_the_volume_of_the_material():
    """Cells a little full count for little: here a ball, blurred at its edge."""
    radius, blur = 0.7, 0.1
    space = DesignSpace.around(
        (-1, -1, 0), (1, 1, 2), 0.05, lambda p: np.ones(len(p), dtype=bool)
    )
    center = np.array([0, 0, 1])
    distances = np.linalg.norm(space.centers - center, axis=1)
    fillings = np.clip(0.5 + (radius - distances) / blur, 0, 1)
    mesh = space.mesh(fillings)
    assert mesh.is_volume
    assert mesh.volume == pytest.approx(fillings.sum() * space.cell_volume, rel=1e-3)
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * radius**3, rel=0.01)
    np.testing.assert_allclose(mesh.center_mass, center, atol=1e-6)


def test_catamaran_is_made_self_righting():
    space = DesignSpace.around((0, -3, 0), (0, 3, 4), 0.1, above_deck)
    heels = np.deg2rad(np.arange(1, 180))

    def righting_arms(*loaded):
        curve = righting_arm_curve(*loaded, heels, free_trim=False)
        return np.array([flotation.righting_arm for flotation in curve])

    bare = righting_arms(
        CATAMARAN.hull, CATAMARAN.displacement, CATAMARAN.center_of_gravity
    )
    assert bare.min() < -1

    design = minimize_material(
        CATAMARAN, space, heels_to_check(5), margin=0.1, radius=0.25
    )
    assert design.missing_height < 1e-3
    # Far less than the space could hold, and nearly all full or empty.
    assert design.volume < 0.05 * space.allowed.sum() * space.cell_volume
    assert design.volume == pytest.approx(
        design.fillings.sum() * space.cell_volume, rel=0.1
    )
    assert righting_arms(*CATAMARAN.loaded(space.body(design.fillings))).min() > 0
    # Made of whole cells, as coarse as they are, it is all but exactly so.
    assert righting_arms(*CATAMARAN.loaded(space.body(design.solid))).min() > -0.05


def test_a_boat_that_cannot_be_righted_is_told():
    """Material kept where it never touches the water before it is too late."""
    space = DesignSpace.around(
        (0, -0.5, 1), (0, 0.5, 1.5), 0.25, lambda p: np.ones(len(p), dtype=bool)
    )
    design = minimize_material(
        CATAMARAN, space, heels_to_check(20), margin=0.1, radius=0.25
    )
    assert design.missing_height > 0.1


def test_gradient_of_support_is_that_of_finite_differences():
    hull = trimesh.creation.box((1, 1, 1))
    space = DesignSpace.around(
        (-0.6, -0.6, -0.2),
        (0.6, 0.6, 1.2),
        0.2,
        lambda points: np.ones(len(points), dtype=bool),
        solid=MeshBody(hull).contains,
    )
    support = Support.of(space, limit=1.0)
    random = np.random.default_rng(0)
    fillings = random.uniform(0.1, 0.9, space.allowed.sum())
    change = random.normal(size=len(fillings))
    step = 1e-6
    ahead, behind = (
        support.excess(fillings + side * step * change)[0] for side in (1, -1)
    )
    gradient = support.excess(fillings)[1]
    assert gradient @ change == pytest.approx((ahead - behind) / (2 * step), rel=1e-5)


def test_detached_material_is_badly_held_and_not_drawn():
    """A post on the hull, and a block in the air above its other side."""
    hull = trimesh.creation.box(bounds=[(0, 0, 0), (2, 1, 0.55)])
    space = DesignSpace.around(
        (0, 0, 0),
        (2, 1, 2),
        0.1,
        lambda p: np.ones(len(p), dtype=bool),
        MeshBody(hull).contains,
    )
    x, _, z = space.centers.T
    post = (x < 0.5).astype(float)
    with_block = np.maximum(post, (x > 1.5) & (z > 1.5))
    support = Support.of(space, limit=4.0)
    assert support.excess(post)[0] > 0
    assert support.excess(with_block)[0] < -1

    mesh = space.mesh(with_block, hull)
    assert mesh.bounds[:, 0] == pytest.approx([0, 0.5], abs=0.06)
    inside = trimesh.boolean.intersection([mesh, hull])
    assert inside.volume < 1e-6 * mesh.volume
