import numpy as np
import pytest
import trimesh

from hydrostatic.flotation import MeshBody, find_draft
from hydrostatic.stability import EnergyMap, Stability

CUBE = MeshBody(trimesh.creation.box((1, 1, 1)))


def test_half_heavy_cube_floats_corner_up():
    """A classic: a cube half as dense as water floats with a diagonal upright."""
    rests = EnergyMap(CUBE, 0.5, np.zeros(3)).rests()
    assert len(rests) == 8
    for rest in rests:
        assert np.abs(rest.up) == pytest.approx(np.full(3, 1 / np.sqrt(3)), abs=1e-3)


@pytest.mark.parametrize("depth", [0.05, 0.3])
def test_ballasted_ball_rights_itself(depth):
    """Buoyancy goes through a ball's center: gravity has to be under it."""
    ball = MeshBody(trimesh.creation.icosphere(subdivisions=3))
    stability = Stability.of(ball, 2.0, [0, 0, -depth])
    assert stability.is_self_righting
    assert len(stability.rests) == 1
    assert stability.vanishing_heel_deg is None
    assert stability.spare_height == pytest.approx(depth, abs=1e-2)


def test_flat_boat_stays_upside_down():
    raft = MeshBody(trimesh.creation.box((4, 2, 0.3)))
    stability = Stability.of(raft, 1.0, [0, 0, 0])
    assert not stability.is_self_righting
    assert abs(stability.capsized[0].heel_deg) == pytest.approx(180, abs=0.1)
    assert stability.capsized[0].trim_deg == pytest.approx(0, abs=0.1)
    assert stability.spare_height < 0
    assert 60 < stability.vanishing_heel_deg < 120


def test_openings_go_under_when_they_reach_the_water():
    """Half under water, a ball has the water at its center at every heel."""
    ball = MeshBody(trimesh.creation.icosphere(subdivisions=3))
    half = ball.mesh.volume / 2
    stability = Stability.of(ball, half, [0, 0, -0.2])
    point = [0, np.sin(np.deg2rad(60)), np.cos(np.deg2rad(60))]
    assert stability.flooding_heel_deg(point) == pytest.approx(30, abs=2)
    assert stability.flooding_heel_deg([0, 0, -0.5]) == 0
    assert stability.flooding_heel_deg([0, 0, 2]) == pytest.approx(90, abs=2)


@pytest.mark.parametrize("guess", [None, -3.0, 2.0, 9.0])
def test_draft_across_a_gap(guess):
    """Water between two parts of a boat has no waterplane to go by."""
    lifted = trimesh.transformations.translation_matrix((0, 0, 5))
    parts = [CUBE.mesh, trimesh.creation.box((1, 1, 1), lifted)]
    body = MeshBody(trimesh.util.concatenate(parts))
    up = np.array([0.0, 0.0, 1.0])
    assert find_draft(body, up, 1.5, guess) == pytest.approx(5)
