# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
import json
import tomllib

import numpy as np
import pytest
import trimesh

from hydrostatic import web
from hydrostatic.boat_file import RealBoat
from hydrostatic.design import find_float
from hydrostatic.generic_hulls import GENERIC_HULLS, Lines, loft


@pytest.mark.parametrize("key", GENERIC_HULLS)
def test_generic_hulls_are_closed_and_float(key):
    kind = GENERIC_HULLS[key]
    mesh = kind.mesh(kind.size)
    assert mesh.is_volume
    np.testing.assert_allclose(mesh.extents, kind.size)
    # Alike on both sides, in the axes of a boat's file.
    boat = RealBoat.of(kind.boat_file(key), mesh)
    np.testing.assert_allclose(
        boat.hull.mesh.vertices,
        mesh.vertices - [0, mesh.bounds[:, 1].mean(), 0],
        atol=1e-9,
    )
    assert mesh.center_mass[1] == pytest.approx(mesh.bounds[:, 1].mean(), abs=1e-4)
    assert boat.boat.displacement < mesh.volume
    # Buoyancy can hold to it.
    space = boat.design_space(boat.file.buoyancy)
    assert space.solid.any() and space.allowed.any()


def test_volume_of_a_lofted_box():
    """Full sections, and straight sides: nearly a box, but for its camber."""
    square = Lines(0.5, 1.0, 2.0, (0, 0), (0, 0), bilge=40)
    mesh = loft(square)
    after = trimesh.intersections.slice_mesh_plane(mesh, [-1, 0, 0], [0.5, 0, 0])
    breadth = np.ptp(after.vertices[:, 1])
    assert breadth == pytest.approx(1)
    # Aft half: a box of height 1 under half an ellipse of height 0.05.
    half = trimesh.intersections.slice_mesh_plane(
        mesh, [-1, 0, 0], [0.5, 0, 0], cap=True
    )
    assert half.volume == pytest.approx(0.5 * (1 + 0.05 * np.pi / 4), rel=0.02)


def test_a_boat_that_needs_no_float_gets_none():
    kind = GENERIC_HULLS["rowing"]
    boat = RealBoat.of(kind.boat_file("rowing"), kind.mesh(kind.size))
    coarse = boat.file.buoyancy.model_copy(update={"cell": 0.3, "thickness": 0.6})
    assert find_float(boat, coarse, 0.5).mesh is None


def test_web_catalog_opens_and_saves():
    catalog = json.loads(web.catalog())
    boat = catalog["hulls"]["rowing"]["boat"]
    written = json.loads(web.write_boat(json.dumps(boat), json.dumps([6, 1.5, 1.2])))
    assert json.loads(web.read_toml(written["toml"])) == boat
    assert tomllib.loads(written["toml"])["hull"]["mesh"] == "rowing.stl"
    assert written["stl"]


def test_web_analyzes_a_mesh_as_the_library_does():
    """A barge in centimeters, from its guesses: its metacenter is known."""
    length, beam, height = 6.0, 2.0, 1.0
    content = trimesh.creation.box((600, 200, 100)).export(file_type="stl")
    hull = json.dumps({"mesh": "barge.STL", "unit": "cm"})
    boat = json.loads(web.describe_mesh(hull, content))
    assert boat["masses"][0]["position"] == [length / 2, 0, height / 2]
    draft = 0.25
    boat["masses"][0]["mass"] = draft * length * beam * boat["water_density"]
    found = json.loads(web.analyze(json.dumps(boat), content, None))["stability"]
    assert found["draft"] == pytest.approx(draft, abs=1e-4)
    metacentric = draft / 2 + beam**2 / 12 / draft - height / 2
    assert found["metacentric_height"] == pytest.approx(metacentric, rel=1e-4)
    assert not found["self_righting"]
    assert len(found["heels"]) == len(found["arms"]) == len(found["drafts"])


def test_web_optimizes_and_reports():
    content = trimesh.creation.box((3, 1, 0.5)).export(file_type="stl")
    hull = json.dumps({"mesh": "punt.stl", "unit": "m"})
    boat = json.loads(web.describe_mesh(hull, content))
    boat["masses"][0]["mass"] = 150
    boat["buoyancy"] |= {
        "low": [0, -0.5, 0.3],
        "high": [3, 0.5, 1.5],
        "cell": 0.25,
        "thickness": 0.5,
    }
    reports = []
    found = json.loads(
        web.optimize(
            json.dumps(boat), content, None, 1.0, lambda told: reports.append(told)
        )
    )
    progress = [json.loads(report)["done"] for report in reports]
    assert progress == sorted(progress) and 0 < progress[0] < progress[-1] <= 1
    assert found["mass"] == pytest.approx(found["volume"] * 50)
    assert found["stability"]["displacement"] == pytest.approx(150 + found["mass"])
    # Lower ranks first: 0 and 1 right themselves.
    assert (found["rank"][0] < 2) == found["stability"]["self_righting"]


def test_web_says_what_is_wrong():
    boat = json.loads(web.catalog())["hulls"]["kayak"]["boat"]
    boat["masses"][1]["mass"] = -1
    with pytest.raises(ValueError, match="masses 2 mass: .*greater than 0"):
        web.analyze(json.dumps(boat), None, None)
