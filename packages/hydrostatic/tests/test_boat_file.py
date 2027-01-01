import sys

import numpy as np
import pytest
import trimesh

from hydrostatic.boat_file import RealBoat
from hydrostatic.cli import main

BOAT = """
name = "punt"
water_density = 1000
[hull]
mesh = "hull.stl"
unit = "{unit}"
forward = "{forward}"
up = "{up}"
half = {half}
[[masses]]
name = "all"
mass = 250
position = [1.5, 0, 0.3]
[[openings]]
name = "hatch"
position = [2, 0, 0.5]
"""
BUOYANCY = """
[buoyancy]
density = 30
low = [0, -0.5, 0.25]
high = [3, 0.5, 1.25]
cell = 0.2
thickness = 0.4
margin = 0.03
"""


def write(folder, mesh, extra="", unit="m", forward="+x", up="+z", half="false"):
    """Write a boat's file and mesh, and return the former's path."""
    mesh.export(folder / "hull.stl")
    path = folder / "boat.toml"
    text = BOAT.format(unit=unit, forward=forward, up=up, half=half)
    path.write_text(text + extra)
    return path


def box(low, high):
    return trimesh.creation.box(bounds=np.array([low, high]))


@pytest.mark.parametrize("side", [-1, 1])
def test_half_hull_in_centimeters_bow_to_minus_x(tmp_path, side):
    # Cut at y = 150, narrower at the bottom than on deck.
    section = [(150, -10), (150 + side * 30, -10), (150, 40), (150 + side * 50, 40)]
    half = trimesh.convex.convex_hull([(x, *yz) for x in (0, 300) for yz in section])
    boat = RealBoat.read(
        write(tmp_path, half, unit="cm", forward="-x", half="true", extra="")
    )
    assert boat.hull.mesh.is_volume
    assert boat.hull.mesh.bounds == pytest.approx(
        np.array([(0, -0.5, 0), (3, 0.5, 0.5)])
    )
    # The bow, on the centerline, at the bottom, where it is in the file.
    bow = boat.to_mesh_file @ [3, 0, 0, 1]
    assert bow[:3] == pytest.approx([0, 150, -10])
    assert np.linalg.det(boat.to_mesh_file[:3, :3]) > 0
    assert boat.boat.displacement == pytest.approx(0.25)


def test_mesh_with_another_axis_up(tmp_path):
    """Drawn with y up and the bow along z, as some programs do."""
    mesh = box((-0.5, 0, 0), (0.5, 0.5, 3))
    boat = RealBoat.read(write(tmp_path, mesh, forward="+z", up="+y"))
    assert boat.hull.mesh.extents == pytest.approx([3, 1, 0.5])
    assert boat.hull.mesh.volume == pytest.approx(1.5)


@pytest.mark.parametrize(
    "extra, options, message",
    [
        ("colour = 1", {}, "colour"),
        ("", {"forward": "-z"}, "different axes"),
        ("", {"half": "true", "forward": "+y"}, None),
        (BUOYANCY.replace("0.4\nmargin", "0.3\nmargin"), {}, "at least 2 times"),
        (BUOYANCY.replace("high = [3", "high = [-3"), {}, "low must be below"),
    ],
)
def test_mistakes_are_told(tmp_path, extra, options, message):
    path = write(tmp_path, box((0, -0.5, 0), (3, 0.5, 0.5)), extra, **options)
    if message is None:
        assert RealBoat.read(path).hull.mesh.volume == pytest.approx(3)
        return
    with pytest.raises(ValueError, match=message):
        RealBoat.read(path)


def test_round_hull_is_no_half(tmp_path):
    path = write(tmp_path, trimesh.creation.icosphere(), half="true")
    with pytest.raises(ValueError, match="no flat side"):
        RealBoat.read(path)


def test_hole_in_the_hull_is_told(tmp_path):
    mesh = box((0, -0.5, 0), (3, 0.5, 0.5))
    mesh.update_faces(np.arange(len(mesh.faces)) > 0)
    with pytest.raises(ValueError, match="not watertight"):
        RealBoat.read(write(tmp_path, mesh))


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["self-righting", *map(str, arguments)])
    return main()


def test_command_from_capsizing_to_self_righting(tmp_path, monkeypatch, capsys):
    """The whole way: a punt that stays upside down gets floats that right it."""
    path = write(tmp_path, box((0, -0.5, 0), (3, 0.5, 0.5)), BUOYANCY)
    results = tmp_path / "results"

    assert run(monkeypatch, "analyze", path, "--output", results) == 1
    assert "NOT SELF-RIGHTING" in capsys.readouterr().out

    assert run(monkeypatch, "optimize", path, "--output", results) == 0
    printed = capsys.readouterr().out
    assert "\nSELF-RIGHTING" in printed
    assert "WARNING" not in printed
    for name in ("righting_arm.csv", "righting_arm.png", "float.png"):
        assert (results / name).stat().st_size > 0
    # Every piece sits on the hull, and none in it.
    mesh = trimesh.load_mesh(results / "float.stl")
    hull = RealBoat.read(path).hull.mesh
    assert mesh.is_volume
    for piece in mesh.split():
        swollen = (
            hull.copy()
            .apply_translation(-hull.centroid)
            .apply_scale(1.002)
            .apply_translation(hull.centroid)
        )
        assert trimesh.boolean.intersection([piece, swollen]).volume > 0
    inside = trimesh.boolean.intersection([mesh, hull])
    assert inside.volume < 1e-4 * mesh.volume


def test_command_tells_what_is_wrong(tmp_path, monkeypatch, capsys):
    assert run(monkeypatch, "analyze", tmp_path / "missing.toml") == 2
    assert "missing.toml" in capsys.readouterr().err
