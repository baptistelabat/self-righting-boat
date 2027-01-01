# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Everything the web page asks for, in JSON: see ``web/worker.js``.

A boat is described as in its TOML file. Its hull is either one of
``GENERIC_HULLS``, stretched to a size, or the content of a mesh file.
"""

import base64
import io
import json
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import numpy as np
import tomli_w
import trimesh
from pydantic import ValidationError
from trimesh.exchange.stl import export_stl

from hydrostatic.boat_file import BoatFile, Hull, Mass, RealBoat, simplified
from hydrostatic.design import SLENDERNESSES, find_float
from hydrostatic.flotation import Array, MeshBody, find_draft
from hydrostatic.generic_hulls import GENERIC_HULLS, default_buoyancy
from hydrostatic.stability import HEELS_DEG, Stability
from hydrostatic.topology import DesignSpace

# The page works on a hull simplified to this part of its length: nothing to
# see, or to feel in the righting arm, and quicker.
HULL_TOLERANCE = 1e-3
# Mass guessed for a hull that comes alone, relative to what it can float.
GUESSED_LOAD = 0.15
# Cells fuller than this are drawn while the search goes on.
DRAWN_FILLING = 0.5
HEIGHT_DECIMALS = 4


def catalog() -> str:
    """Generic hulls, and what the search needs to know."""
    return json.dumps(
        {
            "hulls": {
                key: {
                    "description": hull.description,
                    "size": hull.size,
                    "boat": _plain(hull.boat_file(key)),
                }
                for key, hull in GENERIC_HULLS.items()
            },
            "slendernesses": SLENDERNESSES,
        }
    )


def read_toml(text: str) -> str:
    """A boat's file, checked."""
    return json.dumps(_plain(_boat_file(tomllib.loads(text))))


def write_boat(boat: str, size: Optional[str]) -> str:
    """A boat's file, as the ``self-righting`` command reads it, and the mesh that
    goes with it if its hull is a generic one, of a given size [m]."""
    file = _boat_file(json.loads(boat))
    stl = None
    if size is not None:
        stl = _encoded(_real_boat(file, None, json.loads(size)).hull.mesh)
    return json.dumps({"toml": tomli_w.dumps(_plain(file)), "stl": stl})


def describe_mesh(hull: str, content: bytes) -> str:
    """A boat for a mesh file that comes alone: guesses, to be corrected."""
    entry = _checked(Hull, json.loads(hull))
    guess = BoatFile(
        name=entry.mesh.stem,
        hull=entry,
        masses=[Mass(name="guess", mass=1, position=(0, 0, 0))],
    )
    mesh = _real_boat(guess, content, None).hull.mesh
    length, breadth, height = (float(size) for size in mesh.extents)
    x, _, z = mesh.center_mass
    guess.masses = [
        Mass(
            name="everything on board (a guess)",
            mass=float(f"{mesh.volume * guess.water_density * GUESSED_LOAD:.2g}"),
            position=(round(float(x), 2), 0, round(float(z), 2)),
        )
    ]
    guess.buoyancy = default_buoyancy((length, breadth, height))
    return json.dumps(_plain(guess))


def show_hull(boat: str, content: Optional[bytes], size: Optional[str]) -> str:
    """The hull's surface, in the boat's axes."""
    real = _read(boat, content, size)
    return json.dumps(
        {"hull": _surface(real.hull.mesh), "volume": real.hull.mesh.volume}
    )


def analyze(boat: str, content: Optional[bytes], size: Optional[str]) -> str:
    """How the boat floats, and whether it rights itself."""
    real = _read(boat, content, size)
    bare = real.boat
    stability = Stability.of(real.hull, bare.displacement, bare.center_of_gravity)
    return json.dumps(
        {
            "hull": _surface(real.hull.mesh),
            "volume": real.hull.mesh.volume,
            "stability": _stability(
                real, stability, real.hull, list(bare.center_of_gravity)
            ),
        }
    )


def optimize(
    boat: str,
    content: Optional[bytes],
    size: Optional[str],
    slenderness: float,
    report: Callable[[str], None],
) -> str:
    """One of the tries at a float, see ``design.SLENDERNESSES``.

    Args:
        boat: as in its TOML file
        content: of its mesh file, unless the hull is a generic one
        size: of the generic hull [m]
        slenderness: of the links to the hull
        report: told how far the search is, and the cells it fills
    """
    real = _read(boat, content, size)
    buoyancy = real.file.buoyancy
    if buoyancy is None:
        raise ValueError("Say where buoyancy may go")

    def tell(done: float, space: DesignSpace, fillings: Array) -> None:
        cells = space.centers[fillings > DRAWN_FILLING]
        report(
            json.dumps(
                {"done": done, "cell": space.cell_size, "cells": _rounded(cells)}
            )
        )

    candidate = find_float(real, buoyancy, slenderness, tell)
    rank = candidate.rank(buoyancy.margin)
    mesh, stability = candidate.mesh, candidate.stability
    if mesh is None or stability is None:
        return json.dumps({"rank": rank})
    body, _, center = real.with_float(mesh)
    # In the hull file's own axes and unit: it opens in its place.
    in_file = mesh.copy().apply_transform(real.to_mesh_file)
    return json.dumps(
        {
            "rank": rank,
            "float": _surface(mesh),
            "volume": mesh.volume,
            "mass": mesh.volume * buoyancy.density,
            "pieces": mesh.body_count,
            "margin_reached": stability.spare_height >= buoyancy.margin,
            "stability": _stability(real, stability, body, list(center)),
            "stl": _encoded(in_file),
        }
    )


def _plain(boat: BoatFile) -> dict[str, Any]:
    return boat.model_dump(mode="json", exclude_none=True)


def _checked(model: Any, entries: Any) -> Any:
    """Entries checked, what is wrong said in a line each."""
    try:
        return model.model_validate(entries)
    except ValidationError as error:
        raise ValueError(
            "\n".join(
                " ".join(
                    str(part + 1 if isinstance(part, int) else part)
                    for part in item["loc"]
                )
                + f": {item['msg']}"
                for item in error.errors()
            )
        ) from error


def _boat_file(entries: Any) -> BoatFile:
    boat: BoatFile = _checked(BoatFile, entries)
    return boat


def _read(boat: str, content: Optional[bytes], size: Optional[str]) -> RealBoat:
    return _real_boat(
        _boat_file(json.loads(boat)), content, json.loads(size) if size else None
    )


def _real_boat(
    file: BoatFile, content: Optional[bytes], size: Optional[list[float]]
) -> RealBoat:
    if content is None:
        kind = GENERIC_HULLS[file.hull.mesh.stem]
        if size is not None and not min(size) > 0:
            raise ValueError("The hull's length, breadth and height must be positive")
        mesh = kind.mesh(size or kind.size)
    else:
        suffix = Path(file.hull.mesh).suffix.lstrip(".").lower()
        mesh = trimesh.load_mesh(io.BytesIO(bytes(content)), file_type=suffix)
    real = RealBoat.of(file, mesh)
    hull = real.hull.mesh
    lighter = simplified(hull, HULL_TOLERANCE * float(hull.extents.max()))
    return RealBoat(file, MeshBody(lighter), real.to_mesh_file)


def _rounded(values: Array) -> list[float]:
    """Flat, and short once written."""
    return [round(float(value), HEIGHT_DECIMALS) for value in np.ravel(values)]


def _encoded(mesh: trimesh.Trimesh) -> str:
    """An STL file, in base 64."""
    return base64.b64encode(export_stl(mesh)).decode()


def _surface(mesh: trimesh.Trimesh) -> dict[str, Any]:
    return {"vertices": _rounded(mesh.vertices), "faces": mesh.faces.ravel().tolist()}


def _stability(
    real: RealBoat, stability: Stability, body: Any, center: list[float]
) -> dict[str, Any]:
    upright = stability.upright
    lowest = float((real.hull.mesh.vertices @ upright.attitude.up).min())
    flotations = [upright, *stability.curve]
    return {
        "self_righting": stability.is_self_righting,
        "spare_height": stability.spare_height,
        "vanishing_heel": stability.vanishing_heel_deg,
        "displacement": upright.immersion.volume * real.file.water_density,
        "load": upright.immersion.volume / stability.volume,
        "draft": upright.draft - lowest,
        "trim": float(np.rad2deg(upright.trim)),
        "metacentric_height": upright.metacentric_height(upright.attitude.lever),
        "center_of_gravity": [float(part) for part in center],
        "openings": [
            {
                "name": opening.name,
                "position": opening.position,
                "heel": stability.flooding_heel_deg(opening.position),
            }
            for opening in real.file.openings
        ],
        # One way round, from upright: 0 to 359°.
        "heels": [0, *HEELS_DEG.tolist()],
        "arms": [flotation.righting_arm for flotation in flotations],
        "trims": [float(np.rad2deg(flotation.trim)) for flotation in flotations],
        "drafts": [float(flotation.draft) for flotation in flotations],
        "rests": [
            {
                "heel": rest.heel_deg,
                "trim": rest.trim_deg,
                "upright": rest.is_upright,
                "draft": find_draft(body, rest.up, upright.immersion.volume),
            }
            for rest in stability.rests
        ],
    }
