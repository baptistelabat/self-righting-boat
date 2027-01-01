# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Stands for the ``manifold3d`` package in the browser, where there is no wheel
of it: the same library, in its own WebAssembly build, given by ``worker.js``.

Only what hydrostatic and trimesh use of it is here.
"""

from typing import Any

import numpy as np
from js import manifoldModule  # type: ignore[import-not-found]
from pyodide.ffi import to_js  # type: ignore[import-not-found]


class Mesh:
    """Vertices, one per row, and triangles."""

    def __init__(self, vert_properties: np.ndarray, tri_verts: np.ndarray) -> None:
        self.vert_properties = vert_properties
        self.tri_verts = tri_verts


class Manifold:
    """A solid."""

    def __init__(self, mesh: Mesh) -> None:
        drawn = manifoldModule.Mesh.new(
            numProp=3,
            vertProperties=_typed(mesh.vert_properties, np.float32),
            triVerts=_typed(mesh.tri_verts, np.uint32),
        )
        self._solid = manifoldModule.Manifold.new(drawn)

    @classmethod
    def _of(cls, solid: Any) -> "Manifold":
        made = cls.__new__(cls)
        made._solid = solid
        return made

    def __add__(self, other: "Manifold") -> "Manifold":
        return self._of(self._solid.add(other._solid))

    def __sub__(self, other: "Manifold") -> "Manifold":
        return self._of(self._solid.subtract(other._solid))

    def __xor__(self, other: "Manifold") -> "Manifold":
        return self._of(self._solid.intersect(other._solid))

    def simplify(self, tolerance: float) -> "Manifold":
        """The same with fewer faces, its surface moved by less than a tolerance."""
        return self._of(self._solid.simplify(tolerance))

    def to_mesh(self) -> Mesh:
        """Its surface."""
        drawn = self._solid.getMesh()
        return Mesh(
            np.array(drawn.vertProperties.to_py()).reshape(-1, drawn.numProp),
            np.array(drawn.triVerts.to_py()).reshape(-1, 3),
        )

    def __del__(self) -> None:
        # WebAssembly's memory is not freed by itself.
        if hasattr(self, "_solid"):
            self._solid.delete()


def _typed(values: np.ndarray, kind: type) -> Any:
    """A flat typed array of JavaScript's."""
    return to_js(np.ascontiguousarray(values, dtype=kind).ravel())
