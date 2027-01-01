# self-righting-boat: working notes

## Before writing anything, look for it

| Need | Already in |
|---|---|
| Immersed volume, center of buoyancy, waterplane of a mesh, of a grid, or of both | `hydrostatic.flotation` (`MeshBody`, `GridBody`, `Assembly`) |
| Draft, trim, righting arm, metacentric height, GZ curve | `hydrostatic.flotation` (`float_at_heel`, `righting_arm_curve`, `Flotation`) |
| Whether a boat rights itself, where it rests, how much higher its center of gravity could be | `hydrostatic.stability` (`Stability`, `EnergyMap`) |
| A real boat from its TOML file and CAD mesh | `hydrostatic.boat_file.RealBoat` |
| Generic hulls, and default masses and room for a float | `hydrostatic.generic_hulls` |
| Finding a float for a real boat | `hydrostatic.design.find_float` |
| The `self-righting` command | `hydrostatic.cli` |
| The web page: what it asks of Python, in JSON | `hydrostatic.web` |
| The web page itself, its workers, its build and its test | `web/` |
| Holding material to the hull | `hydrostatic.topology.Support` |
| A 2D section in the same code | `hydrostatic.flotation.extrude_section` |
| Gradient of the righting arm with respect to material | `hydrostatic.topology.righting_arm_gradient` |
| Topology optimization | `hydrostatic.topology.minimize_material` |
| Meshes: reading, writing, slicing, extruding, joining | `trimesh` |
| 2D polygons: union, offset, area | `shapely` |

`hydrostatic.hydrostatic_2d` is the first, polygon only, code. It is kept as an
independent check of `flotation` (`tests/test_flotation.py`) and for its plots:
new features go in `flotation`.

## Rules

- **Dependencies are allowed.** Before writing something low level, look for a
  maintained library and use it.
- **One implementation**, for 2D and 3D: a section is a body one unit long.
- **No magic numbers.** A number that means something gets a name and a comment.
- **SI units, radians**, or a unit in the name: `heel_deg`.
- **Signs.** x forward, y sideways, z up, in the boat's axes. GZ is positive when
  the boat comes back: its slope is positive where it is stable.
- **Gradients are tested** against finite differences, physics against a closed
  form or a second implementation.
- **A righting arm curve is not enough** to call a boat self-righting: it follows
  one trim among several. Use `EnergyMap.rests`.
- **Check designs at heels the optimizer did not see**, near 0° and 180° above all.
- **Commit only what you mean to.** `git add` named paths.

- **The web page computes nothing itself**: what it shows comes from
  `hydrostatic.web`, tested in Python. What it imports must run in Pyodide: no
  matplotlib nor `mapbox-earcut` there, and of `manifold3d` only what
  `web/python/manifold3d.py` stands for.

## Before pushing

```sh
make lint && make typecheck && make test
```

and `make studio studio-test` if the web page, or what it runs, changed.
