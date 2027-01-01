# self-righting-boat: working notes

## Before writing anything, look for it

| Need | Already in |
|---|---|
| Areas, flotation, righting arm and GZ curve of 2D polygons | `hydrostatic.hydrostatic_2d` |

## Rules

- **Dependencies are allowed.** Before writing something low level, look for a
  maintained library and use it.
- **No magic numbers.** A number that means something gets a name and a comment.
- **SI units, radians**, or a unit in the name: `heel_deg`.
- **Signs.** x forward, y sideways, z up, in the boat's axes. GZ is positive when
  the boat comes back: its slope is positive where it is stable.
- **Gradients are tested** against finite differences, physics against a closed
  form or a second implementation.
- **Commit only what you mean to.** `git add` named paths.

## Before pushing

```sh
make lint && make test
```
