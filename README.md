# Self-Righting Boat

This project explores the optimized design of self-righting boats, including the development of mathematical models and software tools to support this endeavor.

---

## 📜 Context

Most ships lack the ability to self-right, making them vulnerable to capsizing under the influence of large waves and propulsion forces. Smaller and faster ships, in particular, are at higher risk.

While rescue boats and some sailing ships (equipped with heavy keels) are designed to self-right, other types of vessels, such as kiteboats, could benefit significantly from this capability. Kiteboats, subjected to strong pulling forces from kites, lack long, heavy keels and thus present unique design challenges.

This project aims to address these challenges and contribute to the safety and reliability of kiteboats and similar vessels.

---

## 🛠️ Installation
You can download the code directly from GitHub or using git:

```bash
git clone git@github.com:Azmadax/self-righting-boat.git
```

To install the required dependencies, follow the steps below:

1. Install `uv` by following the official [installation guide](https://docs.astral.sh/uv/getting-started/installation).
2. Alternatively, run the command from root of repository:  
   ```bash
   cd self-righting-boat
   make install-uv
   ```

---

## 🚀 Usage

### In your browser
Self-righting Studio is the whole tool in a web page: load your hull, or pick a
generic one, say what is on board and where a float may go, look for one, and heel
the boat with and without it.

![Self-righting Studio, a dinghy and the float found for it](docs/source/img/studio.png)

Everything is computed in the browser, by the same code as the command below
([Pyodide](https://pyodide.org)): there is no server, and your hull stays on your
computer. The price is speed: about ten seconds to start, as much to check a
boat, and several minutes to look for a float. What it saves is a boat's file, which
the command reads.

To build it and use it on your machine, with Node.js and uv:
```bash
make studio studio-serve
```
Each change to `develop` publishes it on GitHub Pages, if they are on, with
"GitHub Actions" as their source, in the repository's settings.

### Your own boat
Describe it in a file: its hull as a watertight mesh (STL, OBJ, PLY..., half a hull
will do), what is on board, and its openings. Copy
[`examples/mini650/boat.toml`](examples/mini650/boat.toml), where every entry is
explained. Then ask whether it rights itself:
```bash
uv run self-righting analyze examples/mini650/boat.toml
```
and, if not, where to add the least buoyancy for it to do so (a few minutes):
```bash
uv run self-righting optimize examples/mini650/boat.toml
```
The `results` folder then holds the righting arm curve (picture and table), and the
float as an STL file, which opens in its place next to your hull in your CAD
program.

![float found for a Mini 6.50 without keel](docs/source/img/mini650_float.png)
![righting arm of a Mini 6.50 without keel, and with its float](docs/source/img/mini650_righting_arm.png)

A boat is said to be self-righting if upright is the only attitude, heel and trim
together, where it stays. A righting arm curve alone does not tell: upside down, a
boat can right itself from one trim and not from another.

Before you trust it with your life:
- It is hydrostatics: no waves, wind, kite nor dynamics.
- The hull is taken as watertight. The heel at which each opening goes under is
  reported; water inside, which moves, is not computed.
- The result is as good as the masses and the center of gravity. Measure them, and
  keep a margin.
- Floats are held to the hull, but their strength is not computed.
- The search finds a good float, not surely the best one. Another `cell` or
  `thickness` can give another, sometimes lighter.

### Sections in 2D
To launch an example, run the following command from root of repository:  
```bash
uv sync --package hydrostatic
uv run examples/hydrostatic_2d_example.py
```
Alternatively, if you have make install, just run:
```bash
make demo
```
![circle example](docs/source/img/circle_example.png)
![catamaran example](docs/source/img/catamaran.png)
![catamaran GZ curve example](docs/source/img/GZ_curve.png)
### The lightest self-righting float
```bash
make demo-topology
```
finds where to put the least buoyant material so that a boat rights itself from
any heel: a 2D section first, then a catamaran in 3D, trimming freely, whose
float is written as an STL file. How it works is told in
[`hydrostatic.topology`](packages/hydrostatic/src/hydrostatic/topology.py), and
the hydrostatics under it in
[`hydrostatic.flotation`](packages/hydrostatic/src/hydrostatic/flotation.py).

Good to know:
- Floats are the better the higher: give material a `cost` that grows with
  height (structure, windage), or they go to the top of the space allowed.
- `Design.missing_height` well above zero means that the boat cannot be made
  self-righting in that space.
- The 3D example takes a couple of minutes, and ends by checking the STL file's
  own righting arm. With cells much coarser than its 0.1 m, details are about a
  cell thick and the surface can fail where the grid does not: refine.
- There are several local optima. Another smoothing radius or cell size can give
  another shape: compare them.
- These two examples let pieces float apart. To hold them to the hull, give
  `minimize_material` a `Support`, as `self-righting optimize` does.

## Test
To launch the complete suite of tests, launch the following command:
```bash
uv sync --package hydrostatic
uv run pytest packages/hydrostatic/tests
```
Alternatively, if you have make install, just run:
   ```bash
   make test
   ```


---

## 📝 Features

- **Mathematical modeling:** Tools for analyzing hydrostatic and dynamic stability.
- **Software support:** Examples and scripts for evaluating boat designs.
- **Applications:** Tailored solutions for kiteboats and other vessels requiring self-righting capabilities.

---

## 📜 Documentation
Documentation is available at:
https://self-righting-boat.readthedocs.io/en/latest/

## 🛠️ Development Roadmap

The project was started in November 2024 and is still at an early stage.  
The optimization is expected to be ready by March 2025, at the end of the student project.  
The developments might be continued afterward.

Features:
- [x] Center of buoyancy computation
- [x] Vertical equilibrium
- [x] Placement of center of gravity
- [x] Righting arm (GZ) computation
- [x] GZ curve computation
- [x] Research of equilibrium points
- [x] Metacentric height at any heel, in 2D and 3D
- [x] Topology optimization of a low density superstructure to enable self-righting, in 2D and 3D
- [x] Floats held to the hull
- [x] Command line tool for real boats: CAD hull, masses, openings
- [x] The same in a web page, with generic hulls
- [x] Self-righting checked in all attitudes, heel and trim together
- [ ] Strength of the floats and of their links to the hull
- [ ] Optimized high density static keel to enable self-righting 

Supported geometries:
- [x] single 2D closed polygon
- [x] multiple 2D closed polygons
- [ ] single 2D NURBS (numerical integration)
- [x] 3D meshes, heeled and freely trimmed
- [ ] 2D polygons with closed holes partially filled (free surface effect)

## 📚 Credits

This project was initiated as part of the Ocean Options program at **École Centrale Nantes**.
It was proposed by the **International Kiteboat Federation France (IKIFF)** [kiteboat.org], with the goal of improving the safety of kiteboats.

### Project Team:
Students:
- **Nicolas Fihey**  
- **Lucas Vieillefond**  
- **Thimothée Leroy**  

Advisers: 
- **Baptiste Labat**
[![LinkedIn](https://img.shields.io/badge/-LinkedIn-blue?logo=linkedin&logoWidth=20&style=flat-square)](https://www.linkedin.com/in/baptiste-labat-01751138/)
[![GitHub](https://img.shields.io/badge/-GitHub-black?logo=github&logoWidth=20&style=flat-square)](https://github.com/baptistelabat)

---

## 🤝 Contributions

Contributions are welcome! Please open an issue or submit a pull request to suggest changes, report bugs, or propose new features.

Here are a few code guidelines:  
- We use english for code and comments.
- We use google style docstring.
- We use type hinting.  
- The rules the code is written by are in [AGENTS.md](AGENTS.md), the same for a person and for an assistant.  
Please be sure to install the pre-commit tool in order to check your code while commiting in order to keep a clean project history.
```bash
pre-commit install
```
Please have a look to makefile to find helpful commands.

## 📜 License
![License](https://img.shields.io/badge/license-MPL%202.0-brightgreen)

This project is licensed under the Mozilla Public License 2.0 - see the [LICENSE](./LICENSE) file for details.

---

## 🖇️ References

- [International Kiteboat Federation France (IKIFF)](https://kiteboat.org)  
- [Option Ocean at Centrale Nantes](https://www.ec-nantes.fr/formation/les-options-de-2e-et-3e-annee/option-ocean)
