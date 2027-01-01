# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Assemble Self-righting Studio in ``web/site``: static files, no server.

Needs ``npm ci`` in this folder, and uv.
"""

import hashlib
import json
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
SITE = HERE / "site"
# Pure Python wheels that Pyodide does not have, in uv.lock's versions.
FROM_PYPI = ("trimesh", "tomli-w")
EXAMPLES = ("mini650",)
THREE_ADDONS = ("controls/OrbitControls.js", "utils/BufferGeometryUtils.js")


def locked(name: str) -> str:
    """Version of a package in uv.lock."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text("utf-8"))
    return next(item["version"] for item in lock["package"] if item["name"] == name)


def run(*command: str) -> None:
    subprocess.run(command, check=True, cwd=ROOT)


def build_python(folder: Path) -> None:
    """Wheels, each named after its content so that no browser keeps an old one."""
    raw = folder / "raw"
    run("uv", "build", "--package", "hydrostatic", "--wheel", "-o", str(raw))
    wanted = [f"{name}=={locked(name)}" for name in FROM_PYPI]
    options = ["--no-deps", "--only-binary", ":all:", "--quiet", "-d", str(raw)]
    run(
        "uv",
        "run",
        "--no-project",
        "--with",
        "pip",
        "pip",
        "download",
        *options,
        *wanted,
    )
    with zipfile.ZipFile(raw / "manifold3d.whl", "w") as wheel:
        wheel.write(HERE / "python/manifold3d.py", "manifold3d.py")

    names = []
    for wheel in sorted(raw.glob("*.whl")):
        print_of = hashlib.sha256(wheel.read_bytes()).hexdigest()[:12]
        name = f"{wheel.stem.split('-')[0]}-{print_of}.whl"
        shutil.move(wheel, folder / name)
        names.append(name)
    shutil.rmtree(raw)
    (folder / "manifest.json").write_text(json.dumps({"wheels": names}), "utf-8")


def main() -> None:
    modules = HERE / "node_modules"
    if not modules.exists():
        raise SystemExit("Run `npm ci` in web/ first")
    shutil.rmtree(SITE, ignore_errors=True)
    python = SITE / "python"
    python.mkdir(parents=True)
    for pattern in ("*.html", "*.js", "*.css"):
        for file in HERE.glob(pattern):
            shutil.copy(file, SITE)

    three = SITE / "vendor/three"
    for source, place in [
        (modules / "three/build/three.module.js", three / "three.module.js"),
        *(
            (modules / "three/examples/jsm" / addon, three / "addons" / addon)
            for addon in THREE_ADDONS
        ),
        (modules / "three/LICENSE", three / "LICENSE"),
        *(
            (modules / "manifold-3d" / name, SITE / "vendor/manifold" / name)
            for name in ("manifold.js", "manifold.wasm", "LICENSE")
        ),
    ]:
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, place)
    for example in EXAMPLES:
        shutil.copytree(ROOT / "examples" / example, SITE / "boats" / example)
    build_python(python)
    print(f"Built in {SITE}")


if __name__ == "__main__":
    main()
