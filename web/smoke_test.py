# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Use Self-righting Studio, built in ``web/site``, in a headless browser, as
someone would, and compare it with hydrostatic run here.

    uv run --all-packages --with playwright python web/smoke_test.py [hull] [search]

Needs the site built (build.py), and Playwright's Chromium.
"""

import argparse
import json
import re
import threading
import tomllib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import trimesh
from playwright.sync_api import Page, sync_playwright

from hydrostatic import web

HERE = Path(__file__).parent
SITE = HERE / "site"
SCREENSHOTS = HERE / "screenshots"
# Python loads, then the first boat is turned all round.
START_TIMEOUT = 180_000  # [ms]
SEARCH_TIMEOUT = 900_000
# The browser's numbers are those of this machine, to what it shows.
SAME = 5e-3


class Handler(SimpleHTTPRequestHandler):
    """Serves the site, and Pyodide from a folder if given."""

    pyodide: Path | None = None
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
    }

    def translate_path(self, path: str) -> str:
        if self.pyodide and path.startswith("/pyodide/"):
            return str(self.pyodide / Path(path.split("?")[0]).name)
        return super().translate_path(path)

    def log_message(self, *arguments: object) -> None:
        pass


def settled(page: Page, timeout: int = START_TIMEOUT) -> str:
    """Wait until the page has done what was asked, and what it says."""
    page.wait_for_function(
        "!document.querySelector('#analyze').disabled", timeout=timeout
    )
    status = page.locator("#status")
    assert "error" not in (status.get_attribute("class") or ""), status.inner_text()
    return status.inner_text()


def spare_height(page: Page, column: int = 1) -> float:
    """How much higher the center of gravity could be, in a column of facts [m]."""
    row = page.locator(".facts tr", has_text="Center of gravity")
    value, _, *what = row.locator("td").nth(column - 1).inner_text().split()
    return -float(value) if what == ["too", "high"] else float(value)


def try_hulls(page: Page) -> None:
    """A generic hull, a boat's file, a mesh alone, a mass changed."""
    assert "can stay capsized" in page.locator(".answer").inner_text()
    here = json.loads(web.catalog())["hulls"]["dinghy"]["boat"]
    expected = json.loads(web.analyze(json.dumps(here), None, None))["stability"]
    assert abs(spare_height(page) - expected["spare_height"]) < SAME
    page.locator("#room").check()
    page.locator("#heel").fill("60")
    page.screenshot(path=SCREENSHOTS / "dinghy.png")
    page.get_by_role("button", name=re.compile("See it rest at")).first.click()
    assert "at rest" in page.locator("#attitude").inner_text()

    # Another mass, and its center of gravity: shown as out of date, then not.
    page.get_by_label("Mass of crew").fill("150")
    assert "stale" in page.locator("#verdict").get_attribute("class")
    page.locator("#analyze").click()
    settled(page)
    mass = page.locator(".facts tr", has_text="Mass").locator("td").first
    assert mass.inner_text() == "230 kg"
    assert "stale" not in page.locator("#verdict").get_attribute("class")

    with page.expect_download() as toml, page.expect_download():
        page.locator("#save").click()
    saved = tomllib.loads(Path(toml.value.path()).read_text("utf-8"))
    assert saved["masses"][1]["mass"] == 150
    settled(page)

    # A real hull, from its own file.
    boat = SITE / "boats/mini650"
    page.locator("#files").set_input_files([boat / "boat.toml", boat / "half_hull.stl"])
    settled(page)
    plain = web.read_toml((boat / "boat.toml").read_text("utf-8"))
    content = (boat / "half_hull.stl").read_bytes()
    expected = json.loads(web.analyze(plain, content, None))["stability"]
    assert abs(spare_height(page) - expected["spare_height"]) < SAME
    page.screenshot(path=SCREENSHOTS / "mini650.png")

    # A mesh alone, in millimeters.
    box = SCREENSHOTS / "barge.stl"
    trimesh.creation.box((6000, 2000, 1000)).export(box)
    page.locator("#files").set_input_files(box)
    assert "guesses" in settled(page)
    page.get_by_label("unit of the file").select_option("mm")
    settled(page)
    # 15 % of what it can float: 0.15 x 12 m³ x 1025 kg/m³.
    assert page.locator("#total").inner_text().startswith("1800 kg")

    # Another size, and back to one's own boat.
    page.locator("#boat").select_option("rowing")
    settled(page)
    page.get_by_label("length [m]").fill("8")
    page.get_by_label("length [m]").blur()
    settled(page)
    assert "rights itself from any attitude" in page.locator(".answer").inner_text()
    page.locator("#boat").select_option("own")
    settled(page)
    assert page.locator("#total").inner_text().startswith("1800 kg")


def try_search(page: Page) -> None:
    """A float for a dinghy."""
    page.locator("#optimize").click()
    page.locator(".tries").wait_for()
    said = settled(page, SEARCH_TIMEOUT)
    print(said, "|", page.locator(".answer").inner_text())
    page.screenshot(path=SCREENSHOTS / "float.png", full_page=True)
    assert "Float found" in said
    assert "With its float, it rights itself" in page.locator(".answer").inner_text()
    assert spare_height(page, 2) > 0
    with page.expect_download() as stl:
        page.get_by_role("button", name="Save the float").click()
    path = SCREENSHOTS / "float.stl"
    stl.value.save_as(path)
    assert trimesh.load_mesh(path).is_watertight


TRIES = {"hulls": try_hulls, "search": try_search}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tries", nargs="*", default=list(TRIES), help="what to try")
    parser.add_argument(
        "--pyodide", type=Path, help="folder of Pyodide, instead of its CDN"
    )
    parser.add_argument("--chromium", help="browser to use, instead of Playwright's")
    arguments = parser.parse_args()
    SCREENSHOTS.mkdir(exist_ok=True)
    Handler.pyodide = arguments.pyodide
    server = ThreadingHTTPServer(("localhost", 0), partial(Handler, directory=SITE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://localhost:{server.server_port}/"
    if arguments.pyodide:
        address += "?pyodide=/pyodide/"

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=arguments.chromium)
        for name in arguments.tries:
            page = browser.new_page(
                viewport={"width": 1400, "height": 950}, device_scale_factor=2
            )
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(address)
            settled(page)
            TRIES[name](page)
            assert not errors, errors
            page.close()
            print(f"{name}: fine")
        browser.close()


if __name__ == "__main__":
    main()
