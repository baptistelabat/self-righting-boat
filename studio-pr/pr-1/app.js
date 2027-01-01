// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Self-righting Studio: what happens when something is asked.

import { at, csv, drawChart, sidesDiffer } from "./chart.js";
import { fill } from "./form.js";
import { $, download, element, fromBase64, say, signed } from "./page.js";
import { Python } from "./python.js";
import * as view from "./scene.js";

// Boats with their own mesh, served with the page: boats/<key>/boat.toml.
const EXAMPLES = { mini650: "Mini 6.50 without keel (real hull)" };
const FIRST_BOAT = "dinghy";
const MESHES = /\.(stl|obj|ply|off)$/i;
// Tries run at once at most, each Python taking some 300 MB.
const MOST_WORKERS = 4;
const ROLL_DEG_PER_S = 30;
// Cells are drawn again no more often than this [ms].
const DRAW_EVERY = 500;
const NAMES = { bare: "As it is", float: "With its float" };

const python = new Python((text) => say(text, "busy"));
let catalog = null;
// What is edited: the boat as in its file; the size of a generic hull, or what
// is in a mesh file.
let edited = null;
// What was computed, each {stability, …}, and whether the form changed since.
let results = {};
let stale = false;
let shown = "bare";
let heel = 0;
// A rest is at a trim of its own, off the curve, until the heel is changed.
let resting = null;
let moveCursor = () => {};
let search = null;
// The last boat read from files.
let own = null;

// -- Asking Python ------------------------------------------------------------

const given = () => [
  JSON.stringify(edited.boat),
  edited.content ?? null,
  edited.size ? JSON.stringify(edited.size) : null,
];

// Do something that takes time, and say so, or what went wrong.
async function working(text, work) {
  setBusy(true);
  say(text, "busy");
  try {
    say((await work()) ?? "Ready");
  } catch (error) {
    console.error(error);
    say(error.message, "error");
  }
  setBusy(false);
}

function setBusy(value) {
  $("analyze").disabled = $("optimize").disabled = value || !edited;
  // One thing at a time: nothing else can be asked for meanwhile.
  $("asked").disabled = value;
}

// -- The boat -----------------------------------------------------------------

// Edit another boat: {boat, size?, content?}.
async function open(next, key) {
  const shownBoat = await python.call("show_hull", [
    JSON.stringify(next.boat),
    next.content ?? null,
    next.size ? JSON.stringify(next.size) : null,
  ]);
  edited = next;
  if (key === "own") own = next;
  edited.boat.openings ??= [];
  results = {};
  resting = null;
  $("boat").value = key;
  $("description").textContent = catalog.hulls[key]?.description ?? "";
  refill();
  view.showFloat(null);
  view.showCells(null);
  view.showHull(shownBoat.hull, true);
  showResults();
  setHeel(0);
  await analyze();
}

function refill() {
  fill(edited, { edit: changed, hull: reshape, size: resize });
  view.showRoom($("room").checked ? edited.boat.buoyancy : null);
}

function changed() {
  stale = true;
  $("verdict").classList.add("stale");
  view.showRoom($("room").checked ? edited.boat.buoyancy : null);
}

// The hull is another: its axes or its unit were wrong, or its size changed.
function reshape() {
  working("Reading the hull…", async () => {
    const guess = edited.size ? null : edited.guessed;
    if (guess) {
      // Masses were guessed from the hull as it was read: guess again.
      const again = await python.call("describe_mesh", [JSON.stringify(edited.boat.hull), edited.content]);
      edited.boat = { ...again, hull: edited.boat.hull };
    }
    await open({ ...edited }, $("boat").value);
  });
}

// What is on board keeps its place in the boat: positions follow the hull.
function resize(axis, value) {
  const ratio = value / edited.size[axis];
  const { boat } = edited;
  const follow = (position) => {
    position[axis] = Number((position[axis] * ratio).toFixed(3));
  };
  [...boat.masses, ...boat.openings].forEach(({ position }) => follow(position));
  [boat.buoyancy, ...(boat.buoyancy.keep_clear ?? [])].forEach(({ low, high }) => {
    follow(low);
    follow(high);
  });
  for (const key of ["cell", "thickness"]) {
    boat.buoyancy[key] = Number((boat.buoyancy[key] * Math.cbrt(ratio)).toPrecision(3));
  }
  // Rounding must not make the float thinner than two cells.
  boat.buoyancy.thickness = Math.max(boat.buoyancy.thickness, 2 * boat.buoyancy.cell);
  edited.size[axis] = value;
  reshape();
}

async function fromFile(toml, mesh) {
  let boat;
  let guessed = false;
  if (toml) {
    boat = await python.call("read_toml", [toml]);
    if (!mesh) throw new Error(`Choose the boat's mesh, ${boat.hull.mesh}, together with its file`);
    // The mesh chosen is the one, wherever the file says it is.
    boat.hull.mesh = mesh.name;
    if (!boat.buoyancy) {
      const guess = await python.call("describe_mesh", [JSON.stringify(boat.hull), mesh.content]);
      boat.buoyancy = guess.buoyancy;
    }
  } else {
    guessed = true;
    const hull = { mesh: mesh.name, unit: "m" };
    boat = await python.call("describe_mesh", [JSON.stringify(hull), mesh.content]);
  }
  return { boat, content: mesh.content, guessed };
}

async function choose(key) {
  if (key === "own") return open(own, key);
  if (EXAMPLES[key]) {
    const folder = `boats/${key}/`;
    const toml = await (await fetch(folder + "boat.toml")).text();
    const { hull } = await python.call("read_toml", [toml]);
    const content = await (await fetch(folder + hull.mesh)).arrayBuffer();
    return open(await fromFile(toml, { name: hull.mesh, content }), key);
  }
  const { boat, size } = structuredClone(catalog.hulls[key]);
  return open({ boat, size }, key);
}

$("boat").onchange = ({ target }) => working("Drawing the hull…", () => choose(target.value));

$("files").onchange = ({ target }) => {
  const files = [...target.files];
  target.value = "";
  const meshFile = files.find(({ name }) => MESHES.test(name));
  const tomlFile = files.find(({ name }) => /\.toml$/i.test(name));
  if (!meshFile && !tomlFile) return say("Choose an STL, OBJ, PLY, OFF or TOML file", "error");
  working("Reading the files…", async () => {
    const mesh = meshFile && { name: meshFile.name, content: await meshFile.arrayBuffer() };
    const next = await fromFile(tomlFile && (await tomlFile.text()), mesh);
    if (!$("boat").querySelector("[value=own]")) {
      $("boat").append(element("option", { value: "own" }, "Your own"));
    }
    $("boat").querySelector("[value=own]").textContent = next.boat.name;
    await open(next, "own");
    if (next.guessed) return "Check the unit, the axes and the masses: they are guesses";
  });
};

$("save").onclick = () =>
  working("Writing the boat…", async () => {
    const [boat, , size] = given();
    const { toml, stl } = await python.call("write_boat", [boat, size]);
    download("boat.toml", toml);
    if (stl) download(edited.boat.hull.mesh, fromBase64(stl));
  });

// -- Stability ----------------------------------------------------------------

async function analyze() {
  say("Turning the boat all round…", "busy");
  results = { bare: await python.call("analyze", given()) };
  stale = false;
  shown = "bare";
  view.showFloat(null);
  view.showCells(null);
  showResults();
}

$("analyze").onclick = () => valid() && working("", analyze);

const valid = () => $("panel").reportValidity();

// -- The search for a float ----------------------------------------------------

$("optimize").onclick = () => valid() && working("", optimize);

async function optimize() {
  if (stale || !results.bare) await analyze();
  const { stability } = results.bare;
  const { margin } = edited.boat.buoyancy;
  if (stability.self_righting && stability.spare_height >= margin) {
    return "No float is needed: the boat rights itself";
  }
  results = { bare: results.bare };
  const waiting = [...catalog.slendernesses];
  const count = Math.min(waiting.length, MOST_WORKERS, Math.max(1, (navigator.hardwareConcurrency ?? 2) - 1));
  const tries = waiting.map(() => ({ done: 0, text: "waiting" }));
  const workers = Array.from({ length: count }, () => new Python());
  let drawnAt = 0;
  let failure = null;
  let stop;
  const stopped = new Promise((resolve) => (stop = resolve));
  search = { tries, stop: () => stop(true) };
  $("stop").hidden = false;
  say("Looking for a float: this takes minutes…", "busy");
  showResults();

  const run = async (worker) => {
    while (waiting.length) {
      const index = catalog.slendernesses.length - waiting.length;
      const attempt = tries[index];
      attempt.text = "";
      const slenderness = waiting.shift();
      try {
        const found = await worker.call("optimize", [...given0, slenderness], ({ done, ...cells }) => {
          attempt.done = done;
          showTries();
          const now = performance.now();
          if (!results.float && now - drawnAt > DRAW_EVERY) {
            drawnAt = now;
            view.showCells(cells);
          }
        });
        attempt.text = outcome(found);
        keepBest(found);
      } catch (error) {
        console.error(error);
        failure = error;
        attempt.text = error.message;
      }
      attempt.done = 1;
      showResults();
    }
  };
  // The boat as it was when asked, whatever is typed meanwhile.
  const given0 = given();
  try {
    const given_up = await Promise.race([stopped, Promise.all(workers.map(run)).then(() => false)]);
    view.showCells(null);
    if (results.float) {
      return given_up ? "Stopped: this is the best float so far" : floatSaid(results.float);
    }
    if (given_up) return "Stopped before a float was found";
    throw failure ?? new Error("No float found: give it more room, next to the hull");
  } finally {
    workers.forEach((worker) => worker.stop());
    search = null;
    $("stop").hidden = true;
    view.showCells(null);
    showResults();
  }
}

$("stop").onclick = () => search?.stop();

const floatSaid = ({ stability, margin_reached }) => {
  if (!stability.self_righting) return "No float found is enough: give more room, or finer cells";
  return margin_reached ? "Float found" : "Float found, with less margin than asked";
};

function outcome({ stability, volume }) {
  if (!stability) return "nothing that holds to the hull";
  const works = stability.self_righting ? "rights the boat" : "is not enough";
  return `${volume.toPrecision(3)} m³ ${works}`;
}

// Ranks are Python's: see Candidate.rank.
function keepBest(found) {
  if (!found.stability) return;
  const best = results.float;
  const better =
    !best || found.rank[0] < best.rank[0] || (found.rank[0] === best.rank[0] && found.rank[1] < best.rank[1]);
  if (!better) return;
  results.float = found;
  shown = "float";
  view.showCells(null);
  view.showFloat(found.float);
}

// -- What was found -----------------------------------------------------------

const series = () =>
  Object.keys(NAMES)
    .filter((which) => results[which])
    .map((which) => ({
      name: NAMES[which],
      color: `var(--${which})`,
      stability: results[which].stability,
    }));

const FACTS = [
  ["Mass", ({ displacement }) => `${displacement.toFixed(0)} kg`],
  ["Of what it can float", ({ load }) => `${(100 * load).toFixed(0)} %`],
  ["Draft", ({ draft }) => `${signed(draft)} m`],
  ["Bow up", ({ trim }) => `${signed(trim, 1)}°`],
  ["Metacentric height GM", ({ metacentric_height }) => `${signed(metacentric_height)} m`],
  ["Stability lost past", ({ vanishing_heel }) => (vanishing_heel === null ? "never" : `${vanishing_heel.toFixed(0)}°`)],
  [
    "Center of gravity",
    ({ spare_height }) =>
      spare_height < 0 ? `${(-spare_height).toFixed(2)} m too high` : `${spare_height.toFixed(2)} m to spare`,
  ],
];

function verdict() {
  const which = shown;
  const { stability } = results[which];
  const capsized = stability.rests.filter(({ upright }) => !upright).map(toSideDrawn);
  const all = series();
  const facts = [
    ...FACTS,
    ...stability.openings.map(({ name }, index) => [
      `${name} under water at`,
      ({ openings }) => (openings[index].heel === null ? "never" : `${openings[index].heel.toFixed(0)}°`),
    ]),
  ];
  const float = results.float;
  return [
    element(
      "p",
      { className: `answer ${stability.self_righting ? "good" : "bad"}` },
      stability.self_righting
        ? `✓ ${NAMES[which]}, it rights itself from any attitude`
        : `✗ ${NAMES[which]}, it can stay capsized`,
    ),
    capsized.length
      ? element(
          "div",
          { className: "buttons" },
          ...capsized.map((rest) =>
            element(
              "button",
              { type: "button", onclick: () => showRest(rest) },
              `See it rest at ${signed(rest.heel, 0)}°${Math.abs(rest.trim) > 1 ? `, bow ${rest.trim > 0 ? "up" : "down"} ${Math.abs(rest.trim).toFixed(0)}°` : ""}`,
            ),
          ),
        )
      : null,
    float
      ? element(
          "p",
          {},
          `Float: ${float.volume.toPrecision(3)} m³, ${float.mass.toFixed(0)} kg, in ${float.pieces} ${float.pieces === 1 ? "piece" : "pieces"}.`,
        )
      : null,
    element(
      "table",
      { className: "facts" },
      element(
        "thead",
        {},
        element("tr", {}, element("td"), ...all.map(({ name }) => element("th", { scope: "col" }, name))),
      ),
      element(
        "tbody",
        {},
        ...facts.map(([name, write]) =>
          element(
            "tr",
            {},
            element("th", { scope: "row" }, name),
            ...all.map((item) => element("td", {}, write(item.stability))),
          ),
        ),
      ),
    ),
    element(
      "div",
      { className: "buttons" },
      element("button", { type: "button", onclick: () => download("righting_arm.csv", csv(all)) }, "Save the curve"),
      float
        ? element(
            "button",
            { type: "button", onclick: () => download("float.stl", fromBase64(float.stl)) },
            "Save the float (STL)",
          )
        : null,
    ),
  ];
}

function showTries() {
  if (!search) return;
  const box = $("verdict").querySelector(".tries");
  const rows = search.tries.map(({ done, text }, index) =>
    element(
      "div",
      { className: "try" },
      `Shape ${index + 1}`,
      text && done === 1 ? text : element("progress", { max: 1, value: done, "aria-label": `Shape ${index + 1}` }),
    ),
  );
  box?.replaceChildren(...rows);
}

// Everything that depends on what was computed.
function showResults() {
  const any = Boolean(results.bare);
  $("which").hidden = !results.float;
  for (const button of $("which").children) {
    button.setAttribute("aria-pressed", button.dataset.which === shown);
  }
  $("verdict").classList.toggle("stale", stale);
  $("verdict").replaceChildren(
    ...(search ? [element("div", { className: "tries" })] : []),
    ...(any ? verdict().filter(Boolean) : []),
  );
  showTries();
  if (!any) {
    $("chart").replaceChildren();
    $("table").replaceChildren();
    moveCursor = () => {};
    return;
  }
  const all = series();
  moveCursor = drawChart(all, setHeel);
  $("heel").min = all.some(({ stability }) => sidesDiffer(stability)) ? -180 : 0;
  view.showGravity(results[shown].stability.center_of_gravity);
  place();
}

for (const button of $("which").children) {
  button.onclick = () => {
    shown = button.dataset.which;
    resting = null;
    view.showFloat(shown === "float" ? results.float.float : null);
    showResults();
  };
}

// -- Heel ---------------------------------------------------------------------

function place() {
  if (!results[shown]) return;
  const now = resting ?? at(results[shown].stability, heel);
  view.setAttitude(now);
  moveCursor(Math.round(now.heel));
  $("attitude").textContent =
    `Heel ${signed(now.heel, 0)}°, bow ${now.trim >= 0 ? "up" : "down"} ${Math.abs(now.trim).toFixed(0)}°` +
    (resting ? ", at rest" : "");
}

function setHeel(value) {
  heel = value;
  resting = null;
  $("heel").value = value;
  place();
}

// The curve is drawn to one side only when both are alike.
const toSideDrawn = (rest) =>
  series().some(({ stability }) => sidesDiffer(stability)) ? rest : { ...rest, heel: Math.abs(rest.heel) };

function showRest(rest) {
  stopRolling();
  resting = rest;
  heel = resting.heel;
  $("heel").value = heel;
  place();
}

$("heel").oninput = ({ target }) => {
  stopRolling();
  setHeel(target.valueAsNumber);
};

let rolling = 0;
function stopRolling() {
  cancelAnimationFrame(rolling);
  rolling = 0;
  $("play").setAttribute("aria-pressed", false);
}

// Round and round: past 180° comes the other side.
$("play").onclick = () => {
  if (rolling) return stopRolling();
  $("play").setAttribute("aria-pressed", true);
  let before = performance.now();
  const both = Number($("heel").min) < 0;
  let away = heel;
  const turn = (now) => {
    away += (ROLL_DEG_PER_S * (now - before)) / 1000;
    before = now;
    // To one side only, it goes to 180° and back.
    const round = ((away + 180) % 360) - 180;
    setHeel(both ? round : Math.abs(round));
    rolling = requestAnimationFrame(turn);
  };
  rolling = requestAnimationFrame(turn);
};

$("room").onchange = () => edited && view.showRoom($("room").checked ? edited.boat.buoyancy : null);

let width = 0;
new ResizeObserver(([{ contentRect }]) => {
  if (Math.abs(contentRect.width - width) < 1 || !results.bare) return;
  width = contentRect.width;
  moveCursor = drawChart(series(), setHeel);
  place();
}).observe($("chart"));

// -- Start --------------------------------------------------------------------

$("panel").onsubmit = (event) => event.preventDefault();
setBusy(true);
try {
  await python.ready;
  catalog = await python.call("catalog", []);
  $("boat").append(
    ...Object.entries(catalog.hulls).map(([key, { boat }]) => element("option", { value: key }, boat.name)),
    ...Object.entries(EXAMPLES).map(([key, name]) => element("option", { value: key }, name)),
  );
  await working("Drawing the hull…", () => choose(FIRST_BOAT));
} catch (error) {
  console.error(error);
  say(`Python did not start: ${error.message}`, "error");
}
