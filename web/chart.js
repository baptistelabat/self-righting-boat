// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The righting arm at each heel, as a curve and as a table.

import { $, element, signed } from "./page.js";

const HEIGHT = 230;
const MARGIN = { top: 12, right: 20, bottom: 34, left: 48 };
const HEEL_TICK = 30;
const TABLE_STEP = 10;
// A boat loaded to one side by less than this heels alike both ways [m].
const ALIKE = 1e-3;

const svg = (tag, attributes, ...children) => {
  const made = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) made.setAttribute(name, value);
  made.append(...children);
  return made;
};

// What floats at a heel within [-180°, 180°], between two that were computed.
export function at({ heels, arms, trims, drafts }, heel) {
  const round = ((heel % 360) + 360) % 360;
  const next = heels.findIndex((value) => value >= round);
  const after = next < 0 ? 0 : next;
  const before = next < 0 ? heels.length - 1 : Math.max(next - 1, 0);
  const end = next < 0 ? 360 : heels[after];
  const part = end > heels[before] ? (round - heels[before]) / (end - heels[before]) : 0;
  const between = (values) => values[before] + part * (values[after] - values[before]);
  return { heel, arm: between(arms), trim: between(trims), draft: between(drafts) };
}

export const sidesDiffer = ({ center_of_gravity }) => Math.abs(center_of_gravity[1]) > ALIKE;

// A round step that gives a few ticks.
function roundStep(span) {
  const rough = span / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 5, 10].map((factor) => factor * power).find((step) => step >= rough);
}

const meters = (value) => `${signed(value)} m`;

// series: [{name, color, stability}]; onHeel: told where one points.
// Returns what moves the cursor to a heel.
export function drawChart(series, onHeel) {
  const width = Math.max($("chart").clientWidth, 280);
  const least = series.some(({ stability }) => sidesDiffer(stability)) ? -180 : 0;
  const arms = series.flatMap(({ stability }) => stability.arms);
  const reach = least ? arms : series.flatMap(({ stability: { heels, arms: all } }) => all.filter((_, i) => heels[i] <= 180));
  const step = roundStep(Math.max(...reach, 0) - Math.min(...reach, 0) || 1);
  const low = Math.floor(Math.min(...reach, 0) / step) * step;
  const high = Math.ceil(Math.max(...reach, 0) / step) * step;
  const x = (heel) =>
    MARGIN.left + ((heel - least) / (180 - least)) * (width - MARGIN.left - MARGIN.right);
  const y = (arm) =>
    MARGIN.top + ((high - arm) / (high - low)) * (HEIGHT - MARGIN.top - MARGIN.bottom);

  const drawing = svg("svg", {
    viewBox: `0 0 ${width} ${HEIGHT}`,
    height: HEIGHT,
    role: "img",
    "aria-label": "Righting arm at each heel; the table below gives the same",
  });
  const decimals = Math.max(0, -Math.floor(Math.log10(step)));
  for (let tick = Math.round(low / step); tick <= Math.round(high / step); tick++) {
    const line = { x1: MARGIN.left, x2: width - MARGIN.right, y1: y(tick * step), y2: y(tick * step) };
    drawing.append(
      svg("line", { ...line, class: tick ? "grid" : "zero" }),
      svg("text", { x: MARGIN.left - 8, y: y(tick * step) + 4, "text-anchor": "end" }, (tick * step).toFixed(decimals)),
    );
  }
  for (let heel = least; heel <= 180; heel += HEEL_TICK * (least && width < 500 ? 2 : 1)) {
    drawing.append(
      svg("text", { x: x(heel), y: HEIGHT - 18, "text-anchor": "middle" }, `${heel}°`),
    );
  }
  drawing.append(
    svg("text", { x: width - MARGIN.right, y: HEIGHT - 3, "text-anchor": "end" }, "heel"),
    svg("text", { x: 0, y: HEIGHT - 3 }, "arm [m]"),
  );
  for (const { color, stability } of series) {
    const points = [];
    for (let heel = least; heel <= 180; heel++) {
      points.push(`${x(heel).toFixed(1)},${y(at(stability, heel).arm).toFixed(1)}`);
    }
    const curve = svg("polyline", { points: points.join(" "), class: "curve" });
    curve.style.stroke = color;
    drawing.append(curve);
  }

  const cursor = svg("line", { y1: MARGIN.top, y2: HEIGHT - MARGIN.bottom, class: "cursor" });
  const dots = series.map(({ color }) => {
    const dot = svg("circle", { r: 5, class: "dot" });
    dot.style.fill = color;
    return dot;
  });
  drawing.append(cursor, ...dots);

  const legend = element("div", { className: "legend" });
  const keys = series.map(({ color }) => {
    const key = element("span");
    key.style.setProperty("--key", color);
    legend.append(key);
    return key;
  });
  const point = ({ offsetX }) => {
    const scale = width / drawing.clientWidth;
    const along = (offsetX * scale - MARGIN.left) / (width - MARGIN.left - MARGIN.right);
    onHeel(Math.round(Math.min(Math.max(least + along * (180 - least), least), 180)));
  };
  drawing.addEventListener("pointermove", point);
  drawing.addEventListener("pointerdown", point);
  $("chart").replaceChildren(legend, drawing);
  fillTable(series, least);

  return (heel) => {
    cursor.setAttribute("x1", x(heel));
    cursor.setAttribute("x2", x(heel));
    series.forEach(({ name, stability }, index) => {
      const { arm } = at(stability, heel);
      dots[index].setAttribute("cx", x(heel));
      dots[index].setAttribute("cy", y(arm));
      keys[index].textContent = `${name}: ${meters(arm)} at ${heel}°`;
    });
  };
}

function fillTable(series, least) {
  const rows = [];
  for (let heel = least; heel <= 180; heel += TABLE_STEP) {
    const cells = series.map(({ stability }) => element("td", {}, meters(at(stability, heel).arm)));
    rows.push(element("tr", {}, element("th", { scope: "row" }, `${heel}°`), ...cells));
  }
  const names = series.map(({ name }) => element("th", { scope: "col" }, name));
  $("table").replaceChildren(
    element(
      "table",
      {},
      element("thead", {}, element("tr", {}, element("th", { scope: "col" }, "heel"), ...names)),
      element("tbody", {}, ...rows),
    ),
  );
}

// Every heel computed, as the self-righting command writes them.
export function csv(series) {
  const head = ["heel [deg]", ...series.map(({ name }) => `righting arm ${name.toLowerCase()} [m]`)];
  const rows = series[0].stability.heels.map((heel, index) =>
    [heel, ...series.map(({ stability }) => stability.arms[index].toFixed(4))].join(","),
  );
  return [head.join(","), ...rows].join("\n") + "\n";
}
