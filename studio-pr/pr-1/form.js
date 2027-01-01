// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The form: a boat as in its TOML file, edited in place.

import { $, element } from "./page.js";

// Steps of the numbers typed [m, kg].
const STEP = { place: 0.01, mass: 1 };
const AXES = ["+x", "-x", "+y", "-y", "+z", "-z"];
const UNITS = ["m", "cm", "mm", "in", "ft"];

// A number in an object, or nothing if it may be left out.
function number(holder, key, { label, step = "any", min, optional = false, onEdit }) {
  const input = element("input", { type: "number", step, value: holder[key] ?? "" });
  input.setAttribute("aria-label", label);
  input.required = !optional;
  if (min !== undefined) input.min = min;
  input.oninput = () => {
    if (input.value === "" && !optional) return;
    if (input.value === "") delete holder[key];
    else holder[key] = input.valueAsNumber;
    onEdit();
  };
  return input;
}

const labelled = (text, input) => element("label", {}, text, input);

function choice(holder, key, label, values, onEdit) {
  const select = element(
    "select",
    { onchange: () => onEdit((holder[key] = select.value)) },
    ...values.map((value) => element("option", { value, selected: value === holder[key] }, value)),
  );
  return labelled(label, select);
}

function removeButton(list, index, name, onEdit) {
  return element(
    "button",
    {
      type: "button",
      className: "remove",
      "aria-label": `Remove ${name}`,
      onclick: () => {
        list.splice(index, 1);
        onEdit(true);
      },
    },
    "×",
  );
}

function addButton(text, add) {
  return element("button", { type: "button", onclick: add }, text);
}

// Things with a name and a position: masses and openings.
function places(list, { what, fresh, withMass, onEdit }) {
  const entries = list.map((item, index) => {
    const name = element("input", { value: item.name, className: "name" });
    name.setAttribute("aria-label", `Name of ${what} ${index + 1}`);
    name.oninput = () => {
      item.name = name.value;
      onEdit();
    };
    const numbers = ["x", "y", "z"].map((axis, place) =>
      labelled(
        `${axis} [m]`,
        number(item.position, place, { label: `${axis} of ${item.name}`, step: STEP.place, onEdit }),
      ),
    );
    if (withMass) {
      const input = number(item, "mass", { label: `Mass of ${item.name}`, step: STEP.mass, min: 0, onEdit });
      numbers.unshift(labelled("mass [kg]", input));
    }
    const remove = removeButton(list, index, item.name, onEdit);
    remove.disabled = withMass && list.length === 1;
    const entry = element("div", { className: "entry" }, name, remove, ...numbers);
    entry.style.setProperty("--columns", numbers.length);
    return entry;
  });
  const add = addButton(`Add ${what}`, () => {
    list.push(fresh());
    onEdit(true);
  });
  return [...entries, add];
}

function corners(box, name, onEdit) {
  return ["low", "high"].map((key) =>
    element(
      "div",
      { className: "corner" },
      key === "low" ? "from x, y, z" : "to x, y, z",
      ...["x", "y", "z"].map((axis, place) =>
        number(box[key], place, { label: `${name}, ${key} ${axis}`, step: STEP.place, onEdit }),
      ),
    ),
  );
}

function buoyancyFields(buoyancy, onEdit) {
  const field = (key, label, options = {}) =>
    labelled(label, number(buoyancy, key, { label, min: 0, onEdit, ...options }));
  const clear = (buoyancy.keep_clear ??= []);
  return [
    element(
      "div",
      { className: "fields" },
      field("density", "density [kg/m³]"),
      field("thickness", "thickness [m]"),
      field("cell", "cell [m]"),
      field("margin", "margin [m]"),
      field("cost_doubles_at", "low, under [m]", { optional: true }),
    ),
    element(
      "p",
      { className: "hint" },
      "Cells half as big take ten times longer, or more; thickness is two cells at least. " +
        "Margin: how much higher the center of gravity could still be. " +
        "Low, under: height at which a float costs twice as much as at 0, if it had better stay low.",
    ),
    element(
      "div",
      { className: "box" },
      element("div", { className: "box-title" }, "Anywhere in this box, out of the hull"),
      ...corners(buoyancy, "box", onEdit),
    ),
    ...clear.map((box, index) =>
      element(
        "div",
        { className: "box" },
        element(
          "div",
          { className: "box-title" },
          `But not here (${index + 1})`,
          removeButton(clear, index, `room kept clear ${index + 1}`, onEdit),
        ),
        ...corners(box, `kept clear ${index + 1}`, onEdit),
      ),
    ),
    addButton("Keep room clear", () => {
      clear.push({ low: [...buoyancy.low], high: [...buoyancy.high] });
      onEdit(true);
    }),
  ];
}

// How the hull is drawn in its file, or the size of a generic one.
function hullFields({ boat, size }, { onHull, onSize }) {
  if (size) {
    return element(
      "div",
      { className: "fields" },
      ...["length", "beam", "height"].map((name, axis) => {
        const input = element("input", { type: "number", min: 0.05, step: 0.05, value: size[axis] });
        input.onchange = () => input.valueAsNumber > 0 && onSize(axis, input.valueAsNumber);
        return labelled(`${name} [m]`, input);
      }),
    );
  }
  const half = element("input", { type: "checkbox", checked: boat.hull.half });
  half.onchange = () => onHull((boat.hull.half = half.checked));
  return element(
    "div",
    { className: "fields" },
    choice(boat.hull, "unit", "unit of the file", UNITS, onHull),
    choice(boat.hull, "forward", "bow points to", AXES, onHull),
    choice(boat.hull, "up", "up is", AXES, onHull),
    element("label", { className: "check" }, half, "one side only"),
  );
}

// Fill the form from what is edited: {boat, size}, size only for a generic hull.
// on: edit() after each change, hull() once the hull is another, size(axis, m).
export function fill(edited, on) {
  const { boat } = edited;
  const onEdit = (again = false) => {
    if (again) fill(edited, on);
    showTotal(boat);
    on.edit();
  };
  $("hull").replaceChildren(hullFields(edited, { onHull: on.hull, onSize: on.size }));
  const middle = () => [boat.buoyancy.high[0] / 2, 0, boat.buoyancy.low[2]];
  $("masses").replaceChildren(
    ...places(boat.masses, {
      what: "a mass",
      fresh: () => ({ name: "new", mass: 10, position: middle() }),
      withMass: true,
      onEdit,
    }),
  );
  $("openings").replaceChildren(
    ...places(boat.openings, {
      what: "an opening",
      fresh: () => ({ name: "new", position: middle() }),
      withMass: false,
      onEdit,
    }),
  );
  $("buoyancy").replaceChildren(...buoyancyFields(boat.buoyancy, onEdit));
  showTotal(boat);
}

function showTotal({ masses }) {
  const total = masses.reduce((sum, { mass }) => sum + mass, 0);
  const center = [0, 1, 2].map(
    (axis) => masses.reduce((sum, { mass, position }) => sum + mass * position[axis], 0) / total,
  );
  $("total").textContent =
    `${total.toFixed(0)} kg in all, center of gravity at ` +
    center.map((part, axis) => `${"xyz"[axis]} ${part.toFixed(2)}`).join(", ") +
    "\u00a0m";
}
