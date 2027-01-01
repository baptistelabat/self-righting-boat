// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Small things every module of the page uses.

export const $ = (id) => document.getElementById(id);

// An element, its properties, and what is in it. Text stays text: names come
// from files that others may have written.
export function element(tag, properties = {}, ...children) {
  const made = document.createElement(tag);
  for (const [name, value] of Object.entries(properties)) {
    if (name in made) made[name] = value;
    else made.setAttribute(name, value);
  }
  made.append(...children.filter((child) => child !== null));
  return made;
}

export function say(text, kind = "") {
  $("status").textContent = text;
  $("status").className = kind;
}

export function download(name, content) {
  const url = URL.createObjectURL(new Blob([content]));
  element("a", { href: url, download: name }).click();
  // Once the browser has had time to start it.
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// A number with so many digits, and a minus sign only if it still shows.
export function signed(value, digits = 2) {
  const size = Math.abs(value).toFixed(digits);
  return value < 0 && Number(size) > 0 ? `−${size}` : size;
}

export const fromBase64 = (text) => Uint8Array.from(atob(text), (letter) => letter.charCodeAt(0));
