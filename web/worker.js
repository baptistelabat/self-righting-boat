// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// hydrostatic in the browser: Pyodide runs the same Python as the
// self-righting command, in this worker, so the page stays responsive.
//
// Messages in:   {type: "init", pyodideUrl}
//                {type: "call", id, name, args}
//                  a function of hydrostatic.web (packages/hydrostatic)
// Messages out:  {type: "status", text}
//                {type: "ready"}
//                {type: "progress", id, value}   while optimize searches
//                {type: "result", id, value}
//                {type: "error", id?, message}

// What hydrostatic needs among the packages built for Pyodide.
const PACKAGES = ["numpy", "scipy", "shapely", "scikit-image", "pydantic"];

let pyodide = null;
let web = null;

const status = (text) => self.postMessage({ type: "status", text });

async function bytesOf(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.arrayBuffer();
}

async function init(pyodideUrl) {
  status("Loading Python…");
  const base = new URL("python/", self.location.href);
  const { loadPyodide } = await import(pyodideUrl + "pyodide.mjs");
  pyodide = await loadPyodide({ indexURL: pyodideUrl });

  status("Loading the numerical libraries…");
  const Module = (await import(new URL("vendor/manifold/manifold.js", self.location.href))).default;
  const manifold = await Module();
  manifold.setup();
  self.manifoldModule = manifold;
  await pyodide.loadPackage(PACKAGES, { messageCallback: () => {} });

  // Wheels of pure Python: unpacked, not installed, for two of hydrostatic's
  // dependencies have no wheel here; neither is asked for by hydrostatic.web.
  const { wheels } = JSON.parse(
    new TextDecoder().decode(await bytesOf(new URL("manifest.json", base), { cache: "no-cache" })),
  );
  for (const wheel of wheels) {
    pyodide.unpackArchive(await bytesOf(new URL(wheel, base)), "wheel");
  }
  status("Starting…");
  web = pyodide.pyimport("hydrostatic.web");
  self.postMessage({ type: "ready" });
}

function call({ id, name, args }) {
  // Files go as Python's bytes, which a typed array is not by itself.
  const given = args.map((arg) =>
    arg instanceof ArrayBuffer ? pyodide.toPy(new Uint8Array(arg)) : (arg ?? undefined),
  );
  if (name === "optimize") {
    given.push((value) => self.postMessage({ type: "progress", id, value: JSON.parse(value) }));
  }
  return web[name](...given);
}

// The last line of a Python error, or all of what a ValueError says.
function said(error) {
  const text = String(error.message ?? error).trim();
  const known = text.lastIndexOf("\nValueError: ");
  return known >= 0 ? text.slice(known + "\nValueError: ".length) : text.split("\n").at(-1);
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      await init(data.pyodideUrl);
    } else {
      const value = call(data);
      self.postMessage({ type: "result", id: data.id, value });
    }
  } catch (error) {
    console.error(error);
    self.postMessage({ type: "error", id: data.id, message: said(error) });
  }
};
