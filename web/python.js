// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// hydrostatic, in workers: one for what the page asks, more while a float is
// looked for.

const PYODIDE =
  new URLSearchParams(location.search).get("pyodide") ??
  "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

export class Python {
  #worker = new Worker("worker.js", { type: "module" });
  #asked = new Map();
  #last = 0;

  // onStatus: told what is loading.
  constructor(onStatus = () => {}) {
    this.ready = new Promise((resolve, reject) => {
      this.#worker.onmessage = ({ data }) => {
        if (data.type === "status") return onStatus(data.text);
        if (data.type === "ready") return resolve();
        if (data.id === undefined) return reject(new Error(data.message));
        const asked = this.#asked.get(data.id);
        if (data.type === "progress") return asked.onProgress(data.value);
        this.#asked.delete(data.id);
        if (data.type === "result") asked.resolve(data.value);
        else asked.reject(new Error(data.message));
      };
      this.#worker.onerror = (event) => reject(new Error(event.message ?? "Python did not start"));
    });
    this.#worker.postMessage({ type: "init", pyodideUrl: PYODIDE });
  }

  // Call a function of hydrostatic.web, and read its JSON.
  async call(name, args, onProgress = () => {}) {
    await this.ready;
    const id = ++this.#last;
    return JSON.parse(
      await new Promise((resolve, reject) => {
        this.#asked.set(id, { resolve, reject, onProgress });
        this.#worker.postMessage({ type: "call", id, name, args });
      }),
    );
  }

  // Whatever it is doing; what was asked is never answered.
  stop() {
    this.#worker.terminate();
  }
}
