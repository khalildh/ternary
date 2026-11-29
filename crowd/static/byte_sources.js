// Checkpoint bytes may be Uint8Arrays or immutable Blob/File snapshots from
// browser storage. Large files are hashed in bounded slices, never read whole.
(function (g) {
  "use strict";
  const CHUNK_BYTES = 4 * 1024 * 1024;
  const need = (ok, why) => { if (!ok) throw new Error(why); };
  function size(source) {
    if (source instanceof Uint8Array) return source.byteLength;
    need(typeof Blob !== "undefined" && source instanceof Blob &&
      Number.isSafeInteger(source.size) && source.size >= 0, "unsupported byte source");
    return source.size;
  }
  async function read(source, start, end) {
    const n = size(source);
    need(Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && end >= start && end <= n,
      "byte source range out of bounds");
    const result = source instanceof Uint8Array ? source.subarray(start, end) :
      new Uint8Array(await source.slice(start, end).arrayBuffer());
    need(result.byteLength === end - start, "short byte source read");
    return result;
  }
  async function small(source, limit = 16 * 1024 * 1024) {
    const n = size(source);
    need(n <= limit, "metadata file exceeds read budget");
    return read(source, 0, n);
  }
  async function* chunks(source) {
    for (let offset = 0, n = size(source); offset < n; offset += CHUNK_BYTES)
      yield await read(source, offset, Math.min(offset + CHUNK_BYTES, n));
  }
  async function sha256(source) {
    size(source);
    if (source instanceof Uint8Array) {
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", source));
      return [...digest].map(x => x.toString(16).padStart(2, "0")).join("");
    }
    let library = g.hashwasm;
    if (!library && typeof module !== "undefined" && module.exports)
      library = require("./vendor/hash-wasm/sha256.umd.min.js");
    if (!library && typeof importScripts === "function") {
      importScripts("/static/vendor/hash-wasm/sha256.umd.min.js");
      library = g.hashwasm;
    }
    need(library && library.createSHA256, "streaming SHA-256 unavailable");
    const hash = await library.createSHA256();
    for await (const chunk of chunks(source)) hash.update(chunk);
    return hash.digest("hex");
  }
  const api = {CHUNK_BYTES, size, read, small, chunks, sha256};
  g.AgentBytes = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof self !== "undefined" ? self : globalThis);
