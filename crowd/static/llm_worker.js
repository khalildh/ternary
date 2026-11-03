// The browser's LLM crowd worker (docs/crowd_training.md "Training the LLM"): a Web Worker that runs the integer
// hybrid's trainer (examples/hybrid_int_train.tern compiled to WebAssembly, /web/hybrid_int_train.{js,wasm}, env
// "web") on the coordinator's jobs, with crowd/static/llm_core.js's loop (the same as the Node worker's).
//
// On WebGPU when the browser has a suitable GPU (32-lane subgroups: Apple, NVIDIA, Intel Xe, AMD in wave32), the
// trainer's GPU path with its device copies kept across the step's batches (TERN_DEVICE=gpu, TERN_GPU_RESIDENT=1):
// the native integers, so the coordinator's native replay checks it unchanged (docs/wasm.md "Training on WebGPU").
// Else the CPU (WebAssembly threads), which runs LoRA jobs; a full-weight job doesn't fit it, and the coordinator
// sends such a worker no full-weight jobs.
//
// One program instance for all jobs: its in-memory files keep the round's state (a new round writes only the files
// that changed), and its GPU device stays open; each job calls main again, and the device copies of the last job
// are dropped first (they name host memory the next job reuses).
//
// Messages to the page: {type: "status" | "device" | "job" | "result" | "progress" | "error" | "done", ...}.
importScripts("/static/llm_core.js", "/web/hybrid_int_train.js");   // CrowdLLM; TernProgram (Emscripten MODULARIZE)

let mod = null, lines = [], stopped = false, device = null;
const say = (type, extra) => postMessage({type, ...extra});

// a WebGPU adapter the trainer's kernels can use: subgroups of exactly 32 lanes (the kernels' simdgroups)
async function probeGPU() {
  if (!self.navigator || !navigator.gpu) return {ok: false, reason: "no WebGPU in this browser"};
  const ad = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
  if (!ad) return {ok: false, reason: "no WebGPU adapter"};
  const info = ad.info || {};
  const name = `${info.vendor || ""} ${info.architecture || ""} ${info.description || ""}`.trim();
  if (!ad.features.has("subgroups")) return {ok: false, reason: `${name}: no subgroups`, adapter: name};
  if (info.subgroupMinSize !== 32 || info.subgroupMaxSize !== 32)
    return {ok: false, reason: `${name}: subgroups of ${info.subgroupMinSize}..${info.subgroupMaxSize} lanes, not 32`, adapter: name};
  return {ok: true, adapter: name};
}

async function program(threads, want) {
  if (mod) return mod;
  const wasmBinary = new Uint8Array(await (await fetch("/web/hybrid_int_train.wasm")).arrayBuffer());
  const make = env => TernProgram({
    wasmBinary, noInitialRun: true, mainScriptUrlOrBlob: "/web/hybrid_int_train.js", locateFile: f => "/web/" + f,
    tern_env: env,
    print: t => { lines.push(t); progress(t); }, printErr: t => { lines.push(t); progress(t); },
  });
  let probe = want === "cpu" ? {ok: false, reason: "the CPU was chosen"} : await probeGPU();
  if (probe.ok) {
    say("status", {text: `loading the trainer (WebAssembly, WebGPU on ${probe.adapter})`});
    mod = await make({TERN_DEVICE: "gpu", TERN_GPU_RESIDENT: "1", TERN_THREADS: String(threads)});
    try {     // (the coordinator's kernels' WGSL, when it serves one: else the build's own)
      const r = await fetch("/web/kernels.wgsl");
      if (r.ok) mod.ternWGSL = await r.text();
    } catch (e) { /* the build's */ }
    if (await mod.ternGPU.init()) {
      device = {device: "webgpu", adapter: mod.ternGPU.adapterInfo || probe.adapter};
      say("device", {...device, text: `WebGPU: ${device.adapter} (subgroups ${mod.ternGPU.subgroupSizes})`});
      return mod;
    }
    probe = {ok: false, reason: mod.ternGPU.reason};
    mod = null;
  }
  say("status", {text: `loading the trainer (WebAssembly, CPU: ${probe.reason})`});
  mod = await make({TERN_DEVICE: "cpu", TERN_THREADS: String(threads)});
  device = {device: "wasm-cpu", adapter: probe.reason || ""};
  say("device", {...device, text: `CPU, ${threads} threads (${probe.reason})`});
  return mod;
}

function progress(t) {
  const m = /^(step|val) (\d+) \| (?:train |tokens \d+ \| )?([\d.]+)/.exec(t);
  if (m) say("progress", {kind: m[1], step: Number(m[2]), loss: Number(m[3]), text: t});
}

function mkdirs(FS, p) {
  let cur = "";
  for (const part of p.split("/").filter(Boolean)) {
    cur += "/" + part;
    try { FS.mkdir(cur); } catch (e) { /* exists */ }
  }
}

function rmrf(FS, p) {
  let st;
  try { st = FS.stat(p); } catch (e) { return; }
  if (FS.isDir(st.mode)) {
    for (const n of FS.readdir(p)) if (n !== "." && n !== "..") rmrf(FS, `${p}/${n}`);
    FS.rmdir(p);
  } else {
    FS.unlink(p);
  }
}

// a file's bytes in the in-memory file system, without a copy (MEMFS keeps them in one typed array)
function view(FS, p) {
  const node = FS.lookupPath(p).node;
  if (node.contents && node.contents.subarray && typeof node.usedBytes === "number")
    return node.contents.subarray(0, node.usedBytes);
  return FS.readFile(p);
}

async function start(name, threads, want) {
  if (!self.crossOriginIsolated) throw new Error("this page is not cross-origin isolated: WebAssembly threads need it");
  const m = await program(threads, want);
  const FS = m.FS;
  const io = {
    device,
    // (canOwn: the file system keeps u8 itself, no copy; the worker's state map holds the same bytes)
    writeFile: async (p, b) => { try { FS.unlink(p); } catch (e) { /* new */ } FS.writeFile(p, b, {canOwn: true}); },
    readFile: async p => FS.readFile(p),
    view: async p => view(FS, p),
    listDir: async p => FS.readdir(p).filter(n => n !== "." && n !== ".." && FS.isFile(FS.stat(`${p}/${n}`).mode)),
    mkdir: async p => mkdirs(FS, p),
    rmrf: async p => rmrf(FS, p),
    train: async args => {
      lines = [];
      let code;
      try {
        code = await m.callMain(args);       // (JSPI: a promise)
      } catch (e) {
        mod = null;                          // (an exit or a trap: this instance is done)
        return {code: 1, lines: lines.concat(String(e))};
      } finally {
        // the job's device copies stay on the GPU after main returns (TERN_GPU_RESIDENT): drop them, so the next
        // job's tensors (in the same host memory) upload afresh
        if (m.ternGPU && m.ternGPU.device) m.ternGPU.invalidate(0, 0);
      }
      const s = m.ternGPU && m.ternGPU.stats;
      if (s) say("gpu", {launches: s.launches, up: s.up, down: s.down, resident: m.ternGPU.resident()});
      return {code: code || 0, lines};
    },
    say,
  };
  const dirs = {base: "/base", state: "/state", data: "/data", run: "/run"};
  await CrowdLLM.run("", name, io, dirs, {stopped: () => stopped});
  say("status", {text: "stopped"});
}

onmessage = e => {
  if (e.data.type === "stop") { stopped = true; return; }
  if (e.data.type === "start") {
    stopped = false;
    const threads = Math.max(1, Math.min(8, Number(e.data.threads) || 2));
    start(e.data.name, threads, e.data.device || "auto").catch(err => say("error", {text: String(err && err.message || err)}));
  }
};
