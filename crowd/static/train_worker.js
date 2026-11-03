// The browser's crowd-training worker (docs/crowd_training.md, docs/wasm.md): a Web Worker that asks the coordinator
// for jobs, runs each one with examples/crowd_tool.tern compiled to WebAssembly (`crowd_tool replay`: the same code and
// the same bytes as a native worker), and uploads the result. The coordinator checks it like any other worker's (by
// replaying a share of jobs natively and comparing SHA-256s).
//
// Messages to the page: {type: "status" | "job" | "error" | "done", ...}.
//
// Two builds of the program: /web/ (wasm64, with WebGPU through JSPI) where the browser has 64-bit WebAssembly memory
// and JSPI, else /web32/ (the 32-bit build: Safari, so every iPhone browser; CPU only). ?wasm32=1 on this script's URL
// (the page passes its own) forces the 32-bit one.
const memory64 = (() => {
  try {  // a module with one 64-bit memory: magic, version, a memory section (flags 0x04: i64 addresses, min 1)
    return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 4, 1]));
  } catch (e) {
    return false;
  }
})();
const jspi = typeof WebAssembly.Suspending === "function" && typeof WebAssembly.promising === "function";
const BUILD = memory64 && jspi && !/[?&]wasm32=1\b/.test(self.location.search) ? "/web/" : "/web32/";
importScripts(BUILD + "crowd_tool.js");  // TernProgram (Emscripten, MODULARIZE)

let wasmBinary = null, data = null, ckpt = null, ckptRound = null, stopped = false, useGpu = true, env = {};

const field = (text, key) => {
  for (const line of text.split("\n")) {
    const w = line.split(" ");
    if (w.length === 2 && w[0] === key) return w[1];
  }
  return "";
};
const sleep = ms => new Promise(r => setTimeout(r, ms));
const say = (type, extra) => postMessage({type, ...extra});

async function sha256hex(text) {
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, "0")).join("");
}

async function fetchOk(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}: ${url}`);
  return r;
}

// The program, once: its threads start once and the training data is written into its in-memory files once; each job
// calls main again (the build keeps the runtime alive between calls). A failed job starts a new instance.
let mod = null, lines = [];
async function program() {
  if (mod) return mod;
  // (the runtime's kernels use threads: Web Workers that load the program's script, not this one)
  mod = await TernProgram({wasmBinary, noInitialRun: true, print: t => lines.push(t), printErr: t => lines.push(t),
                           tern_env: env, mainScriptUrlOrBlob: BUILD + "crowd_tool.js", locateFile: f => BUILD + f});
  // WebGPU for the big integer matmuls (tern/wasm_webgpu.js): only after its exact self-test passes; the 32-bit build
  // has none (no JSPI to wait for the GPU)
  if (BUILD === "/web32/") {
    say("gpu", {on: false, text: "CPU only (the 32-bit build, for browsers without 64-bit WebAssembly or JSPI: no GPU)"});
  } else {
    const gpu = useGpu && await mod.ternGPU.init();
    say("gpu", {on: gpu, text: gpu ? `GPU: ${mod.ternGPU.adapterInfo || "WebGPU"}` : `CPU only (${useGpu ? mod.ternGPU.reason : "GPU off"})`});
  }
  mod.FS.mkdir("/data");
  mod.FS.writeFile("/data/xtr.npy", data.x);
  mod.FS.writeFile("/data/ytr.npy", data.y);
  return mod;
}

async function runJob(job) {
  const m = await program();
  lines = [];
  m.FS.writeFile("/ckpt.txt", ckpt);
  m.FS.writeFile("/job.txt", job);
  let code;
  try {
    code = await m.callMain(["replay", "/ckpt.txt", "/job.txt", "/data", "/out.txt"]);  // (JSPI: a promise; 32-bit: a number)
  } catch (e) {
    mod = null;  // (an exit or a trap: the next job gets a new instance)
    throw new Error(`crowd_tool failed: ${lines.join(" | ") || e}`);
  }
  if (code) {
    mod = null;
    throw new Error(`crowd_tool exited with ${code}: ${lines.join(" | ")}`);
  }
  return m.FS.readFile("/out.txt", {encoding: "utf8"});
}

async function loop(name) {
  if (!self.crossOriginIsolated) throw new Error("this page is not cross-origin isolated: WebAssembly threads need it");
  say("status", {text: "loading the program and the training data…"});
  wasmBinary = new Uint8Array(await (await fetchOk(BUILD + "crowd_tool.wasm")).arrayBuffer());
  const [x, y] = await Promise.all(["xtr", "ytr"].map(async f =>
    new Uint8Array(await (await fetchOk(`/data/${f}.npy`)).arrayBuffer())));
  data = {x, y};
  say("status", {text: "training"});
  const who = "worker=" + encodeURIComponent(name);
  while (!stopped) {
    const job = await (await fetchOk("/api/job?" + who)).text();
    if (field(job, "done")) return say("done", {});
    const wait = field(job, "wait");
    if (wait) { await sleep(Number(wait)); continue; }
    const round = field(job, "round");
    if (round !== ckptRound) {
      const text = await (await fetchOk(field(job, "ckpt"))).text();
      if (await sha256hex(text) !== field(job, "sha256")) throw new Error(`round ${round}: the checkpoint fails its SHA-256`);
      ckpt = text, ckptRound = round;
    }
    const t0 = performance.now();
    const out = await runJob(job);
    const ms = Math.round(performance.now() - t0);
    const id = field(job, "job");
    const r = await fetchOk(`/api/result?${who}&job=${encodeURIComponent(id)}`, {method: "POST", body: out,
                                                                                   headers: {"Content-Type": "text/plain"}});
    say("job", {id, round, ms, reply: (await r.text()).trim(), gpuCalls: mod ? mod.ternGPU.calls : 0});
  }
  say("status", {text: "stopped"});
}

onmessage = e => {
  if (e.data.type === "stop") { stopped = true; return; }
  if (e.data.type === "start") {
    useGpu = e.data.gpu !== false;
    if (e.data.gpuMin != null && /^\d+$/.test(e.data.gpuMin)) env.TERN_WEBGPU_MIN = e.data.gpuMin;
    loop(e.data.name).catch(err => say("error", {text: String(err && err.message || err)}));
  }
};
