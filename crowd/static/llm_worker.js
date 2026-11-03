// The browser's LLM crowd worker (docs/crowd_training.md "Training the LLM"): a Web Worker that runs the integer
// hybrid's trainer (examples/hybrid_int_train.tern compiled to WebAssembly, /web/hybrid_int_train.{js,wasm}, env
// "web") on the coordinator's jobs, with crowd/static/llm_core.js's loop (the same as the Node worker's). One program
// instance for all jobs: its in-memory files keep the round's state, so a new round writes only what changed. CPU
// threads only (the trainer has no WebGPU kernels yet).
//
// Messages to the page: {type: "status" | "job" | "result" | "progress" | "error" | "done", ...}.
importScripts("/static/llm_core.js", "/web/hybrid_int_train.js");   // CrowdLLM; TernProgram (Emscripten MODULARIZE)

let mod = null, lines = [], stopped = false;
const say = (type, extra) => postMessage({type, ...extra});

async function program(threads) {
  if (mod) return mod;
  say("status", {text: "loading the trainer (WebAssembly)"});
  const wasmBinary = new Uint8Array(await (await fetch("/web/hybrid_int_train.wasm")).arrayBuffer());
  mod = await TernProgram({
    wasmBinary, noInitialRun: true, mainScriptUrlOrBlob: "/web/hybrid_int_train.js", locateFile: f => "/web/" + f,
    tern_env: {TERN_DEVICE: "cpu", TERN_THREADS: String(threads)},
    print: t => { lines.push(t); progress(t); }, printErr: t => { lines.push(t); progress(t); },
  });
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

async function start(name, threads) {
  if (!self.crossOriginIsolated) throw new Error("this page is not cross-origin isolated: WebAssembly threads need it");
  const m = await program(threads);
  const FS = m.FS;
  const io = {
    writeFile: async (p, b) => FS.writeFile(p, b),
    readFile: async p => FS.readFile(p),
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
      }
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
    const threads = Math.max(1, Math.min(8, Number(e.data.threads) || 2));
    start(e.data.name, threads).catch(err => say("error", {text: String(err && err.message || err)}));
  }
};
