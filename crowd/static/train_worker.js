// The browser's crowd-training worker (docs/crowd_training.md, docs/wasm.md): a Web Worker that asks the coordinator
// for jobs, runs each one with examples/crowd_tool.tern compiled to WebAssembly (`crowd_tool replay`: the same code and
// the same bytes as a native worker), and uploads the result. The coordinator checks it like any other worker's (by
// replaying a share of jobs natively and comparing SHA-256s).
//
// Messages to the page: {type: "status" | "job" | "error" | "done", ...}.
importScripts("/web/crowd_tool.js");  // TernProgram (Emscripten, MODULARIZE)

let wasmBinary = null, data = null, ckpt = null, ckptRound = null, stopped = false;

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

// One job: a fresh instance of the program (it exits after main), the data and the checkpoint in its in-memory files.
async function runJob(job) {
  const lines = [];
  const mod = await TernProgram({wasmBinary, noInitialRun: true, print: t => lines.push(t), printErr: t => lines.push(t),
                                 tern_env: {}});
  mod.FS.mkdir("/data");
  mod.FS.writeFile("/data/xtr.npy", data.x);
  mod.FS.writeFile("/data/ytr.npy", data.y);
  mod.FS.writeFile("/ckpt.txt", ckpt);
  mod.FS.writeFile("/job.txt", job);
  const code = mod.callMain(["replay", "/ckpt.txt", "/job.txt", "/data", "/out.txt"]);
  if (code) throw new Error(`crowd_tool exited with ${code}: ${lines.join(" | ")}`);
  return mod.FS.readFile("/out.txt", {encoding: "utf8"});
}

async function loop(name) {
  say("status", {text: "loading the program and the training data…"});
  wasmBinary = new Uint8Array(await (await fetchOk("/web/crowd_tool.wasm")).arrayBuffer());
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
    say("job", {id, round, ms, reply: (await r.text()).trim()});
  }
  say("status", {text: "stopped"});
}

onmessage = e => {
  if (e.data.type === "stop") { stopped = true; return; }
  if (e.data.type === "start") loop(e.data.name).catch(err => say("error", {text: String(err && err.message || err)}));
};
