// A volunteer for the LLM crowd without a browser (docs/crowd_training.md "Training the LLM"): the browser page's
// logic (crowd/static/llm_core.js) with the trainer compiled to WebAssembly for Node (tern.wasm, env "node": the
// same .wasm.o as the page's build), on the real file system.
//
//   node crowd/llm_node_worker.js http://HOST:8770 NAME build/wasm/hybrid_int_train.js [WORKDIR] [--jobs N] [--token T]
//
// Node 24+ (wasm64). TERN_THREADS etc. pass through to the trainer.
"use strict";
const fs = require("fs");
const path = require("path");
const {spawn} = require("child_process");
const core = require("./static/llm_core.js");
const optedIn = process.argv.includes("--agent-opt-in");
if (optedIn) require("./static/agent_package.js");

const argv = process.argv.slice(2);
const maxJobs = argv.includes("--jobs") ? Number(argv[argv.indexOf("--jobs") + 1]) : Infinity;
const token = argv.includes("--token") ? argv[argv.indexOf("--token") + 1] : "";   // (the coordinator's --name-check)
const pos = argv.filter((a, i) => !a.startsWith("--") && argv[i - 1] !== "--jobs" && argv[i - 1] !== "--token");
const [root, name, trainer] = pos;
const work = path.resolve(pos[3] || fs.mkdtempSync(path.join(require("os").tmpdir(), "crowd-llm-")));
if (!root || !name || !trainer) {
  console.error("usage: node crowd/llm_node_worker.js URL NAME TRAINER.js [WORKDIR] [--jobs N] [--token T]");
  process.exit(2);
}
let done = 0;
const io = {
  // (what the coordinator's status shows: the WebAssembly trainer under Node, or a native one and its TERN_DEVICE)
  device: {device: trainer.endsWith(".js") ? "node-wasm" : `native-${process.env.TERN_DEVICE || "cpu"}`, adapter: ""},
  writeFile: async (p, b) => fs.promises.writeFile(p, b),
  readFile: async p => new Uint8Array(await fs.promises.readFile(p)),
  listDir: async p => (await fs.promises.readdir(p, {withFileTypes: true})).filter(e => e.isFile()).map(e => e.name),
  mkdir: async p => fs.promises.mkdir(p, {recursive: true}),
  rmrf: async p => fs.promises.rm(p, {recursive: true, force: true}),
  train: args => new Promise(resolve => {
    const lines = [];
    // (a .js trainer runs under this Node; anything else is a native trainer: tests of this worker's protocol)
    const [cmd, pre] = trainer.endsWith(".js") ? [process.execPath, [path.resolve(trainer)]] : [path.resolve(trainer), []];
    // (the CPU: the trainer's default device is "auto", and its gpu kernels have no WebGPU device under Node)
    const env = {...process.env, TERN_DEVICE: process.env.TERN_DEVICE || "cpu"};
    const t = spawn(cmd, [...pre, ...args], {cwd: work, env, stdio: ["ignore", "pipe", "pipe"]});
    let buf = "";
    const take = d => {
      buf += d;
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const l = buf.slice(0, i);
        buf = buf.slice(i + 1);
        lines.push(l);
        if (/^(step|val) /.test(l)) console.log(`${name}: ${l}`);
      }
    };
    t.stdout.on("data", take);
    t.stderr.on("data", take);
    t.on("close", code => { if (buf) lines.push(buf); resolve({code, lines}); });
  }),
  say: (type, extra) => {
    if (type === "result") {
      done++;
      console.log(`${name}: job ${extra.id} (round ${extra.round}) ${extra.ms} ms, upload ${extra.upload} bytes: ${extra.reply}`);
    } else if (extra.text) {
      console.log(`${name}: ${extra.text}`);
    }
  },
};
const dirs = {base: `${work}/base`, state: `${work}/state`, data: `${work}/data`, run: `${work}/run`};
core.run(root.replace(/\/$/, ""), name, io, dirs, {
  stopped: () => done >= maxJobs, token, optedIn, requireProtectedAgent: optedIn})
  .then(n => { console.log(`${name}: ${n} jobs`); process.exit(0); })
  .catch(e => { console.error(`${name}: ${e && e.stack || e}`); process.exit(1); });
