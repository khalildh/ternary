// One job of the browser's LLM crowd worker (crowd/static/llm_worker.js starts this Web Worker for each job and ends
// it after): an instance of the trainer's web build (examples/hybrid_int_train.tern, /web/hybrid_int_train.{js,wasm})
// that gets the job's files (transferred: the round's state, the job's data), runs `hybrid_int_train ARGS` once on
// WebGPU or the CPU, and sends back the files it was given and the files it wrote under /run (transferred).
//
// A fresh instance per job, because a full-weight job of next6-l8 needs most of the 12 GB WebAssembly heap: in one
// instance that runs main again, the last job's tensors that held device copies, and the heap's fragments, are still
// there when the next job loads E (out of memory on the third job, measured). Ending the worker frees its heap and its
// GPU device at once. What it costs per job: instantiating the compiled module and a GPU self-test.
//
// Message in: {module (a compiled WebAssembly.Module), env (tern_env), wgsl (or ""), files [[path, u8]], args,
// probe (only start the GPU and report)}. Messages out: {type: "line", text} per line the trainer prints, then
// {type: "done", code, lines, files, gpu, stats}.
importScripts("/web/hybrid_int_train.js");      // TernProgram (Emscripten MODULARIZE)

function mkdirs(FS, p) {
  let cur = "";
  for (const part of p.split("/").filter(Boolean)) {
    cur += "/" + part;
    try { FS.mkdir(cur); } catch (e) { /* exists */ }
  }
}

// a file's bytes in the in-memory file system, without a copy (MEMFS keeps them in one typed array)
function view(FS, p) {
  const node = FS.lookupPath(p).node;
  if (node.contents && node.contents.subarray && typeof node.usedBytes === "number")
    return node.contents.subarray(0, node.usedBytes);
  return FS.readFile(p);
}

function walk(FS, d, out) {
  let names;
  try { names = FS.readdir(d); } catch (e) { return out; }
  for (const n of names) {
    if (n === "." || n === "..") continue;
    const p = `${d}/${n}`;
    if (FS.isDir(FS.stat(p).mode)) walk(FS, p, out); else out.push(p);
  }
  return out;
}

onmessage = async e => {
  const {module, env, wgsl, files, args, probe, job = {}} = e.data;
  const lines = [], out = {type: "done", code: 1, lines, files: [], gpu: null, stats: null};
  const say = t => { lines.push(t); postMessage({type: "line", text: t}); };
  let mod = null, written = false;
  try {
    mod = await TernProgram({
      noInitialRun: true, mainScriptUrlOrBlob: "/web/hybrid_int_train.js", locateFile: f => "/web/" + f,
      instantiateWasm: (imports, done) => {
        WebAssembly.instantiate(module, imports).then(inst => done(inst, module));
        return {};
      },
      tern_env: env, print: say, printErr: say,
    });
    if (env.TERN_DEVICE === "gpu") {
      if (wgsl) mod.ternWGSL = wgsl;
      if (!(await mod.ternGPU.init())) throw new Error("WebGPU: " + mod.ternGPU.reason);
      out.gpu = {adapter: mod.ternGPU.adapterInfo, subgroups: mod.ternGPU.subgroupSizes};
    }
    if (probe) {
      out.code = 0;
    } else {
      for (const [p, b] of files) {
        mkdirs(mod.FS, p.slice(0, p.lastIndexOf("/")));
        mod.FS.writeFile(p, b, {canOwn: true});      // (no copy: the file system keeps b)
        written = true;
      }
      const t0 = performance.now();
      // Snapshot after device initialization/self-tests, immediately before the
      // actual job. Adapter availability and startup dispatches are not learning.
      const beforeGPU = mod.ternGPU.device ? {...mod.ternGPU.stats} : null;
      const memoryTimer = setInterval(() => postMessage({type:"memory",
        launches:mod.ternGPU.stats.launches,
        memory_flushes:mod.ternGPU.stats.memoryFlushes || 0,
        device_working_peak_bytes:mod.ternGPU.stats.deviceWorkingPeakBytes || 0}), 2000);
      try { out.code = (await mod.callMain(args)) || 0; }   // (JSPI: a promise)
      finally { clearInterval(memoryTimer); }
      out.ms = performance.now() - t0;
      if (mod.ternGPU.device) {
        const s = mod.ternGPU.stats;
        out.stats = {launches: s.launches - beforeGPU.launches, up: s.up - beforeGPU.up, down: s.down - beforeGPU.down,
          readback_peak_bytes: s.readbackPeakBytes || 0, readback_waves: (s.readbackWaves || 0) - (beforeGPU.readbackWaves || 0),
          memory_flushes: (s.memoryFlushes || 0) - (beforeGPU.memoryFlushes || 0), device_working_peak_bytes: s.deviceWorkingPeakBytes || 0,
          phase: "training", job_sha256: job.job_sha256, package_id: job.package_id};
      }
    }
  } catch (err) {
    say(String(err && err.message || err));
    out.code = out.code || 1;
  }
  // back: the files we were given (their bytes, as the file system holds them) and what the job wrote under /run
  const seen = new Set(), transfer = [];
  const give = (p, b) => {
    try {
      if (written) { try { b = view(mod.FS, p); } catch (err) { /* (not written: b itself) */ } }
      if (!b || (b.buffer.detached)) return;     // (lost: the caller downloads it again)
      out.files.push([p, b]);
      if (!seen.has(b.buffer)) { seen.add(b.buffer); transfer.push(b.buffer); }
    } catch (err) { /* (lost: the caller downloads it again) */ }
  };
  for (const [p, b] of files || []) give(p, b);
  if (written) for (const p of walk(mod.FS, "/run", [])) give(p);
  postMessage(out, transfer);
};
