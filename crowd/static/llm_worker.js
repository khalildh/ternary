// The browser's LLM crowd worker (docs/crowd_training.md "Training the LLM"): a Web Worker that runs the coordinator's
// jobs with crowd/static/llm_core.js's loop (the same as the Node worker's), holding the round's state in memory across
// rounds (a new round downloads and applies only the delta). Each job runs in a fresh trainer instance,
// crowd/static/llm_trainer.js (the trainer's web build, /web/hybrid_int_train.{js,wasm}), which gets the job's files
// transferred in (no copy) and gives them back with the result.
//
// On WebGPU when the browser has a suitable GPU (32-lane subgroups: Apple, NVIDIA, Intel Xe, AMD in wave32): the
// trainer's GPU path, its device copies kept across the step's batches (TERN_DEVICE=gpu, TERN_GPU_RESIDENT=1), with
// the native integers, so the coordinator's native replay checks it unchanged (docs/wasm.md "Training on WebGPU").
// Else the CPU (WebAssembly threads), which runs LoRA jobs; a full-weight job doesn't fit it, and the coordinator
// gives such a worker no full-weight jobs.
//
// Messages to the page: {type: "status" | "device" | "job" | "result" | "progress" | "gpu" | "error" | "done", ...}.
importScripts("/static/llm_core.js");    // CrowdLLM

let stopped = false, wasmModule = null, wgsl = "", env = null, device = null;
let storageMode = false, running = false;
let reportTarget = null, report = {}, reportBusy = false;
const say = (type, extra) => {
  postMessage({type, ...extra});
  if (['status','phase','progress','step-progress'].includes(type)) {
    if (typeof extra.text === 'string') report.text = extra.text.slice(0,240);
    if (Number.isInteger(extra.step)) report.step = extra.step;
    if (Number.isFinite(extra.loss)) report.loss = extra.loss;
  }
};
setInterval(async()=>{
  if (!reportTarget || reportBusy) return;
  reportBusy = true;
  try {await fetch(reportTarget,{method:'POST',body:JSON.stringify(report),signal:AbortSignal.timeout(3000)})}
  catch (_) { /* Telemetry cannot block or authorize training. */ }
  finally {reportBusy = false}
},2000);

// a WebGPU adapter the trainer's kernels can use: subgroups of exactly 32 lanes (the kernels' simdgroups)
async function probeAdapter() {
  if (!self.navigator || !navigator.gpu) return {ok: false, reason: "no WebGPU in this browser"};
  const ad = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
  if (!ad) return {ok: false, reason: "no WebGPU adapter"};
  const info = ad.info || {};
  const name = `${info.vendor || ""} ${info.architecture || ""} ${info.description || ""}`.trim();
  if (!ad.features.has("subgroups")) return {ok: false, reason: `${name}: no subgroups`};
  if (info.subgroupMinSize !== 32 || info.subgroupMaxSize !== 32)
    return {ok: false, reason: `${name}: subgroups of ${info.subgroupMinSize}..${info.subgroupMaxSize} lanes, not 32`};
  return {ok: true, adapter: name};
}

// one run of the trainer in a fresh instance: {code, lines, files (back, transferred), gpu, stats, ms}
function runTrainer(msg, transfer) {
  return new Promise(resolve => {
    const w = new Worker("/static/llm_trainer.js");
    const lines = [];
    const track = pagedStepProgress(msg.storage && !msg.probe ? msg.job?.steps : 0);
    w.onmessage = e => {
      const m = e.data;
      if (m.type === "line") { lines.push(m.text); track(m.text); progress(m.text); return; }
      if (m.type === "memory") { say("memory", m); return; }
      w.terminate();          // (its heap and its GPU device go at once)
      resolve(m);
    };
    w.onerror = e => {
      w.terminate();
      resolve({code: 1, lines: lines.concat(`the trainer's worker failed: ${e.message || e}`), files: []});
    };
    w.postMessage(msg, transfer);
  });
}

// Paged batch=1 jobs log every layer/update, but loss only every ten steps.
// The next forward pass proves the preceding update cycle has finished.
// Never count a matrix's start as a completed update, or validation as a step.
function pagedStepProgress(total) {
  let completed = 0, updating = false, firstCompletedAt = null;
  return text => {
    if (!Number.isSafeInteger(total) || total <= 0) return;
    const report = /^(step) (\d+) \| train /.exec(text);
    let next = completed;
    if (report) {next = Number(report[2]); updating = false}
    else if (/^paged update matrix /.test(text)) {updating = true; return}
    else if (/^paged forward layer 1\//.test(text)) {
      if (updating) {next++; updating = false}
      say('training-active', {step:Math.min(total, next + 1), validating:next >= total});
    } else return;
    if (next <= completed || next > total) return;
    const now = Date.now();
    // Only use a consecutive sample beginning at step 1. Older/nonpaged logs
    // that jump straight to step 10 must not imply nine observed intervals.
    if (next === 1) firstCompletedAt = now;
    const remainingMs = next === total ? 0 : firstCompletedAt !== null && next > 1 ?
      (now - firstCompletedAt) / (next - 1) * (total - next) : null;
    completed = next;
    say('step-progress', {step:completed, total, remainingMs});
  };
}

async function setup(threads, want, profile = null) {
  if (env) return;
  say("status", {text: "loading the trainer (WebAssembly)"});
  if (!storageMode) wasmModule = await WebAssembly.compileStreaming(fetch("/web/hybrid_int_train.wasm"));
  try {     // (the coordinator's kernels' WGSL, when it serves one: else the build's own)
    const r = await fetch("/web/kernels.wgsl");
    if (r.ok) wgsl = await r.text();
  } catch (e) { /* the build's */ }
  if (storageMode) {
    if (want === 'cpu') throw Error('The paged donor requires WebGPU.');
    const genv = {TERN_DEVICE:'cpu', TERN_THREADS:'1', TERN_WEBGPU_SUBGROUPS:'0', TERN_WEBGPU_MAX_BUFFER_MB:'1024',
      TERN_H2_LOW_MEMORY:'1', TERN_TENSOR_STREAM_LOAD:'1', TERN_H2_COMPACT_GRAD:'1', TERN_H2_STREAM_E:'1',
      TERN_H2_PAGED:'1', TERN_GC_MAX_MB:'128', TERN_GC_GROWTH:'2', TERN_GPU_RESIDENT:'0'};
    const r = await runTrainer({env:genv,wgsl,args:[],probe:true,storage:true},[]);
    if (r.code || !r.gpu) throw Error(r.lines.slice(-1)[0] || 'Portable WebGPU initialization failed');
    env=genv; device={device:'webgpu',adapter:r.gpu.adapter};
    say('device',{...device,environment:genv,text:'WebGPU with paged browser storage: '+device.adapter});
    return;
  }
  let p = want === "cpu" ? {ok: false, reason: "the CPU was chosen"} : await probeAdapter();
  if (p.ok) {
    const bounded = profile && profile.format === "tern-agent-session2-package-v1";
    // Full M5c shares unified RAM with the browser and the Mac coordinator.
    // Release GPU copies between train/eval batches and collect temporaries
    // sooner. Arithmetic and the donor's signed optimizer arguments are unchanged.
    const genv = {TERN_DEVICE: "gpu", TERN_GPU_RESIDENT: bounded ? "0" : "1", TERN_THREADS: String(threads)};
    if (bounded) Object.assign(genv, {TERN_GC_MAX_MB:"256", TERN_GC_GROWTH:"2",
      TERN_GPU_BATCH_MB:"1024", TERN_GPU_POOL_MB:"128"});
    const r = await runTrainer({module: wasmModule, env: genv, wgsl, files: [], args: [], probe: true}, []);
    if (r.code === 0 && r.gpu) {
      env = genv;
      device = {device: "webgpu", adapter: r.gpu.adapter || p.adapter};
      say("device", {...device, environment:genv, text: `WebGPU: ${device.adapter} (subgroups ${r.gpu.subgroups})`});
      return;
    }
    p = {ok: false, reason: r.lines.slice(-1)[0] || "the GPU didn't start"};
  }
  env = {TERN_DEVICE: "cpu", TERN_THREADS: String(threads)};
  device = {device: "wasm-cpu", adapter: p.reason || ""};
  say("device", {...device, text: `CPU, ${threads} threads (${p.reason})`});
}

function progress(t) {
  const m = /^(step|val) (\d+) \| (?:train |tokens \d+ \| )?([\d.]+)/.exec(t);
  if (m) say("progress", {kind: m[1], step: Number(m[2]), loss: Number(m[3]), text: t});
  const layer = /^paged (forward|backward) layer (\d+)\/(\d+)$/.exec(t);
  if (layer) say('phase', {text:`${layer[1] === 'forward' ? 'Forward pass' : 'Backward pass'} — layer ${layer[2]} of ${layer[3]}`});
  const update = /^paged update matrix (.+)$/.exec(t);
  if (update) say('phase', {text:`Applying weight updates — ${update[1]}`});
  const loading = /^loading parameters (.+)$/.exec(t);
  if (loading) say('phase', {text:`Loading model parameters — ${loading[1]}`});
  if (/^allocating (training context|backward buffers)$/.test(t)) say('phase', {text:t});
}

// the job's files in memory: path -> bytes (llm_core.js's io over it)
const files = new Map();
const under = (p, d) => p === d || p.startsWith(d + "/");

async function start(name, threads, want, token, optedIn, expectedPackageId, requireProtectedAgent, requireWebGPU) {
  if (!self.crossOriginIsolated) throw new Error("this page is not cross-origin isolated: WebAssembly threads need it");
  if (requireProtectedAgent && !optedIn) throw new Error("protected jobs require explicit compute donation consent");
  if (storageMode && (!requireProtectedAgent || !requireWebGPU)) throw Error('Paged storage requires a protected WebGPU campaign');
  if (optedIn && !self.AgentPackage) importScripts("/static/agent_package.js");
  // Probe before claiming the campaign's single job, so unsupported visitors
  // cannot reserve its lease while falling back to CPU.
  if (requireProtectedAgent && requireWebGPU) {
    await setup(threads, want, {format:"tern-agent-session2-package-v1"});
    if (device.device !== "webgpu")
      throw new Error("This M5c campaign requires supported WebGPU hardware. Return to the campaign page on a compatible device.");
  }
  if (!requireProtectedAgent) await setup(threads, want);
  const deviceClaim = device || {device:"unknown", adapter:""};
  const io = {
    setJob: ({id,ticket,progressUrl}) => {
      report = {};
      reportTarget = progressUrl === '/api/llm/agent/progress' ?
        `${progressUrl}?worker=${encodeURIComponent(name)}&job=${encodeURIComponent(id)}&ticket=${encodeURIComponent(ticket)}` : null;
    },
    device: deviceClaim,
    prepare: requireProtectedAgent ? async profile => {
      await setup(threads, want, profile);
      if (requireWebGPU && device.device !== "webgpu")
        throw new Error("This M5c campaign requires supported WebGPU hardware. Return to the campaign page on a compatible device.");
      Object.assign(deviceClaim, device);
    } : undefined,
    writeFile: async (p, b) => { files.set(p, b); },
    readFile: async p => { const b = files.get(p); if (!b) throw new Error(`no file ${p}`); return b; },
    listDir: async d => [...files.keys()].filter(p => under(p, d) && !p.slice(d.length + 1).includes("/"))
      .map(p => p.slice(d.length + 1)),
    mkdir: async () => {},
    rmrf: async d => { for (const p of [...files.keys()]) if (under(p, d)) files.delete(p); },
    train: async (args, job = {}) => {
      const give = [...files].filter(([p]) => !under(p, "/run"));
      const seen = new Set(), transfer = [];
      for (const [, b] of give) if (!seen.has(b.buffer)) { seen.add(b.buffer); transfer.push(b.buffer); }
      for (const [p] of give) files.delete(p);
      const r = await runTrainer({module: wasmModule, env, wgsl, files: give, args, probe: false, job}, transfer);
      for (const [p, b] of r.files || []) files.set(p, b);
      if (r.stats) say("gpu", r.stats);
      return {code: r.code, lines: r.lines};
    },
    say,
  };
  let store;
  if (storageMode) {
    say('status', {text:'GPU ready. Checking browser storage from previous runs…'});
    importScripts('/static/byte_sources.js','/static/opfs_store.js','/static/storage_fs.js');
    store=await AgentOPFS.create();
    Object.assign(io,store);
    io.train=async(args,job)=>{
      const r=await runTrainer({env,wgsl,fileRefs:store.references(),args,job,
        probe:false,storage:true,directoryName:store.directoryName},[]);
      if (r.code === 0 && r.backing) {
        say('status', {text:'Saving the trained checkpoint to browser storage…'});
        await TernFinishCheckpoint(store.directory,r);
        await store.adopt(r.backing,r.records);
      }
      if (r.stats) say('gpu',r.stats);
      return {code:r.code,lines:r.lines};
    };
  }
  const dirs = {base: "/base", state: "/state", data: "/data", run: "/run"};
  try {await CrowdLLM.run("", name, io, dirs, {
    stopped: () => stopped, token, optedIn, expectedPackageId, requireProtectedAgent});}
  finally {await store?.close()}
}

onmessage = e => {
  if (e.data.type === "stop") { stopped = true; return; }
  if (e.data.type === "start") {
    if (running) {say('error',{text:'A training session is already running.'}); return}
    running=true;
    storageMode=e.data.storage === true;
    stopped = false;
    const threads = Math.max(1, Math.min(8, Number(e.data.threads) || 2));
    start(e.data.name, threads, e.data.device || "auto", e.data.token || "", e.data.optedIn === true,
      e.data.expectedPackageId || "", e.data.requireProtectedAgent === true, e.data.requireWebGPU === true)
      .catch(err => say("error", {text: String(err && err.message || err)}))
      .finally(()=>{running=false;wasmModule=null;env=null;device=null;reportTarget=null;say('idle',{});});
  }
};
