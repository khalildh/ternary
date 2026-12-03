// WebGPU for tern programs on WebAssembly (docs/wasm.md "WebGPU"), linked before every program's JavaScript
// (tern/wasm.py). The runtime's integer matmuls (int8, trits, int64) run here when a page turned the GPU on:
//
//     const mod = await TernProgram({...});
//     await mod.ternGPU.init();          // true when a WebGPU device passed the self-test
//
// The products are exact. The operands come as int8 limb planes (a 1-byte operand's raw values, or an int64's balanced
// base-128 digits, tern/rt_wasm.c rt_wasm_mm_gpu); each limb pair's dot product is summed in i32 (|sum| <= 2^14 K <
// 2^31: the runtime keeps K < 2^17) and added, shifted, into a 64-bit sum held in two u32 words, wrapping modulo 2^64
// as int64 does. So a GPU's result is the CPU's, bit for bit, and a coordinator can still verify it by native replay. The runtime waits for the GPU through JSPI
// (EM_ASYNC_JS suspends WebAssembly until the promise settles).
Module["ternGPU"] = (function () {
  const WGSL = `
struct P { M: u32, N: u32, K4: u32, batches: u32, la: u32, lb: u32, pa: u32, pb: u32 }
@group(0) @binding(0) var<storage, read> A: array<u32>;
@group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> C: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

// the dot product of 4 int8 lanes packed in each u32, exactly (no packed_4x8_integer_dot_product needed)
fn dot4(a: u32, b: u32) -> i32 {
  var s = 0;
  for (var i = 0u; i < 4u; i++) {
    let x = i32(a << (24u - 8u * i)) >> 24u;
    let y = i32(b << (24u - 8u * i)) >> 24u;
    s += x * y;
  }
  return s;
}

// acc + (v sign-extended to 64 bits) << sh, modulo 2^64: (lo, hi) words
fn add64(acc: vec2<u32>, v: i32, sh: u32) -> vec2<u32> {
  var lo = bitcast<u32>(v);
  var hi = select(0u, 0xffffffffu, v < 0);
  if (sh >= 32u) {
    hi = lo << (sh - 32u);
    lo = 0u;
  } else if (sh > 0u) {
    hi = (hi << sh) | (lo >> (32u - sh));
    lo = lo << sh;
  }
  let nlo = acc.x + lo;
  return vec2<u32>(nlo, acc.y + hi + select(0u, 1u, nlo < acc.x));
}

// C[t, m, n] = sum_k A[t, m, k] B[t, n, k] (B transposed: both read along k), the operands as limb planes: A's plane i
// weighs 128^i, B's plane j 128^j (a single raw int8 plane is plane 0). Each limb pair's dot is exact in i32.
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = g.x;
  let m = g.y;
  let t = g.z;
  if (n >= p.N || m >= p.M) { return; }
  let ao = (t * p.M + m) * p.K4;
  let bo = (t * p.N + n) * p.K4;
  var acc = vec2<u32>(0u, 0u);
  for (var i = 0u; i < p.la; i++) {
    for (var j = 0u; j < p.lb; j++) {
      let sh = 7u * (i + j);
      if (sh >= 64u) { continue; }  // (a multiple of 2^64: nothing modulo 2^64)
      var s = 0;
      for (var k = 0u; k < p.K4; k++) { s += dot4(A[i * p.pa + ao + k], B[j * p.pb + bo + k]); }
      acc = add64(acc, s, sh);
    }
  }
  let o = 2u * ((t * p.M + m) * p.N + n);
  C[o] = acc.x;
  C[o + 1u] = acc.y;
}`;

  const gpu = {device: null, pipeline: null, reason: "not initialized", calls: 0};

  // writeBuffer snapshots its input synchronously. Unthreaded WASM can upload
  // a view directly; shared memory retains the compatible copied-input path.
  const bytes = (ptr, n) => {
    const view = new Uint8Array(wasmMemory.buffer, Number(ptr), Number(n));
    return typeof SharedArrayBuffer !== "undefined" && view.buffer instanceof SharedArrayBuffer ? view.slice() : view;
  };

  // a, bt: Uint8Array of la (lb) planes; returns Uint32Array of (lo, hi) words, (batches, M, N)
  async function run(a, bt, batches, M, N, K4, la, lb, destination = null) {
    const d = gpu.device;
    const mk = (size, usage) => d.createBuffer({size: Math.max(16, Math.ceil(size / 16) * 16), usage});
    const S = GPUBufferUsage;
    const bufA = mk(a.byteLength, S.STORAGE | S.COPY_DST), bufB = mk(bt.byteLength, S.STORAGE | S.COPY_DST);
    const outBytes = batches * M * N * 8;
    const bufC = mk(outBytes, S.STORAGE | S.COPY_SRC), bufR = mk(outBytes, S.MAP_READ | S.COPY_DST);
    const bufP = mk(32, S.UNIFORM | S.COPY_DST);
    gpu.matmulDevicePeakBytes = Math.max(gpu.matmulDevicePeakBytes || 0,
      bufA.size + bufB.size + bufC.size + bufR.size + bufP.size);
    try {
      d.queue.writeBuffer(bufA, 0, a);
      d.queue.writeBuffer(bufB, 0, bt);
      d.queue.writeBuffer(bufP, 0, new Uint32Array([M, N, K4, batches, la, lb, batches * M * K4, batches * N * K4]));
      const bind = d.createBindGroup({layout: gpu.pipeline.getBindGroupLayout(0), entries: [
        {binding: 0, resource: {buffer: bufA}}, {binding: 1, resource: {buffer: bufB}},
        {binding: 2, resource: {buffer: bufC}}, {binding: 3, resource: {buffer: bufP}}]});
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(gpu.pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(Math.ceil(N / 8), Math.ceil(M / 8), batches);
      pass.end();
      enc.copyBufferToBuffer(bufC, 0, bufR, 0, Math.ceil(outBytes / 16) * 16);
      d.queue.submit([enc.finish()]);
      await bufR.mapAsync(GPUMapMode.READ);
      try {
        const out = new Uint32Array(bufR.getMappedRange(), 0, outBytes / 4);
        if (destination === null) return out.slice(); // self-test keeps its result
        // Resolve memory after the await: a growth may have replaced its buffer.
        new Uint32Array(wasmMemory.buffer, Number(destination), out.length).set(out);
      } finally { bufR.unmap(); }
    } finally {
      for (const b of [bufA, bufB, bufC, bufR, bufP]) b.destroy();
    }
  }

  // the same product on the CPU, in JavaScript with BigInt (the self-test's reference): (lo, hi) words
  function reference(a, bt, batches, M, N, K4, la, lb) {
    const A = new Int8Array(a.buffer), B = new Int8Array(bt.buffer), C = new Uint32Array(batches * M * N * 2);
    const pa = batches * M * K4 * 4, pb = batches * N * K4 * 4;
    for (let t = 0; t < batches; t++)
      for (let m = 0; m < M; m++)
        for (let n = 0; n < N; n++) {
          let s = 0n;
          for (let i = 0; i < la; i++)
            for (let j = 0; j < lb; j++) {
              let dot = 0;
              const ao = i * pa + (t * M + m) * K4 * 4, bo = j * pb + (t * N + n) * K4 * 4;
              for (let k = 0; k < K4 * 4; k++) dot += A[ao + k] * B[bo + k];
              s += BigInt(dot) << BigInt(7 * (i + j));
            }
          s = BigInt.asUintN(64, s);
          const o = 2 * ((t * M + m) * N + n);
          C[o] = Number(s & 0xffffffffn);
          C[o + 1] = Number(s >> 32n);
        }
    return C;
  }

  gpu.init = async function () {
    try {
      if (typeof navigator === "undefined" || !navigator.gpu) return (gpu.reason = "no WebGPU in this browser"), false;
      const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
      if (!adapter) return (gpu.reason = "no WebGPU adapter"), false;
      const L = adapter.limits, want = {};
      for (const k of ["maxStorageBufferBindingSize", "maxBufferSize", "maxStorageBuffersPerShaderStage",
                       "maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupSizeX", "maxComputeWorkgroupSizeY",
                       "maxComputeWorkgroupSizeZ", "maxComputeWorkgroupStorageSize", "maxBindingsPerBindGroup"])
        if (L[k] !== undefined) want[k] = L[k];
      // Capability-restricted qualification also runs on desktop hardware: do
      // not request the feature at all, rather than merely hiding its result.
      const env = Module["tern_env"] || {};
      const capMB = Number(env["TERN_WEBGPU_MAX_BUFFER_MB"] || 0);
      if (Number.isFinite(capMB) && capMB > 0) {
        const cap = Math.floor(capMB * 1048576);
        for (const key of ["maxBufferSize", "maxStorageBufferBindingSize"])
          want[key] = Math.min(want[key], cap);
      }
      const sg = adapter.features.has("subgroups") && env["TERN_WEBGPU_SUBGROUPS"] !== "0";
      // (timestamp-query: gpu.prof, the per-kernel GPU times of a profiling run)
      const features = [...(sg ? ["subgroups"] : []), ...(adapter.features.has("timestamp-query") ? ["timestamp-query"] : [])];
      gpu.device = await adapter.requestDevice({requiredLimits: want, requiredFeatures: features});
      gpu.timestamps = gpu.device.features.has("timestamp-query");
      // (tests: TERN_WEBGPU_PACK=1 runs every kernel that has a packed module on it)
      gpu.forcePack = !!(Module["tern_env"] && Module["tern_env"]["TERN_WEBGPU_PACK"] === "1");
      const batchMB = Number(Module["tern_env"]?.["TERN_GPU_BATCH_MB"] || 0);
      if (Number.isFinite(batchMB) && batchMB > 0) gpu.batchBytes = batchMB * 1048576;
      const poolMB = Number(Module["tern_env"]?.["TERN_GPU_POOL_MB"] || 0);
      if (Number.isFinite(poolMB) && poolMB > 0) gpu.poolMB = poolMB;
      // tern's simdgroups have 32 lanes: kernels using subgroup operations run where subgroups have exactly 32
      const info = adapter.info || {};
      gpu.subgroups32 = sg && info.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
      gpu.subgroupSizes = sg ? `${info.subgroupMinSize}..${info.subgroupMaxSize}` : "none";
      gpu.maxBinding = gpu.device.limits.maxStorageBufferBindingSize;
      gpu.maxStorage = gpu.device.limits.maxStorageBuffersPerShaderStage;
      // the merge of a secondary binding's changed words (gpu.queue): E[eo + i] = S[i] where S[i] != O[i]
      gpu.merge = gpu.device.createComputePipeline({layout: "auto", compute: {entryPoint: "main", module:
        gpu.device.createShaderModule({code: `
@group(0) @binding(0) var<storage, read_write> E: array<u32>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> O: array<u32>;
@group(0) @binding(3) var<uniform> p: vec4<u32>;  // word offset in E, words, words per grid row
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.y * p.z + g.x;
  if (i < p.y && S[i] != O[i]) { E[p.x + i] = S[i]; }
}`})}});
      gpu.pipeline = gpu.device.createComputePipeline({layout: "auto",
        compute: {module: gpu.device.createShaderModule({code: WGSL}), entryPoint: "main"}});
      // self-test: a GPU (or driver) that gets an integer product wrong must not train (its results would be
      // rejected by the coordinator's replay and the volunteer banned): raw int8 planes, and int64 limb planes
      let x = 12345;
      const rnd = () => (x = (x * 1103515245 + 12345) >>> 0, (x >>> 16) & 255);
      for (const [M, N, K4, batches, la, lb] of [[13, 9, 37, 2, 1, 1], [7, 11, 20, 1, 4, 3], [5, 6, 9, 3, 10, 10]]) {
        const a = new Uint8Array(la * batches * M * K4 * 4), bt = new Uint8Array(lb * batches * N * K4 * 4);
        a.forEach((_, i) => a[i] = rnd());
        bt.forEach((_, i) => bt[i] = rnd());
        const got = await run(a, bt, batches, M, N, K4, la, lb), want = reference(a, bt, batches, M, N, K4, la, lb);
        if (got.length !== want.length || got.some((v, i) => v !== want[i])) {
          gpu.device.destroy();
          gpu.device = null;
          return (gpu.reason = "the GPU failed the integer self-test"), false;
        }
      }
      gpu.adapterInfo = adapter.info ? `${adapter.info.vendor} ${adapter.info.architecture} ${adapter.info.description}`.trim() : "";
      gpu.reason = "";
      return true;
    } catch (e) {
      gpu.device = null;
      gpu.reason = "WebGPU: " + (e && e.message || e);
      return false;
    }
  };

  // Called by the runtime (tern/rt_wasm.c, through JSPI): the packed operands in WebAssembly memory, the int32 result
  // written to C. 1 when done, 0 when the CPU should compute it (no device, or too big for one binding).
  gpu.mm = async function (A, Bt, batches, M, N, K4, la, lb, C) {
    [batches, M, N, K4, la, lb] = [batches, M, N, K4, la, lb].map(Number);
    if (!gpu.device) return 0;
    const na = la * batches * M * K4 * 4, nb = lb * batches * N * K4 * 4, nc = batches * M * N * 8;
    if (Math.max(na, nb, nc) > gpu.maxBinding || batches > 65535 || Math.ceil(M / 8) > 65535 || Math.ceil(N / 8) > 65535)
      return 0;
    await run(bytes(A, na), bytes(Bt, nb), batches, M, N, K4, la, lb, C);
    gpu.calls++;
    return 1;
  };

  // ---- `gpu kernel`s (tern/gpuk_wgsl.py's WGSL, one module per kernel; tern/rt_wasm.c rt_gpuk_launch)
  //
  // Every launch is queued into the open batch (a launch outside a batch is a batch of one, synced at once): the
  // tensors' device copies stay in GPU buffers between launches, keyed by their host bytes [lo, hi) ("res" below,
  // as tern/rt_cuda.c's), so a step's ~1000 launches upload each tensor once, encode their dispatches into a few
  // command buffers without waiting, and the host waits once, at the batch's end (docs/wasm.md "Training on
  // WebGPU"). The end downloads what the kernels wrote; with TERN_GPU_RESIDENT=1 the copies stay on the GPU for the
  // next batch too, and a host read or write of their bytes goes through the read / write barrier (gpu.dirty,
  // gpu.sync, gpu.invalidate: tern/rt_tensor.c's ready / ready_w).
  const sources = new Map();   // the source string's address -> {module name -> {code, buffers, scalars, simd, ...}}
  const pipelines = new Map();  // address + module name -> GPUComputePipeline (or an error message)

  // the program's WGSL, or Module.ternWGSL when a page gives one (development: tern/gpuk_wgsl.py's output for the same
  // program, without rebuilding it; the kernels' parameters must be the program's)
  function kernels(srcPtr) {
    const key = Number(srcPtr);
    if (sources.has(key)) return sources.get(key);
    const out = new Map();
    const text = Module["ternWGSL"] || UTF8ToString(Number(srcPtr));
    for (const part of text.split("//#tern-module ").slice(1)) {
      const name = part.slice(0, part.indexOf("\n")).trim();
      const k = {code: "// " + part, entry: name.split("#")[0], buffers: 0, scalars: 0, simd: false, fails: false,
                 pack: null, unsupported: null};
      const m = /\/\/ tern-kernel: \S+ buffers=(\d+) scalars=(\d+) simd=(\d) fails=(\d)(?: pack=([\d,]+))?/.exec(part);
      if (m) Object.assign(k, {buffers: +m[1], scalars: +m[2], simd: m[3] === "1", fails: m[4] === "1",
                               pack: m[5] ? m[5].split(",").map(Number) : null});
      const u = /\/\/ tern-unsupported: \S+: (.*)/.exec(part);
      if (u) k.unsupported = u[1];
      out.set(name, k);
    }
    sources.set(key, out);
    return out;
  }

  // the module a launch of kernel kname runs on this device: NAME, or NAME#nosg (the whole-matrix emulation of
  // simdgroup matrices) where subgroups aren't 32 lanes, then its #pk form (buffers sharing bindings) where the
  // device takes fewer storage buffers than it has
  function variant(srcPtr, kname) {
    const ks = kernels(srcPtr);
    let name = kname, k = ks.get(name);
    if (!k) return [null, null];
    if (k.simd && !gpu.subgroups32 && ks.has(name + "#nosg")) name += "#nosg", k = ks.get(name);
    const storage = k.buffers + (k.fails ? 1 : 0);
    if ((storage > gpu.maxStorage || gpu.forcePack) && ks.has(name + "#pk")) name += "#pk", k = ks.get(name);
    return [name, k];
  }

  function pipelineSync(srcPtr, name, k) {
    const key = Number(srcPtr) + ":" + name;
    return pipelines.get(key);
  }

  // compile a module (once), with the browser's messages when it rejects it
  async function pipeline(srcPtr, name, k) {
    const key = Number(srcPtr) + ":" + name;
    if (pipelines.has(key)) return pipelines.get(key);
    const d = gpu.device;
    d.pushErrorScope("validation");
    const module = d.createShaderModule({code: k.code});
    const ci = await module.getCompilationInfo();
    const errs = ci.messages.filter(m => m.type === "error");
    let p;
    if (errs.length) {
      await d.popErrorScope();
      p = "WebGPU rejects its WGSL: " + errs.map(m => `${m.lineNum}:${m.linePos}: ${m.message}`).join("; ");
    } else {
      try {
        p = await d.createComputePipelineAsync({layout: "auto", compute: {module, entryPoint: k.entry}});
      } catch (e) {
        p = "WebGPU rejects the kernel: " + (e && e.message || e);
      }
      const e = await d.popErrorScope();
      if (e && typeof p !== "string") p = "WebGPU rejects the kernel: " + e.message;
    }
    pipelines.set(key, p);
    return p;
  }

  // ---- the batch: device copies of host ranges, the open command encoder, scalars and gpu_fail slots
  const B = {
    open: 0,        // gpu_batch_begin depth (tern/rt_wasm.c)
    res: [],        // {lo, hi, buf, dirty, seq}: device copies of host bytes [lo, hi)
    seq: 0,         // the batch count (an entry a batch didn't use is evicted at its end in resident mode)
    enc: null, pass: null, inPass: 0,   // the command encoder being filled, its open compute pass
    nq: 0,          // dispatches encoded since the last submit
    uni: null, uniOff: 0, uniBufs: [],  // scalars: 256-byte slots of uniform buffers
    fail: null, failOff: 0, failBufs: [], fails: [],  // gpu_fail flags: 256-byte slots; fails: [buffer, offset, name]
    later: [],      // buffers to pool once the queued work using them is done (at the end)
    pool: new Map(),  // byte size -> free GPU buffers
    poolBytes: 0,
    errScope: false,
  };
  const SUBMIT_EVERY = 64;   // dispatches per command buffer: the GPU starts while the rest is encoded
  const ALIGN = 256;         // minStorageBufferOffsetAlignment / minUniformBufferOffsetAlignment (WebGPU's maximum)
  const S = () => GPUBufferUsage;
  const round = (n, a) => Math.ceil(n / a) * a;
  const mem = () => wasmMemory.buffer;
  const stats = {launches: 0, batches: 0, up: 0, down: 0, flushMs: 0, waitMs: 0, encodeMs: 0, packCopies: 0, evicted: 0};
  gpu.stats = stats;

  function newBuf(size, usage) {
    size = Math.max(16, round(size, 16));
    if (usage === (S().STORAGE | S().COPY_DST | S().COPY_SRC)) {
      const l = B.pool.get(size);
      if (l && l.length) { B.poolBytes -= size; return l.pop(); }
    }
    return gpu.device.createBuffer({size, usage});
  }
  function toPool(buf) {   // (a storage buffer no queued work uses any more)
    const cap = (gpu.poolMB || 1024) * 1048576;
    if (B.poolBytes + buf.size > cap) { buf.destroy(); return; }
    if (!B.pool.has(buf.size)) B.pool.set(buf.size, []);
    B.pool.get(buf.size).push(buf);
    B.poolBytes += buf.size;
  }
  function encoder() {
    if (!B.enc) B.enc = gpu.device.createCommandEncoder();
    return B.enc;
  }
  function pass() {
    if (!B.pass) B.pass = encoder().beginComputePass();
    return B.pass;
  }
  function endPass() {
    if (B.pass) { B.pass.end(); B.pass = null; }
  }
  function submit() {
    endPass();
    if (B.enc) { gpu.device.queue.submit([B.enc.finish()]); B.enc = null; }
    B.nq = 0;
  }
  // host bytes [lo, lo + n) into buf at off (a copy: WebGPU doesn't take views of shared memory)
  function upload(buf, off, lo, n) {
    if (!n) return;
    const host = new Uint8Array(round(n, 4));
    host.set(new Uint8Array(mem(), lo, n));
    gpu.device.queue.writeBuffer(buf, off, host);
    stats.up += n;
  }
  function find(lo, hi) {
    for (const e of B.res) if (e.lo <= lo && hi <= e.hi) return e;
    return null;
  }
  function overlaps(lo, hi) {
    for (const e of B.res) if (lo < e.hi && e.lo < hi) return true;
    return false;
  }
  // the device copy holding host bytes [lo, hi): found, or made (uploaded); null when it partly overlaps others (the
  // caller syncs them back and drops them first)
  function resident(lo, hi) {
    const e = find(lo, hi);
    if (e) { e.seq = B.seq; return e; }
    if (overlaps(lo, hi)) return null;
    const n = hi - lo;
    const ne = {lo, hi, buf: newBuf(n, S().STORAGE | S().COPY_DST | S().COPY_SRC), dirty: false, seq: B.seq};
    upload(ne.buf, 0, lo, n);
    if (gpu.debug) console.log("upload", lo, n, new Int8Array(mem(), lo, Math.min(n, 8)).join(","));
    B.res.push(ne);
    return ne;
  }
  function slot(kind, words) {   // a 256-byte aligned slot of `words` u32 in the scalars' (uniform) or fails' buffers
    const bytes = round(Math.max(words, 4) * 4, 16);
    const big = 65536;
    if (kind === "uni") {
      if (!B.uni || B.uniOff + bytes > big) {
        B.uni = gpu.device.createBuffer({size: big, usage: S().UNIFORM | S().COPY_DST});
        B.uniBufs.push(B.uni);
        B.uniOff = 0;
      }
      const o = B.uniOff;
      B.uniOff = round(o + bytes, ALIGN);
      return [B.uni, o, bytes];
    }
    if (!B.fail || B.failOff + bytes > big) {
      B.fail = gpu.device.createBuffer({size: big, usage: S().STORAGE | S().COPY_SRC | S().COPY_DST});
      B.failBufs.push(B.fail);
      B.failOff = 0;
    }
    const o = B.failOff;
    B.failOff = round(o + bytes, ALIGN);
    return [B.fail, o, bytes];
  }

  // Queue one launch (sync: no wait). 0: queued; 2: an error (err: the message); 3: a buffer partly overlaps device
  // copies (the caller ends the batch's copies, gpu.flushAll, and retries); 4: the kernel's module isn't compiled
  // yet (the caller awaits gpu.prepare and retries); 5: release device copies at the working-set budget.
  // bufs: per buffer parameter 4 int64s (host address, bytes, written by the kernel, element size)
  gpu.queue = function (src, mname, tname, nb, bufs, words, nwords, g, err, errlen) {
    const say = (code, msg) => (stringToUTF8(String(msg), Number(err), Number(errlen)), code);
    if (!gpu.device) return say(2, "no WebGPU device (gpu kernels need the GPU: the page calls ternGPU.init())");
    const t0 = performance.now();
    const kname = UTF8ToString(Number(mname));
    const [vname, k] = variant(src, kname);
    if (!k) return say(2, "the kernel is not in the program's WGSL");
    if (k.unsupported) return say(2, "not available on WebGPU: " + k.unsupported);
    if (k.simd && !gpu.subgroups32)
      return say(2, `its simdgroup operations need subgroups of exactly 32 lanes (this GPU's: ${gpu.subgroupSizes})`);
    const p = pipelineSync(src, vname, k);
    if (p === undefined) return 4;
    if (typeof p === "string") return say(2, p);
    nb = Number(nb), nwords = Number(nwords);
    if (nb !== k.buffers) return say(2, `the program passes ${nb} buffers, its WGSL takes ${k.buffers}`);
    const BF = new BigInt64Array(mem(), Number(bufs), 4 * nb), G = new BigInt64Array(mem(), Number(g), 3);
    const groups = [...G].map(Number), lim = gpu.device.limits.maxComputeWorkgroupsPerDimension;
    // the grid flattened (the kernel rebuilds its group ids from the extents it is given): WebGPU's at most 65535
    // groups per axis
    const total = groups[0] * groups[1] * groups[2];
    const dx = Math.min(total, lim), rest = Math.ceil(total / dx), dy = Math.min(rest, lim), dz = Math.ceil(rest / dy);
    if (dz > lim) return say(2, `${groups.join(" x ")} groups: more than WebGPU's ${lim}^3`);
    const lo = [], hi = [], wr = [], es = [];
    for (let i = 0; i < nb; i++) {
      const a = Number(BF[4 * i]);
      lo.push(a), hi.push(a + Number(BF[4 * i + 1])), wr.push(BF[4 * i + 2] !== 0n), es.push(Number(BF[4 * i + 3]));
    }
    // Native Metal already flushes bounded batches. Without this on WebGPU,
    // device copies keep otherwise-dead activations rooted for the entire step,
    // including activations intentionally discarded by layer recomputation.
    // A single dispatch may need more than the budget: never split its math.
    const liveBytes = () => B.res.reduce((n, e) => n + e.buf.size, 0) + B.later.reduce((n, b) => n + b.size, 0);
    if (gpu.batchBytes > 0 && B.res.length) {
      let additional = 0;
      for (let i = 0; i < nb; i++)
        if (hi[i] > lo[i] && !find(lo[i], hi[i])) additional += round(hi[i] - lo[i], 16);
      if (liveBytes() + additional > gpu.batchBytes) {
        stats.memoryFlushes = (stats.memoryFlushes || 0) + 1;
        return 5;
      }
    }
    // every buffer's device copy first (a partial overlap: the caller flushes and retries)
    const ents = [];
    for (let i = 0; i < nb; i++) {
      if (hi[i] === lo[i]) { ents.push(null); continue; }
      const e = resident(lo[i], hi[i]);
      // (a copy GPU commands can't address: not a multiple of 4 bytes into the copy holding it)
      if (!e || (lo[i] - e.lo) % 4) {
        if (gpu.debug) console.log("overlap", kname, lo[i], hi[i]);
        return 3;
      }
      ents.push(e);
    }
    const d = gpu.device;
    if (gpu.debug)
      for (let i = 0; i < nb; i++)
        for (let j = i + 1; j < nb; j++)
          if (ents[i] && ents[i] === ents[j] && lo[i] < hi[j] && lo[j] < hi[i] && (wr[i] || wr[j]))
            console.log("ALIASED", kname, i, j, lo[i], hi[i], lo[j], hi[j], wr[i], wr[j]);
    // a binding of buffer i: its entry at its offset, or (offset not 256-aligned) a scratch copy, copied back after
    // the dispatch when the kernel writes it
    const pre = [], post = [];   // copies before / after the dispatch: [src, srcOff, dst, dstOff, size]
    const scratch = n => { const b = newBuf(n, S().STORAGE | S().COPY_DST | S().COPY_SRC); B.later.push(b); return b; };
    // Two written bindings over the same bytes (a dummy tensor passed for several unused outputs, say): WebGPU takes
    // no overlapping writable bindings, so the later one (secondary) writes a scratch copy, and after the dispatch the
    // words it changed (against a second copy, made before) are merged back: the device copy ends as if both names
    // were the same memory, unless both wrote one word.
    const merges = [];   // [entry buffer, its byte offset, scratch, scratch offset, original, bytes]
    const secondary = i => wr[i] && ents[i] &&
      ents.some((f, k) => k < i && wr[k] && f === ents[i] && lo[k] < hi[i] && lo[i] < hi[k]);
    const binding = i => {
      if (!ents[i]) {   // an empty tensor: a small dummy buffer
        return {buffer: scratch(16), offset: 0, size: 16};
      }
      const e = ents[i], off = lo[i] - e.lo, n = round(hi[i] - lo[i], 4);
      // (WebGPU takes no buffer both read-only and writable in one dispatch: a read-only binding of a copy another
      // binding writes reads a scratch copy, made before the dispatch)
      const shared = !wr[i] && ents.some((f, j) => j !== i && f === e && wr[j]);
      const sec = secondary(i);
      if (off % ALIGN === 0 && !shared && !sec) return {buffer: e.buf, offset: off, size: Math.min(n, e.buf.size - off)};
      const b = scratch(n);
      pre.push([e.buf, off, b, 0, n]);
      if (sec) {
        const o = scratch(n);
        pre.push([e.buf, off, o, 0, n]);
        merges.push([e.buf, off, b, 0, o, n]);
      } else if (wr[i]) post.push([b, 0, e.buf, off, n]);
      return {buffer: b, offset: 0, size: n};
    };
    const entries = [];
    let offs = null;
    if (k.pack) {   // the #pk form: the buffers of one binding copied into one scratch buffer, element offsets after the scalars
      const nbind = Math.max(...k.pack) + 1;
      offs = new Uint32Array(nb);
      for (let b = 0; b < nbind; b++) {
        let size = 0;
        const members = [];
        for (let i = 0; i < nb; i++) if (k.pack[i] === b) members.push([i, size]), size += round(Math.max(hi[i] - lo[i], 4), ALIGN);
        const buf = scratch(size);
        for (const [i, at] of members) {
          if (ents[i]) {
            const e = ents[i], off = lo[i] - e.lo, n = round(hi[i] - lo[i], 4);
            pre.push([e.buf, off, buf, at, n]);
            if (secondary(i)) {
              const o = scratch(n);
              pre.push([e.buf, off, o, 0, n]);
              merges.push([e.buf, off, buf, at, o, n]);
            } else if (wr[i]) post.push([buf, at, e.buf, off, n]);
            stats.packCopies++;
          }
          offs[i] = at;   // bytes for now: divided by the element size below
        }
        entries.push({binding: b, resource: {buffer: buf, offset: 0, size}});
      }
      for (let i = 0; i < nb; i++) offs[i] = offs[i] / es[i];   // (in elements: the kernels index by element)
    } else {
      for (let i = 0; i < nb; i++) entries.push({binding: i, resource: binding(i)});
    }
    const nbind = entries.length;
    const nw = nwords + (offs ? nb : 0) + 3;
    {
      const [ub, uo, ubytes] = slot("uni", nw);
      const w = new Uint32Array(ubytes / 4);
      w.set(new Uint32Array(mem(), Number(words), nwords));
      if (offs) w.set(offs, nwords);
      w.set(groups, nw - 3);
      d.queue.writeBuffer(ub, uo, w);
      entries.push({binding: nbind, resource: {buffer: ub, offset: uo, size: round(Math.ceil(nw / 4) * 16, 16)}});
    }
    if (k.fails) {
      const [fb, fo] = slot("fail", 4);
      d.queue.writeBuffer(fb, fo, new Uint32Array(4));
      entries.push({binding: 30, resource: {buffer: fb, offset: fo, size: 16}});
      B.fails.push([fb, fo, UTF8ToString(Number(tname))]);
    }
    if (!B.errScope) { d.pushErrorScope("validation"); B.errScope = true; }
    const bind = d.createBindGroup({layout: p.getBindGroupLayout(0), entries});
    if (pre.length) {
      endPass();
      for (const c of pre) encoder().copyBufferToBuffer(...c);
    }
    let ps;
    if (gpu.prof && gpu.timestamps) {   // profiling (gpu.prof = true): each dispatch its own pass, timed
      if (!B.qs) B.qs = d.createQuerySet({type: "timestamp", count: 4096}), B.qn = 0, B.qnames = [];
      if (B.qn === 2048) submitProf();
      endPass();
      B.pass = encoder().beginComputePass({timestampWrites: {querySet: B.qs, beginningOfPassWriteIndex: 2 * B.qn,
                                                             endOfPassWriteIndex: 2 * B.qn + 1}});
      B.qnames.push(`${kname.replace(/^tk_/, "")}[${groups.join("x")}]`);
      B.qn++;
      ps = B.pass;
    } else ps = pass();
    ps.setPipeline(p);
    ps.setBindGroup(0, bind);
    ps.dispatchWorkgroups(dx, dy, dz);
    if (gpu.prof && gpu.timestamps) endPass();
    if (post.length) {
      endPass();
      for (const c of post) encoder().copyBufferToBuffer(...c);
    }
    for (const [eb, eo, sb, so, ob, n] of merges) {   // the secondaries' changed words into the device copy
      const [ub, uo] = slot("uni", 4), nw4 = n / 4;
      const gx = Math.min(65535, Math.ceil(nw4 / 64)), gy = Math.ceil(Math.ceil(nw4 / 64) / gx);
      d.queue.writeBuffer(ub, uo, new Uint32Array([eo / 4, nw4, gx * 64, 0]));
      const mb = d.createBindGroup({layout: gpu.merge.getBindGroupLayout(0), entries: [
        {binding: 0, resource: {buffer: eb}}, {binding: 1, resource: {buffer: sb, offset: so, size: n}},
        {binding: 2, resource: {buffer: ob, offset: 0, size: n}}, {binding: 3, resource: {buffer: ub, offset: uo, size: 16}}]});
      const mp = pass();
      mp.setPipeline(gpu.merge);
      mp.setBindGroup(0, mb);
      mp.dispatchWorkgroups(gx, gy);
    }
    for (let i = 0; i < nb; i++) if (wr[i] && ents[i]) ents[i].dirty = true;
    stats.launches++;
    stats.deviceWorkingPeakBytes = Math.max(stats.deviceWorkingPeakBytes || 0, liveBytes());
    gpu.launches = (gpu.launches || 0) + 1;
    if (++B.nq >= SUBMIT_EVERY) submit();
    stats.encodeMs += performance.now() - t0;
    return 0;
  };

  // the profiling run's timestamps so far: resolved, read when the GPU is done, added to gpu.profile (ns per kernel
  // and grid: {name: [ns, launches]})
  function submitProf() {
    const d = gpu.device, n = B.qn, names = B.qnames;
    endPass();
    const rb = d.createBuffer({size: 16 * n, usage: S().QUERY_RESOLVE | S().COPY_SRC});
    const st = d.createBuffer({size: 16 * n, usage: S().MAP_READ | S().COPY_DST});
    encoder().resolveQuerySet(B.qs, 0, 2 * n, rb, 0);
    encoder().copyBufferToBuffer(rb, 0, st, 0, 16 * n);
    B.qn = 0, B.qnames = [];
    submit();
    gpu.profile = gpu.profile || {};
    (B.qreads = B.qreads || []).push(st.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(st.getMappedRange());
      for (let i = 0; i < n; i++) {
        const e = gpu.profile[names[i]] || (gpu.profile[names[i]] = [0, 0]);
        e[0] += Number(t[2 * i + 1] - t[2 * i]), e[1]++;
      }
      st.destroy(), rb.destroy();
    }));
  }

  gpu.prepare = async function (src, mname, err, errlen) {
    const say = (code, msg) => (stringToUTF8(String(msg), Number(err), Number(errlen)), code);
    const [vname, k] = variant(src, UTF8ToString(Number(mname)));
    if (!k) return say(2, "the kernel is not in the program's WGSL");
    const p = await pipeline(src, vname, k);
    return typeof p === "string" ? say(2, p) : 0;
  };

  // copy entries' device bytes back into WebAssembly memory (after everything queued), then check the gpu_fail flags
  // and validation errors of the queued work. 0, or 1 (err: the first failing launch's name and code), or 2 (err: a
  // message)
  async function download(list, err, errlen) {
    const say = (code, msg) => (stringToUTF8(String(msg), Number(err), Number(errlen)), code);
    const d = gpu.device;
    const t0 = performance.now();
    endPass();
    const fl = B.fails.splice(0);
    const fstg = [];
    for (const [fb, fo, name] of fl) {
      const r = d.createBuffer({size: 16, usage: S().MAP_READ | S().COPY_DST});
      encoder().copyBufferToBuffer(fb, fo, r, 0, 16);
      fstg.push([r, name]);
    }
    if (B.qn) submitProf();
    submit();
    if (B.qreads) await Promise.all(B.qreads.splice(0));
    let verr = null;
    if (B.errScope) { verr = await d.popErrorScope(); B.errScope = false; }
    const t1 = performance.now();
    await Promise.all([...fstg.map(([r]) => r.mapAsync(GPUMapMode.READ)), d.queue.onSubmittedWorkDone()]);
    stats.waitMs += performance.now() - t1;
    let fail = null;
    for (const [r, name] of fstg) {
      const w = new Uint32Array(r.getMappedRange(), 0, 4);
      if (fail === null && (w[0] & 0x80000000)) fail = `${name} ${w[3]}`;
      r.destroy();
    }
    // the scalars' and flags' slots and the scratch buffers are free again: the queue is idle
    B.uniOff = B.failOff = 0;
    for (const b of B.uniBufs.slice(0, -1)) b.destroy();
    B.uniBufs = B.uni ? [B.uni] : [];
    for (const b of B.failBufs.slice(0, -1)) b.destroy();
    B.failBufs = B.fail ? [B.fail] : [];
    for (const b of B.later.splice(0)) toPool(b);
    // One reusable staging buffer, including when a single tensor exceeds the budget.
    // Mapping every dirty tensor together doubled the full-model device footprint.
    // Pack small tensors into each wave so the bound does not require one wait per tensor.
    const requested = Number(gpu.readbackBytes ?? (64 * 1048576));
    const cap = Math.max(16, Math.floor((Number.isFinite(requested) && requested > 0 ? requested : 64 * 1048576) / 16) * 16);
    const size = Math.min(cap, round(list.reduce((n, e) => n + round(e.hi - e.lo, 4), 0), 16));
    let staging = null;
    try {
      if (!verr && size) {
        staging = d.createBuffer({size, usage: S().MAP_READ | S().COPY_DST});
        stats.readbackPeakBytes = Math.max(stats.readbackPeakBytes || 0, size);
        let index = 0, offset = 0;
        while (index < list.length) {
          const pieces = [];
          let used = 0;
          d.pushErrorScope("validation");
          const copy = d.createCommandEncoder();
          while (index < list.length && used < size) {
            const e = list[index], remaining = e.hi - e.lo - offset;
            const n = Math.min(remaining, size - used), aligned = round(n, 4);
            if (n) {
              copy.copyBufferToBuffer(e.buf, offset, staging, used, aligned);
              pieces.push({e, offset, at: used, n});
            }
            used += aligned;
            offset += n;
            if (offset === e.hi - e.lo) { index++; offset = 0; }
          }
          d.queue.submit([copy.finish()]);
          const copyError = await d.popErrorScope();
          if (copyError) throw new Error(copyError.message);
          const wait = performance.now();
          await staging.mapAsync(GPUMapMode.READ);
          stats.waitMs += performance.now() - wait;
          const mapped = new Uint8Array(staging.getMappedRange());
          for (const {e, offset: off, at, n} of pieces) {
            new Uint8Array(mem(), e.lo + off, n).set(mapped.subarray(at, at + n));
            if (off + n === e.hi - e.lo) e.dirty = false;
            stats.down += n;
          }
          staging.unmap();
          stats.readbackWaves = (stats.readbackWaves || 0) + 1;
        }
      }
    } catch (error) {
      verr = error;
    } finally {
      if (staging) staging.destroy();
    }
    stats.flushMs += performance.now() - t0;
    if (verr) return say(2, "the GPU command failed: " + verr.message);
    if (fail !== null) return say(1, fail);
    return 0;
  }

  // the batch's end: its results back (keep: the device copies stay for the next batch, and only the ones this batch
  // didn't use are evicted, downloaded when dirty: TERN_GPU_RESIDENT=1)
  gpu.flush = async function (keep, err, errlen) {
    stats.batches++;
    const out = keep ? B.res.filter(e => e.seq !== B.seq && e.dirty) : B.res.filter(e => e.dirty);
    const t0 = performance.now(), up0 = stats.up, down0 = stats.down, l0 = stats.launches;
    const r = await download(out, err, errlen);
    // per batch: launches, MB up (since the last batch's end), MB down, ms of this end, ms since the last end
    const now = performance.now();
    (stats.perBatch = stats.perBatch || []).push([l0 - (B.l0 || 0), +((up0 - (B.up0 || 0)) / 1048576).toFixed(1),
      +((stats.down - down0) / 1048576).toFixed(1), +(now - t0).toFixed(1), +(now - (B.t0 || now)).toFixed(1)]);
    B.l0 = stats.launches, B.up0 = stats.up, B.t0 = now;
    if (keep) {
      const stay = [];
      for (const e of B.res) {
        if (e.seq === B.seq) stay.push(e);
        else toPool(e.buf), stats.evicted++;
      }
      B.res = stay;
    } else {
      for (const e of B.res) toPool(e.buf);
      B.res = [];
    }
    B.seq++;
    return r;
  };

  // the read barrier: does queued or resident work hold newer bytes of [lo, hi)?
  gpu.dirty = function (lo, hi) {
    lo = Number(lo), hi = Number(hi);
    for (const e of B.res) if (e.dirty && lo < e.hi && e.lo < hi) return 1;
    return 0;
  };
  // bring [lo, hi)'s bytes (lo = hi = 0: every dirty copy's) back to the host, keeping the device copies
  gpu.sync = async function (lo, hi, err, errlen) {
    lo = Number(lo), hi = Number(hi);
    const all = lo === 0 && hi === 0;
    return await download(B.res.filter(e => e.dirty && (all || (lo < e.hi && e.lo < hi))), err, errlen);
  };
  // the host is about to write [lo, hi) (0, 0: anything): drop the device copies over it (synced by the caller)
  gpu.invalidate = function (lo, hi) {
    lo = Number(lo), hi = Number(hi);
    const all = lo === 0 && hi === 0;
    B.res = B.res.filter(e => {
      if (!all && !(lo < e.hi && e.lo < hi)) return true;
      B.later.push(e.buf);
      return false;
    });
  };
  // is a device copy of the bytes at lo kept (the runtime's GC roots: tern/rt_wasm.c)?
  gpu.held = function (lo) {
    lo = Number(lo);
    for (const e of B.res) if (e.lo <= lo && lo < e.hi) return 1;
    return 0;
  };
  gpu.resident = () => ({entries: B.res.length, bytes: B.res.reduce((s, e) => s + (e.hi - e.lo), 0), pool: B.poolBytes});

  return gpu;
})();
