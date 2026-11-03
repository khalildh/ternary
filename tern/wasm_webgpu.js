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

  // a fresh (non-shared) copy of n bytes of WebAssembly memory at ptr (WebGPU may refuse SharedArrayBuffer views)
  const bytes = (ptr, n) => new Uint8Array(wasmMemory.buffer, Number(ptr), Number(n)).slice();

  // a, bt: Uint8Array of la (lb) planes; returns Uint32Array of (lo, hi) words, (batches, M, N)
  async function run(a, bt, batches, M, N, K4, la, lb) {
    const d = gpu.device;
    const mk = (size, usage) => d.createBuffer({size: Math.max(16, Math.ceil(size / 16) * 16), usage});
    const S = GPUBufferUsage;
    const bufA = mk(a.byteLength, S.STORAGE | S.COPY_DST), bufB = mk(bt.byteLength, S.STORAGE | S.COPY_DST);
    const outBytes = batches * M * N * 8;
    const bufC = mk(outBytes, S.STORAGE | S.COPY_SRC), bufR = mk(outBytes, S.MAP_READ | S.COPY_DST);
    const bufP = mk(32, S.UNIFORM | S.COPY_DST);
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
      const out = new Uint32Array(bufR.getMappedRange().slice(0, outBytes));
      bufR.unmap();
      return out;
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
      const features = adapter.features.has("subgroups") ? ["subgroups"] : [];
      gpu.device = await adapter.requestDevice({requiredLimits: want, requiredFeatures: features});
      // tern's simdgroups have 32 lanes: kernels using subgroup operations run where subgroups have exactly 32
      const info = adapter.info || {};
      gpu.subgroups32 = features.length > 0 && info.subgroupMinSize === 32 && info.subgroupMaxSize === 32;
      gpu.subgroupSizes = features.length ? `${info.subgroupMinSize}..${info.subgroupMaxSize}` : "none";
      gpu.maxBinding = adapter.limits.maxStorageBufferBindingSize;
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
    const out = await run(bytes(A, na), bytes(Bt, nb), batches, M, N, K4, la, lb);
    new Uint32Array(wasmMemory.buffer, Number(C), batches * M * N * 2).set(out);
    gpu.calls++;
    return 1;
  };

  // ---- `gpu kernel`s (tern/gpuk_wgsl.py's WGSL, one module per kernel; tern/rt_wasm.c rt_gpuk_launch)
  const sources = new Map();   // the source string's address -> {kernel name -> {code, buffers, scalars, simd, ...}}
  const pipelines = new Map();  // address + name -> GPUComputePipeline (or an error message)

  function kernels(srcPtr) {
    const key = Number(srcPtr);
    if (sources.has(key)) return sources.get(key);
    const out = new Map();
    for (const part of UTF8ToString(Number(srcPtr)).split("//#tern-module ").slice(1)) {
      const name = part.slice(0, part.indexOf("\n")).trim();
      const k = {code: "// " + part, buffers: 0, scalars: 0, simd: false, fails: false, unsupported: null};
      const m = /\/\/ tern-kernel: \S+ buffers=(\d+) scalars=(\d+) simd=(\d) fails=(\d)/.exec(part);
      if (m) Object.assign(k, {buffers: +m[1], scalars: +m[2], simd: m[3] === "1", fails: m[4] === "1"});
      const u = /\/\/ tern-unsupported: \S+: (.*)/.exec(part);
      if (u) k.unsupported = u[1];
      out.set(name, k);
    }
    sources.set(key, out);
    return out;
  }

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
      p = d.createComputePipeline({layout: "auto", compute: {module, entryPoint: name}});
      const e = await d.popErrorScope();
      if (e) p = "WebGPU rejects the kernel: " + e.message;
    }
    pipelines.set(key, p);
    return p;
  }

  // 0: done; 1: gpu_fail (err: its code); 2: an error (err: the message)
  gpu.launch = async function (src, name, nb, ptrs, sizes, written, words, nwords, g, err, errlen) {
    const say = (code, msg) => (stringToUTF8(String(msg), Number(err), Number(errlen)), code);
    if (!gpu.device) return say(2, "no WebGPU device (gpu kernels need the GPU: the page calls ternGPU.init())");
    const kname = UTF8ToString(Number(name));
    const k = kernels(src).get(kname);
    if (!k) return say(2, "the kernel is not in the program's WGSL");
    if (k.unsupported) return say(2, "not available on WebGPU: " + k.unsupported);
    if (k.simd && !gpu.subgroups32)
      return say(2, `its simdgroup operations need subgroups of exactly 32 lanes (this GPU's: ${gpu.subgroupSizes})`);
    const p = await pipeline(src, kname, k);
    if (typeof p === "string") return say(2, p);
    nb = Number(nb), nwords = Number(nwords);
    const mem = () => wasmMemory.buffer;
    const P64 = new BigInt64Array(mem(), Number(ptrs), nb), S64 = new BigInt64Array(mem(), Number(sizes), nb);
    const W64 = new BigInt64Array(mem(), Number(written), nb), G = new BigInt64Array(mem(), Number(g), 3);
    const groups = [...G].map(Number), lim = gpu.device.limits.maxComputeWorkgroupsPerDimension;
    if (groups.some(x => x > lim)) return say(2, `${groups.join(" x ")} groups: WebGPU takes at most ${lim} per axis`);
    const d = gpu.device, S = GPUBufferUsage, made = [];
    const mk = (size, usage) => { const b = d.createBuffer({size: Math.max(16, Math.ceil(size / 4) * 4), usage}); made.push(b); return b; };
    try {
      const entries = [], back = [];
      for (let i = 0; i < nb; i++) {
        const n = Number(S64[i]), w = W64[i] !== 0n;
        const b = mk(n, S.STORAGE | S.COPY_DST | S.COPY_SRC);
        const host = new Uint8Array(Math.ceil(n / 4) * 4);
        host.set(new Uint8Array(mem(), Number(P64[i]), n));
        d.queue.writeBuffer(b, 0, host);
        entries.push({binding: i, resource: {buffer: b}});
        if (w) back.push([b, Number(P64[i]), n]);
      }
      if (k.scalars) {
        const pb = mk(nwords * 4, S.STORAGE | S.COPY_DST);
        d.queue.writeBuffer(pb, 0, new Uint32Array(mem(), Number(words), nwords).slice());
        entries.push({binding: nb, resource: {buffer: pb}});
      }
      let fb = null;
      if (k.fails) {
        fb = mk(16, S.STORAGE | S.COPY_SRC | S.COPY_DST);
        entries.push({binding: 30, resource: {buffer: fb}});
        back.push([fb, -1, 16]);
      }
      d.pushErrorScope("validation");
      const bind = d.createBindGroup({layout: p.getBindGroupLayout(0), entries});
      const enc = d.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(p);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
      pass.end();
      const staging = back.map(([b, , n]) => {
        const r = mk(n, S.MAP_READ | S.COPY_DST);
        enc.copyBufferToBuffer(b, 0, r, 0, Math.ceil(n / 4) * 4);
        return r;
      });
      d.queue.submit([enc.finish()]);
      const verr = await d.popErrorScope();
      if (verr) return say(2, "the GPU command failed: " + verr.message);
      await Promise.all(staging.map(r => r.mapAsync(GPUMapMode.READ)));
      let failCode = null;
      back.forEach(([, ptr, n], i) => {
        const bytes = new Uint8Array(staging[i].getMappedRange(), 0, n);
        if (ptr < 0) {
          const w = new Uint32Array(staging[i].getMappedRange(), 0, 4);
          if (w[0] & 0x80000000) failCode = w[3];
        } else {
          new Uint8Array(mem(), ptr, n).set(bytes);
        }
        staging[i].unmap();
      });
      gpu.launches = (gpu.launches || 0) + 1;
      return failCode === null ? 0 : say(1, failCode);
    } finally {
      for (const b of made) b.destroy();
    }
  };

  return gpu;
})();
