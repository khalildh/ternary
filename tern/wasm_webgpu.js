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
      gpu.device = await adapter.requestDevice({requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize}});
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

  return gpu;
})();
