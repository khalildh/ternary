// tern/gpuk_wgsl.py's soft floats (the sf_* functions of its WGSL prelude) against JavaScript's IEEE arithmetic, bit
// for bit, on random and edge-case float32 bit patterns (tests/test_wasm.py test_webgpu_softfloat). JavaScript computes
// in float64 and Math.fround / Math.f16round round once more: exact for + - * / sqrt (53 >= 2 * 24 + 2 bits), and the
// 64-bit integer conversions are done in BigInt. NaN results only need to be NaNs (JavaScript canonicalizes them).
const KERNEL = `
@group(0) @binding(0) var<storage, read> inp: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
const NO = 18u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&inp)) { return; }
  let a = inp[i].x; let b = inp[i].y;
  let o = i * NO;
  outp[o] = sf_add(a, b);
  outp[o + 1u] = sf_sub(a, b);
  outp[o + 2u] = sf_mul(a, b);
  outp[o + 3u] = sf_div(a, b);
  outp[o + 4u] = sf_sqrt(a);
  outp[o + 5u] = sf_f16q(a);
  outp[o + 6u] = select(0u, 1u, sf_lt(a, b)) | select(0u, 2u, sf_le(a, b)) | select(0u, 4u, sf_eq(a, b));
  outp[o + 7u] = sf_from_i32(bitcast<i32>(a));
  outp[o + 8u] = sf_from_u32(a);
  outp[o + 9u] = bitcast<u32>(sf_to_i32(a));
  outp[o + 10u] = sf_from_half(a & 0xffffu);
  outp[o + 11u] = sf_to_half(sf_f16q(a));
  outp[o + 12u] = sf_from_u64(vec2<u32>(a, b));
  outp[o + 13u] = sf_from_i64(vec2<u32>(a, b));
  let t = sf_to_i64(a);
  outp[o + 14u] = t.x;
  outp[o + 15u] = t.y;
  outp[o + 16u] = sf_min(a, b);
  outp[o + 17u] = sf_max(a, b);
}
`;
window.softfloat = async (n, seed, prelude = 'prelude.wgsl') => {
  const ad = navigator.gpu && await navigator.gpu.requestAdapter();
  if (!ad) return {nogpu: true};
  const d = await ad.requestDevice();
  const code = (await (await fetch(prelude)).text()) + KERNEL;
  const mod = d.createShaderModule({code});
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter(m => m.type === 'error').map(m => `${m.lineNum}:${m.linePos} ${m.message}`);
  if (errs.length) return {errs};
  const pipe = d.createComputePipeline({layout: 'auto', compute: {module: mod, entryPoint: 'main'}});
  // inputs: random bits, biased to edge exponents / mantissas / specials
  let s = seed >>> 0;
  const rnd = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s; };
  const special = [0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0x00000001, 0x007fffff, 0x00800000, 0x7f7fffff,
                   0x3f800000, 0xbf800000, 0x477fe000, 0x477ff000, 0x33800000, 0x33000000, 0x38800000, 0x4f000000,
                   0xcf000000, 0x5f000000, 0x3f800001, 0x40000000];
  const pick = () => {
    const k = rnd() % 8;
    if (k === 0) return special[rnd() % special.length];
    if (k === 1) return (rnd() & 0x807fffff) | ((rnd() % 4) << 23);                 // subnormal / tiny
    if (k === 2) return (rnd() & 0x807fffff) | ((250 + rnd() % 6) << 23);           // huge, near overflow
    if (k === 3) return (rnd() & 0x807fffff) | ((100 + rnd() % 50) << 23);          // half range
    if (k === 4) return (rnd() & 0x80000000) | ((rnd() % 256) << 23) | (rnd() % 4 ? 0 : rnd() & 0x7fffff) | (rnd() & 1 ? 0x7ffff0 : 0);
    return rnd();
  };
  const inp = new Uint32Array(n * 2);
  for (let i = 0; i < n; i++) {
    inp[2 * i] = pick(); inp[2 * i + 1] = pick();
    if (rnd() % 4 === 0) inp[2 * i + 1] = (inp[2 * i] & 0xff800000) | (rnd() & 0x7fffff);  // close exponents
  }
  const NO = 18;
  const ib = d.createBuffer({size: inp.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  d.queue.writeBuffer(ib, 0, inp);
  const ob = d.createBuffer({size: n * NO * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
  const rb = d.createBuffer({size: n * NO * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
  const bg = d.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: ib}}, {binding: 1, resource: {buffer: ob}}]});
  const enc = d.createCommandEncoder(); const p = enc.beginComputePass();
  p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(n / 64)); p.end();
  enc.copyBufferToBuffer(ob, 0, rb, 0, n * NO * 4); d.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ); const out = new Uint32Array(rb.getMappedRange().slice(0));
  // reference
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  const F = x => { u[0] = x; return f[0]; };
  const B = x => { f[0] = x; return u[0]; };
  const isnan = x => (x & 0x7fffffff) > 0x7f800000;
  const h16 = new Float16Array(1), hu = new Uint16Array(h16.buffer);
  const u64f = (lo, hi) => {  // exact nearest-even BigInt -> float32
    let v = (BigInt(hi) << 32n) | BigInt(lo);
    if (v === 0n) return 0;
    const bits = v.toString(2).length;
    if (bits <= 24) return B(Number(v));
    const sh = BigInt(bits - 24); let q = v >> sh; const r = v - (q << sh), half = 1n << (sh - 1n);
    if (r > half || (r === half && (q & 1n))) q += 1n;
    return B(Number(q) * 2 ** Number(sh));
  };
  const fails = {}; let nf = 0;
  const names = ['add','sub','mul','div','sqrt','f16q','cmp','fi32','fu32','ti32','fhalf','thalf','fu64','fi64','ti64lo','ti64hi','min','max'];
  for (let i = 0; i < n; i++) {
    const a = inp[2 * i], b = inp[2 * i + 1], x = F(a), y = F(b);
    const exp = [B(x + y), B(x - y), B(x * y), B(x / y), B(Math.sqrt(x)), B(Math.f16round(x)),
                 (x < y ? 1 : 0) | (x <= y ? 2 : 0) | (x === y ? 4 : 0), B(a | 0), B(a >>> 0), null,
                 null, null, u64f(a, b), null, null, null, null, null];
    // to_i32: truncation in range
    const tr = Math.trunc(x); exp[9] = (Number.isFinite(tr) && Math.abs(tr) < 2 ** 31) ? (tr | 0) >>> 0 : null;
    hu[0] = a & 0xffff; exp[10] = B(h16[0]);
    h16[0] = Math.f16round(x); exp[11] = hu[0];
    { const neg = (b >>> 31) === 1; let v = (BigInt(b) << 32n) | BigInt(a); if (neg) v = (1n << 64n) - v;
      const m = u64f(Number(v & 0xffffffffn), Number(v >> 32n)); exp[13] = (neg ? (m | 0x80000000) : m) >>> 0; }
    if (Number.isFinite(tr) && Math.abs(tr) < 2 ** 63) { let v = BigInt(tr); if (v < 0n) v += 1n << 64n; exp[14] = Number(v & 0xffffffffn); exp[15] = Number(v >> 32n); }
    const nx = isnan(a), ny = isnan(b);
    exp[16] = (nx || ny) ? (ny ? a : b) : (y < x ? b : (x < y ? a : b));
    exp[17] = (nx || ny) ? (ny ? a : b) : (y > x ? b : (x > y ? a : b));
    for (let k = 0; k < NO; k++) {
      const e = exp[k], g = out[i * NO + k];
      if (e === null) continue;
      const fl = !['cmp','ti32','thalf','ti64lo','ti64hi'].includes(names[k]);
      if (fl && isnan(e) && isnan(g)) continue;
      if (names[k] === 'thalf' && (e & 0x7fff) > 0x7c00 && (g & 0x7fff) > 0x7c00 && (e & 0x8000) === (g & 0x8000)) continue;
      if (e >>> 0 !== g >>> 0) { nf++; (fails[names[k]] = fails[names[k]] || []).length < 4 && fails[names[k]].push([a.toString(16), b.toString(16), (e>>>0).toString(16), g.toString(16)]); }
    }
  }
  return {n, nf, fails};
};
