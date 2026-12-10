// examples/hybrid_int_kernels.tern immh_wg's WGSL (tern/gpuk_wgsl.py) on the page's WebGPU device, against references
// computed in numpy (tests/test_wasm.py test_webgpu_immh_wg): each case's buffers bound as tern/wasm_webgpu.js binds a
// launch (the 8 buffers, then the scalars' words and the grid in a uniform), one dispatch, C and SAT read back.
window.immhWg = async (wgslUrl, casesUrl) => {
  if (!navigator.gpu) return [{nogpu: true}];
  const a = await navigator.gpu.requestAdapter();
  if (!a) return [{nogpu: true}];
  const d = await a.requestDevice({requiredLimits: {maxStorageBuffersPerShaderStage: 8}});
  const code = await (await fetch(wgslUrl)).text();
  const entry = /\/\/ tern-kernel: (\S+)/.exec(code)[1];
  const mod = d.createShaderModule({code});
  const errs = (await mod.getCompilationInfo()).messages.filter(m => m.type === "error");
  if (errs.length) return [{error: errs.map(m => m.lineNum + ": " + m.message).join("; ")}];
  const pipe = await d.createComputePipelineAsync({layout: "auto", compute: {module: mod, entryPoint: entry}});
  const cases = await (await fetch(casesUrl)).json();
  const S = GPUBufferUsage, out = [];
  const buf = (arr, ctor) => {
    const t = new ctor(arr.length ? arr : [0, 0, 0, 0]);
    const b = d.createBuffer({size: Math.max(16, Math.ceil(t.byteLength / 16) * 16), usage: S.STORAGE | S.COPY_SRC | S.COPY_DST});
    d.queue.writeBuffer(b, 0, t);
    return b;
  };
  for (const c of cases) {
    const C = buf(c.C0, Int32Array), SAT = buf([0, 0, 0, 0], Uint32Array);
    const P = d.createBuffer({size: 96, usage: S.UNIFORM | S.COPY_DST});
    const w = new Uint32Array(24);
    w.set(c.scal);
    w.set(c.grid, c.scal.length);
    d.queue.writeBuffer(P, 0, w);
    const ents = [buf(c.A, Uint32Array), buf(c.B, Uint32Array), C, buf(c.R, Int32Array), buf(c.RA, Uint32Array),
                  buf(c.CE, Uint32Array), buf(c.RK, Uint32Array), SAT, P];
    const bg = d.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: ents.map((b, i) => ({binding: i, resource: {buffer: b}}))});
    const e = d.createCommandEncoder(), p = e.beginComputePass();
    p.setPipeline(pipe);
    p.setBindGroup(0, bg);
    p.dispatchWorkgroups(...c.grid);
    p.end();
    const rc = d.createBuffer({size: C.size, usage: S.MAP_READ | S.COPY_DST}), rs = d.createBuffer({size: 16, usage: S.MAP_READ | S.COPY_DST});
    e.copyBufferToBuffer(C, 0, rc, 0, C.size);
    e.copyBufferToBuffer(SAT, 0, rs, 0, 16);
    d.queue.submit([e.finish()]);
    await rc.mapAsync(GPUMapMode.READ);
    await rs.mapAsync(GPUMapMode.READ);
    const got = new Int32Array(rc.getMappedRange()), sat = new Uint32Array(rs.getMappedRange());
    let bad = -1;
    for (let i = 0; i < c.want.length; i++) if (got[i] !== c.want[i]) { bad = i; break; }
    out.push({name: c.name, bad: bad < 0 ? null : [bad, got[bad], c.want[bad]], sat: [sat[0], sat[1]], want_sat: c.sat});
  }
  return out;
};
