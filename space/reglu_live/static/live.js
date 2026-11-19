// The live viewer's session: one conversation stepped microtick by microtick on the instrumented executor
// (host_live.c), with what the page shows read from the executor after each microtick. Shared by the Web Worker
// (worker.js) and the exactness check (space/reglu_live/check_live.mjs, under node).
//
//   counters(M, net, pack)   the provenance node of every gate (pack.runs, from prepare.py) written into the
//                            WebAssembly memory and handed to the executor: per microtick it counts, per node, the
//                            gates evaluated, changed and nonzero, and the gates kept by the selectors for the next
//                            state (and the observers) under this tick's values (C, during the step; nothing is
//                            shipped per gate)
//   new Live(net, pack)      start(prompt, limit, delta) is Run.run's setup (space/reglu/static/toy.js); step() is
//                            one Run.tick; frame() copies the values the page shows
//
// Every value in a frame is a copy of executor memory: state ports, observers, probe wires (wire ids from the
// lowering), counters. int64 values stay BigInt64Array; nothing here computes a model value.
import {Run} from './toy.js';

export function counters(M, net, pack) {
  if (pack.gates !== net.gates) throw new Error(`the pack has ${pack.gates} gates, the archive ${net.gates}`);
  const p = M._h_alloc(BigInt(2 * net.gates));
  if (!p) throw new Error('out of WebAssembly memory');
  const g = new Uint16Array(M.HEAPU8.buffer, p, net.gates), runs = pack.runs;
  for (let r = 0; r < runs.length; r++) g.fill(runs[r][1], runs[r][0], r + 1 < runs.length ? runs[r + 1][0] : net.gates);
  if (M._h_counters(p, BigInt(pack.nodes.length))) throw new Error('h_counters failed');
  return {ptr: p, n: pack.nodes.length, free() { M._h_counters(0, 0n); M._h_dealloc(p); }};
}

const OBS_SMALL = ['begin', 'finish', 'ready', 'step', 'stopped', 'next_phase', 'block', 'layer'];
const OBS_VALUES = ['probabilities', 'mask', 'block_residual', 'skill', 'embedding', 'slot', 'position'];
const STATE_VALUES = ['x', 'xlast', 'logits', 'regs', 'pending', 't', 'o', 'j', 'c', 'KS', 'VS', 'ctx_k', 'ctx_skill',
  'ctx_tail', 'ctx_candidate', 'ctx_before'];
const STATE_SCALARS = ['phase', 'at', 'fault', 'budget', 'prompt_length', 'tlast', 'ctx_argmax', 'ctx_active', 'ctx_fault',
  'ctx_bad_copy', 'ctx_bad_prompt', 'ctx_token', 'ctx_address', 'ctx_owner', 'ctx_local', 'ctx_next_at', 'ctx_forced',
  'ctx_skill_forced', 'ctx_from_prompt', 'ctx_from_model', 'ctx_live'];

const small = x => {  // a flag / index / token as a Number, only when exact
  const n = Number(x);
  if (!Number.isSafeInteger(n)) throw new Error('value outside the exact Number range: ' + x);
  return n;
};

export class Live {
  constructor(net, pack, {counted = true} = {}) {
    this.net = net; this.pack = pack; this.M = net.M; this.counted = counted;
    this.run = new Run(net, {trace: false});
    this.total = 0; this.done = false; this.error = null; this.sentRecords = 0; this.sentEvents = 0;
    this.probeWires = Object.fromEntries(Object.entries(pack.probes).map(([k, v]) => [k, Uint32Array.from(v.wires)]));
  }
  views() {  // re-made if the WebAssembly memory grew (a grown memory detaches the old views)
    const M = this.M, buf = M.HEAPU8.buffer;
    if (this.buf !== buf) {
      this.buf = buf;
      this.run.st = new BigInt64Array(buf, M._h_state(), this.net.nf);
      this.run.out = new BigInt64Array(buf, M._h_out(), this.net.ny);
      this.wires = new BigInt64Array(buf, M._h_wires(), this.pack.wires);
      if (this.counted) {
        const n = this.pack.nodes.length;
        this.nev = new Uint32Array(buf, M._h_nev(), n);
        this.nch = new Uint32Array(buf, M._h_nch(), n);
        this.nnz = new Uint32Array(buf, M._h_nnz(), n);
        this.nkeep = new Uint32Array(buf, M._h_nkeep(), n);
        this.nkeepo = new Uint32Array(buf, M._h_nkeepo(), n);
        this.nchkeep = new Uint32Array(buf, M._h_nchkeep(), n);
      }
    }
  }
  // Run.run's checks and writes (toy.js), without its loop
  start(prompt, limit, delta = 0) {
    const r = this.run, N = this.net.meta.capacity;
    limit = limit ?? N;
    this.views();
    if (r.ticks) throw new Error('fresh run required');
    if (!(prompt.length <= limit && limit <= N)) throw new Error('prompt/budget outside capacity');
    if (prompt.some(t => !(t >= 0 && t < this.net.meta.vocabulary))) throw new Error('token outside vocabulary');
    prompt.forEach((t, i) => r.set('p', i, t));
    r.set('prompt_length', 0, prompt.length); r.set('budget', 0, limit); r.set('intervention_delta', 0, delta);
    this.total = limit * this.net.meta.ticks_per_token + 1;
    this.prompt = prompt; this.limit = limit; this.delta = delta;
  }
  // one microtick (Run.run's loop body); true when the run is over
  step() {
    if (this.done) return true;
    this.views();
    let stopped;
    try { stopped = this.run.tick(); } catch (e) { this.error = String(e.message || e); this.done = true; this.M._h_invalidate(); return true; }
    if (stopped || this.run.ticks >= this.total) {
      this.done = true;
      if (this.run.s('fault')) this.error = 'compiled recurrent graph rejected input';
    }
    return this.done;
  }
  state(k) { const v = this.net.layout[k]; return this.run.st.slice(v.start, v.stop); }
  obs(k) { const v = this.net.observers[k]; return this.run.out.slice(v.start, v.stop); }
  // the values the page shows after the last microtick: copies, int64 as BigInt64Array
  frame() {
    this.views();
    const r = this.run, f = {tick: r.ticks, done: this.done, error: this.error, evaluated: r.evaluated.at(-1) ?? 0,
      gates: this.net.gates, obs: {}, values: {}, scalars: {}, probes: {}};
    for (const k of OBS_SMALL) f.obs[k] = Array.from(this.obs(k), small);
    for (const k of OBS_VALUES) f.values[k] = this.obs(k);
    for (const k of STATE_VALUES) f.values[k] = this.state(k);
    for (const k of STATE_SCALARS) f.scalars[k] = small(r.st[this.net.layout[k].start]);
    for (const [k, w] of Object.entries(this.probeWires)) {
      const a = new BigInt64Array(w.length);
      for (let i = 0; i < w.length; i++) a[i] = this.wires[w[i]];
      f.probes[k] = a;
    }
    if (this.counted) {
      f.counts = {ev: this.nev.slice(), ch: this.nch.slice(), nz: this.nnz.slice()};
      if (this.M._h_keep_on()) Object.assign(f.counts, {keep: this.nkeep.slice(), keepo: this.nkeepo.slice(), chkeep: this.nchkeep.slice()});
    }
    f.records = r.records.slice(this.sentRecords); f.events = r.events.slice(this.sentEvents);
    this.sentRecords = r.records.length; this.sentEvents = r.events.length;
    return f;
  }
}
