// The live viewer's exactness check under node, for space/reglu_live/check_live.py.
//   node space/reglu_live/check_live.mjs SITE_DIR MODE CASES.json
// SITE_DIR: prepare.py's site (reglu_live.js / .wasm, toy.js, live.js, live_<mode>.json, weights/<mode>.npz).
// CASES.json: [{prompt: [...], delta: 0, limit: 160}, ...]. Each case runs twice on the page's own code (live.js):
// with the counters on and off, both from a full evaluation. Per microtick it asserts, with the counters on:
//   - the per-node evaluated counts sum to the executor's evaluated count;
//   - the per-node nonzero counts equal a recount over the wire bank (h_recount);
//   - the probe wires agree with the observers that read the same tensors (probabilities, block_residual) and, on a
//     finish tick, the new logits with the logits register;
//   - the kept counts are ordered (changed-and-kept <= kept <= kept incl. observers <= gates), and their SHA-256 is
//     printed per microtick (check_live.py compares it with the native executor's);
// and prints one JSON line per case: per microtick SHA-256 of the state and of the observers, for both runs, the
// records, events and answer.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';

const [dir, mode, casesPath] = process.argv.slice(2);
const imp = f => import(pathToFileURL(resolve(dir, f)));
const toy = await imp('toy.js'), live = await imp('live.js');
const factory = (await imp('reglu_live.js')).default;
const M = await factory({wasmBinary: readFileSync(resolve(dir, 'reglu_live.wasm'))});
const pack = JSON.parse(readFileSync(resolve(dir, `live_${mode}.json`), 'utf8'));
const buf = readFileSync(resolve(dir, 'weights', `${mode}.npz`));
const net = await toy.loadNetwork(M, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const sha = a => createHash('sha256').update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)).digest('hex');
const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const fail = m => { throw new Error(m); };

function once(c, counted) {
  const cnt = counted ? live.counters(M, net, pack) : (M._h_counters(0, 0n), null);
  M._h_invalidate();
  const L = new live.Live(net, pack, {counted});
  L.start(c.prompt, c.limit ?? net.meta.capacity, c.delta || 0);
  const state = [], obs = [], kept = [], rp = M._h_alloc(BigInt(4 * pack.nodes.length));
  let checks = 0;
  while (!L.done) {
    L.step();
    if (L.error) break;
    L.views();
    state.push(sha(L.run.st)); obs.push(sha(L.run.out.subarray(net.nf)));  // the observers: outputs past the next state
    if (counted) {
      const f = L.frame();
      const ev = f.counts.ev.reduce((s, x) => s + x, 0);
      if (ev !== f.evaluated) fail(`tick ${f.tick}: node counts sum to ${ev}, the executor evaluated ${f.evaluated}`);
      M._h_recount(rp);
      const rc = new Uint32Array(M.HEAPU8.buffer, rp, pack.nodes.length).slice();
      if (!eq(rc, f.counts.nz)) fail(`tick ${f.tick}: nonzero counts differ from the recount`);
      if (!eq(f.probes.probs, f.values.probabilities)) fail(`tick ${f.tick}: probs probe != probabilities observer`);
      const blk = f.probes.injected ?? f.probes.ffn_out;
      if (!eq(blk, f.values.block_residual)) fail(`tick ${f.tick}: block probe != block_residual observer`);
      if (f.obs.finish[0] && !eq(f.probes.logits_new, f.values.logits)) fail(`tick ${f.tick}: logits probe != logits register`);
      for (let i = 0; i < pack.nodes.length; i++)
        if (f.counts.keep[i] > f.counts.keepo[i] || f.counts.keepo[i] > pack.nodes[i].gates || f.counts.chkeep[i] > Math.min(f.counts.keep[i], f.counts.ch[i]))
          fail(`tick ${f.tick}: kept counts of node ${i} out of order`);
      const k = new Uint32Array(3 * pack.nodes.length);  // the kept counts, for check_live.py to compare with the native ones
      k.set(f.counts.keep); k.set(f.counts.keepo, pack.nodes.length); k.set(f.counts.chkeep, 2 * pack.nodes.length);
      kept.push(sha(k));
      checks++;
    }
  }
  M._h_dealloc(rp);
  cnt?.free();
  return {state, obs, kept, checks, error: L.error, records: L.run.records.map(({tick, ...r}) => r), events: L.run.events.map(({tick, ...e}) => e),
    tokens: L.run.tokens, answer: L.run.publicAnswer(), ticks: L.run.ticks, counted};
}

for (const c of JSON.parse(readFileSync(casesPath, 'utf8'))) {
  const t0 = performance.now(), on = once(c, true), t1 = performance.now(), off = once(c, false), t2 = performance.now();
  const same = eq(on.state, off.state) && eq(on.obs, off.obs) && on.error === off.error;
  console.log(JSON.stringify({prompt: c.prompt, delta: c.delta || 0, on, off: {state: off.state, obs: off.obs, error: off.error},
    instrumented_equals_plain: same, seconds_on: (t1 - t0) / 1000, seconds_off: (t2 - t1) / 1000}));
}
