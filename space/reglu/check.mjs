// Runs conversations through the page's WebAssembly executor under node, for space/reglu/check_exact.py.
//   node space/reglu/check.mjs STATIC_DIR ARCHIVE.npz CASES.json [--limit N]
// STATIC_DIR holds reglu_wasm.js / .wasm and toy.js (space/reglu/static). CASES.json: [{prompt: [...], delta: 0}, ...].
// Prints one JSON line per case: records, events, counters, the final state (int64 bytes, base64), seconds, and the
// gates evaluated per microtick.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';

const [dir, archive, casesPath, ...rest] = process.argv.slice(2);
const limitArg = rest.indexOf('--limit') >= 0 ? +rest[rest.indexOf('--limit') + 1] : null;
const toy = await import(pathToFileURL(resolve(dir, 'toy.js')));
const factory = (await import(pathToFileURL(resolve(dir, 'reglu_wasm.js')))).default;
const M = await factory({wasmBinary: readFileSync(resolve(dir, 'reglu_wasm.wasm'))});
let t = performance.now();
const buf = readFileSync(archive);
const net = await toy.loadNetwork(M, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
process.stderr.write(`loaded ${archive} in ${((performance.now() - t) / 1000).toFixed(2)} s: ${net.gates} gates, ` +
  `packed ${net.packedBytes} B, executor state ${net.stateBytes} B, wasm memory ${M.HEAPU8.length} B\n`);
const sha = b => createHash('sha256').update(b).digest('hex');
for (const c of JSON.parse(readFileSync(casesPath, 'utf8'))) {
  const run = new toy.Run(net, {logitHash: sha, trace: true});
  t = performance.now();
  let error = null;
  try { await run.run(c.prompt, limitArg ?? net.meta.capacity, {delta: c.delta || 0}); } catch (e) { error = String(e.message || e); }
  const seconds = (performance.now() - t) / 1000;
  const state = Object.fromEntries(Object.entries(run.finalState()).map(([k, v]) => [k, {dtype: v.dtype, shape: v.shape, int64: Buffer.from(v.int64).toString('base64')}]));
  console.log(JSON.stringify({records: run.records, events: run.events, phases: run.phases, ticks: run.ticks, skill_calls: run.skill_calls,
    layer_checks: run.layer_checks, forbidden_nonzero: run.forbidden_nonzero, answer: run.publicAnswer(), tokens: run.tokens,
    state, seconds, evaluated: run.evaluated, gates: net.gates, error}));
}
