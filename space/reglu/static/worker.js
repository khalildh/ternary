// The Web Worker: holds one archive (inline or token delivery) in the WebAssembly executor and runs conversations.
// Messages in:  {type: 'load', mode}  {type: 'run', id, prompt, limit, delta}  {type: 'stop'}
// Messages out: {type: 'status', text, fraction}  {type: 'ready', mode, info}  {type: 'tick', ...}  {type: 'done', ...}
//               {type: 'error', text}
import {loadNetwork, Run} from './toy.js';
import factory from './reglu_wasm.js';

let M = null, net = null, mode = null, stopping = false, busy = false;
const post = m => self.postMessage(m);

// a zero-delay yield to the event loop (a setTimeout(0) chain is clamped to 4 ms)
const channel = new MessageChannel(), waiting = [];
channel.port1.onmessage = () => waiting.shift()?.();
const pause = () => new Promise(r => { waiting.push(r); channel.port2.postMessage(0); });

async function download(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = +res.headers.get('content-length') || 0, reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    post({type: 'status', text: `Downloading ${label}: ${(got / 1e6).toFixed(1)}${total ? ' / ' + (total / 1e6).toFixed(1) : ''} MB`, fraction: total ? 0.8 * got / total : 0});
  }
  const buf = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { buf.set(p, at); at += p.length; }
  return buf;
}

async function load(want) {
  if (busy) throw new Error('busy');
  busy = true;
  try {
    const t0 = performance.now();
    if (!M) M = await factory();
    if (net) { net.free(); net = null; mode = null; }
    const manifest = await (await fetch('weights/manifest.json')).json();
    const art = manifest.artifacts[want];
    const bytes = await download(`weights/${art.file}`, `${art.file}`);
    post({type: 'status', text: 'Checking the archive SHA-256', fraction: 0.82});
    const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(b => b.toString(16).padStart(2, '0')).join('');
    if (digest !== art.sha256) throw new Error(`${art.file}: SHA-256 ${digest} is not the manifest's ${art.sha256}`);
    const t1 = performance.now();
    net = await loadNetwork(M, bytes.buffer, f => post({type: 'status', text: 'Decoding the packed arrays into WebAssembly memory', fraction: 0.82 + 0.15 * f}));
    mode = want;
    post({type: 'ready', mode, info: {gates: net.gates, packedBytes: net.packedBytes, stateBytes: net.stateBytes,
      wasmBytes: M.HEAPU8.length, archiveBytes: bytes.length, sha256: digest, meta: net.meta,
      loadSeconds: (performance.now() - t0) / 1000, decodeSeconds: (performance.now() - t1) / 1000}});
  } finally { busy = false; }
}

async function run({id, prompt, limit, delta}) {
  if (busy) throw new Error('busy');
  if (!net) throw new Error('no archive loaded');
  busy = true; stopping = false;
  try {
    const r = new Run(net);
    const t0 = performance.now();
    let sent = 0, sentEvents = 0;
    const onTick = r => {
      if (stopping) throw new Error('stopped');
      if (r.records.length > sent || r.events.length > sentEvents || r.ticks % 6 === 0) {
        post({type: 'tick', id, ticks: r.ticks, records: r.records.slice(sent), events: r.events.slice(sentEvents),
          evaluated: r.evaluated.at(-1), gates: net.gates, seconds: (performance.now() - t0) / 1000});
        sent = r.records.length; sentEvents = r.events.length;
      }
    };
    let error = null;
    try { await r.run(prompt, limit, {delta, onTick, pause, every: 6}); } catch (e) { error = String(e.message || e); }
    if (error) net.M._h_invalidate();  // the next run starts with a full evaluation, as after an executor error
    const seconds = (performance.now() - t0) / 1000, ev = r.evaluated.slice(1);
    post({type: 'done', id, mode, error, seconds, ticks: r.ticks, tokens: r.tokens, owners: r.owners, positions: r.positions,
      records: r.records, events: r.events, answer: r.publicAnswer(), regs: r.regs, layer_checks: r.layer_checks,
      forbidden_nonzero: r.forbidden_nonzero, skill_calls: r.skill_calls, gates: net.gates, first: r.evaluated[0],
      meanEvaluated: ev.length ? ev.reduce((s, x) => s + x, 0) / ev.length : 0});
  } finally { busy = false; }
}

self.onmessage = async e => {
  const m = e.data;
  if (m.type === 'stop') { stopping = true; return; }
  try {
    if (m.type === 'load') await load(m.mode);
    else if (m.type === 'run') await run(m);
  } catch (err) { post({type: 'error', text: String(err.message || err), id: m.id}); }
};
