// The live viewer's Web Worker: one archive in the instrumented WebAssembly executor, one conversation stepped on
// command. After every microtick it posts a frame (live.js Live.frame: copies of executor memory, int64 as
// BigInt64Array; the buffers are transferred, not copied again).
// In:  {type: 'load', mode}  {type: 'start', prompt, limit, delta}  {type: 'step', until: 'tick'|'token'|'end'}
//      {type: 'play', tps}  {type: 'speed', tps}  {type: 'pause'}  {type: 'kept', on} (the kept analysis)
// Out: {type: 'status', text, fraction}  {type: 'ready', mode, info, pack}  {type: 'started'}  {type: 'frame', frame}
//      {type: 'idle'}  {type: 'error', text}
import {loadNetwork} from './toy.js';
import {counters, Live} from './live.js';
import factory from './reglu_live.js';

let M = null, net = null, pack = null, mode = null, cnt = null, live = null, busy = false;
let want = 'idle', tps = 8, generation = 0;
const post = (m, transfer) => self.postMessage(m, transfer || []);

const channel = new MessageChannel(), waiting = [];
channel.port1.onmessage = () => waiting.shift()?.();
const yieldNow = () => new Promise(r => { waiting.push(r); channel.port2.postMessage(0); });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function download(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = +res.headers.get('content-length') || 0, reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    post({type: 'status', text: `Loading ${label}: ${(got / 1e6).toFixed(1)}${total ? ' / ' + (total / 1e6).toFixed(1) : ''} MB`, fraction: total ? 0.7 * got / total : 0});
  }
  const buf = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { buf.set(p, at); at += p.length; }
  return buf;
}

async function load(m) {
  busy = true; want = 'idle'; generation++;
  try {
    const t0 = performance.now();
    if (!M) M = await factory();
    if (net) { cnt?.free(); net.free(); net = null; cnt = null; live = null; mode = null; }
    const manifest = await (await fetch('weights/manifest.json')).json(), art = manifest.artifacts[m];
    const bytes = await download(`weights/${art.file}`, art.file);
    post({type: 'status', text: 'Checking the archive SHA-256', fraction: 0.72});
    const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(b => b.toString(16).padStart(2, '0')).join('');
    if (digest !== art.sha256) throw new Error(`${art.file}: SHA-256 ${digest} is not the manifest's ${art.sha256}`);
    pack = await (await fetch(`live_${m}.json`)).json();
    if (pack.program_sha256 !== art.program_sha256) throw new Error(`live_${m}.json labels another program`);
    net = await loadNetwork(M, bytes.buffer, f => post({type: 'status', text: 'Decoding the packed arrays into WebAssembly memory', fraction: 0.72 + 0.25 * f}));
    cnt = counters(M, net, pack);
    mode = m;
    const {runs, ...meta} = pack;  // the page needs the labels, not the per-gate runs or the wire ids
    meta.probes = Object.fromEntries(Object.entries(pack.probes).map(([k, {wires, ...v}]) => [k, {...v, size: wires.length}]));
    post({type: 'ready', mode, pack: meta, info: {gates: net.gates, archiveBytes: bytes.length, sha256: digest,
      programSha256: art.program_sha256, wasmBytes: M.HEAPU8.length, meta: net.meta, seconds: (performance.now() - t0) / 1000}});
  } finally { busy = false; }
}

function start({prompt, limit, delta}) {
  if (!net) throw new Error('no archive loaded');
  want = 'idle'; generation++;
  live = new Live(net, pack);
  live.start(prompt, limit, delta);
  sendFrame();
  post({type: 'started'});
}

function sendFrame() {
  const f = live.frame(), transfer = [];
  for (const group of [f.values, f.probes, f.counts || {}]) for (const a of Object.values(group)) transfer.push(a.buffer);
  post({type: 'frame', frame: f}, transfer);
}

// the stepping loop: one microtick, one frame, then a yield (to hear 'pause') or the play delay
async function loop(until) {
  const gen = ++generation;
  want = until;
  while (live && !live.done && want !== 'idle' && gen === generation) {
    const t0 = performance.now();
    live.step();
    sendFrame();
    const finish = live.run.o('finish');
    if (want === 'tick' || (want === 'token' && finish)) want = 'idle';
    if (want === 'play') await sleep(Math.max(0, 1000 / tps - (performance.now() - t0)));
    else await yieldNow();
  }
  if (gen === generation) { want = 'idle'; post({type: 'idle', done: !!live?.done}); }
}

self.onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === 'pause') { want = 'idle'; generation++; post({type: 'idle', done: !!live?.done}); return; }
    if (m.type === 'speed') { tps = m.tps; return; }
    if (m.type === 'kept') { if (net && cnt) M._h_keep(m.on ? 1 : 0); return; }  // between microticks: the worker is single-threaded
    if (busy) throw new Error('busy loading');
    if (m.type === 'load') await load(m.mode);
    else if (m.type === 'start') start(m);
    else if (m.type === 'step') loop(m.until);
    else if (m.type === 'play') { tps = m.tps || tps; loop('play'); }
  } catch (err) { post({type: 'error', text: String(err.message || err)}); }
};
