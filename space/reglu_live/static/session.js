// The live viewer's session, shared by the 2D page (app.js) and the 3D page (app3d.js): the Web Worker, the task
// builder, the controls (load, step, step token, play / pause and speed, run to end, keys) and the frame bookkeeping
// (per-group sums of the per-node counts, the last frame of each phase, the token records). The state is exported as
// live bindings, read-only to the pages; a page sets `hooks` and calls start().
// Nothing here computes a model value: frames are the worker's copies of executor memory.
import * as T from './toy.js';

export const $ = id => document.getElementById(id);
export const ROLES = ['begin', 'block 1', 'block 2', 'block 3', 'block 4', 'finish'];
export const CUT = 1;  // the inline skill runs in block CUT + 1 = 2 and is added before block 3
export const hooks = {ready() {}, frame(f) {}, idle() {}, reset() {}};
export let data = null, pack = null, info = null, loaded = null, loadingMode = null;
export let running = false, done = false, started = false, latest = null;
export let comps = [], compIndex = {}, order = [], nodeComp = null, colFrame = [], history = [], records = [], events = [];
export let countsOk = true, countChecks = 0, task = null, runPrompt = null, runMode = null, runBook = null;
const worker = new Worker('./worker.js', {type: 'module'});

// ---------------------------------------------------------------------------------------------- the task builder
export function readTask() {
  const kind = $('kind').value, v = k => Math.max(0, Math.min(30, parseInt($(k).value, 10) || 0)), book = +$('book').value;
  if (kind === 'siblings') return [kind, v('a'), v('b'), book, v('c'), v('d')];
  if (kind === 'chain') return [kind, v('a'), v('b'), book, v('c')];
  return [kind, v('a'), v('b'), book];
}
export function problems(t) {
  const [kind, a, b, , ...r] = t;
  if (a + b > 30) return 'a + b must be at most 30';
  if (kind === 'siblings' && r[0] + r[1] > 30) return 'c + d must be at most 30';
  if (kind === 'chain' && a + b + r[0] > 30) return 'a + b + c must be at most 30';
  return null;
}
function refreshBuilder() {
  const kind = $('kind').value;
  $('lc').classList.toggle('hidden', !(kind === 'siblings' || kind === 'chain'));
  $('ld').classList.toggle('hidden', kind !== 'siblings');
  setButtons();
}
function setButtons() {
  const ok = loaded && loaded === $('mode').value && !loadingMode;
  $('reset').disabled = !ok || !!problems(readTask());
  for (const id of ['step', 'steptok', 'end']) $(id).disabled = !ok || !started || done || running;
  $('play').disabled = !ok || !started || done;
  $('play').textContent = running ? 'Pause' : 'Play';
}
export function status(text) { $('status').textContent = text; }

// ---------------------------------------------------------------------------------------------- frames
export function roleOf(f) {
  if (f.obs.begin[0]) return 0;
  const b = f.obs.block.indexOf(1);
  if (b >= 0) return 1 + b;
  if (f.obs.finish[0]) return 5;
  return -1;
}
function aggregate(f) {
  // per group: evaluated, changed, nonzero; kept for the next state, kept incl. the observers, changed and kept
  const n = comps.length, a = {};
  for (const k of ['ev', 'ch', 'nz', 'keep', 'keepo', 'chkeep']) a[k] = new Uint32Array(n);
  if (f.counts) {
    let sum = 0;
    const have = Object.keys(a).filter(k => f.counts[k]);  // keep / keepo / chkeep only with the kept analysis on
    for (let i = 0; i < nodeComp.length; i++) {
      const c = nodeComp[i];
      for (const k of have) a[k][c] += f.counts[k][i];
      sum += f.counts.ev[i];
    }
    if (f.tick) { countChecks++; if (sum !== f.evaluated) countsOk = false; }
  }
  a.split = !!f.counts?.keep;  // with the kept analysis off, every gate counts as kept: no split is shown
  if (!a.split) for (let c = 0; c < n; c++) { a.keep[c] = a.keepo[c] = comps[c].gates; a.chkeep[c] = a.ch[c]; }
  return a;
}
export const pageErrors = [];  // failures while taking in or drawing a frame: shown by the pages, never silent
export function reportError(where, e) {
  pageErrors.push(`${where}: ${e?.message || e}`);
  if (pageErrors.length > 20) pageErrors.shift();
  console.error(where, e);
  status(`Error in ${where}: ${e?.message || e} (see the console)`);
}
function onFrame(f) {
  try { f.agg = aggregate(f); } catch (e) { reportError('the frame counts', e); f.agg = aggregate({...f, counts: null}); }
  f.pos = f.scalars.ctx_address;
  const role = roleOf(f);
  if (f.tick === 0) { colFrame = []; history = []; records = []; events = []; }
  if (role >= 0) colFrame[role] = f;
  if (f.tick) history.push({tick: f.tick, role, ch: f.agg.ch, chkeep: f.agg.chkeep, keep: f.agg.keep});
  records.push(...f.records); events.push(...f.events);
  if (f.done) done = true;
  latest = f;
  try { hooks.frame(f); } catch (e) { reportError('the page', e); }
}
// the frame a column / layer shows: phase role 0..5, or 'skill' (block 2 in inline delivery, finish in token)
export function phaseFrame(role) {
  if (role === 'skill') return runMode === 'token' ? colFrame[5] : colFrame[1 + CUT];
  return colFrame[role];
}
export function publicAnswer(owner = 0) {
  const ids = records.filter(r => r.owner === owner).map(r => r.token);
  const b = ids.lastIndexOf(T.PUBLISH);
  if (b < 0) return [];
  const e = ids.indexOf(T.RET, b);
  return e < 0 ? [] : ids.slice(b + 1, e);
}
// A token's name with the number it stands for: a codebook label decoded through the task's book (the books are the
// task's data, toy_data.json; the token itself is the circuit's). Number tokens (n13) already read as numbers.
export function withNumber(t) {
  const name = T.tokenName(t);
  if (t >= T.LABEL && t < T.V && data && (runBook === 0 || runBook === 1)) {
    const v = data.books[runBook].indexOf(t - T.LABEL);
    if (v >= 0) return `${name} (${v})`;
  }
  return name;
}
export function liveSummary(f) {  // window.__live, for headless checks
  return {tick: f.tick, done: f.done, error: f.error, answer: done ? publicAnswer() : null, countsOk, countChecks, records: records.length,
    pageErrors: pageErrors.slice()};
}

// ---------------------------------------------------------------------------------------------- worker messages and controls
worker.onmessage = e => {
  const m = e.data;
  if (m.type === 'status') status(m.text);
  else if (m.type === 'ready') {
    loaded = m.mode; loadingMode = null; pack = m.pack; info = m.info;
    comps = pack.components; compIndex = Object.fromEntries(comps.map((c, i) => [c.name, i]));
    nodeComp = Uint16Array.from(pack.nodes, n => n.c);
    const first = comps.map(() => Infinity); pack.nodes.forEach((n, i) => { if (n.gates) first[n.c] = Math.min(first[n.c], i); });
    order = comps.map((c, i) => i).filter(i => comps[i].gates).sort((a, b) => first[a] - first[b]);
    if ($('keptOn') && !$('keptOn').checked) worker.postMessage({type: 'kept', on: false});
    hooks.ready();
    status(`Ready: ${loaded} archive, ${info.gates.toLocaleString()} gates, ${comps.length} provenance groups, ${pack.nodes.length} source nodes; loaded in ${info.seconds.toFixed(1)} s.`);
    setButtons();
    if (autostart) { autostart = false; loadTask(); if (q.get('play')) play(); }
  } else if (m.type === 'frame') onFrame(m.frame);
  else if (m.type === 'started') { started = true; done = false; setButtons(); }
  else if (m.type === 'idle') { running = false; if (m.done) done = true; setButtons(); hooks.idle();
    if (done) status(`Done at tick ${latest?.tick}: ${records.length} tokens.`); }
  else if (m.type === 'error') { status('Error: ' + m.text); loadingMode = null; running = false; setButtons(); }
};
function ensureLoaded() {
  const mode = $('mode').value;
  if (loaded === mode || loadingMode === mode) return;
  loadingMode = mode; loaded = null; started = false; setButtons();
  worker.postMessage({type: 'load', mode});
}
function loadTask() {
  const t = readTask();
  if (problems(t)) return status(problems(t));
  task = +$('delta').value ? null : t; runPrompt = T.prompt(t); runMode = loaded; runBook = t[3];
  started = false; done = false; running = false; countsOk = true; countChecks = 0;
  hooks.reset();
  worker.postMessage({type: 'start', prompt: runPrompt, limit: info.meta.capacity, delta: parseInt($('delta').value, 10) || 0});
  status(`Loaded ${t[0]} ${t.slice(1).join(' ')} (${runPrompt.length} prompt tokens). Step or play.`);
}
function play() {
  if (running) { worker.postMessage({type: 'pause'}); return; }
  running = true; setButtons();
  worker.postMessage({type: 'play', tps: +$('speed').value});
}
function stepUntil(until) { worker.postMessage({type: 'step', until}); }

const q = new URLSearchParams(location.search);
let autostart = !!q.get('task') || !q.has('manual');
// ?task=delegate,4,9,0&mode=token&play=1&speed=20 presets the builder (and plays); the 2D / 3D links keep the query
export async function start() {
  $('reset').onclick = loadTask;
  $('step').onclick = () => stepUntil('tick');
  $('steptok').onclick = () => stepUntil('token');
  $('end').onclick = () => { running = true; setButtons(); worker.postMessage({type: 'step', until: 'end'}); };
  $('play').onclick = play;
  $('speed').oninput = () => { $('speedv').textContent = $('speed').value + '/s'; worker.postMessage({type: 'speed', tps: +$('speed').value}); };
  for (const id of ['kind', 'a', 'b', 'c', 'd', 'book', 'delta']) $(id).addEventListener('input', refreshBuilder);
  $('mode').addEventListener('input', () => { ensureLoaded(); refreshBuilder(); });
  if ($('keptOn')) $('keptOn').onchange = () => worker.postMessage({type: 'kept', on: $('keptOn').checked});
  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === ' ') { e.preventDefault(); if (!$('play').disabled) play(); }
    else if (e.key === '.' && !$('step').disabled) stepUntil('tick');
    else if (e.key === ',' && !$('steptok').disabled) stepUntil('token');
  });
  const other = $('otherView');
  if (other) other.href = other.getAttribute('href').split('?')[0] + location.search;
  data = await (await fetch('toy_data.json')).json();
  if (q.get('task')) {
    const [kind, ...n] = q.get('task').split(',');
    $('kind').value = kind; ['a', 'b', 'book', 'c', 'd'].forEach((k, i) => { if (n[i] != null) $(k).value = n[i]; });
  } else { $('kind').value = 'delegate'; }
  if (q.get('mode')) $('mode').value = q.get('mode');
  if (q.get('speed')) { $('speed').value = q.get('speed'); $('speedv').textContent = q.get('speed') + '/s'; }
  refreshBuilder(); ensureLoaded();
}
