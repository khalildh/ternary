// The live viewer's page: the task builder, the controls, and the panels drawn from the worker's frames.
// Every number shown comes from a frame (copies of the executor's memory, int64 as BigInt64Array). The page only
// scales values for color, sorts the logits, and sums the per-node counts into their provenance groups.
import * as T from './toy.js';

const $ = id => document.getElementById(id);
const worker = new Worker('./worker.js', {type: 'module'});
const ROLES = ['begin', 'block 1', 'block 2', 'block 3', 'block 4', 'finish'];
const CUT = 1;  // the inline skill runs in block CUT + 1 = 2 and is added before block 3
let data = null, pack = null, info = null, loaded = null, loadingMode = null;
let running = false, done = false, started = false, latest = null, dirty = false;
let comps = [], compIndex = {}, order = [], nodeComp = null, colFrame = [], history = [], records = [], events = [];
let prevRegs = null, selected = null, countsOk = true, countChecks = 0, task = null, runPrompt = null, runMode = null;

// ---------------------------------------------------------------------------------------------- colors
const probe = document.createElement('canvas').getContext('2d');
const css = name => { probe.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888'; return probe.fillStyle; };
const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
let C = {};
function colors() {
  for (const k of ['pos', 'neg', 'zero', 'cur', 'learned', 'model', 'compiled', 'skill', 'ink', 'panel']) C[k] = rgb(css('--' + k));
}
const mix = (a, b, t) => [0, 1, 2].map(i => Math.round(a[i] + (b[i] - a[i]) * t));
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { colors(); dirty = true; });

// ---------------------------------------------------------------------------------------------- exact helpers
const absBig = x => x < 0n ? -x : x;
function maxAbs(a) { let m = 0n; for (const x of a) { const y = absBig(x); if (y > m) m = y; } return m; }
const ratio = (x, m) => m === 0n ? 0 : Number(x) / Number(m);  // for color only

// ---------------------------------------------------------------------------------------------- the task builder
function readTask() {
  const kind = $('kind').value, v = k => Math.max(0, Math.min(30, parseInt($(k).value, 10) || 0)), book = +$('book').value;
  if (kind === 'siblings') return [kind, v('a'), v('b'), book, v('c'), v('d')];
  if (kind === 'chain') return [kind, v('a'), v('b'), book, v('c')];
  return [kind, v('a'), v('b'), book];
}
function problems(t) {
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
function status(text) { $('status').textContent = text; }

// ---------------------------------------------------------------------------------------------- the diagram
const ctxComps = n => n.startsWith('state.ctx_');
const COLUMNS = [
  {title: 'begin', role: 0, sub: 'choose token', boxes: [
    ['phase clock', ['phase']], ['controller read', ['actor.control_read']], ['clock decision', ['clock.decision']],
    ['controller', ['actor.control', 'actor.latch', 'actor.regs']], ['token memory t o j c', ['state.t', 'state.o', 'state.j', 'state.c']],
    ['context latch', ctxComps], ['embed', ['embed']], ['x ← embedding', ['state.x']]]},
  ...[1, 2].map(b => blockColumn(b)),
  {title: 'skill', role: 'skill', sub: 'compiled +', skill: true, boxes: [
    ['addition circuit', ['skill.add']], ['result port', ['skill.result_port']], ['projection', ['skill.projection']],
    ['observe', ['skill.observe']], ['inject into x', ['skill.inject']], ['pending token', ['skill.pending', 'state.pending']]]},
  ...[3, 4].map(b => blockColumn(b)),
  {title: 'finish', role: 5, sub: 'logits · commit', boxes: [
    ['final norm', ['final.norm']], ['unembed', ['unembed']], ['logits register', ['state.logits']], ['pending', ['state.pending']],
    ['at · regs · fault', ['state.at', 'state.regs', 'state.fault']], ['xlast · tlast', ['state.xlast', 'state.tlast']]]},
];
function blockColumn(b) {
  return {title: `block ${b}`, role: b, sub: b === 2 ? 'skill reads' : '', boxes: [
    ['weights select', n => n.startsWith('weights.')], ['attn norm', ['attn.norm']], ['qkv', ['attn.qkv']],
    ['RoPE q k · v', ['attn.rope_q', 'attn.rope_k', 'attn.v']], ['K/V quant', n => n.startsWith('kv.quant')],
    ['cache write', n => n === 'cache.address' || n.startsWith('cache.write')], ['cache read', n => n.startsWith('cache.read')],
    ['dots · scores', ['attn.dots', 'attn.scores']], ['region mask', ['attn.mask']], ['softmax', ['attn.softmax']],
    'HEADS', ['mix heads', ['attn.mix']], ['quant · O', ['attn.quant', 'attn.o']], ['residual +', ['attn.residual']],
    ['ffn norm', ['ffn.norm']], ['ffn xy', ['ffn.xy']], ['codes', ['ffn.codes']], ['pair', ['ffn.pair']],
    ['triadic cube', ['ffn.cube']], ['x ← block', ['state.x']]]};
}
let boxEls = [];  // {el, col, comps: [index], kind}
function buildDiagram() {
  const el = $('diagram'); el.innerHTML = ''; boxEls = [];
  COLUMNS.forEach((col, ci) => {
    const c = document.createElement('div');
    c.className = 'col' + (col.skill ? ' skillcol' : '');
    c.innerHTML = `<div class="colhead"><span>${col.title}</span><small>${col.sub}</small></div>`;
    for (const box of col.boxes) {
      if (box === 'HEADS') {
        const h = document.createElement('div'); h.className = 'heads';
        for (let i = 0; i < 4; i++) {
          const w = document.createElement('div');
          w.innerHTML = `<canvas width="160" height="1"></canvas>h${i}`;
          w.title = `head ${i}: its attention over the positions in this block (the probabilities' wires)`;
          h.appendChild(w);
        }
        c.appendChild(h); col.headsEl = h; continue;
      }
      const [label, sel] = box;
      const ix = comps.map((x, i) => i).filter(i => typeof sel === 'function' ? sel(comps[i].name) : sel.includes(comps[i].name));
      if (!ix.length) continue;
      const kinds = [...new Set(ix.map(i => comps[i].kind))];
      const b = document.createElement('div');
      b.className = `box k-${kinds.length === 1 ? kinds[0] : kinds.includes('learned') ? 'learned' : kinds[0]}`;
      b.innerHTML = `<span class="n"></span>${label}`;
      b.onclick = () => select(ix.length === 1 ? ix[0] : ix, label);
      c.appendChild(b);
      boxEls.push({el: b, col: ci, comps: ix, label, gates: ix.reduce((s, i) => s + comps[i].gates, 0)});
    }
    el.appendChild(c);
    col.el = c;
  });
}
function columnFrame(ci) {
  const col = COLUMNS[ci];
  if (col.role === 'skill') return runMode === 'token' ? colFrame[5] : colFrame[1 + CUT];
  return colFrame[col.role];
}
function drawDiagram(f) {
  const pos = f.scalars.ctx_address, role = roleOf(f);
  COLUMNS.forEach((col, ci) => {
    const cf = columnFrame(ci);
    const now = cf && cf.tick === f.tick && (col.role !== 'skill' || f.obs.block[CUT] || (runMode === 'token' && f.obs.finish[0]));
    col.el.classList.toggle('now', !!now && role >= 0);
    col.el.classList.toggle('stale', !cf || cf.pos !== pos);
    col.el.querySelector('small').textContent = cf ? `pos ${cf.pos} · t${cf.tick}` : (col.sub || '');
    if (col.headsEl) drawHeads(col.headsEl, cf);
  });
  for (const b of boxEls) {
    const cf = columnFrame(b.col);
    let ch = 0, ev = 0, nz = 0;
    if (cf) for (const i of b.comps) { ch += cf.agg.ch[i]; ev += cf.agg.ev[i]; nz += cf.agg.nz[i]; }
    const a = b.gates ? Math.sqrt(ch / b.gates) : 0;
    b.el.style.setProperty('--a', a.toFixed(3));
    b.el.classList.toggle('hot', a > 0.55);
    b.el.firstChild.textContent = ch ? ch.toLocaleString() : '';
    b.el.title = `${b.label}: ${b.comps.map(i => comps[i].name).join(', ')}\n${b.gates.toLocaleString()} gates; when this phase last ran` +
      (cf ? ` (tick ${cf.tick}, position ${cf.pos}): ${ev.toLocaleString()} evaluated, ${ch.toLocaleString()} changed, ${nz.toLocaleString()} nonzero` : ': not yet');
    b.el.classList.toggle('sel', !!selected && b.comps.some(i => selected.set.has(i)));
  }
}
function drawHeads(el, cf) {
  const cs = el.querySelectorAll('canvas');
  for (let h = 0; h < 4; h++) {
    const cv = cs[h], g = cv.getContext('2d'), n = 160;
    const img = g.createImageData(n, 1);
    const p = cf?.probes.probs, mask = cf?.values.mask;
    for (let i = 0; i < n; i++) {
      let c = C.zero;
      if (p && mask[i]) {
        const v = p[h * n + i];
        c = v === 32768n ? C.cur : v === 0n ? mix(C.zero, C.ink, 0.12) : mix(C.zero, C.pos, Math.sqrt(Number(v) / 32768));
      }
      img.data.set([...c, 255], 4 * i);
    }
    g.putImageData(img, 0, 0);
  }
}

// ---------------------------------------------------------------------------------------------- frames
function roleOf(f) {
  if (f.obs.begin[0]) return 0;
  const b = f.obs.block.indexOf(1);
  if (b >= 0) return 1 + b;
  if (f.obs.finish[0]) return 5;
  return -1;
}
function aggregate(f) {
  const n = comps.length, ch = new Uint32Array(n), ev = new Uint32Array(n), nz = new Uint32Array(n);
  if (f.counts) {
    let sum = 0;
    for (let i = 0; i < nodeComp.length; i++) {
      const c = nodeComp[i];
      ch[c] += f.counts.ch[i]; ev[c] += f.counts.ev[i]; nz[c] += f.counts.nz[i]; sum += f.counts.ev[i];
    }
    if (f.tick) { countChecks++; if (sum !== f.evaluated) countsOk = false; }
  }
  return {ch, ev, nz};
}
function onFrame(f) {
  f.agg = aggregate(f);
  f.pos = f.scalars.ctx_address;
  const role = roleOf(f);
  if (f.tick === 0) { colFrame = []; history = []; records = []; events = []; prevRegs = null; resizeTimeline(); }
  if (role >= 0) colFrame[role] = f;
  if (f.tick) history.push({tick: f.tick, role, ch: f.agg.ch});
  records.push(...f.records); events.push(...f.events);
  if (f.tick) drawTimelineColumn(f);
  if (f.done) { done = true; }
  latest = f; dirty = true;
}
function render() {
  requestAnimationFrame(render);
  if (!dirty || !latest || !pack) return;
  dirty = false;
  const f = latest;
  const role = roleOf(f);
  $('clock').textContent = `tick ${f.tick} · position ${f.pos} · ${role >= 0 ? ROLES[role] : f.tick ? 'idle' : 'loaded'} · ` +
    `${f.evaluated.toLocaleString()} of ${f.gates.toLocaleString()} gates recomputed`;
  drawDiagram(f); drawStream(f); drawPaths(f); drawStrips(f); drawAttention(f); drawLogits(f); drawSkill(f); drawRegs(f);
  drawBanks(f); drawGroups(f); drawAbout(f);
  window.__live = {tick: f.tick, done: f.done, error: f.error, answer: done ? publicAnswer() : null, countsOk, countChecks, records: records.length};
}

// ---------------------------------------------------------------------------------------------- token stream
function publicAnswer(owner = 0) {
  const ids = records.filter(r => r.owner === owner).map(r => r.token);
  const b = ids.lastIndexOf(T.PUBLISH);
  if (b < 0) return [];
  const e = ids.indexOf(T.RET, b);
  return e < 0 ? [] : ids.slice(b + 1, e);
}
function drawStream(f) {
  const el = $('stream'), t = f.values.t, o = f.values.o, n = f.tick ? Math.max(f.scalars.at, f.scalars.ctx_address + 1) : 0;
  const byAt = new Map(records.map(r => [r.at, r])), fired = new Map(events.map(e => [e.at, e]));
  let html = '', owner = null, open = false;
  for (let i = 0; i < Math.min(n, 160); i++) {
    const r = byAt.get(i), own = Number(o[i]);
    if (own !== owner) {
      if (open) html += '</div></div>';
      owner = own;
      const d = Math.min(2, r ? r.depth : Number(f.values.ctx_before[0]));
      html += `<div class="region d${d}"><div class="rhead">actor ${own} · ${['root', 'child', 'grandchild'][d]}</div><div class="toks">`;
      open = true;
    }
    const kind = i < runPrompt.length ? 'prompt' : !r ? '' : r.skill_forced ? 'skill' : r.forced ? 'forced' : 'model';
    const now = i === f.scalars.ctx_address && !r ? ' now' : '';
    html += `<span class="tok ${kind}${now}" title="position ${i} · actor ${own}${r ? ` · local ${r.local} · tick ${r.tick}` : ' · being computed'}">${T.tokenName(Number(t[i]))}</span>`;
    const ev = fired.get(i);
    if (ev && ev.owner === own) html += `<span class="firing" title="tick ${ev.tick}">+ = ${ev.result}${ev.delivered !== ev.result ? ' → ' + ev.delivered : ''}</span>`;
  }
  if (open) html += '</div></div>';
  el.innerHTML = html || `<span class="note">${runPrompt ? 'prompt ' + runPrompt.map(T.tokenName).join(' ') + ': step to write it into token memory' : 'Load a task.'}</span>`;
  if (done) {
    const ans = publicAnswer(), exp = task ? T.teacher(task, runMode, data.books).answer : null;
    const same = exp && ans.length === exp.length && ans.every((x, i) => x === exp[i]);
    $('answer').innerHTML = f.error ? `<span class="bad">${f.error}</span>` :
      `Answer <b class="mono">${ans.map(T.tokenName).join(' ') || '(none)'}</b>` + (exp && !(+$('delta').value) ?
        (same ? ' <span class="ok">= the expected answer</span>' : ` <span class="bad">expected ${exp.map(T.tokenName).join(' ')}</span>`) : '');
  } else $('answer').innerHTML = '';
}

// ---------------------------------------------------------------------------------------------- code paths
const GH = () => `https://github.com/khalildh/ternary/blob/${pack.source_commit || 'main'}/${pack.source}`;
function drawPaths(f) {
  const role = roleOf(f), dec = $('decision');
  const s = f.scalars;
  const src = s.ctx_from_prompt ? 'a prompt token, forced' : s.ctx_skill_forced ? "the compiled skill's result, forced" :
    s.ctx_forced ? 'a controller copy, forced (question into a child, or a result back to the parent)' :
    s.ctx_from_model ? `the model's choice: argmax of the logits (${T.tokenName(s.ctx_argmax)})` : 'none';
  let html = f.tick ? `<div class="decision">${role === 0 ? '<b>now</b> ' : ''}position <b>${s.ctx_address}</b> (actor ${s.ctx_owner}, local ${s.ctx_local}): token <b>${T.tokenName(s.ctx_token)}</b>, ${src}. ` +
    `<span class="mono"><a href="${GH()}#L64" target="_blank">L64 clock.decision</a> · <a href="${GH()}#L74" target="_blank">L74 controller</a></span>` +
    (s.ctx_bad_copy || s.ctx_bad_prompt || s.ctx_fault ? ' <span class="bad">fault flag set</span>' : '') + '</div>' : '';
  for (const ev of f.events) html += `<div class="decision" style="background:var(--skillbg)">compiled addition fired for actor ${ev.owner} at position ${ev.at}: ` +
    `<b>${ev.result}</b>${ev.delivered !== ev.result ? `, delivered <b>${ev.delivered}</b>` : ''} (${ev.delivery}) · <a href="${GH()}#L79" target="_blank" class="mono">L79 skill.add</a></div>`;
  dec.innerHTML = html;
  if (!f.counts) { $('paths').innerHTML = ''; return; }
  const only = $('onlyCompiled').checked, lines = new Map();
  pack.nodes.forEach((n, i) => {
    const ch = f.counts.ch[i];
    if (!ch || (only && n.kind !== 'compiled' && !(selected && selected.set.has(n.c)))) return;
    if (selected && !selected.set.has(n.c)) return;
    const key = n.line || ('c' + n.c);
    const e = lines.get(key) || {line: n.line, ch: 0, comps: new Set(), kinds: new Set(), subs: new Set()};
    e.ch += ch; e.comps.add(comps[n.c].name); e.kinds.add(n.kind); if (n.sub) e.subs.add(n.sub.split('/')[0]);
    lines.set(key, e);
  });
  const rows = [...lines.values()].sort((a, b) => b.ch - a.ch).slice(0, 60);
  $('paths').innerHTML = (selected ? `<div class="note">filtered to ${selected.label} · <a href="#" id="clearSel">clear</a></div>` : '') +
    (rows.map(e => `<div class="path"><a href="${GH()}#L${e.line}" target="_blank">L${e.line || '?'}</a>` +
      `<span class="k k-${[...e.kinds][0]}"><code>${esc(pack.lines[e.line] ?? '').trim()}</code><span class="who">${[...e.comps].join(', ')}` +
      `${e.subs.size ? ' · ' + [...e.subs].slice(0, 3).join(', ') : ''}</span></span><span class="num mono" style="text-align:right">${e.ch.toLocaleString()}</span></div>`).join('') ||
      '<div class="note">no gates of this kind changed this microtick</div>');
  const c = $('clearSel'); if (c) c.onclick = ev => { ev.preventDefault(); selected = null; dirty = true; };
}
const esc = s => s.replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
function select(ix, label) {
  const set = new Set(Array.isArray(ix) ? ix : [ix]);
  selected = selected && selected.label === label ? null : {set, label};
  if (selected) $('onlyCompiled').checked = false;
  dirty = true;
}

// ---------------------------------------------------------------------------------------------- value strips
let stripRows = [];
function strip(name, values, meta, old = false) { stripRows.push({name, values, meta, old}); }
function drawStrips(f) {
  stripRows = [];
  const lastBlock = [4, 3, 2, 1].map(b => colFrame[b]).filter(Boolean).sort((a, b) => b.tick - a.tick)[0];
  const b0 = colFrame[0];
  if (b0) strip('embedding', b0.probes.embedded, `begin · pos ${b0.pos} · t${b0.tick}`, b0.pos !== f.pos);
  for (let b = 1; b <= 4; b++) {
    const cf = colFrame[b];
    if (cf) strip(`x after block ${b}`, cf.values.block_residual, `block ${b} · pos ${cf.pos} · t${cf.tick}`, cf.pos !== f.pos);
    if (b === 2 && cf && cf.probes.skill_delta) strip('skill Δ (inline)', cf.probes.skill_delta, `block 2 · pos ${cf.pos}`, cf.pos !== f.pos);
  }
  strip('x (state)', f.values.x, `state now · t${f.tick}`);
  if (lastBlock) {
    const m = `block ${roleOf(lastBlock)} · pos ${lastBlock.pos} · t${lastBlock.tick}`, old = lastBlock.pos !== f.pos;
    for (const [k, lab] of [['h', 'attn norm codes'], ['q', 'q (RoPE)'], ['k', 'k (RoPE)'], ['v', 'v'], ['attended', 'heads mixed (4×32)'],
      ['projected', 'attn out (O)'], ['xm', 'x + attn'], ['pp', 'ffn xy (16)'], ['codes', 'ffn codes (16)'], ['pair', 'ffn pairs (64)'], ['ffn_out', 'ffn out (cube)']])
      if (lastBlock.probes[k]) strip(lab, lastBlock.probes[k], m, old);
  }
  strip('logits (register)', f.values.logits, `state now · t${f.tick}`);
  const el = $('strips');
  if (el.children.length !== stripRows.length) {
    el.innerHTML = stripRows.map(() => '<div class="strip"><span class="lab"></span><canvas height="1"></canvas><span class="rng"></span></div>').join('');
    [...el.children].forEach((row, i) => {
      const cv = row.querySelector('canvas');
      cv.onmousemove = e => {
        const r = stripRows[i]; if (!r) return;
        const j = Math.min(r.values.length - 1, Math.floor((e.offsetX / cv.clientWidth) * r.values.length));
        const extra = r.name.startsWith('heads') ? ` (head ${j >> 5}, dim ${j & 31})` : r.name.startsWith('logits') ? ` (${T.tokenName(j)})` : '';
        $('readout').textContent = `${r.name}[${j}]${extra} = ${r.values[j].toString()}   · ${r.meta}`;
      };
    });
  }
  stripRows.forEach((r, i) => {
    const row = el.children[i], cv = row.querySelector('canvas'), n = r.values.length, m = maxAbs(r.values);
    row.classList.toggle('old', r.old);
    row.querySelector('.lab').textContent = r.name; row.querySelector('.lab').title = r.meta;
    row.querySelector('.rng').textContent = '±' + m.toString();
    if (cv.width !== n) cv.width = n;
    const g = cv.getContext('2d'), img = g.createImageData(n, 1);
    for (let j = 0; j < n; j++) {
      const t = ratio(r.values[j], m);
      img.data.set([...(t >= 0 ? mix(C.zero, C.pos, Math.sqrt(t)) : mix(C.zero, C.neg, Math.sqrt(-t))), 255], 4 * j);
    }
    g.putImageData(img, 0, 0);
  });
}

// ---------------------------------------------------------------------------------------------- attention
let attnShown = null;
function drawAttention(f) {
  const lastBlock = [1, 2, 3, 4].map(b => colFrame[b]).filter(Boolean).sort((a, b) => b.tick - a.tick)[0];
  const cv = $('attnc');
  const n = Math.max(8, Math.min(160, Math.max(f.scalars.at, f.pos + 1)));
  if (cv.width !== n) cv.width = n;
  cv.style.height = Math.min(110, 5 * Math.max(10, Math.floor(cv.clientWidth / n))) + 'px';
  const g = cv.getContext('2d'), img = g.createImageData(n, 5);
  attnShown = lastBlock;
  for (let h = 0; h < 5; h++) for (let i = 0; i < n; i++) {
    let c = C.zero;
    if (lastBlock) {
      if (h < 4) {
        const v = lastBlock.probes.probs[h * 160 + i];
        if (lastBlock.values.mask[i]) c = v === 32768n ? C.cur : v === 0n ? C.zero : mix(C.zero, C.pos, Math.sqrt(Number(v) / 32768));
      } else c = lastBlock.values.mask[i] ? mix(C.zero, C.compiled, 0.7) : C.zero;
    }
    img.data.set([...c, 255], 4 * (h * n + i));
  }
  g.putImageData(img, 0, 0);
  cv.onmousemove = e => {
    const lb = attnShown; if (!lb) return;
    const i = Math.min(n - 1, Math.floor(e.offsetX / cv.clientWidth * n)), h = Math.min(4, Math.floor(e.offsetY / cv.clientHeight * 5));
    const tok = T.tokenName(Number(f.values.t[i]));
    if (h === 4) $('readout').textContent = `region mask[${i}] (${tok}) = ${lb.values.mask[i].toString()}   · block ${roleOf(lb)}, pos ${lb.pos}`;
    else {
      const v = lb.probes.probs[h * 160 + i], s = lb.probes.scores[h * 160 + i];
      $('readout').textContent = `head ${h} → position ${i} (${tok}): p = ${v.toString()} / 32768${v === 32768n ? ' (exactly 1)' : v === 0n ? ' (exactly 0)' : ''}` +
        `, score ${lb.values.mask[i] ? s.toString() : 'masked'}   · block ${roleOf(lb)}, pos ${lb.pos}, tick ${lb.tick}`;
    }
  };
}

// ---------------------------------------------------------------------------------------------- logits, skill, registers
function drawLogits(f) {
  const l = f.values.logits, idx = [...l.keys()].sort((a, b) => (l[b] > l[a] ? 1 : l[b] < l[a] ? -1 : a - b)).slice(0, 8);
  const top = l[idx[0]], low = l[idx[idx.length - 1]];
  $('logits').innerHTML = idx.map((i, k) => `<div class="logit${k === 0 ? ' top' : ''}"><span class="mono">${T.tokenName(i)}</span>` +
    `<div class="b" style="width:${top === low ? 100 : (8 + 92 * ratio(l[i] - low, top - low)).toFixed(1)}%"></div><span class="mono" style="text-align:right">${l[i].toString()}</span></div>`).join('') +
    `<div class="note" style="margin-top:3px">the logits register (written at finish); the clock takes its argmax at the next begin</div>`;
}
function drawSkill(f) {
  const s = f.values.skill, y = s.slice(4), hot = y.findIndex(v => v !== 0n);
  const cells = [...y].map((v, i) => `<span style="display:inline-block;width:7px;height:12px;margin-right:1px;border-radius:1px;background:${v ? 'var(--skill)' : 'var(--zero)'}" title="y${i} = ${v}"></span>`).join('');
  $('skill').innerHTML = `<div class="mono" style="font-size:11.5px">valid ${s[0]} · sum ${s[1]} · delivered ${s[2]} · token ${T.tokenName(Number(s[3]))}</div>` +
    `<div style="margin-top:2px">${cells}</div><div class="note">one-hot result y0..y30${hot >= 0 ? ` (y${hot})` : ''}; ${runMode === 'inline' ? 'computed at block 2, added to x before block 3' : 'computed at finish, forced as the next token'}</div>`;
}
function drawRegs(f) {
  const r = f.values.regs;
  $('regs').innerHTML = '<table>' + T.REGS.map((k, i) => `<tr class="${prevRegs && prevRegs[i] !== r[i] ? 'chg' : ''}"><th>${k}</th><td class="num">${r[i].toString()}</td></tr>`).join('') + '</table>';
  if (f.obs.finish[0] || !prevRegs) prevRegs = r;
}

// ---------------------------------------------------------------------------------------------- K/V banks
function drawBanks(f) {
  const el = $('banks');
  if (!el.children.length) el.innerHTML = [0, 1, 2, 3].map(b => `<div>bank ${b + 1} (block ${b + 1})<canvas width="160" height="8"></canvas></div>`).join('');
  const KS = f.values.KS, VS = f.values.VS, m = maxAbs(KS) > maxAbs(VS) ? maxAbs(KS) : maxAbs(VS);
  const wl = f.obs.block.indexOf(1), slot = f.values.slot.indexOf(1n);
  [...el.querySelectorAll('canvas')].forEach((cv, l) => {
    const g = cv.getContext('2d'), img = g.createImageData(160, 8);
    for (let row = 0; row < 8; row++) for (let n = 0; n < 160; n++) {
      const v = (row < 4 ? KS : VS)[(l * 160 + n) * 4 + (row & 3)];
      let c = v === 0n ? C.zero : mix(C.zero, row < 4 ? C.learned : C.model, 0.25 + 0.75 * Math.sqrt(ratio(absBig(v), m)));
      if (l === wl && n === slot) c = C.cur;
      img.data.set([...c, 255], 4 * (row * 160 + n));
    }
    g.putImageData(img, 0, 0);
    cv.onmousemove = e => {
      const n = Math.min(159, Math.floor(e.offsetX / cv.clientWidth * 160)), row = Math.min(7, Math.floor(e.offsetY / cv.clientHeight * 8));
      const v = (row < 4 ? latest.values.KS : latest.values.VS)[(l * 160 + n) * 4 + (row & 3)];
      $('readout').textContent = `${row < 4 ? 'KS' : 'VS'}[${l}, ${n}, ${row & 3}] = ${v.toString()}   (bank ${l + 1}, slot ${n}, head ${row & 3}; ${T.tokenName(Number(latest.values.t[n]))})`;
    };
  });
}

// ---------------------------------------------------------------------------------------------- groups and the timeline
function drawGroups(f) {
  const el = $('groups');
  if (el.children.length !== order.length) {
    el.innerHTML = order.map(i => `<div class="grp k-${comps[i].kind}" data-c="${i}"><span class="nm" title="${comps[i].name} (${comps[i].kind})">${comps[i].name}</span>` +
      `<span class="bars"><i class="ev"></i><i class="ch"></i><i class="nz"></i></span><span class="num"></span></div>`).join('');
    for (const row of el.children) row.onclick = () => select(+row.dataset.c, comps[+row.dataset.c].name);
  }
  [...el.children].forEach((row, k) => {
    const i = order[k], g = comps[i].gates || 1, a = f.agg;
    const [ev, ch, nz] = row.querySelectorAll('i');
    ev.style.width = (100 * a.ev[i] / g) + '%'; ch.style.width = (100 * a.ch[i] / g) + '%'; nz.style.width = (100 * a.nz[i] / g) + '%';
    row.querySelector('.num').textContent = `${a.ch[i].toLocaleString()} / ${comps[i].gates.toLocaleString()}`;
    row.style.outline = selected && selected.set.has(i) ? '1px solid var(--accent)' : '';
  });
}
const TL_W = 2, TL_H = 3;
function resizeTimeline() {
  const cv = $('timeline'), cap = (info?.meta.capacity ?? 160) * 6 + 2;
  cv.width = cap * TL_W; cv.height = order.length * TL_H;
  cv.style.width = cv.width + 'px'; cv.style.height = cv.height + 'px';
  const g = cv.getContext('2d'); g.fillStyle = `rgb(${C.zero})`; g.fillRect(0, 0, cv.width, cv.height);
}
function drawTimelineColumn(f) {
  const cv = $('timeline'), g = cv.getContext('2d'), x = f.tick * TL_W;
  order.forEach((i, k) => {
    const a = Math.sqrt(f.agg.ch[i] / (comps[i].gates || 1));
    g.fillStyle = `rgb(${mix(C.zero, C[comps[i].kind], a)})`;
    g.fillRect(x, k * TL_H, TL_W, TL_H);
  });
  const wrap = $('timelineWrap');
  if (running && x > wrap.scrollLeft + wrap.clientWidth - 40) wrap.scrollLeft = x - wrap.clientWidth + 80;
}
$('timeline').onmousemove = e => {
  const t = Math.floor(e.offsetX / TL_W), k = Math.floor(e.offsetY / TL_H), h = history[t - 1], i = order[k];
  if (!h || i == null) return;
  $('tlLegend').textContent = `tick ${t} (${h.role >= 0 ? ROLES[h.role] : 'idle'}): ${comps[i].name} (${comps[i].kind}) ${h.ch[i].toLocaleString()} of ${comps[i].gates.toLocaleString()} gates changed`;
};

function drawAbout(f) {
  $('about').innerHTML = `<b>Exactness.</b> Archive <code>${loaded}.npz</code> SHA-256 <code>${info.sha256.slice(0, 16)}…</code> checked against the manifest;
    the provenance labels are of program <code>${info.programSha256.slice(0, 16)}…</code> (rebuilt and hash-checked by prepare.py).
    Every value shown is read from the executor's memory after the microtick: state ports, observers, or probe wires taken from the
    lowering. In this page so far: <span class="${countsOk ? 'ok' : 'bad'}">${countsOk ? '✓' : '✗'} the per-node counts summed to the executor's
    evaluated count on ${countChecks} microticks</span>. Offline, <code>space/reglu_live/check_live.py</code> checks that this page's code gives the
    packed CPU reference's state and observer SHA-256 at every microtick, with the counters on and off.`;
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
    colors(); buildDiagram(); $('groups').innerHTML = ''; $('banks').innerHTML = '';
    status(`Ready: ${loaded} archive, ${info.gates.toLocaleString()} gates, ${comps.length} provenance groups, ${pack.nodes.length} source nodes; loaded in ${info.seconds.toFixed(1)} s.`);
    setButtons();
    if (autostart) { autostart = false; loadTask(); if (q.get('play')) play(); }
  } else if (m.type === 'frame') onFrame(m.frame);
  else if (m.type === 'started') { started = true; done = false; setButtons(); }
  else if (m.type === 'idle') { running = false; if (m.done) done = true; setButtons(); dirty = true;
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
  task = +$('delta').value ? null : t; runPrompt = T.prompt(t); runMode = loaded;
  started = false; done = false; running = false; countsOk = true; countChecks = 0; selected = null;
  worker.postMessage({type: 'start', prompt: runPrompt, limit: info.meta.capacity, delta: parseInt($('delta').value, 10) || 0});
  status(`Loaded ${t[0]} ${t.slice(1).join(' ')} (${runPrompt.length} prompt tokens). Step or play.`);
}
function play() {
  if (running) { worker.postMessage({type: 'pause'}); return; }
  running = true; setButtons();
  worker.postMessage({type: 'play', tps: +$('speed').value});
}
function stepUntil(until) { worker.postMessage({type: 'step', until}); }
$('reset').onclick = loadTask;
$('step').onclick = () => stepUntil('tick');
$('steptok').onclick = () => stepUntil('token');
$('end').onclick = () => { running = true; setButtons(); worker.postMessage({type: 'step', until: 'end'}); };
$('play').onclick = play;
$('speed').oninput = () => { $('speedv').textContent = $('speed').value + '/s'; worker.postMessage({type: 'speed', tps: +$('speed').value}); };
$('onlyCompiled').onchange = () => { dirty = true; };
for (const id of ['kind', 'a', 'b', 'c', 'd', 'book', 'delta']) $(id).addEventListener('input', refreshBuilder);
$('mode').addEventListener('input', () => { ensureLoaded(); refreshBuilder(); });
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === ' ') { e.preventDefault(); if (!$('play').disabled) play(); }
  else if (e.key === '.' && !$('step').disabled) stepUntil('tick');
  else if (e.key === ',' && !$('steptok').disabled) stepUntil('token');
});

// ?task=delegate,4,9,0&mode=token&play=1&speed=20 presets the builder (and plays)
const q = new URLSearchParams(location.search);
let autostart = !!q.get('task') || !q.has('manual');
data = await (await fetch('toy_data.json')).json();
if (q.get('task')) {
  const [kind, ...n] = q.get('task').split(',');
  $('kind').value = kind; ['a', 'b', 'book', 'c', 'd'].forEach((k, i) => { if (n[i] != null) $(k).value = n[i]; });
} else { $('kind').value = 'delegate'; }
if (q.get('mode')) $('mode').value = q.get('mode');
if (q.get('speed')) { $('speed').value = q.get('speed'); $('speedv').textContent = q.get('speed') + '/s'; }
colors(); refreshBuilder(); ensureLoaded(); render();
