// The live viewer's 3D page: the architecture as a 3D model driven by the same worker frames as the 2D page
// (session.js). Every cell's color, every bar and every arc comes from a frame (copies of the executor's memory, int64
// as BigInt64Array): values are scaled for color only, and the hover readout prints them exactly from BigInt.
//
// Layout (x: the token positions to the right of 0, the architecture tower to the left; y: up through the phases):
//   y 0          the token stream (160 positions, colored by actor region) and the region mask above it
//   y Y(0)       begin: the embedding (16x8 cells), the controller registers, the begin phase's gate groups
//   y Y(1..4)    blocks 1-4 (one shared gate set; each layer shows what it computed when its block last ran): the
//                residual after the block (the spine, 16x8), the 4 heads' mixed outputs (4 x 32), the FFN xy, codes and
//                pairs, the gate groups; to the right, the block's K/V bank (8 rows x 160 slots) and attention arcs
//                from the query position to its keys
//   y between 2 and 3   the compiled skill: its one-hot result (31) and its projection into the residual
//   top          finish: the gate groups and the logits register as bars
// One InstancedMesh holds every cell; a frame repaints only the segments whose source changed.
import * as THREE from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';
import * as T from './toy.js';
import {$, ROLES, CUT, hooks, start, roleOf, phaseFrame, liveSummary, withNumber, pack, info, loaded, done, latest, comps, colFrame,
  records, events, runPrompt, runMode} from './session.js';

const PX = 0.5, CELL = 0.42, Y = b => 1.8 + 3.2 * b, YSKILL = (Y(2) + Y(3)) / 2, YFIN = Y(4) + 3, YLOG = YFIN + 0.8;
const absBig = x => x < 0n ? -x : x;
function maxAbs(a) { let m = 0n; for (const x of a) { const y = absBig(x); if (y > m) m = y; } return m; }
const ratio = (x, m) => m === 0n ? 0 : Number(x) / Number(m);  // for color only

// ---------------------------------------------------------------------------------------------- colors
const C = {};
function colors() {
  const st = getComputedStyle(document.documentElement), c = new THREE.Color();
  for (const k of ['bg', 'ink', 'zero', 'pos', 'neg', 'cur', 'learned', 'model', 'compiled', 'skill', 'd0', 'd1', 'd2', 'line']) {
    c.setStyle(st.getPropertyValue('--' + k).trim() || '#888'); C[k] = c.getRGB({}, THREE.SRGBColorSpace);
  }
}
const mix = (a, b, t) => ({r: a.r + (b.r - a.r) * t, g: a.g + (b.g - a.g) * t, b: a.b + (b.b - a.b) * t});
const diverge = t => t >= 0 ? mix(C.zero, C.pos, Math.sqrt(Math.min(1, t))) : mix(C.zero, C.neg, Math.sqrt(Math.min(1, -t)));

// ---------------------------------------------------------------------------------------------- scene
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setPixelRatio(Math.min(2, devicePixelRatio));
stage.prepend(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 500);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(-20, 40, 30); scene.add(sun);
let needsRender = true;
controls.addEventListener('change', () => { needsRender = true; });
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); needsRender = true;
}
new ResizeObserver(resize).observe(stage);

// ---------------------------------------------------------------------------------------------- cells: segments of one InstancedMesh
let mesh = null, segs = [], arcs = [], frames = [], labels = [], beam = null, beamUntil = 0;
const COLOR = new THREE.Color(), MAT = new THREE.Matrix4(), V = new THREE.Vector3(), Q = new THREE.Quaternion(), S = new THREE.Vector3();
// seg: {name, start, count, at(i) -> [x,y,z], size, key(f) -> source identity, paint(f, i) -> color, describe(f, i), focus}
function seg(def) { def.start = segs.reduce((s, x) => s + x.count, 0); segs.push(def); return def; }
const grid = (n, w, x0, y, z0) => i => [x0 + (i % w) * CELL, y, z0 + Math.floor(i / w) * CELL];
const valueText = (name, a, i, extra = '') => a ? `${name}[${i}]${extra} = ${a[i].toString()}` : `${name}: not computed yet`;

const BLOCK_BOXES = [
  ['weights select', n => n.startsWith('weights.')], ['attn norm', ['attn.norm']], ['qkv', ['attn.qkv']],
  ['RoPE q k · v', ['attn.rope_q', 'attn.rope_k', 'attn.v']], ['K/V quant', n => n.startsWith('kv.quant')],
  ['cache write', n => n === 'cache.address' || n.startsWith('cache.write')], ['cache read', n => n.startsWith('cache.read')],
  ['dots · scores', ['attn.dots', 'attn.scores']], ['region mask', ['attn.mask']], ['softmax', ['attn.softmax']],
  ['mix heads', ['attn.mix']], ['quant · O', ['attn.quant', 'attn.o']], ['residual +', ['attn.residual']],
  ['ffn norm', ['ffn.norm']], ['ffn xy', ['ffn.xy']], ['codes', ['ffn.codes']], ['pair', ['ffn.pair']],
  ['triadic cube', ['ffn.cube']], ['x ← block', ['state.x']]];
const BEGIN_BOXES = [['phase clock', ['phase']], ['controller read', ['actor.control_read']], ['clock decision', ['clock.decision']],
  ['controller', ['actor.control', 'actor.latch', 'actor.regs']], ['token memory', ['state.t', 'state.o', 'state.j', 'state.c']],
  ['context latch', n => n.startsWith('state.ctx_')], ['embed', ['embed']], ['x ← embedding', ['state.x']]];
const SKILL_BOXES = [['addition circuit', ['skill.add']], ['result port', ['skill.result_port']], ['projection', ['skill.projection']],
  ['observe', ['skill.observe']], ['inject into x', ['skill.inject']], ['pending token', ['skill.pending', 'state.pending']]];
const FINISH_BOXES = [['final norm', ['final.norm']], ['unembed', ['unembed']], ['logits register', ['state.logits']],
  ['pending', ['state.pending']], ['at · regs · fault', ['state.at', 'state.regs', 'state.fault']], ['xlast · tlast', ['state.xlast', 'state.tlast']]];

function groupBoxes(name, role, y, boxes) {
  const resolved = boxes.map(([label, sel]) => {
    const ix = comps.map((c, i) => i).filter(i => typeof sel === 'function' ? sel(comps[i].name) : sel.includes(comps[i].name));
    const kinds = [...new Set(ix.map(i => comps[i].kind))];
    return {label, ix, kind: kinds.includes('learned') ? 'learned' : kinds[0], gates: ix.reduce((s, i) => s + comps[i].gates, 0)};
  }).filter(b => b.ix.length);
  // two bars per group: the gates kept for the next state (full hue; shade: how many changed) and the gates discarded by
  // a selector this tick (desaturated, behind it); heights are fractions of the group's gates
  const sums = cf => { const s = {ch: 0, ev: 0, nz: 0, keep: 0, keepo: 0, chkeep: 0}; if (cf.f) for (const c of cf.b.ix) for (const k in s) s[k] += cf.f.agg[k][c]; return s; };
  const at = i => sums({f: phaseFrame(role), b: resolved[i]});
  const describe = (f, i) => {
    const cf = phaseFrame(role), b = resolved[i], s = at(i), disc = b.gates - s.keep;
    const lines = [...new Set(pack.nodes.filter(n => b.ix.includes(n.c) && n.line).map(n => n.line))].slice(0, 4);
    return `${b.label} (${b.kind}): ${b.ix.map(c => comps[c].name).join(', ')}\n${b.gates.toLocaleString()} gates, all run every microtick; ` +
      (cf ? `at tick ${cf.tick} (position ${cf.pos}):\n  kept (can reach the next state): ${s.keep.toLocaleString()}, changed ${s.chkeep.toLocaleString()}` +
        `\n  discarded by a selector: ${disc.toLocaleString()}, changed ${(s.ch - s.chkeep).toLocaleString()}` +
        `\n  kept incl. the observers ${s.keepo.toLocaleString()}; recomputed ${s.ev.toLocaleString()}; nonzero ${s.nz.toLocaleString()}` : 'not run yet') +
      (lines.length ? `\n${pack.source} ` + lines.map(l => `L${l}: ${(pack.lines[l] || '').trim().slice(0, 70)}`).join('\n  ') : '');
  };
  const H = 1.6, ghost = k => mix(mix(C[k], {r: 0.56, g: 0.56, b: 0.54}, 0.62), C.zero, 0.15);
  seg({name: name + ' (kept)', count: resolved.length, size: [0.62, 1, 0.62], at: i => [-21 + i * 0.85, y - 0.2, -3.4],
    key: () => phaseFrame(role), focus: y, describe,
    height: (f, i) => { const b = resolved[i]; return phaseFrame(role) && b.gates ? 0.06 + H * at(i).keep / b.gates : 0.06; },
    paint(f, i) {
      const b = resolved[i], s = at(i);
      return mix(mix(C.zero, C[b.kind], 0.45), C[b.kind], Math.sqrt(s.chkeep / Math.max(1, s.keep)));
    }});
  seg({name: name + ' (discarded)', count: resolved.length, size: [0.62, 1, 0.62], at: i => [-21 + i * 0.85, y - 0.2, -4.15],
    key: () => phaseFrame(role), focus: y, describe,
    height: (f, i) => { const b = resolved[i]; return onlyKept || !phaseFrame(role) || !b.gates ? 0.001 : 0.06 + H * (b.gates - at(i).keep) / b.gates; },
    paint(f, i) {
      const b = resolved[i], s = at(i);
      return mix(ghost(b.kind), mix(C[b.kind], C.ink, 0.2), 0.5 * Math.sqrt((s.ch - s.chkeep) / Math.max(1, b.gates - s.keep)));
    }});
}
let onlyKept = false;
$('onlyKept').onchange = () => { onlyKept = $('onlyKept').checked; for (const s of segs) s.last = undefined; dirty = true; };

function build() {
  if (mesh) { scene.remove(mesh); mesh.dispose(); }
  for (const o of [...arcs.map(a => a.obj), ...frames.map(f => f.obj), ...labels, beam].filter(Boolean)) scene.remove(o);
  segs = []; arcs = []; frames = []; labels = [];
  const N = info.meta.capacity;
  // the token stream and the region mask
  seg({name: 'stream', count: N, size: [CELL, CELL, CELL], at: i => [i * PX, 0, 0], key: f => f, focus: 0,
    paint(f, i) {
      const n = f.tick ? Math.max(f.scalars.at, f.scalars.ctx_address + 1) : 0;
      if (i >= n) return C.zero;
      if (i === f.scalars.ctx_address && !doneAt.has(i)) return C.cur;
      const d = Math.min(2, depthAt.get(i) ?? 0), base = C['d' + d], own = Number(f.values.o[i]);
      return mix(base, C.ink, (own % 4) * 0.1 + (i < runPrompt.length ? 0.25 : 0));
    },
    describe: (f, i) => `token memory t[${i}] = ${f.values.t[i].toString()} (${T.tokenName(Number(f.values.t[i]))}), owner o[${i}] = ${f.values.o[i].toString()}, ` +
      `local j[${i}] = ${f.values.j[i].toString()}  · state ports t / o / j (compiled: the clock writes them at begin)`});
  seg({name: 'mask', count: N, size: [CELL, 0.08, CELL], at: i => [i * PX, 0.42, 0], key: f => f, focus: 0,
    paint: (f, i) => f.values.ctx_k[i] ? mix(C.zero, C.compiled, 0.8) : C.zero,
    describe: (f, i) => `region mask ctx_k[${i}] = ${f.values.ctx_k[i].toString()}  · state.ctx_k (compiled: the controller's region of actor ${f.scalars.ctx_owner})`});
  // begin layer
  seg({name: 'embedding', count: 128, size: [0.36, 0.14, 0.36], at: grid(128, 16, -8.5, Y(0), -1.5), key: () => phaseFrame(0), focus: Y(0),
    paint: (f, i) => { const a = phaseFrame(0)?.probes.embedded; return a ? diverge(scaled(a, i)) : C.zero; },
    describe: (f, i) => valueText('embedding', phaseFrame(0)?.probes.embedded, i) + `  · probe embed (learned, ${pack.source} L${pack.probes.embedded.line})`});
  seg({name: 'regs', count: 14, size: [0.42, 0.3, 0.42], at: i => [-8.5 + i * 0.5, Y(0), 2.0], key: f => f, focus: Y(0),
    paint: (f, i) => f.values.regs[i] ? mix(C.zero, C.compiled, 0.85) : mix(C.zero, C.compiled, 0.15),
    describe: (f, i) => `controller register ${T.REGS[i]} = ${f.values.regs[i].toString()}  · state.regs (compiled actor controller)`});
  groupBoxes('begin groups', 0, Y(0), BEGIN_BOXES);
  // blocks
  for (let b = 1; b <= 4; b++) {
    const y = Y(b), src = () => phaseFrame(b);
    seg({name: `block ${b} residual`, count: 128, size: [0.36, 0.2, 0.36], at: grid(128, 16, -8.5, y, -1.5), key: src, focus: y, block: b,
      paint: (f, i) => { const a = src()?.values.block_residual; return a ? diverge(scaled(a, i)) : C.zero; },
      describe: (f, i) => valueText(`x after block ${b}`, src()?.values.block_residual, i) + `  · observer block_residual (${runMode === 'inline' ? 'skill.inject' : 'ffn.cube'} output) at ${where(src())}`});
    seg({name: `block ${b} heads`, count: 128, size: [0.36, 0.14, 0.36], at: i => [-8.5 + (i >> 5) * 1.85 + (i & 3) * CELL, y, 2.0 + ((i & 31) >> 2) * CELL],
      key: src, focus: y, block: b,
      paint: (f, i) => { const a = src()?.probes.attended; return a ? diverge(scaled(a, i)) : C.zero; },
      describe: (f, i) => valueText(`head ${i >> 5} output`, src()?.probes.attended, i, ` (dim ${i & 31})`) + `  · probe attended (attn.mix, model, L${pack.probes.attended.line}) at ${where(src())}`});
    const ffn = [['pp', 16, 4, -18.4, 'ffn xy'], ['codes', 16, 4, -16.4, 'ffn codes'], ['pair', 64, 8, -14.4, 'ffn pairs']];
    for (const [k, n, w, x0, lab] of ffn) seg({name: `block ${b} ${lab}`, count: n, size: [0.36, 0.2, 0.36], at: grid(n, w, x0, y, -1.5), key: src, focus: y, block: b,
      paint: (f, i) => { const a = src()?.probes[k]; return a ? diverge(scaled(a, i)) : C.zero; },
      describe: (f, i) => valueText(lab, src()?.probes[k], i) + `  · probe ${k} (${pack.probes[k].component}, L${pack.probes[k].line}) at ${where(src())}`});
    // a bank changes only on its block's tick (and is repainted once after it, to clear the written-slot flash)
    seg({name: `bank ${b}`, count: 8 * N, size: [0.4, 0.1, 0.34], at: i => [(i % N) * PX, y, -1.1 - Math.floor(i / N) * CELL],
      key: f => f.obs.block[b - 1] || !f.tick ? f : `after ${src()?.tick}`, focus: y, block: b,
      paint(f, i) {
        const n = i % N, r = Math.floor(i / N), a = r < 4 ? f.values.KS : f.values.VS, v = a[((b - 1) * N + n) * 4 + (r & 3)];
        if (f.obs.block[b - 1] && f.values.slot[n] === 1n) return C.cur;
        return v === 0n ? C.zero : mix(C.zero, r < 4 ? C.learned : C.model, 0.3 + 0.7 * Math.sqrt(ratio(absBig(v), bankMax(f))));
      },
      describe(f, i) {
        const n = i % N, r = Math.floor(i / N), k = r < 4 ? 'KS' : 'VS';
        return `${k}[${b - 1}, ${n}, ${r & 3}] = ${(r < 4 ? f.values.KS : f.values.VS)[((b - 1) * N + n) * 4 + (r & 3)].toString()}  · bank ${b}, slot ${n}, head ${r & 3} (${T.tokenName(Number(f.values.t[n]))}); state.${k} (cache.write.${k}, compiled)`;
      }});
    groupBoxes(`block ${b} groups`, b, y, BLOCK_BOXES);
    arcs.push(makeArcs(b, N));
  }
  // skill
  seg({name: 'skill result', count: 31, size: [0.36, 0.3, 0.36], at: i => [-8.5 + i * 0.42, YSKILL, 2.0], key: () => phaseFrame('skill'), focus: YSKILL,
    paint: (f, i) => phaseFrame('skill')?.values.skill[4 + i] ? C.skill : mix(C.zero, C.skill, 0.12),
    describe: (f, i) => { const s = phaseFrame('skill')?.values.skill; return s ? `skill y${i} = ${s[4 + i].toString()} (valid ${s[0]}, sum ${s[1]}, delivered ${s[2]})  · observer skill (compiled skill.result_port, L86)` : 'skill: not run yet'; }});
  if (pack.probes.skill_delta) seg({name: 'skill projection', count: 128, size: [0.36, 0.1, 0.36], at: grid(128, 16, -8.5, YSKILL, -1.5), key: () => phaseFrame('skill'), focus: YSKILL,
    paint: (f, i) => { const a = phaseFrame('skill')?.probes.skill_delta; return a ? diverge(scaled(a, i)) : C.zero; },
    describe: (f, i) => valueText('skill Δ into x', phaseFrame('skill')?.probes.skill_delta, i) + `  · probe skill_delta (skill.projection, compiled, L${pack.probes.skill_delta.line})`});
  groupBoxes('skill groups', 'skill', YSKILL, SKILL_BOXES);
  // finish
  groupBoxes('finish groups', 5, YFIN, FINISH_BOXES);
  const logits = seg({name: 'logits', count: info.meta.vocabulary, size: [0.2, 1, 0.2], at: i => [-21 + i * 0.25, YLOG, 0], key: f => f, focus: YLOG,
    height(f, i) {  // the register's values, scaled between its min and max (for the bar only)
      const l = f.values.logits;
      if (l._range === undefined) l._range = [l.reduce((m, x) => x < m ? x : m, l[0]), l.reduce((m, x) => x > m ? x : m, l[0])];
      const [lo, hi] = l._range;
      return 0.08 + 3 * (hi === lo ? 0 : Number(l[i] - lo) / Number(hi - lo));
    },
    paint(f, i) { return i === argmax(f.values.logits) ? C.cur : mix(C.zero, C.learned, 0.85); },
    describe: (f, i) => `logits[${i}] (${T.tokenName(i)}) = ${f.values.logits[i].toString()}  · state.logits (unembed, learned; written at finish, argmax taken at the next begin)`});

  const geo = new THREE.BoxGeometry(1, 1, 1), mat = new THREE.MeshLambertMaterial({color: 0xffffff});
  const total = segs.reduce((s, x) => s + x.count, 0);
  mesh = new THREE.InstancedMesh(geo, mat, total);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * total), 3);
  mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
  for (const s of segs) for (let i = 0; i < s.count; i++) {
    const [x, y, z] = s.at(i);
    MAT.compose(V.set(x, y, z), Q, S.set(...s.size)); mesh.setMatrixAt(s.start + i, MAT);
    COLOR.setRGB(C.zero.r, C.zero.g, C.zero.b, THREE.SRGBColorSpace); mesh.setColorAt(s.start + i, COLOR);
  }
  mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  scene.add(mesh);
  // phase frames (outlines) and labels
  const layer = (role, y, x0, x1, z0, z1, text) => {
    const box = new THREE.Box3(new THREE.Vector3(x0, y - 0.35, z0), new THREE.Vector3(x1, y + 0.5, z1));
    const obj = new THREE.Box3Helper(box, 0x888888); scene.add(obj); frames.push({role, obj});
    label(text, x0 - 7.2, y + 0.1, -3.4);
  };
  layer(0, Y(0), -21.6, -1.6, -3.9, 5.5, 'begin');
  for (let b = 1; b <= 4; b++) layer(b, Y(b), -21.6, N * PX, -4.6, 5.5, `block ${b}`);
  layer('skill', YSKILL, -21.6, -1.6, -3.9, 2.6, 'skill');
  layer(5, YFIN, -21.6, -1.6, -3.9, 1, 'finish');
  label('token stream →', 0, -0.9, 0.6); label('logits', -21.5, YLOG + 1.6, 0.4);
  for (let b = 1; b <= 4; b++) label(`K/V bank ${b}`, N * PX + 1, Y(b), -2.5);
  for (const a of arcs) scene.add(a.obj);
  beam = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.25, Y(3) - Y(2), 12), new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0}));
  beam.position.set(-5.2, YSKILL, -0.1); scene.add(beam);
  for (const s of segs) s.last = undefined;
  focus('all');
  buildFocus();
}
// the scale of a vector for color: its max |value| (cached per array)
const maxes = new WeakMap();
function scaled(a, i) { let m = maxes.get(a); if (m === undefined) { m = maxAbs(a); maxes.set(a, m); } return ratio(a[i], m); }
function bankMax(f) { if (f._bank === undefined) { const k = maxAbs(f.values.KS), v = maxAbs(f.values.VS); f._bank = k > v ? k : v; } return f._bank; }
function argmax(l) { if (l._arg === undefined) { let j = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[j]) j = i; l._arg = j; } return l._arg; }
const where = cf => cf ? `tick ${cf.tick}, position ${cf.pos}` : 'not run yet';
function label(text, x, y, z) {
  const cv = document.createElement('canvas'), g = cv.getContext('2d'); cv.width = 512; cv.height = 64;
  g.font = '600 34px system-ui, sans-serif'; g.fillStyle = `rgb(${[C.ink.r, C.ink.g, C.ink.b].map(v => Math.round(255 * v))})`; g.fillText(text, 4, 44);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(cv), transparent: true, depthWrite: false}));
  sp.scale.set(6, 0.75, 1); sp.position.set(x + 3, y, z); sp.center.set(0, 0.5); scene.add(sp); labels.push(sp);
}

// ---------------------------------------------------------------------------------------------- attention arcs
const ARC = 8;
function makeArcs(b, N) {
  const n = 4 * N * ARC * 2, pos = new Float32Array(3 * n), col = new Float32Array(3 * n);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3).setUsage(THREE.DynamicDrawUsage));
  const obj = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({vertexColors: true, transparent: true, opacity: 0.85}));
  obj.frustumCulled = false;
  return {b, N, pos, col, geo, obj, last: undefined};
}
function paintArcs(a) {
  const cf = phaseFrame(a.b);
  if (cf === a.last) return false;
  a.last = cf;
  a.pos.fill(0); a.col.fill(0);
  if (cf) {
    const y = Y(a.b), q = cf.pos, p = cf.probes.probs, mask = cf.values.mask, faint = mix(C.bg, C.ink, 0.22);
    let k = 0;
    for (let h = 0; h < 4; h++) for (let i = 0; i < a.N; i++, k++) {
      if (!mask[i]) continue;
      const v = p[h * a.N + i], c = v === 32768n ? C.cur : v === 0n ? faint : mix(C.zero, C.pos, 0.35 + 0.65 * Math.sqrt(Number(v) / 32768));
      const x0 = q * PX, z0 = 0.25, x1 = i * PX, z1 = -1.1 - h * CELL, lift = 0.4 + 0.06 * Math.abs(q - i) + (v === 0n ? 0 : 0.5);
      for (let s = 0; s < ARC; s++) {
        for (let e = 0; e < 2; e++) {
          const t = (s + e) / ARC, o = 3 * ((k * ARC + s) * 2 + e);
          a.pos[o] = x0 + (x1 - x0) * t; a.pos[o + 1] = y + 0.12 + 4 * lift * t * (1 - t); a.pos[o + 2] = z0 + (z1 - z0) * t;
          a.col[o] = c.r; a.col[o + 1] = c.g; a.col[o + 2] = c.b;
        }
      }
    }
  }
  a.geo.attributes.position.needsUpdate = true; a.geo.attributes.color.needsUpdate = true;
  return true;
}

// ---------------------------------------------------------------------------------------------- per frame
let depthAt = new Map(), doneAt = new Set(), dirty = false, lastEventTick = -1;
let paintMs = 0, paints = 0;
function paint(f) {
  const t0 = performance.now();
  depthAt = new Map(records.map(r => [r.at, r.depth])); doneAt = new Set(records.map(r => r.at));
  if (f.tick) depthAt.set(f.scalars.ctx_address, depthAt.get(f.scalars.ctx_address) ?? Number(f.values.ctx_before[0]));
  const ic = mesh.instanceColor;
  ic.clearUpdateRanges();
  mesh.instanceMatrix.clearUpdateRanges();
  let touched = false;
  for (const s of segs) {
    const key = s.key(f);
    if (key === s.last) continue;                    // the source of this segment did not change: keep its colors
    s.last = key; touched = true;
    for (let i = 0; i < s.count; i++) {
      const c = s.paint(f, i);
      COLOR.setRGB(c.r, c.g, c.b, THREE.SRGBColorSpace); mesh.setColorAt(s.start + i, COLOR);
    }
    ic.addUpdateRange(3 * s.start, 3 * s.count);
    if (s.height) {                                  // bars: heights from the frame (logits, kept / discarded gates)
      for (let i = 0; i < s.count; i++) {
        const h = s.height(f, i), [x, y, z] = s.at(i);
        MAT.compose(V.set(x, y + h / 2, z), Q, S.set(s.size[0], h, s.size[2])); mesh.setMatrixAt(s.start + i, MAT);
      }
      mesh.instanceMatrix.addUpdateRange(16 * s.start, 16 * s.count); mesh.instanceMatrix.needsUpdate = true;
    }
  }
  if (touched) ic.needsUpdate = true;
  for (const a of arcs) paintArcs(a);
  const role = roleOf(f);
  for (const fr of frames) {
    const now = fr.role === role || (fr.role === 'skill' && (runMode === 'token' ? f.obs.finish[0] : f.obs.block[CUT]));
    fr.obj.material.color.setRGB(...(now ? [C.cur.r, C.cur.g, C.cur.b] : [C.line.r, C.line.g, C.line.b]), THREE.SRGBColorSpace);
  }
  if (f.events.length) { beamUntil = performance.now() + 1500; lastEventTick = f.tick; beam.material.color.setRGB(C.skill.r, C.skill.g, C.skill.b, THREE.SRGBColorSpace); }
  $('clock').textContent = `tick ${f.tick} · position ${f.pos} · ${role >= 0 ? ROLES[role] : f.tick ? 'idle' : 'loaded'} · ` +
    `${f.evaluated.toLocaleString()} of ${f.gates.toLocaleString()} gates recomputed`;
  drawEvents(f);
  needsRender = true;
  paintMs += performance.now() - t0; paints++;
  window.__live = {...liveSummary(f), view: '3d', instances: mesh.count, paintMsMean: paintMs / paints};
}
function drawEvents(f) {
  const s = f.scalars;
  const src = s.ctx_from_prompt ? 'prompt token' : s.ctx_skill_forced ? 'skill result, forced' : s.ctx_forced ? 'controller copy, forced' :
    s.ctx_from_model ? `model's argmax (${T.tokenName(s.ctx_argmax)})` : '';
  const ev = events.slice(-3).reverse().map(e => `<div style="color:var(--skill)">tick ${e.tick}: skill fired for actor ${e.owner} at ${e.at}: <b>${e.result}</b>${e.delivered !== e.result ? ` → ${e.delivered}` : ''}</div>`).join('');
  let ans = '';
  if (done) ans = `<div>answer <b class="mono">${(liveSummary(f).answer || []).map(withNumber).join(' ') || '(none)'}</b></div>`;
  $('events').innerHTML = (f.tick ? `<div>position <b>${s.ctx_address}</b> (actor ${s.ctx_owner}): <b class="mono">${withNumber(s.ctx_token)}</b> · ${src}</div>` : '') + ev + ans;
}

// ---------------------------------------------------------------------------------------------- hover, focus, render
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let hoverAt = null, downAt = null;
renderer.domElement.addEventListener('pointermove', e => { hoverAt = e; });
renderer.domElement.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4) return;
  const hit = pick(e);
  if (hit) focus(hit.s);
});
function pick(e) {
  if (!mesh) return null;
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObject(mesh, false)[0];
  if (!hit) return null;
  const id = hit.instanceId;
  let lo = 0, hi = segs.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (segs[m].start <= id) lo = m; else hi = m - 1; }
  return {s: segs[lo], i: id - segs[lo].start};
}
window.__pick = (x, y) => { const h = pick({clientX: x, clientY: y}); return h && latest ? `${h.s.name}: ${h.s.describe(latest, h.i)}` : null; };  // for headless checks
let tween = null;
function focus(target) {
  const N = info?.meta.capacity ?? 160;
  let center, dist;
  const used = Math.max(32, latest ? latest.scalars.at + 4 : 32) * PX;  // the positions in use so far
  if (target === 'all') { center = new THREE.Vector3((used - 22) / 2, YFIN / 2, 0); dist = 18 + 0.85 * (used + 22);
    tween = {t0: performance.now(), from: [controls.target.clone(), camera.position.clone()],
      to: [center, center.clone().add(new THREE.Vector3(-0.32, 0.42, 1).normalize().multiplyScalar(dist))]};
    return; }
  else if (target === 'stream') { center = new THREE.Vector3(used / 2, 0, -1); dist = 12 + used; }
  else if (typeof target === 'number') { center = new THREE.Vector3(-10, target, 0); dist = 26; }
  else {  // a segment: its own center
    const [x0, , z0] = target.at(0), [x1, , z1] = target.at(target.count - 1);
    center = new THREE.Vector3((x0 + x1) / 2, target.focus, (z0 + z1) / 2); dist = Math.max(16, Math.abs(x1 - x0) * 2.4);
  }
  const dir = camera.position.clone().sub(controls.target).normalize();
  if (!isFinite(dir.x) || dir.lengthSq() === 0) dir.set(0.35, 0.55, 1).normalize();
  tween = {t0: performance.now(), from: [controls.target.clone(), camera.position.clone()], to: [center, center.clone().add(dir.multiplyScalar(dist))]};
}
function buildFocus() {
  const el = $('focus');
  const items = [['all', 'all'], ['stream', 'stream'], ['begin', Y(0)], ...[1, 2, 3, 4].map(b => [`block ${b}`, Y(b)]), ['skill', YSKILL], ['finish', YFIN]];
  el.innerHTML = '';
  for (const [t, v] of items) { const b = document.createElement('button'); b.className = 'btn small'; b.textContent = t; b.onclick = () => focus(v); el.appendChild(b); }
}
function frameLoop(now) {
  requestAnimationFrame(frameLoop);
  if (dirty && latest && mesh) { dirty = false; paint(latest); }
  if (tween) {
    const t = Math.min(1, (now - tween.t0) / 600), s = t * t * (3 - 2 * t);
    controls.target.lerpVectors(tween.from[0], tween.to[0], s); camera.position.lerpVectors(tween.from[1], tween.to[1], s);
    if (t >= 1) tween = null;
    needsRender = true;
  }
  if (beam) {
    const left = beamUntil - now, op = left > 0 ? 0.85 * left / 1500 : 0;
    if (op !== beam.material.opacity) { beam.material.opacity = op; needsRender = true; }
  }
  if (hoverAt && mesh) {
    const hit = pick(hoverAt); hoverAt = null;
    if (hit && latest) $('readout').textContent = `${hit.s.name}: ${hit.s.describe(latest, hit.i)}`;
  }
  if (controls.update()) needsRender = true;
  if (needsRender) { needsRender = false; renderer.render(scene, camera); }
}

// ---------------------------------------------------------------------------------------------- session hooks
function setTheme() { colors(); scene.background = new THREE.Color().setRGB(C.bg.r, C.bg.g, C.bg.b, THREE.SRGBColorSpace); }
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { setTheme(); if (info) { build(); dirty = true; } });
hooks.ready = () => { setTheme(); build(); };
hooks.frame = () => { dirty = true; };
hooks.idle = () => { dirty = true; };
camera.position.set(-20, 40, 70); controls.target.set(-2, 8, 0);
setTheme(); resize(); requestAnimationFrame(frameLoop);
await start();
