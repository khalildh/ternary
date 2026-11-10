// The packed recurrent ReGLU toy in JavaScript: the archive loader, the `Run` shell and the task builder.
// Shared by the page's Web Worker (worker.js) and the exactness check (space/reglu/check.mjs, under node).
//
//   loadNetwork(Module, npzBytes)  an .npz of examples/weights/recurrent_reglu, decoded into the WebAssembly memory
//                                  (tfs/packed_reglu.py PackedNetwork: the arrays stay packed; host.c's h_init builds
//                                  tfs/packed_reglu_fast.c's incremental executor over them)
//   new Run(net).run(prompt, limit, {delta})
//                                  tfs/recurrent_actor.py Run.run / Run.tick: the same records, events and counters
//   prompt(task), teacher(task, mode), flatTeacher(task, mode)
//                                  tfs/actor_mid_data.py prompt / teacher, tfs/actor_mid_eval.py flat_teacher
//
// Nothing here decides what the network computes: the shell writes the prompt into the state once and reads
// observers. Every token, copy, child call, skill result and the stop come out of the one ReGLU program.

export const [BOS, ASK, GO, PUBLISH, RET, RESULT, DONE, ERROR, QUOTE, QEND, PAD, UNKNOWN] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
export const [BOOK_A, BOOK_B, BOOK_RAW, PLUS, EQ, DELEGATE, NEST, SIBLINGS, CHAIN, THEN, DEEP] = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22];
export const NUM = 23, LABEL = 54, V = 85, CUT = 1;
export const REGS = ['depth', 'owner', 'serial', 'quote', 'request', 'qstart', 'pub', 'pstart',
  'mode', 'cursor', 'limit', 'parent0', 'parent1', 'halt'];

const CONTROL = ['BOS', 'ASK', 'GO', 'PUBLISH', 'RET', 'RESULT', 'DONE', 'ERROR', 'QUOTE', 'QEND', 'PAD', 'UNKNOWN',
  'BOOK_A', 'BOOK_B', 'BOOK_RAW', '+', '=', 'DELEGATE', 'NEST', 'SIBLINGS', 'CHAIN', 'THEN', 'DEEP'];
// 0..22 control words, 23..53 the numbers 0..30 ("n7"), 54..84 the 31 codebook labels ("L12")
export const NAMES = [...CONTROL, ...Array.from({length: 31}, (_, i) => 'n' + i), ...Array.from({length: 31}, (_, i) => 'L' + i)];
export function tokenName(t) { return NAMES[t] ?? '?' + t; }
export function parseTokens(text) {
  const out = [];
  for (const w of text.split(/[\s,]+/).filter(Boolean)) {
    let t = NAMES.indexOf(w);
    if (t < 0 && /^\d+$/.test(w)) t = +w;
    if (t < 0 && w.toUpperCase() === 'PLUS') t = PLUS;
    if (t < 0 && w.toUpperCase() === 'EQ') t = EQ;
    if (t < 0) { const u = NAMES.indexOf(w.toUpperCase()); if (u >= 0) t = u; }
    if (!(t >= 0 && t < V)) throw new Error(`unknown token "${w}" (names as shown, or ids 0..84)`);
    out.push(t);
  }
  return out;
}

// ---- tasks (tfs/actor_mid_data.py): [kind, a, b, book, ...rest]; book 0 = A, 1 = B, 2 = number
export function prompt(task) {
  const [kind, a, b, book, ...rest] = task;
  if (kind === 'leaf') return [BOS, BOOK_A + book, NUM + a, PLUS, NUM + b, EQ];
  if (kind === 'delegate' || kind === 'nested' || kind === 'deep')
    return [BOS, {delegate: DELEGATE, nested: NEST, deep: DEEP}[kind], BOOK_A + book, NUM + a, PLUS, NUM + b, QEND];
  if (kind === 'siblings') return [BOS, SIBLINGS, BOOK_A + book, NUM + a, PLUS, NUM + b, THEN, NUM + rest[0], PLUS, NUM + rest[1], QEND];
  if (kind === 'chain') return [BOS, CHAIN, BOOK_A + book, NUM + a, PLUS, NUM + b, THEN, NUM + rest[0], QEND];
  throw new Error('task kind ' + kind);
}

export function encoded(value, book, books) { return book === 2 ? NUM + value : LABEL + books[book][value]; }

// {tokens, children, answer}: the actor's own logical stream, its children's documents, its published tokens
export function teacher(task, mode, books, depth = 0) {
  const [kind, a, b, book, ...rest] = task;
  const tokens = prompt(task), children = [];
  const call = sub => {
    tokens.push(ASK, ...prompt(sub), GO);
    if (depth === 2) { tokens.push(ERROR, DONE); return [UNKNOWN]; }
    const child = teacher(sub, mode, books, depth + 1);
    children.push(child);
    tokens.push(RESULT, ...child.answer, DONE);
    return child.answer;
  };
  let answer;
  if (kind === 'leaf') {
    if (mode !== 'inline') tokens.push(NUM + a + b);
    answer = [encoded(a + b, book, books)];
  } else if (kind === 'delegate' || kind === 'nested' || kind === 'deep') {
    answer = call([{delegate: 'leaf', nested: 'delegate', deep: 'nested'}[kind], a, b, book]);
  } else if (kind === 'siblings') {
    answer = [...call(['leaf', a, b, book]), ...call(['leaf', rest[0], rest[1], book])];
  } else if (kind === 'chain') {
    const first = call(['leaf', a, b, 2]);
    answer = first[0] === UNKNOWN ? first : call(['leaf', first[0] - NUM, rest[0], book]);
  }
  tokens.push(PUBLISH, ...answer, RET);
  return {tokens, children, answer};
}

// the whole serial stream: each child's document spliced in after its GO
export function flatTeacher(task, mode, books) {
  const visit = doc => {
    const kids = doc.children[Symbol.iterator](), out = [];
    for (const t of doc.tokens) {
      out.push(t);
      if (t === GO) { const c = kids.next(); if (!c.done) out.push(...visit(c.value)); }
    }
    return out;
  };
  return visit(teacher(task, mode, books));
}

// ---- .npz (a ZIP of .npy members, written by numpy with ZIP64 extras)
async function inflate(bytes) {
  const s = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

export async function readNpz(buf) {
  const u8 = new Uint8Array(buf), dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let eocd = -1;
  for (let i = u8.length - 22; i >= Math.max(0, u8.length - 65557); i--) if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  if (eocd < 0) throw new Error('not a ZIP archive');
  let count = dv.getUint16(eocd + 10, true), cd = dv.getUint32(eocd + 16, true);
  if (cd === 0xffffffff || count === 0xffff) {  // ZIP64 end of central directory, through its locator
    const loc = eocd - 20;
    if (dv.getUint32(loc, true) !== 0x07064b50) throw new Error('ZIP64 locator');
    const z = Number(dv.getBigUint64(loc + 8, true));
    count = Number(dv.getBigUint64(z + 32, true));
    cd = Number(dv.getBigUint64(z + 48, true));
  }
  const members = {};
  for (let k = 0, p = cd; k < count; k++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('ZIP central directory');
    const method = dv.getUint16(p + 10, true), n = dv.getUint16(p + 28, true), e = dv.getUint16(p + 30, true), c = dv.getUint16(p + 32, true);
    let csize = dv.getUint32(p + 20, true), usize = dv.getUint32(p + 24, true), off = dv.getUint32(p + 42, true);
    const name = new TextDecoder().decode(u8.subarray(p + 46, p + 46 + n));
    for (let x = p + 46 + n; x < p + 46 + n + e;) {
      const id = dv.getUint16(x, true), len = dv.getUint16(x + 2, true);
      if (id === 1) {
        let y = x + 4;
        if (usize === 0xffffffff) { usize = Number(dv.getBigUint64(y, true)); y += 8; }
        if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(y, true)); y += 8; }
        if (off === 0xffffffff) { off = Number(dv.getBigUint64(y, true)); y += 8; }
      }
      x += 4 + len;
    }
    if (dv.getUint32(off, true) !== 0x04034b50) throw new Error('ZIP local header');
    const data = off + 30 + dv.getUint16(off + 26, true) + dv.getUint16(off + 28, true);
    members[name.replace(/\.npy$/, '')] = {method, usize, raw: u8.subarray(data, data + csize)};
    p += 46 + n + e + c;
  }
  return members;
}

function parseNpy(b) {
  if (b[0] !== 0x93 || String.fromCharCode(...b.subarray(1, 6)) !== 'NUMPY') throw new Error('not .npy');
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const [hl, at] = b[6] === 1 ? [dv.getUint16(8, true), 10] : [dv.getUint32(8, true), 12];
  const h = new TextDecoder().decode(b.subarray(at, at + hl));
  const descr = /'descr':\s*'([^']+)'/.exec(h)[1], shape = /'shape':\s*\(([^)]*)\)/.exec(h)[1].split(',').filter(s => s.trim()).map(Number);
  if (/'fortran_order':\s*True/.test(h)) throw new Error('fortran order');
  return {descr, shape, data: b.subarray(at + hl)};
}

const DTYPES = {fw: '<u4', ow: '<u4', lp: '<u4', li: '<u4', gp: '<u4', gi: '<u4', yw: '<u4', lc_sign: '|u1', gc_sign: '|u1',
  lc_length: '<u4', gc_length: '<u4', constant_index: '<u4', constant_value: '<i8', wire_count: '<u4', state_index: '<u4',
  state_value: '<i8', metadata: '|u1'};
const PORT_DTYPES = {int64: 0, int32: 1, int8: 2, bool: 3};

// Module: the emscripten instance (reglu_wasm.js). onProgress(fraction) while decoding.
export async function loadNetwork(M, buf, onProgress = () => {}) {
  const members = await readNpz(buf), arrays = {}, ptr = {};
  const keys = Object.keys(DTYPES);
  if (keys.some(k => !members[k]) || Object.keys(members).length !== keys.length) throw new Error('packed array set');
  let done = 0;
  for (const k of keys) {
    const m = members[k], raw = m.method === 8 ? await inflate(m.raw) : m.method === 0 ? m.raw : null;
    if (!raw) throw new Error('ZIP method ' + m.method);
    const a = parseNpy(raw);
    if (a.descr !== DTYPES[k] || a.shape.length !== 1) throw new Error('packed array dtype/shape: ' + k);
    const bytes = a.data.length;
    if (k === 'metadata') arrays.metadata = JSON.parse(new TextDecoder().decode(a.data));
    else {
      const p = M._h_alloc(BigInt(bytes));
      if (!p) throw new Error('out of WebAssembly memory');
      M.HEAPU8.set(a.data, p);
      ptr[k] = p;
      arrays[k] = {length: a.shape[0], bytes};
      if (['wire_count', 'lc_length', 'gc_length'].includes(k)) arrays[k].value = new DataView(a.data.buffer, a.data.byteOffset).getUint32(0, true);
      if (k === 'state_index' || k === 'state_value') arrays[k].copy = a.data.slice();
    }
    onProgress(++done / keys.length);
  }
  const md = arrays.metadata;
  if (md.format !== 'packed-recurrent-reglu-v1') throw new Error('format');
  const nf = arrays.fw.length, ny = arrays.yw.length, no = arrays.ow.length;
  if (arrays.lp.length !== no + 1 || arrays.gp.length !== no + 1 || arrays.lc_length.value !== arrays.li.length ||
      arrays.gc_length.value !== arrays.gi.length || arrays.constant_index.length !== arrays.constant_value.length)
    throw new Error('packed array sizes');
  const order = o => Object.entries(o).sort((x, y) => x[1].start - y[1].start);
  const layout = order(md.layout), observers = order(md.observers);
  let cursor = 0;
  for (const [, v] of [...layout, ...observers]) {
    if (v.start !== cursor || v.stop !== cursor + v.shape.reduce((x, y) => x * y, 1)) throw new Error('port span');
    cursor = v.stop;
  }
  if (layout.at(-1)[1].stop !== nf || cursor !== ny) throw new Error('port layout');
  const np = layout.length, ports = M._h_alloc(BigInt(12 * np));
  const pv = new Int32Array(M.HEAPU8.buffer, ports, 3 * np);
  layout.forEach(([, v], i) => { pv[i] = v.start; pv[np + i] = v.stop; pv[2 * np + i] = PORT_DTYPES[v.dtype]; });
  const r = M._h_init(BigInt(arrays.wire_count.value), BigInt(nf), BigInt(no), BigInt(ny), BigInt(arrays.constant_index.length),
    ptr.constant_index, ptr.constant_value, ptr.fw, ptr.ow, ptr.lp, ptr.li, ptr.lc_sign, ptr.gp, ptr.gi, ptr.gc_sign, ptr.yw,
    BigInt(np), ports, ports + 4 * np, ports + 8 * np);
  if (r) throw new Error('executor allocation failed (' + r + ')');
  // the initial recurrent state, sparse (PackedNetwork.__init__)
  const initial = new BigInt64Array(nf);
  const si = new Uint32Array(arrays.state_index.copy.buffer), sv = new BigInt64Array(arrays.state_value.copy.buffer);
  si.forEach((w, i) => { initial[w] = sv[i]; });
  for (const [k, v] of layout) {
    const [lo, hi] = {int64: [-(2n ** 63n), 2n ** 63n - 1n], int32: [-(2n ** 31n), 2n ** 31n - 1n], int8: [-128n, 127n], bool: [0n, 1n]}[v.dtype];
    for (let i = v.start; i < v.stop; i++) if (initial[i] < lo || initial[i] > hi) throw new Error('initial state outside port dtype: ' + k);
  }
  const packedBytes = Object.values(arrays).reduce((s, a) => s + (a.bytes || 0), 0) + JSON.stringify(md).length;
  const edges = arrays.li.length + arrays.gi.length, nw = arrays.wire_count.value;
  return {M, meta: md.meta, layout: Object.fromEntries(layout), observers: Object.fromEntries(observers.map(([k, v]) => [k, {...v, start: v.start}])),
    nf, ny, gates: no, initial, packedBytes, stateBytes: 8 * nw + 4 * (nw + 1) + 4 * edges + 8 * Math.ceil(no / 64),
    free() { M._h_free(); for (const p of [...Object.values(ptr), ports]) M._h_dealloc(p); }};
}

// ---- Run (tfs/recurrent_actor.py)
export class Run {
  constructor(net, {trace = false, logitHash = null} = {}) {
    this.net = net; this.trace = trace; this.logitHash = logitHash;
    this.records = []; this.events = []; this.phases = []; this.evaluated = [];
    this.skill_calls = 0; this.layer_checks = 0; this.forbidden_nonzero = 0; this.ticks = 0;
    const M = net.M;
    this.st = new BigInt64Array(M.HEAPU8.buffer, M._h_state(), net.nf);
    this.out = new BigInt64Array(M.HEAPU8.buffer, M._h_out(), net.ny);
    this.st.set(net.initial);
  }
  s(k, i = 0) { return Number(this.st[this.net.layout[k].start + i]); }
  o(k, i = 0) { return Number(this.out[this.net.observers[k].start + i]); }
  get at() { return this.s('at'); }
  slice(k, n) { const a = []; for (let i = 0; i < n; i++) a.push(this.s(k, i)); return a; }
  get tokens() { return this.slice('t', this.at); }
  get owners() { return this.slice('o', this.at); }
  get positions() { return this.slice('j', this.at); }
  get regs() { return Object.fromEntries(REGS.map((k, i) => [k, this.s('regs', i)])); }
  set(k, i, value) { this.st[this.net.layout[k].start + i] = BigInt(value); }

  tick() {
    const M = this.net.M, r = M._h_tick();
    this.evaluated.push(Number(M._h_evaluated()));
    if (r) throw new Error(`Packed ReGLU overflow/allocation error ${r}`);
    this.ticks++;
    const mode = this.net.meta.mode, ob = this.net.observers;
    const block = [0, 1, 2, 3].map(i => this.o('block', i)), finish = this.o('finish');
    if (this.trace) this.phases.push({tick: this.ticks, phase: this.s('phase'), at: this.at, begin: this.o('begin'), block, finish, stopped: this.o('stopped')});
    if (block.some(x => x)) {
      this.layer_checks++;
      const m = ob.mask.start, p = ob.probabilities.start, n = ob.mask.shape[0], h = ob.probabilities.shape[0];
      for (let j = 0; j < h; j++) for (let i = 0; i < n; i++) if (this.out[m + i] === 0n && this.out[p + j * n + i] !== 0n) this.forbidden_nonzero++;
    }
    const skillPhase = mode === 'token' ? finish : block[CUT];
    if (skillPhase) {
      this.skill_calls++;
      if (this.o('skill', 0)) this.events.push({at: this.s('ctx_address'), owner: this.s('ctx_owner'), depth: this.s('ctx_before'),
        result: this.o('skill', 1), delivered: this.o('skill', 2), after_block: mode === 'token' ? null : CUT + 1, delivery: mode, tick: this.ticks});
    }
    if (finish) {
      const rec = {at: this.s('ctx_address'), token: this.s('ctx_token'), owner: this.s('ctx_owner'), local: this.s('ctx_local'),
        forced: !!this.s('ctx_forced'), state: this.regs, skill_forced: !!this.s('ctx_skill_forced'), skill_live: this.s('ctx_live'),
        depth: this.s('ctx_before'), tick: this.ticks};
      if (this.logitHash) { const l = this.net.layout.logits; rec.logit_sha256 = this.logitHash(new Uint8Array(this.st.buffer, this.st.byteOffset + 8 * l.start, 8 * (l.stop - l.start))); }
      this.records.push(rec);
    }
    return this.o('stopped');
  }

  // onTick(run) after each microtick; return a promise from `pause` to yield (the worker's event loop)
  async run(promptTokens, limit, {delta = 0, onTick = null, pause = null, every = 16} = {}) {
    const N = this.net.meta.capacity;
    limit = limit ?? N;
    if (this.ticks) throw new Error('fresh run required');
    if (!(promptTokens.length <= limit && limit <= N)) throw new Error('prompt/budget outside capacity');
    if (promptTokens.some(t => !(t >= 0 && t < this.net.meta.vocabulary))) throw new Error('token outside vocabulary');
    promptTokens.forEach((t, i) => this.set('p', i, t));
    this.set('prompt_length', 0, promptTokens.length); this.set('budget', 0, limit); this.set('intervention_delta', 0, delta);
    const total = limit * this.net.meta.ticks_per_token + 1;
    for (let i = 0; i < total; i++) {
      const stopped = this.tick();
      if (onTick) onTick(this);
      if (stopped) break;
      if (pause && i % every === every - 1) await pause();
    }
    if (this.s('fault')) throw new Error('compiled recurrent graph rejected input');
    return this.tokens;
  }

  publicAnswer(owner = 0) {  // region.Clock.public_answer
    const ids = this.tokens.filter((t, i) => this.owners[i] === owner);
    const begin = ids.lastIndexOf(PUBLISH);
    if (begin < 0) return [];
    const end = ids.indexOf(RET, begin);
    return end < 0 ? [] : ids.slice(begin + 1, end);
  }

  // every state port as {dtype, shape, int64: its little-endian int64 bytes (a copy)}, for the exactness check
  finalState() {
    const out = {};
    for (const [k, v] of Object.entries(this.net.layout))
      out[k] = {dtype: v.dtype, shape: v.shape, int64: new Uint8Array(this.st.buffer.slice(this.st.byteOffset + 8 * v.start, this.st.byteOffset + 8 * v.stop))};
    return out;
  }
}
