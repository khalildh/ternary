// The model in a Web Worker (docs/hf_space.md "In the browser"): decoder.wasm (space/web/decoder.c, the tern decoder's
// integers; space/web/tool_nets.c, the compiled tool nets), the weights of model/model.json fetched once into the
// Cache Storage and gunzipped straight into the WebAssembly memory, the run's tokenizer (tokenizers.js), and one
// conversation's K / V cache kept between turns.
//
// Messages in:  {type: "load"} | {type: "generate", messages, system, mode, params: {temp, top_k, max_new, seed, tools}}
//               | {type: "stop"} (the reply ends after the current token)
// Messages out: {type: "progress", loaded, total, phase} | {type: "ready", info} | {type: "start", prompt_tokens,
//               fed, seed} | {type: "delta", text, kind} (kind: "text", "tool": a tool token the model wrote, "forced":
//               a token a tool net forced) | {type: "done", reason, tokens, forced, ms, tok_s, prefill_ms} |
//               {type: "error", message}
// A private Space's files need the page's signed query (?__sign=...): in the hub's iframe the login cookie is a
// third-party cookie, which the browser may block. Every fetch carries the query; the cache keys don't (it changes).
// ?m=NAME picks the model directory model_NAME/ (letters, digits, -, _); without it model/
const DIR = (() => { const m = new URLSearchParams(self.location.search).get("m"); return m && /^[A-Za-z0-9_-]{1,32}$/.test(m) ? `model_${m}/` : "model/"; })();
const SIGN = self.location.search;
const signed = (u) => u + SIGN;

const CACHE = "tern-chat-v2";
const STOPS = ["<|end|>", "<|user|>", "<|assistant|>", "<|system|>", "<|endoftext|>"];
let M = null, tok = null, meta = null, stopIds = new Set([0]);
let cached = [];            // the ids in the decoder's K / V cache, positions 0 .. len - 1
let toolsOn = false;        // the tool nets fed beside the model (they share the cache's positions)
let stopFlag = false;
let ready = null;

async function fetchCached(cache, url, onBytes) {
  let r = await cache.match(url);
  if (!r) {
    const net = await fetch(signed(url), { credentials: "same-origin" });
    if (!net.ok) throw new Error(`${url}: HTTP ${net.status}`);
    await cache.put(url, net.clone()).catch(() => {});
    r = net;
  }
  if (!onBytes) return r;
  const reader = r.body.getReader();          // count the (compressed) bytes as they arrive
  return new Response(new ReadableStream({
    async pull(c) {
      const { done, value } = await reader.read();
      if (done) { c.close(); return; }
      onBytes(value.length);
      c.enqueue(value);
    },
  }));
}

// a gzip file into the WebAssembly memory at base; returns the bytes written
async function gunzipInto(r, base) {
  const reader = r.body.pipeThrough(new DecompressionStream("gzip")).getReader();
  let off = base;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    M.HEAPU8.set(value, off);            // (HEAPU8 is read again each time: the memory may have grown)
    off += value.length;
  }
  return off - base;
}

async function load() {
  const t0 = performance.now();
  let cache;
  try { cache = await caches.open(CACHE); } catch { cache = { match: async () => undefined, put: async () => {} }; }
  meta = await (await fetch(signed(DIR + "model.json"), { cache: "no-cache" })).json();
  const [{ default: createDecoder }, { Tokenizer }] =
    await Promise.all([import(signed("./decoder.js")), import(signed("./tokenizers.js"))]);
  M = await createDecoder({ locateFile: (p) => signed(p) });
  const tj = await (await fetchCached(cache, DIR + "tokenizer.json.gz")).body
    .pipeThrough(new DecompressionStream("gzip"));
  tok = new Tokenizer(await new Response(tj).json(), {});
  for (const s of STOPS) { const id = tok.encode(s, { add_special_tokens: false }).ids; if (id.length === 1) stopIds.add(id[0]); }
  const base = M._dec_alloc(meta.bytes + 16);
  if (!base) throw new Error("out of memory for the weights");
  let off = base, loaded = 0;
  const total = meta.gz_bytes + (meta.tools ? meta.tools.gz_bytes : 0);
  const progress = (n) => { loaded += n; postMessage({ type: "progress", loaded, total, phase: "weights" }); };
  for (const p of meta.parts) off += await gunzipInto(await fetchCached(cache, DIR + p, progress), off);
  if (off - base !== meta.bytes) throw new Error(`weights: ${off - base} bytes, want ${meta.bytes}`);
  const rc = M._dec_init(base);
  if (rc !== 0) throw new Error("dec_init: " + rc);
  if (meta.tools) {                       // the tool nets: their blob, then the nets' caches for the context
    const tb = M._dec_alloc(meta.tools.bytes + 16);
    const n = await gunzipInto(await fetchCached(cache, DIR + meta.tools.file, progress), tb);
    if (n !== meta.tools.bytes) throw new Error(`tools: ${n} bytes, want ${meta.tools.bytes}`);
    const rt = M._tn_init(tb, M._dec_tmax());
    if (rt !== 0) throw new Error("tn_init: " + rt);
    toolsOn = true;
  } else M._tn_enable(0);
  const info = { ...meta, load_ms: Math.round(performance.now() - t0) };
  postMessage({ type: "ready", info });
}

// ternary/tokens.py render_template + build_prompt (the oldest turns dropped to fit budget): the chat template the
// model was trained on (chat-v1-bos: BOS, then the turns, then <|assistant|>)
function render(messages, system) {
  let text = system.trim() ? `<|system|>${system.trim()}<|end|>` : "";
  for (const m of messages) text += `<|${m.role === "assistant" ? "assistant" : "user"}|>${m.content.trim()}<|end|>`;
  return [0, ...tok.encode(text + "<|assistant|>", { add_special_tokens: false }).ids];
}

function buildPrompt(messages, mode, system, budget) {
  messages = messages.filter((m) => (m.role === "user" || m.role === "assistant") && m.content !== "");
  let ids;
  if (mode === "complete") {
    ids = [0, ...tok.encode(messages.length ? messages[messages.length - 1].content : "", { add_special_tokens: false }).ids];
  } else {
    for (;;) {
      ids = render(messages, system);
      if (ids.length <= budget || messages.length <= 1) break;
      messages = messages.slice(1);
    }
  }
  return ids.length > budget ? ids.slice(ids.length - budget) : ids;
}

// one macrotask turn, so a "stop" message is seen between tokens (a MessageChannel: no 4 ms timer clamp)
const chan = new MessageChannel();
let resolveYield = null;
chan.port1.onmessage = () => { const r = resolveYield; resolveYield = null; r && r(); };
const yieldNow = () => new Promise((r) => { resolveYield = r; chan.port2.postMessage(0); });

// Q16 of a decimal string, as examples/hybrid_int_decode.tern q16 (round half up)
function q16(s) {
  const [w, f0 = ""] = s.split(".");
  const f = f0.slice(0, 12), den = 10n ** BigInt(f.length);
  return BigInt(w || 0) * 65536n + (BigInt(f || 0) * 65536n * 2n + den) / (den * 2n);
}

const v0 = () => (meta.tools ? meta.tools.v0 : Infinity);
const decode = (ids) => (ids.length ? tok.decode(ids, { skip_special_tokens: false, clean_up_tokenization_spaces: false }) : "");

async function generate({ messages, system = "", mode = "chat", params = {} }) {
  const tmax = Number(meta.tmax), maxNew = Math.max(1, Math.min(params.max_new | 0 || 160, meta.max_new || 256, tmax - 2));
  const ids = buildPrompt(messages, mode, system, tmax - maxNew);
  const seed = params.seed != null && params.seed !== "" ? Number(params.seed) : Math.floor(Math.random() * 2 ** 31);
  const temp = q16(Number(params.temp ?? 0.7).toFixed(6)), topk = BigInt(Math.max(0, params.top_k | 0));
  const wantTools = !!meta.tools && params.tools !== false;
  if (wantTools !== toolsOn) {                               // the nets' caches must hold every position: start over
    M._tn_enable(wantTools ? 1 : 0);
    toolsOn = wantTools;
    cached = [];
    M._dec_keep(0n);
  }
  let keep = 0;                                             // the cached prefix this prompt reuses
  while (keep < cached.length && keep < ids.length - 1 && cached[keep] === ids[keep]) keep++;
  M._dec_keep(BigInt(keep));
  cached = cached.slice(0, keep);
  postMessage({ type: "start", prompt_tokens: ids.length, fed: ids.length - keep, seed, tools: toolsOn });
  const t0 = performance.now();
  for (let i = keep; i < ids.length; i++) {
    if (M._dec_feed(BigInt(ids[i])) !== 0) throw new Error("feed failed");
    cached.push(ids[i]);
    if ((i - keep) % 16 === 15) { await yieldNow(); if (stopFlag) break; }
  }
  const t1 = performance.now();
  const out = [], flags = [];
  let shown = "", reason = "max", nForced = 0;
  if (stopFlag) {
    postMessage({ type: "done", reason: "cancelled", tokens: 0, forced: 0, ms: 0, prefill_ms: Math.round(t1 - t0), seed, ids: [], flags: [] });
    return;
  }
  // the reply's text is decoded whole (a split UTF-8 character is held back); each delta is the newest token's,
  // tagged by its kind (the page colours forced and tool tokens)
  while (out.length < maxNew) {
    const forced = toolsOn && M._tn_forced() >= 0;
    const t = Number(M._dec_sample(temp, topk, seed));
    if (stopIds.has(t) && !forced) { reason = "stop"; break; }
    out.push(t);
    flags.push(forced ? 2 : t >= v0() ? 1 : 0);
    nForced += forced;
    const text = decode(out);
    const safe = text.endsWith("�") ? text.slice(0, text.lastIndexOf("�")) : text;   // a split UTF-8 char
    if (safe.length > shown.length) {
      postMessage({ type: "delta", text: safe.slice(shown.length), kind: forced ? "forced" : t >= v0() ? "tool" : "text" });
      shown = safe;
    }
    if (out.length >= maxNew) break;
    if (cached.length >= tmax) { reason = "length"; break; }
    if (M._dec_feed(BigInt(t)) !== 0) throw new Error("feed failed");
    cached.push(t);
    await yieldNow();
    if (stopFlag) { reason = "cancelled"; break; }
  }
  const text = decode(out);
  if (text.length > shown.length) postMessage({ type: "delta", text: text.slice(shown.length), kind: "text" });
  const ms = performance.now() - t1;
  postMessage({ type: "done", reason, tokens: out.length, forced: nForced, ms: Math.round(ms), prefill_ms: Math.round(t1 - t0),
                fed: ids.length - keep, tok_s: out.length > 1 ? +(out.length / (ms / 1000)).toFixed(1) : null,
                seed, ids: out, flags, tools: toolsOn });
}

let busy = Promise.resolve();
onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "stop") { stopFlag = true; return; }
  if (m.type === "load") { ready = ready || load().catch((e) => postMessage({ type: "error", message: String(e.message || e) })); return; }
  if (m.type === "generate") {
    busy = busy.then(async () => {
      await ready;
      stopFlag = false;
      try { await generate(m); } catch (e) { postMessage({ type: "error", message: String(e.message || e) }); }
    });
  }
};
