// The browser's decoder.wasm under node, for check_exact.py (docs/hf_space.md):
//   node space/web/wasm_cli.mjs MODEL_DIR ids=0,2,1715 n=48 temp=52429 topk=40 seed=7     (temp in Q16)
//   node space/web/wasm_cli.mjs MODEL_DIR tools=1 ids=... n=48          with the tool nets (MODEL_DIR/tools.bin.gz)
//   node space/web/wasm_cli.mjs MODEL_DIR tools=1 ids=... trace=1       the nets' outputs at every position
// MODEL_DIR: export_web.py's output (model.json, model.NNN.gz, tools.bin.gz). Prints "[0] id,id,..." (and with tools
// "[f] 0,1,...": which were forced); trace=1 prints test_native.c's trace lines.
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import createDecoder from "./static/decoder.js";

const [dir, ...rest] = process.argv.slice(2);
const opt = Object.fromEntries(rest.map((a) => a.split("=")));
const meta = JSON.parse(readFileSync(join(dir, "model.json"), "utf8"));
const M = await createDecoder();
const base = M._dec_alloc(meta.bytes + 16);
let off = base;
for (const p of meta.parts) {
  const b = gunzipSync(readFileSync(join(dir, p)));
  M.HEAPU8.set(b, off);
  off += b.length;
}
if (M._dec_init(base) !== 0) throw new Error("dec_init failed");
const tools = Number(opt.tools || 0) !== 0;
if (tools) {
  const b = gunzipSync(readFileSync(join(dir, meta.tools.file)));
  const tb = M._dec_alloc(b.length + 16);
  M.HEAPU8.set(b, tb);
  const rc = M._tn_init(tb, M._dec_tmax());
  if (rc !== 0) throw new Error("tn_init failed: " + rc);
} else M._tn_enable(0);
const ids = (opt.ids || "0").split(",").map(Number);
const n = Number(opt.n || 16), temp = BigInt(opt.temp || 0), topk = BigInt(opt.topk || 0), seed = Number(opt.seed || 0);
const traceLine = (p) => {
  let s = `${p} ${M._tn_forced()}`;
  const nt = Number(M._tn_count()), nb = Number(M._tn_nb());
  for (let t = 0; t < nt; t++) {
    s += ` ${M._tn_out(t, 0)},${M._tn_out(t, 1)}`;
    for (let b = 0; b < nb; b++) s += `,${M._tn_out(t, 2 + b)}`;
  }
  return s;
};
let t0 = performance.now();
const lines = [];
ids.forEach((t, p) => {
  if (M._dec_feed(BigInt(t)) !== 0) throw new Error("feed failed at " + p);
  if (opt.trace) lines.push(traceLine(p));
});
const pre = (performance.now() - t0) / 1000;
if (opt.trace) {
  process.stdout.write(lines.join("\n") + "\n");
  console.error(`${ids.length} positions in ${pre.toFixed(3)} s, tn_err ${M._tn_err()}`);
  process.exitCode = M._tn_err() ? 1 : 0;           // (no process.exit: it would cut a piped stdout short)
} else {
  t0 = performance.now();
  const out = [], forced = [];
  for (let i = 0; i < n; i++) {
    forced.push(tools && M._tn_forced() >= 0 ? 1 : 0);
    const t = M._dec_sample(temp, topk, seed);
    out.push(Number(t));
    if (i < n - 1) M._dec_feed(t);
  }
  const gen = (performance.now() - t0) / 1000;
  console.log("[0] " + out.join(","));
  if (tools) console.log("[f] " + forced.join(","));
  console.error(`prefill ${pre.toFixed(3)} s, ${n} tokens in ${gen.toFixed(3)} s: ${(n / gen).toFixed(1)} tokens/s, tn_err ${M._tn_err()}`);
}
