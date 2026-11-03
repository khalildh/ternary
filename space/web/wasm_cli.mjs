// The browser's decoder.wasm under node, for check_exact.py (docs/hf_space.md):
//   node space/web/wasm_cli.mjs MODEL_DIR ids=0,2,1715 n=48 temp=52429 topk=40 seed=7     (temp in Q16)
// MODEL_DIR: export_web.py's output (model.json, model.NNN.gz). Prints "[0] id,id,...".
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
const ids = (opt.ids || "0").split(",").map(Number);
const n = Number(opt.n || 16), temp = BigInt(opt.temp || 0), topk = BigInt(opt.topk || 0), seed = Number(opt.seed || 0);
let t0 = performance.now();
for (const t of ids) M._dec_feed(BigInt(t));
const pre = (performance.now() - t0) / 1000;
t0 = performance.now();
const out = [];
for (let i = 0; i < n; i++) {
  const t = M._dec_sample(temp, topk, seed);
  out.push(Number(t));
  if (i < n - 1) M._dec_feed(t);
}
const gen = (performance.now() - t0) / 1000;
console.log("[0] " + out.join(","));
console.error(`prefill ${pre.toFixed(3)} s, ${n} tokens in ${gen.toFixed(3)} s: ${(n / gen).toFixed(1)} tokens/s`);
