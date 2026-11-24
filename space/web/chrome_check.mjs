// The page in headless Chrome (docs/hf_space.md "Exactness" / "Speed"): opens URL?bench=1 (a local
// `python3 -m http.server` over make_space.py --static's OUT, or the deployed Space), waits for the bench, prints
// window.__ternBench as JSON, and with REF (space/web/check_exact.py's questions file or a [{text, reply, written}]
// list) checks the tool question's ids and forced flags against the Mac's reply.
//   node space/web/chrome_check.mjs URL [REF.json]            (puppeteer-core from NODE_PATH or a node_modules beside it)
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const puppeteer = require("puppeteer-core");
const [url, refPath] = process.argv.slice(2);
const chrome = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await puppeteer.launch({ executablePath: chrome, headless: true, args: ["--no-sandbox"] });
const page = await browser.newPage();
page.on("console", (m) => { if (m.type() === "error" || process.env.DEBUG) console.error("console:", m.text()); });
page.on("pageerror", (e) => console.error("page error:", e.message));
const t0 = Date.now();
await page.goto(url + (url.includes("?") ? "&" : "?") + "bench=1", { waitUntil: "load" });
try {
  await page.waitForSelector("#bench", { timeout: Number(process.env.TIMEOUT_S || 1200) * 1000 });
} catch (e) {
  console.error("no bench; the page says:", await page.$eval("#stext", (el) => el.textContent),
                "| log:", (await page.$eval("#log", (el) => el.innerText)).slice(-600));
  throw e;
}
const bench = JSON.parse(await page.$eval("#bench", (e) => e.textContent));
await browser.close();
console.log(JSON.stringify({ ...bench, wall_s: (Date.now() - t0) / 1000 }));
let bad = 0;
if (refPath && bench.tools_on) {
  const refs = JSON.parse(readFileSync(refPath, "utf8"));
  const ref = refs.find((r) => r.text && r.text.startsWith("Sort the list [8, 1, 3]"));
  if (!ref) throw new Error("no reference for the bench question in " + refPath);
  const got = bench.tools_on.split(",").map(Number), flags = bench.tools_on_flags;
  const want = ref.reply, wf = ref.written.map((w) => (w ? "x" : "2"));   // the page: 2 = forced
  const n = Math.min(got.length, want.length);
  let i = 0;
  while (i < n && got[i] === want[i] && (flags[i] === "2") === (wf[i] === "2")) i++;
  const full = i === want.length - 1 && want[want.length - 1] === 4 || i === want.length;   // the page stops before <|end|>
  console.log(`tool question: ${got.length} tokens in the page, ${want.length} on the Mac, ${full ? "equal" : "DIFFER at " + i}`);
  bad += !full;
}
process.exitCode = bad ? 1 : 0;
