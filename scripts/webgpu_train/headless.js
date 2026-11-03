// node scripts/webgpu_train/headless.js URL: open the check page (scripts/webgpu_train/serve.py) in headless Chrome
// with WebGPU on the machine's GPU (Node's playwright and Google Chrome installed), run it, print the results table.
// On macOS, Chrome's new headless mode gives WebGPU on Metal with 32-lane subgroups.
const { chromium } = require("playwright");
(async () => {
  const url = process.argv[2] || "http://127.0.0.1:8790/";
  const b = await chromium.launch({channel: "chrome", args: ["--enable-unsafe-webgpu", "--headless=new"]});
  const p = await b.newPage();
  p.on("console", m => { if (process.env.VERBOSE) process.stderr.write("[page] " + m.text() + "\n"); });
  await p.goto(url + (url.includes("?") ? "&" : "?") + "auto=1");
  await p.waitForFunction(() => window.result, null, {timeout: 0, polling: 1000});
  const rows = await p.evaluate(() => [...document.querySelectorAll("#res tr")].map(r => [...r.cells].map(c => c.textContent)));
  for (const [k, v] of rows) console.log(`${k.padEnd(22)} ${v}`);
  const r = await p.evaluate(() => window.result);
  await b.close();
  process.exit(r.error ? 1 : 0);
})();
