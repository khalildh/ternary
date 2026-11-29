// node scripts/webgpu_train/headless.js URL: open the check page (scripts/webgpu_train/serve.py) in headless Chrome
// with WebGPU on the machine's GPU (Node's playwright and Google Chrome installed), run it, print the results table.
// On macOS, Chrome's new headless mode gives WebGPU on Metal with 32-lane subgroups.
const { chromium, webkit } = require("playwright");
const fs = require("fs");
let browser;
(async () => {
  const url = process.argv[2] || "http://127.0.0.1:8790/";
  const engineName = process.env.BROWSER_ENGINE || 'chromium';
  if (!['chromium','webkit'].includes(engineName)) throw Error('Unsupported BROWSER_ENGINE');
  const engine = engineName === 'webkit' ? webkit : chromium;
  const options = engineName === 'webkit' ? {} : {channel: "chrome", args: ["--enable-unsafe-webgpu", "--headless=new"]};
  // Incognito contexts have smaller storage quotas. Use an explicitly supplied,
  // test-owned profile when qualifying multi-GB OPFS checkpoints.
  const context = process.env.PERSISTENT_PROFILE
    ? await engine.launchPersistentContext(process.env.PERSISTENT_PROFILE, options) : null;
  const b = context ? context.browser() : await engine.launch(options);
  browser = b;
  if (engineName === 'chromium') {
    const inspector = await b.newBrowserCDPSession();
    await inspector.send("Target.setDiscoverTargets", {discover:true});
    inspector.on("Target.targetCrashed", detail => process.stderr.write("[target crashed] " + JSON.stringify(detail) + "\n"));
  }
  const p = context ? await context.newPage() : await b.newPage();
  p.on('crash', () => process.stderr.write('[page crashed]\n'));
  p.on("console", m => { if (process.env.VERBOSE) process.stderr.write("[page] " + m.text() + "\n"); });
  p.on("pageerror", e => process.stderr.write("[page error] " + e + "\n"));
  if (process.env.EVIDENCE) {
    await p.exposeFunction("savePartialTrainingEvidence", value => fs.writeFileSync(process.env.EVIDENCE + ".partial.json", JSON.stringify(value)));
    await p.addInitScript(() => setInterval(() => {
      const log = document.querySelector("#log"), rows = document.querySelector("#res");
      if (log) window.savePartialTrainingEvidence({log:log.textContent, rows:rows?.textContent});
    }, 1000));
  }
  await p.goto(url + (url.includes("?") ? "&" : "?") + "auto=1");
  await p.waitForFunction(() => window.result, null, {timeout: Number(process.env.TIMEOUT_MS || 600000), polling: 1000});
  const rows = await p.evaluate(() => [...document.querySelectorAll("#res tr")].map(r => [...r.cells].map(c => c.textContent)));
  for (const [k, v] of rows) console.log(`${k.padEnd(22)} ${v}`);
  const r = await p.evaluate(() => window.result);
  if (process.env.EVIDENCE) fs.writeFileSync(process.env.EVIDENCE, JSON.stringify(r, null, 2) + "\n");
  await b.close();
  process.exit(r.ok ? 0 : 1);
})().catch(async error => {
  console.error(error);
  if (browser) await browser.close();
  process.exit(1);
});
