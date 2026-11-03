// A browser volunteer without a screen: the coordinator's /train-llm page in headless Chrome (WebGPU on this
// machine's GPU: Chrome's new headless mode on macOS gives Metal with 32-lane subgroups), run until it has done N jobs
// or the coordinator says done; prints the page's events. Node's playwright and Google Chrome installed:
//
//   NODE_PATH=.../node_modules node crowd/headless_worker.js http://127.0.0.1:8770 NAME [--jobs N] [--device cpu]
//
// Memory: a full-weight next6-l8 job peaks at ~10 GB resident here (the WebAssembly heap, the state in the page's
// in-memory files, the GPU's copies in unified memory).
const { chromium } = require("playwright");
const argv = process.argv.slice(2);
const opt = (k, d) => argv.includes(k) ? argv[argv.indexOf(k) + 1] : d;
const [root, name] = argv.filter((a, i) => !a.startsWith("--") && !["--jobs", "--device"].includes(argv[i - 1]));
const jobs = Number(opt("--jobs", "1e9")), device = opt("--device", "auto");
(async () => {
  const b = await chromium.launch({channel: "chrome", args: ["--enable-unsafe-webgpu", "--headless=new"]});
  const p = await b.newPage();
  p.on("console", m => { if (process.env.VERBOSE) process.stderr.write("[page] " + m.text() + "\n"); });
  let pageError = null;
  p.on("pageerror", e => { pageError = e; process.stderr.write("[page error] " + e + "\n"); });
  await p.goto(`${root.replace(/\/$/, "")}/train-llm?name=${encodeURIComponent(name)}&device=${device}&auto=1`);
  let seen = 0, results = 0, end = null;
  const t0 = Date.now();
  while (!end) {
    await new Promise(r => setTimeout(r, 1000));
    const ev = await p.evaluate(n => window.events.slice(n), seen);
    seen += ev.length;
    for (const m of ev) {
      if (m.type === "progress" && m.kind === "step" && m.step % 4) continue;
      const t = ((Date.now() - t0) / 1000).toFixed(0).padStart(5);
      if (m.type === "result") {
        results++;
        console.log(`${t}s ${name}: job ${m.id} (round ${m.round}) ${(m.ms / 1000).toFixed(1)} s, ${m.tok_s} tok/s, ` +
                    `upload ${(m.upload / 1e6).toFixed(1)} MB, downloaded ${(m.down / 1e6).toFixed(1)} MB: ${m.reply}`);
      } else if (m.type === "gpu") {
        console.log(`${t}s ${name}: GPU ${m.launches} launches, ${(m.up / 1e9).toFixed(2)} GB up, ${(m.down / 1e9).toFixed(2)} GB down`);
      } else if (m.text) {
        console.log(`${t}s ${name}: ${m.type} ${m.text}`);
      }
      if (m.type === "error" || m.type === "done") end = m.type;
    }
    if (results >= jobs) end = "jobs";
    if (pageError) end = "error";
  }
  await b.close();
  process.exit(end === "error" ? 1 : 0);
})();
