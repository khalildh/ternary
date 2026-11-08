// A browser volunteer without a screen: the coordinator's /train-llm page in headless Chrome (WebGPU on this
// machine's GPU: Chrome's new headless mode on macOS gives Metal with 32-lane subgroups), run until it has done N jobs
// or the coordinator says done; prints the page's events. Node's playwright and Google Chrome installed:
//
//   NODE_PATH=.../node_modules node crowd/headless_worker.js http://127.0.0.1:8770 NAME [--jobs N] [--device cpu]
//
// Memory: a full-weight next6-l8 job peaks at ~10 GB resident here (the WebAssembly heap, the state in the page's
// in-memory files, the GPU's copies in unified memory).
const { chromium } = require("playwright");
const fs = require("fs");
const argv = process.argv.slice(2);
const opt = (k, d) => argv.includes(k) ? argv[argv.indexOf(k) + 1] : d;
const [root, name] = argv.filter((a, i) => !a.startsWith("--") &&
  !["--jobs", "--device", "--package-id", "--timeout", "--evidence", "--threads"].includes(argv[i - 1]));
const jobs = Number(opt("--jobs", "1e9")), device = opt("--device", "auto");
const protectedAgent = argv.includes("--agent-opt-in"), packageId = opt("--package-id", "");
const deadlineMs = Number(opt("--timeout", protectedAgent ? "600" : "Infinity")) * 1000, evidencePath = opt("--evidence", "");
const threads = opt("--threads", protectedAgent ? "1" : "");
const stageOnly = argv.includes("--stage-only");
if (stageOnly && !protectedAgent) throw new Error("--stage-only requires an explicit protected-agent job");
const requireGpuWork = argv.includes("--require-gpu-work") || protectedAgent && device !== "cpu";
(async () => {
  const b = await chromium.launch({channel: "chrome", args: ["--enable-unsafe-webgpu", "--headless=new",
    ...(protectedAgent ? ["--renderer-process-limit=2"] : [])]});
  const p = await b.newPage();
  p.on("console", m => { if (process.env.VERBOSE) process.stderr.write("[page] " + m.text() + "\n"); });
  let pageError = null;
  p.on("pageerror", e => { pageError = e; process.stderr.write("[page error] " + e + "\n"); });
  const url = `${root.replace(/\/$/, "")}/${protectedAgent ? "train-agent" : "train-llm"}?name=${encodeURIComponent(name)}` +
    `&device=${device}` + (threads ? `&threads=${encodeURIComponent(threads)}` : "") +
    (packageId ? `&package_id=${encodeURIComponent(packageId)}` : "") +
    (protectedAgent ? "" : "&auto=1");
  await p.goto(url);
  if (protectedAgent) {
    // This explicit CLI flag is the operator's donation consent; the URL alone
    // cannot tick the box or trigger protected training.
    await p.locator("#agent-consent").check();
    await p.locator("#start").click();
  }
  let seen = 0, results = 0, end = null;
  const observed = [];
  const gpuJobs = new Map(), verifiedGPUJobs = [], submittedGPUJobs = [];
  const t0 = Date.now();
  while (!end) {
    await new Promise(r => setTimeout(r, 1000));
    const ev = await p.evaluate(n => window.events.slice(n), seen);
    seen += ev.length;
    for (const m of ev) {
      observed.push(m);
      if (m.type === "gpu" && m.phase === "training" && m.job_sha256 && m.launches > 0)
        gpuJobs.set(m.job_sha256, (gpuJobs.get(m.job_sha256) || 0) + m.launches);
      if (m.type === "progress" && m.kind === "step" && m.step % 4) continue;
      const t = ((Date.now() - t0) / 1000).toFixed(0).padStart(5);
      if (m.type === "result") {
        results++;
        const verifiedAcceptance = /^accepted \(verified(?:; (?:promoted|rolled back))?\)$/.test(m.reply.trim());
        if (verifiedAcceptance && m.job_sha256 && m.update_sha256 && gpuJobs.get(m.job_sha256) > 0)
          verifiedGPUJobs.push({job_sha256:m.job_sha256,update_sha256:m.update_sha256,dispatches:gpuJobs.get(m.job_sha256)});
        else if (stageOnly && m.reply.trim() === "staged (unverified)" && m.job_sha256 && m.update_sha256 && gpuJobs.get(m.job_sha256) > 0) {
          submittedGPUJobs.push({job_sha256:m.job_sha256,update_sha256:m.update_sha256,dispatches:gpuJobs.get(m.job_sha256)});
          if (end !== "error") end="staged";
        }
        else if (requireGpuWork) { end="error"; console.error("accepted job lacks observed training dispatches and native replay parity"); }
        console.log(`${t}s ${name}: job ${m.id} (round ${m.round}) ${(m.ms / 1000).toFixed(1)} s, ${m.tok_s} tok/s, ` +
                    `upload ${(m.upload / 1e6).toFixed(1)} MB, downloaded ${(m.down / 1e6).toFixed(1)} MB: ${m.reply}`);
      } else if (m.type === "gpu") {
        console.log(`${t}s ${name}: GPU ${m.launches} launches, ${(m.up / 1e9).toFixed(2)} GB up, ${(m.down / 1e9).toFixed(2)} GB down`);
      } else if (m.text) {
        console.log(`${t}s ${name}: ${m.type} ${m.text}`);
      }
      if (m.type === "error") end = "error";
      if (m.type === "done" && end !== "error" && end !== "staged") end = "done";
    }
    if (results >= jobs && end !== "error" && end !== "staged") end = "jobs";
    if (pageError) end = "error";
    if (Date.now() - t0 > deadlineMs) { end = "error"; console.error("bounded browser observation timed out"); }
  }
  if (requireGpuWork && verifiedGPUJobs.length < 1 && !(stageOnly && submittedGPUJobs.length > 0)) end="error";
  if (evidencePath) fs.writeFileSync(evidencePath, JSON.stringify({format:"tern-browser-observation-v1",
    same_host_simulation:true, browser_version:b.version(), url, end, required_gpu_work:requireGpuWork,
    verified_gpu_jobs:verifiedGPUJobs, submitted_gpu_jobs:submittedGPUJobs,
    native_verification_pending:submittedGPUJobs.length > 0 && verifiedGPUJobs.length === 0,
    events:observed}, null, 2) + "\n");
  await b.close();
  process.exit(end === "error" ? 1 : 0);
})();
