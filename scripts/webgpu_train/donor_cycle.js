// Exercise the real consent page and worker. Close the browser before native replay.
const {chromium, webkit} = require("playwright");
const fs = require("fs");
let browser;
(async () => {
  const timeoutMs=Number(process.env.DONOR_TIMEOUT_MS||540000);
  if(!Number.isSafeInteger(timeoutMs)||timeoutMs<1000||timeoutMs>1800000)
    throw Error('DONOR_TIMEOUT_MS must be an integer from 1000 to 1800000');
  fs.writeFileSync(process.argv[3], "[]\n");
  const engineName=process.env.BROWSER_ENGINE||'chromium';
  if(!['chromium','webkit'].includes(engineName))throw Error('Unsupported BROWSER_ENGINE');
  const engine=engineName==='webkit'?webkit:chromium;
  if(engineName==='webkit'&&!process.env.PERSISTENT_PROFILE)
    throw Error('WebKit OPFS qualification needs a test-owned PERSISTENT_PROFILE');
  const options=engineName==='webkit'?{}:{channel:"chrome",args:["--enable-unsafe-webgpu","--headless=new"]};
  const context=process.env.PERSISTENT_PROFILE ? await engine.launchPersistentContext(process.env.PERSISTENT_PROFILE,options) : null;
  browser = context ? context.browser() : await engine.launch(options);
  const page = context ? await context.newPage() : await browser.newPage();
  await page.exposeFunction("saveQualificationEvents", events => {
    fs.writeFileSync(process.argv[3], JSON.stringify(events, null, 2) + "\n");
  });
  await page.addInitScript(() => {
    let seen = 0;
    setInterval(() => {
      if (window.events && window.events.length !== seen) {
        seen = window.events.length;
        window.saveQualificationEvents(window.events);
      }
    }, 500);
  });
  page.on("pageerror", e => process.stderr.write(String(e) + "\n"));
  const readyDeadline = Date.now() + 60000;
  for (;;) {
    try {
      const response = await page.goto(process.argv[2], {timeout:10000});
      if (new URL(process.argv[2]).pathname === "/" && await page.locator("a.button").count()) {
        await page.screenshot({path:process.argv[3] + ".landing.png", fullPage:true});
        await page.locator("a.button").click();
      }
      if (!response || !response.ok() || !await page.locator("#agent-consent").count())
        throw new Error("volunteer page is not ready");
      break;
    } catch (error) {
      if (Date.now() >= readyDeadline) throw error;
      await page.waitForTimeout(2000);
    }
  }
  await page.locator("#name").fill("m5c-local-qualification");
  await page.locator("#threads").selectOption("1");
  await page.locator("#agent-consent").check();
  await page.screenshot({path:process.argv[3] + ".consent.png", fullPage:true});
  await page.locator("#start").click();
  await page.waitForFunction(() => window.events.some(e => e.type === "result" || e.type === "error"),
    null, {timeout:timeoutMs, polling:1000});
  const events = await page.evaluate(() => window.events);
  fs.writeFileSync(process.argv[3], JSON.stringify(events, null, 2) + "\n");
  await browser.close(); browser = null;
  const result = events.find(e => e.type === "result");
  if (!result || result.reply.trim() !== "staged (unverified)" ||
      !events.some(e => e.type === "gpu" && e.phase === "training" && (e.launches > 0 || e.matmuls > 0)))
    throw new Error("browser did not stage a real WebGPU training update: " + JSON.stringify(events));
  console.log(JSON.stringify(result));
})().catch(async e => { console.error(e); if (browser) await browser.close(); process.exitCode = 1; });
