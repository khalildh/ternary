// The live viewer's pages in headless Chrome: they keep updating as the circuit steps.
//   NODE_PATH=…/node_modules node space/reglu_live/check_page.mjs URL      (URL: the served site, e.g. http://127.0.0.1:7862/)
// puppeteer-core from NODE_PATH, as space/web/chrome_check.mjs; Chrome from CHROME or the macOS default.
// For the 3D page, with the kept analysis on and then off, it steps microticks one by one and asserts that each watched
// segment's instances (colors, solid / ghost matrices: window.__segments) change at least once, and that the page
// reported no errors; for the 2D page (kept analysis off) that the clock follows the steps. Prints JSON; exit 1 on
// a failure.
import {createRequire} from 'node:module';
const require = createRequire(import.meta.url);
const puppeteer = require('puppeteer-core');
const base = (process.argv[2] || 'http://127.0.0.1:7862/').replace(/\/?$/, '/');
const chrome = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const WATCH = ['stream', 'mask', 'embedding', 'block 1 residual', 'block 1 heads', 'block 1 ffn pairs', 'bank 1', 'block 2 residual',
  'logits', 'begin groups (kept)', 'block 1 groups (kept)', 'layer summary (kept)'];
const browser = await puppeteer.launch({executablePath: chrome, headless: true,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist']});
const report = {ok: true, checks: []};
const fail = (name, why) => { report.ok = false; report.checks.push({name, ok: false, why}); };

async function open(path) {
  const page = await browser.newPage();
  await page.setViewport({width: 1400, height: 900});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(base + path);
  await page.waitForFunction(() => window.__live && window.__live.tick === 0, {timeout: 120000});
  return {page, errors};
}
async function step(page, n) {
  for (let k = 0; k < n; k++) {
    const t = await page.evaluate(() => window.__live.tick);
    await page.click('#step');
    await page.waitForFunction(t => window.__live.tick === t + 1, {timeout: 30000}, t);
  }
}
async function kept(page, on) {
  if (await page.$eval('#keptOn', e => e.checked) !== on) await page.click('#keptOn');
}

for (const on of [true, false]) {
  const name = `3d, kept analysis ${on ? 'on' : 'off'}`;
  const {page, errors} = await open('3d.html?task=delegate,4,9,0&mode=inline&manual=1');
  await page.click('#reset');
  await page.waitForFunction(() => window.__live.tick === 0, {timeout: 30000});
  await kept(page, on);
  const seen = new Set(), shots = [];
  const snap = async () => { await new Promise(r => setTimeout(r, 250)); return page.evaluate(() => window.__segments()); };
  shots.push(await snap());
  for (let k = 0; k < 13; k++) {  // two tokens: every phase, every block, twice
    await step(page, 1);
    shots.push(await snap());
    const a = shots.at(-2), b = shots.at(-1);
    b.forEach((s, j) => { if (s.colors !== a[j].colors || s.solid !== a[j].solid || s.ghost !== a[j].ghost) seen.add(s.name); });
  }
  const stuck = WATCH.filter(w => !seen.has(w)), live = await page.evaluate(() => window.__live);
  if (stuck.length) fail(name, 'segments that never changed: ' + stuck.join(', '));
  else if (errors.length || live.pageErrors.length) fail(name, 'page errors: ' + [...errors, ...live.pageErrors].slice(0, 3).join(' | '));
  else report.checks.push({name, ok: true, ticks: live.tick, changed: WATCH.length});
  await page.close();
}
{
  const name = '2d, kept analysis off';
  const {page, errors} = await open('index.html?task=delegate,4,9,0&mode=inline&manual=1');
  await page.click('#reset');
  await page.waitForFunction(() => window.__live.tick === 0, {timeout: 30000});
  await kept(page, false);
  await step(page, 7);
  await new Promise(r => setTimeout(r, 300));
  const clock = await page.$eval('#clock', e => e.textContent), live = await page.evaluate(() => window.__live);
  if (!clock.startsWith('tick 7 ')) fail(name, 'the clock reads ' + clock);
  else if (errors.length || live.pageErrors.length) fail(name, 'page errors: ' + [...errors, ...live.pageErrors].slice(0, 3).join(' | '));
  else report.checks.push({name, ok: true, ticks: live.tick});
  await page.close();
}
await browser.close();
console.log(JSON.stringify(report));
process.exit(report.ok ? 0 : 1);
