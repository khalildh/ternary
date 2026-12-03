// Lightweight real-browser OPFS/UI check; no model download or GPU training.
// NODE_PATH=<playwright modules> node tests/donor_ui_check.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const vm = require('node:vm');
const os = require('node:os');
const {chromium, webkit} = require('playwright');
const root = path.resolve(__dirname, '..');
(async () => {
  const messages = [];
  const context = vm.createContext({importScripts(){}, postMessage:m=>messages.push(m),setInterval(){}});
  vm.runInContext(fs.readFileSync(path.join(root,'crowd/static/llm_worker.js'),'utf8'),context);
  for (const line of ['paged forward layer 2/12', 'paged backward layer 9/12',
    'paged update matrix 11.C', 'step 10 | train 3.862 | 22s | 15 tok/s'])
    vm.runInContext(`progress(${JSON.stringify(line)})`,context);
  assert.equal(messages[0].text,'Forward pass — layer 2 of 12');
  assert.equal(messages[1].text,'Backward pass — layer 9 of 12');
  assert.equal(messages[2].text,'Applying weight updates — 11.C');
  assert.equal(messages[3].step,10);
  messages.length = 0;
  let now = 0;
  context.Date = {now:()=>now};
  vm.runInContext('var track = pagedStepProgress(18)',context);
  const line = text => vm.runInContext(`track(${JSON.stringify(text)})`,context);
  line('paged forward layer 1/12');
  assert.equal(messages.at(-1).type,'training-active');
  for (let step=1; step<=18; step++) {
    line('paged backward layer 12/12');
    line('paged update matrix 11.C');
    line('paged update matrix grp');
    assert.equal(messages.filter(m=>m.type==='step-progress').length,step-1);
    now += 15000;
    if (step === 10 || step === 18) line(`step ${step} | train 3.862 | 22s | 15 tok/s`);
    line('paged forward layer 1/12');
    const updates = messages.filter(m=>m.type==='step-progress');
    assert.equal(updates.length,step);
    assert.equal(updates.at(-1).step,step);
    assert.equal(updates.at(-1).remainingMs,step===1?null:(18-step)*15000);
  }
  line('paged forward layer 1/12');
  line('val 18 | tokens 2304 | 2.04 | 300s');
  assert.equal(messages.filter(m=>m.type==='step-progress').length,18);
  if (process.env.DONOR_TRAINING_LOG) {
    messages.length = 0;
    vm.runInContext('track = pagedStepProgress(18)',context);
    for (const text of JSON.parse(fs.readFileSync(process.env.DONOR_TRAINING_LOG,'utf8')).out.split('\n')) line(text);
    assert.deepEqual(messages.filter(m=>m.type==='step-progress').map(m=>m.step),
      Array.from({length:18},(_,i)=>i+1));
  }

  const server = http.createServer((req,res) => {
    const url = new URL(req.url,'http://localhost');
    res.setHeader('Cross-Origin-Opener-Policy','same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy','require-corp');
    if (url.pathname === '/api/campaign') {
      res.setHeader('Content-Type','application/json');
      res.end(JSON.stringify({package_id:'b'.repeat(64),phase:'ready',browser_profile:'portable-paged'}));return;
    }
    if (url.pathname === '/llm') {res.setHeader('Content-Type','text/html');res.end('<h1>Devices</h1><a href="/train-agent?package_id='+ 'b'.repeat(64) +'&campaign=1&storage=1&name=different-device">Open training</a>');return}
    const name = url.pathname === '/train-agent' ? 'train_llm.html' : url.pathname.slice('/static/'.length);
    if (!['train_llm.html','opfs_store.js'].includes(name)) {res.writeHead(404);res.end();return}
    res.setHeader('Content-Type', name.endsWith('.html') ? 'text/html' : 'text/javascript');
    res.setHeader('Cross-Origin-Opener-Policy','same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy','require-corp');
    res.end(fs.readFileSync(path.join(root,'crowd/static',name)));
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  let browser;
  const profile = fs.mkdtempSync(path.join(os.tmpdir(),'tern-donor-ui-'));
  try {
    // WebKit needs a persistent data store to expose OPFS.
    browser = await (process.env.DONOR_UI_BROWSER === 'webkit' ? webkit : chromium)
      .launchPersistentContext(profile,{headless:true,viewport:{width:390,height:844}});
    const page = await browser.newPage();
    await page.addInitScript(() => {
      window.Worker = class {
        constructor() {window.testWorker=this;window.workerCount=(window.workerCount||0)+1}
        postMessage(m) {this.sent=m}
        terminate() {this.terminated=true}
      };
    });
    const url = `http://127.0.0.1:${server.address().port}/train-agent?campaign=1&storage=1`;
    await page.goto(url);
    await page.evaluate(async () => {
      let phase = 'opening OPFS';
      try {
      const root = await navigator.storage.getDirectory();
      for (const [name,size] of [['tern-donor-aabb',32768],['tern-donor-ccdd',8192],
        ['tern-donor-eeff',4096],['tern-mobile-qualification-aabb',1024],['unrelated',2048]]) {
        phase = 'creating directory ' + name;
        const dir = await root.getDirectoryHandle(name,{create:true});
        phase = 'creating file ' + name;
        const file = await dir.getFileHandle('fixture',{create:true});
        phase = 'writing fixture ' + name;
        const out = await file.createWritable(); await out.write(new Uint8Array(size)); await out.close();
      }
      await new Promise(ready=>{
        navigator.locks.request('tern-donor-eeff',async()=>{
          await new Promise(resolve=>{window.releaseActive=resolve; ready()});
        });
      });
      await refreshStorage();
      } catch(error) {throw Error(phase + ': ' + error.message)}
    });
    const inventory = await page.locator('#saved-runs').innerText();
    assert.match(inventory,/aabb.*1 files.*Will be removed/);
    assert.match(inventory,/ccdd.*Will be removed/);
    assert.match(inventory,/eeff.*in use; will be kept/);
    assert.doesNotMatch(inventory,/qualification|unrelated/);
    await page.locator('#clear-files').click();
    await page.waitForFunction(()=>document.getElementById('storage-status').textContent.startsWith('Removed 2'));
    const remaining = await page.evaluate(async()=>{
      const root=await navigator.storage.getDirectory(), names=[];
      for await (const name of root.keys()) names.push(name);
      return names.sort();
    });
    assert.deepEqual(remaining,['tern-donor-eeff','tern-mobile-qualification-aabb','unrelated']);
    await page.locator('#name').fill('fixture');
    await page.locator('#agent-consent').check();
    await page.locator('#start').click();
    assert.equal(await page.locator('#clear-files').isDisabled(),true);
    await page.evaluate(()=>testWorker.onmessage({data:{type:'device',text:'WebGPU ready'}}));
    assert.equal(await page.locator('#state').innerText(),'WebGPU ready');
    await page.evaluate(()=>testWorker.onmessage({data:{type:'status',waitingForJob:true,text:'Waiting for an available training round.'}}));
    assert.match(await page.locator('#state').innerText(),/Waiting for an available/);
    await page.evaluate(()=>testWorker.onmessage({data:{type:'job',steps:18,text:'job protected: training 18 steps'}}));
    await page.evaluate(()=>testWorker.onmessage({data:{type:'training-active',step:1,validating:false}}));
    assert.match(await page.locator('#training-detail').innerText(),/Step 1 is running/);
    await page.evaluate(()=>testWorker.onmessage({data:{type:'step-progress',step:2,total:18,remainingMs:240000}}));
    assert.match(await page.locator('#training-detail').innerText(),/2 of 18 steps complete/);
    await page.waitForFunction(()=>document.getElementById('training-estimate').textContent.includes('left for training steps'));
    assert.doesNotMatch(await page.locator('#training-detail').innerText(),/Last reported loss/);
    await page.evaluate(()=>testWorker.onmessage({data:{type:'progress',kind:'step',step:10,loss:3.862,text:'step 10 | train 3.862 | 22s | 15 tok/s'}}));
    assert.match(await page.locator('#state').innerText(),/Training — step 11 of 18/);
    assert.match(await page.locator('#training-detail').innerText(),/10 of 18 steps complete \(56%\).*3.862/);
    assert.match(await page.locator('#log').innerText(),/step 10 \| train 3.862/);
    await page.evaluate(()=>testWorker.onmessage({data:{type:'phase',text:'Forward pass — layer 2 of 12'}}));
    assert.match(await page.locator('#training-phase').innerText(),/Forward pass.*2 of 12/);
    await page.waitForFunction(()=>document.getElementById('training-time').textContent.includes('Current step'));
    await page.locator('.site-header a[href="/llm"]').click();
    await page.waitForURL('**/llm');
    await page.evaluate(()=>testWorker.onmessage({data:{type:'step-progress',step:11,total:18,remainingMs:100000}}));
    await page.waitForFunction(()=>document.getElementById('background-training').textContent.includes('11 of 18'));
    await page.frameLocator('#info-frame').getByText('Open training').click();
    await page.waitForURL('**/train-agent?campaign=1&storage=1');
    assert.equal(await page.evaluate(()=>workerCount),1);
    assert.equal(await page.evaluate(()=>Boolean(testWorker.terminated)),false);
    assert.match(await page.locator('#training-detail').innerText(),/11 of 18/);
    if (process.env.DONOR_UI_SCREENSHOT) await page.screenshot({path:process.env.DONOR_UI_SCREENSHOT,fullPage:true});
    await page.locator('#stop').click();
    assert.equal(await page.locator('#start').isDisabled(),true);
    assert.equal(await page.locator('#clear-files').isDisabled(),true);
    await page.evaluate(()=>testWorker.onmessage({data:{type:'idle'}}));
    await page.waitForFunction(()=>!document.getElementById('clear-files').disabled);
    assert.equal(await page.locator('#clear-files').isDisabled(),false);
    // The formerly active run becomes removable only after releasing its lease.
    await page.evaluate(()=>window.releaseActive());
    await page.locator('#clear-files').click();
    await page.waitForFunction(()=>document.getElementById('storage-status').textContent.startsWith('Removed 1'));
    assert.match(await page.locator('#saved-runs').innerText(),/No saved training runs/);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth),true);
    // Stale links must not instantiate/claim a worker or silently replace a pin.
    await page.goto(url+'&package_id='+'a'.repeat(64)+'&name=original-device');
    await page.locator('#agent-consent').check();
    await page.locator('#start').click();
    await page.locator('#campaign-recovery').waitFor({state:'visible'});
    assert.equal(await page.evaluate(()=>window.workerCount||0),0);
    assert.equal(new URL(page.url()).searchParams.get('package_id'),'a'.repeat(64));
    await page.locator('#use-current-campaign').click();
    assert.equal(new URL(page.url()).searchParams.get('package_id'),'b'.repeat(64));
    assert.equal(await page.locator('#name').inputValue(),'original-device');
    await page.locator('#start').click();
    await page.waitForFunction(()=>window.workerCount===1);
    assert.equal(await page.evaluate(()=>testWorker.sent.expectedPackageId),'b'.repeat(64));
    await page.evaluate(()=>testWorker.onmessage({data:{type:'idle'}}));
    console.log('PASS: real OPFS cleanup protects active and unrelated files; inventory, step/loss/phase updates and idle controls work at phone width.');
  } finally {await browser?.close();await new Promise(resolve=>server.close(resolve));fs.rmSync(profile,{recursive:true,force:true})}
})().catch(error=>{console.error(error);process.exitCode=1});
