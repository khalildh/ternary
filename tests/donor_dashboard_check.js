// NODE_PATH=<playwright modules> node tests/donor_dashboard_check.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const {chromium,webkit} = require('playwright');
(async()=>{
  const events = [];
  const workers = {};
  const jobs = [];
  for (const [i,name] of ['love-macbook','love-phone'].entries()) {
    const hash = String(i).repeat(64);
    events.push({kind:'ready',job_sha256:hash,sequence:0},
      {kind:'assigned',job_sha256:hash,worker:name,sequence:1},
      {kind:'assigned',job_sha256:hash,worker:name,sequence:2},
      {kind:'received',job_sha256:hash,worker:name,sequence:3},
      {kind:'staged',job_sha256:hash,native_replay_verified:false,sequence:4});
    workers[name] = {device:'webgpu',adapter:'apple',shard:i+1,step:9,steps:9,loss:3.9,
      stage:'submitted',text:'uploaded 142606336 / 145007967 bytes',last_seen:1};
    jobs.push({id:'protected-'+i,assigned:[name],results:1,verified:false});
  }
  const status = {protected_agent:true,shared:true,phase:'verifying',round:0,rounds:'ongoing',merging:true,
    contributors_required:2,shards_submitted:2,mode:'full',settings:{},history:[],round_history:[],workers,jobs,events,
    traffic:{state_full:650000000,state_delta:0,data:0,base:0,upload:280000000}};
  const campaign = {};
  const server=http.createServer((req,res)=>{
    res.setHeader('Content-Type',req.url.startsWith('/api/')?'application/json':'text/html');
    res.end(req.url==='/api/llm/status'?JSON.stringify(status):req.url==='/api/campaign'?JSON.stringify(campaign):
      fs.readFileSync(path.join(__dirname,'../crowd/static/llm.html')));
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  let browser;
  try {
    browser=await(process.env.DONOR_UI_BROWSER==='webkit'?webkit:chromium).launch({headless:true});
    const page=await browser.newPage({viewport:{width:1200,height:1000}});
    await page.goto(`http://127.0.0.1:${server.address().port}/llm`);
    await page.waitForFunction(()=>document.getElementById('events').textContent.includes('love-phone'));
    assert.match(await page.locator('#phase').innerText(),/Host verification in progress/);
    assert.doesNotMatch(await page.locator('#round').innerText(),/merging/);
    assert.match(await page.locator('#phase-explanation').innerText(),/replays.*merges.*quality/);
    assert.match(await page.locator('#workers').innerText(),/Upload complete and saved/);
    assert.doesNotMatch(await page.locator('#workers').innerText(),/142606336|ago/);
    const readable=await page.locator('#events').innerText();
    assert.equal((readable.match(/received its training assignment/g)||[]).length,2);
    assert.doesNotMatch(readable,/job_sha256|native_replay_verified|00000000000000/);
    assert.equal(await page.locator('details').getAttribute('open'),null);
    assert.match(await page.locator('#event-details').textContent(),/native_replay_verified/);
    if(process.env.DONOR_DASHBOARD_SCREENSHOT) await page.screenshot({path:process.env.DONOR_DASHBOARD_SCREENSHOT,fullPage:true});
    status.phase='waiting_for_verification_memory';await page.evaluate(()=>refresh());
    assert.match(await page.locator('#phase').innerText(),/waiting for host memory/);
    assert.match(await page.locator('#phase-explanation').innerText(),/do not need to upload again/);
    status.round=1;status.phase='ready';status.merging=false;status.shards_submitted=0;
    const previous={attempt:'attempt-old',round:0,verified:true,promoted:false,workers:structuredClone(workers),
      macro_base_loss:3.1,macro_candidate_loss:3.0,macro_gain_passed:true,regressed_families:['language.replay'],
      traffic:structuredClone(status.traffic),families:[{name:'language.replay',tokens:100,base_loss:2.1,candidate_loss:2.2,regressed:true}]};
    for(const worker of Object.values(previous.workers)) Object.assign(worker,{native_replay_verified:true,replay_file_count:435});
    status.round_history=[previous];status.workers={};status.jobs=jobs.map(j=>({...j,assigned:[],results:0}));
    status.events=events.filter(e=>e.kind==='ready');
    status.traffic={state_full:0,state_delta:0,data:0,base:0,upload:0};
    await page.evaluate(()=>refresh());
    assert.match(await page.locator('#current-heading').innerText(),/Current round 1/);
    assert.match(await page.locator('#last-decision').innerText(),/previous model was kept/);
    assert.equal(await page.locator('#nw').innerText(),'0');
    assert.equal(await page.locator('#gb').innerText(),'0.00 / 0.00');
    assert.match(await page.locator('#workers').innerText(),/No devices have joined/);
    assert.doesNotMatch(await page.locator('#workers').innerText(),/love-phone|9 \/ 9/);
    assert.match(await page.locator('#round-history').innerText(),/Round 0 — completed/);
    assert.match(await page.locator('#round-history').innerText(),/435 files matched exactly/);
    assert.match(await page.locator('#round-history').innerText(),/language.replay/);
    assert.equal(await page.locator('#events h3').count(),2);
    const details=page.locator('#round-history details');await details.locator('summary').click();
    await page.evaluate(()=>refresh());assert.equal(await details.getAttribute('open'),'');
    assert.match(await details.innerText(),/2.100000/);
    // A returning device's new progress never overwrites its previous result.
    status.workers={'love-phone':{...workers['love-phone'],step:1,loss:4.2,stage:'training',text:'Training step 1'}};
    status.jobs[0].assigned=['love-phone'];await page.evaluate(()=>refresh());
    assert.match(await page.locator('#workers').innerText(),/1 \/ 9/);
    assert.match(await page.locator('#round-history').innerText(),/9 \/ 9/);
    if(process.env.DONOR_DASHBOARD_SCREENSHOT) await page.screenshot({path:process.env.DONOR_DASHBOARD_SCREENSHOT,fullPage:true});
    previous.promoted=true;await page.evaluate(()=>refresh());
    assert.match(await page.locator('#last-decision').innerText(),/checkpoint was approved/);
    assert.equal(await details.getAttribute('open'),'');
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    console.log('PASS: readable grouped events, completed uploads, current/previous round isolation, receipt results, persistent details and mobile layout.');
  } finally {await browser?.close();await new Promise(resolve=>server.close(resolve))}
})().catch(error=>{console.error(error);process.exitCode=1});
