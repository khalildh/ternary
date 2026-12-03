// NODE_PATH=... node scripts/webgpu_train/test_mobile_recovery.js [local test server URL]
// UI/worker failure regression only: no checkpoint download or training.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
(async()=>{
 const receipts=[],messages=[];
 const context={
  importScripts(){},crypto:{randomUUID:()=> 'test'},postMessage:m=>messages.push(m),
  navigator:{userAgent:'mock worker',storage:{getDirectory:async()=>({getDirectoryHandle:async()=>({async *entries(){}}),removeEntry:async()=>{}}),estimate:async()=>({quota:1e9,usage:0})}},
  fetch:async(url,options)=>url==='/hit.wgsl'?{text:async()=>''}:url==='/manifest.json'?{json:async()=>({ref:{'output.npy':'reference'},files:[],env:{}})}:
   (receipts.push(JSON.parse(options.body)),{ok:true}),
  Worker:class{
   constructor(){assert.equal(receipts.at(-1).stage,'trainer');throw Error('simulated worker allocation failure')}
  },
  AbortController,setTimeout,clearTimeout,Date,Map,JSON,Error,String,
 };
 vm.createContext(context);
 vm.runInContext(fs.readFileSync(__dirname+'/opfs_worker.js','utf8'),context);
 await context.onmessage({data:{type:'start',diagnostics:true}});
 assert.deepEqual(receipts.map(r=>r.stage),['downloading','wasm-init','trainer']);
 assert.equal(messages.at(-1).result.ok,false);
 assert.equal(messages.at(-1).result.retainedInputs,true);
 assert.match(messages.at(-1).result.error,/simulated worker allocation failure/);
 assert.equal(messages.at(-1).result.lastPhase.stage,'trainer');
 receipts.length=0;messages.length=0;
 context.Worker=class{
  terminate(){}
  postMessage(){
   this.onmessage({data:{type:'memory',stage:'checkpoint',file:'/run/step_00001/E.m.npy'}});
   this.onmessage({data:{type:'memory',matmuls:1852}});
   this.onmessage({data:{type:'done',code:1,lines:['simulated save failure']}});
  }
 };
 await context.onmessage({data:{type:'start',diagnostics:true}});
 assert.equal(messages.at(-1).result.lastPhase.stage,'checkpoint');
 assert.equal(messages.at(-1).result.lastPhase.text,'Saving checkpoint: E.m.npy');
 assert.equal(receipts.at(-1).stage,'checkpoint');
 const b=await chromium.launch({channel:'chrome'});
 try{
  const p=await b.newPage({viewport:{width:390,height:844}});
  await p.route('**/report',r=>r.fulfill({json:{receipt:'mock-ui'}}));
  await p.addInitScript(()=>{window.workers=[];window.Worker=class{constructor(){workers.push(this)}postMessage(m){this.sent=m}terminate(){this.stopped=true}}});
  await p.goto((process.argv[2]||'http://127.0.0.1:8782')+'/mobile_training_check.html');
  assert.equal(await p.evaluate(()=>workers.length),0);
  await p.locator('#run').click();
  await p.evaluate(()=>{
   workers[0].onmessage({data:{type:'directory',name:'tern-mobile-qualification-ui-test'}});
   workers[0].onmessage({data:{type:'phase',stage:'wasm-init',text:'Download complete. Initializing the WebAssembly trainer.'}});
  });
  await p.reload();
  assert.match(await p.locator('#status').textContent(),/interrupted.*Initializing the WebAssembly trainer/);
  assert.equal(await p.locator('#run').isEnabled(),true);
  assert.equal(await p.locator('#run').textContent(),'Resume download and test');
  assert.equal(await p.evaluate(()=>workers.length),0);
  await p.locator('#stop').click();
  await p.waitForFunction(()=>document.getElementById('status').textContent==='Stopped and cleared.');
  assert.equal(await p.evaluate(()=>sessionStorage.getItem('m5c-test-progress')),null);
  await p.evaluate(()=>sessionStorage.setItem('m5c-test-directory','tern-mobile-qualification-old-test'));
  await p.reload();
  assert.match(await p.locator('#status').textContent(),/unknown \(the earlier page did not save progress\)/);
  await p.locator('#stop').click();
  await p.waitForFunction(()=>document.getElementById('status').textContent==='Stopped and cleared.');
  assert.equal(await p.locator('#run').isEnabled(),true);
  assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  await p.clock.install();
  await p.locator('#run').click();
  await p.evaluate(()=>{
   workers.at(-1).onmessage({data:{type:'directory',name:'tern-mobile-qualification-timeout-test'}});
   workers.at(-1).onmessage({data:{type:'phase',stage:'downloading',text:'Downloading checkpoint files.'}});
  });
  // A transfer making verified progress must survive the old ten-minute cap.
  for(let minute=1;minute<=12;minute++){
   await p.clock.fastForward(60000);
   await p.evaluate(n=>workers.at(-1).onmessage({data:{type:'download-progress',verifiedBytes:n*1048576,totalBytes:1e9,reusedBytes:0,transferBytes:n*100000}}),minute);
   assert.equal(await p.evaluate(()=>window.result),null);
  }
  await p.clock.fastForward(301000);
  assert.equal(await p.evaluate(()=>window.result.timeoutKind),'download-stalled');
  assert.equal(await p.evaluate(()=>window.result.retainedInputs),true);
  assert.equal(await p.evaluate(()=>window.result.download.verifiedBytes),12*1048576);
  assert.equal(await p.evaluate(()=>workers.at(-1).stopped),true);
  await p.locator('#run').click();
  assert.equal(await p.evaluate(()=>workers.at(-1).sent.resume),'tern-mobile-qualification-timeout-test');
  await p.evaluate(()=>workers.at(-1).onmessage({data:{type:'phase',stage:'wasm-init',text:'Initializing trainer.'}}));
  await p.clock.fastForward(599000);
  assert.equal(await p.evaluate(()=>window.result),null);
  await p.clock.fastForward(2000);
  assert.equal(await p.evaluate(()=>window.result.timeoutKind),'training');
  console.log('PASS: recovery and cleanup; active downloads exceed ten minutes; stalled downloads retain progress; separate training deadline. Mocked execution, no training claim.');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exit(1)});
