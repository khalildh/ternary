// NODE_PATH=... node scripts/webgpu_train/test_download_browser.js [local server URL]
// Real Worker + OPFS resume after an injected network failure. Downloads 10 KB.
const {chromium}=require('playwright');
const assert=require('node:assert/strict'),{createHash}=require('node:crypto');
(async()=>{
 const base=process.argv[2]||'http://127.0.0.1:8782',bytes=Buffer.alloc(10000,23),chunkBytes=4096;
 const spec={size:bytes.length,chunkBytes,sha256:[]};
 for(let i=0;i<bytes.length;i+=chunkBytes)spec.sha256.push(createHash('sha256').update(bytes.subarray(i,i+chunkBytes)).digest('hex'));
 const b=await chromium.launch({channel:'chrome'});
 try{
  const context=await b.newContext(),p=await context.newPage();let failing=true,calls=[];
  await context.route('**/resume-fixture.bin',async route=>{
   const [a,z]=route.request().headers().range.slice(6).split('-').map(Number);calls.push(a);
   if(failing&&a===4096)return route.fulfill({status:503,body:'injected network outage'});
   await route.fulfill({status:206,headers:{'Content-Range':`bytes ${a}-${z}/${bytes.length}`},body:bytes.subarray(a,z+1)});
  });
  await p.goto(base+'/mobile_training_check.html');
  await p.evaluate(({base,spec})=>{
   const code=`importScripts(${JSON.stringify(base+'/downloads.js')});
    let dir,root,name;
    onmessage=async e=>{try{
     root=await navigator.storage.getDirectory();name=name||'resume-regression-'+crypto.randomUUID();
     dir=await root.getDirectoryHandle(name,{create:true});const f=await dir.getFileHandle('input',{create:true});let reused=0;
     await downloadCheckpointFile(f,e.data.url,e.data.spec,{attempts:2,retryMs:0,progress:(n,cached)=>{if(cached)reused+=n}});
     const size=(await f.getFile()).size;await root.removeEntry(name,{recursive:true});postMessage({ok:true,reused,size});
    }catch(e){postMessage({ok:false,error:String(e),size:(await(await dir.getFileHandle('input')).getFile()).size})}};`;
   window.testWorker=new Worker(URL.createObjectURL(new Blob([code],{type:'text/javascript'})));
   testWorker.onmessage=e=>window.testResult=e.data;
   window.testInput={url:base+'/resume-fixture.bin',spec};testWorker.postMessage(testInput);
  },{base,spec});
  await p.waitForFunction(()=>window.testResult);let result=await p.evaluate(()=>testResult);
  assert.equal(result.ok,false);assert.equal(result.size,4096);assert.deepEqual(calls,[0,4096,4096]);
  failing=false;calls=[];
  await p.evaluate(()=>{window.testResult=null;testWorker.postMessage(testInput)});
  await p.waitForFunction(()=>window.testResult);result=await p.evaluate(()=>testResult);
  assert.deepEqual(result,{ok:true,reused:4096,size:10000});assert.deepEqual(calls,[4096,8192]);
  await p.evaluate(()=>testWorker.terminate());
  console.log('PASS: real browser Worker/OPFS retains verified first chunk and resumes only missing ranges after injected HTTP failure.');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exit(1)});
