// NODE_PATH=... node scripts/webgpu_train/test_download_browser.js [local server URL]
// Real Worker + OPFS resume after an injected network failure. Downloads 10 KB.
const {chromium,webkit}=require('playwright');
const assert=require('node:assert/strict'),{createHash}=require('node:crypto');
const {gzipSync}=require('node:zlib'),fs=require('node:fs');
(async()=>{
 const bytes=Buffer.alloc(10000,23),chunkBytes=4096;
 let failing=true,calls=[];
 const server=require('node:http').createServer((req,res)=>{
  res.setHeader('Cross-Origin-Opener-Policy','same-origin');res.setHeader('Cross-Origin-Embedder-Policy','require-corp');
  const url=new URL(req.url,'http://localhost');
  if(url.pathname==='/downloads.js'){res.setHeader('Content-Type','text/javascript');return res.end(fs.readFileSync(__dirname+'/downloads.js'))}
  if(url.pathname!=='/resume-fixture.bin'){res.setHeader('Content-Type','text/html');return res.end('<!doctype html><title>Download regression</title>')}
  const chunk=url.searchParams.get('chunk');
  const [a,z]=chunk!==null?[Number(chunk)*chunkBytes,Math.min((Number(chunk)+1)*chunkBytes,bytes.length)-1]:req.headers.range.slice(6).split('-').map(Number);calls.push(a);
  if(failing&&a===4096){res.statusCode=503;return res.end('injected network outage')}
  const body=chunk!==null?gzipSync(bytes.subarray(a,z+1)):bytes.subarray(a,z+1);
  res.statusCode=chunk!==null?200:206;res.setHeader(chunk!==null?'X-Tern-Chunk-Range':'Content-Range',`bytes ${a}-${z}/${bytes.length}`);
  if(chunk!==null)res.setHeader('Content-Encoding','gzip');res.setHeader('Content-Length',body.length);res.end(body);
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const base='http://127.0.0.1:'+server.address().port;
 const spec={size:bytes.length,chunkBytes,sha256:[]};
 for(let i=0;i<bytes.length;i+=chunkBytes)spec.sha256.push(createHash('sha256').update(bytes.subarray(i,i+chunkBytes)).digest('hex'));
 const compression=process.env.DOWNLOAD_COMPRESSION||'',engine=process.env.BROWSER_ENGINE||'chromium';
 const profile=engine==='webkit'?fs.mkdtempSync(require('node:path').join(require('node:os').tmpdir(),'tern-download-webkit-')):null;
 const persistent=profile?await webkit.launchPersistentContext(profile):null;
 const b=persistent?persistent.browser():await chromium.launch({channel:'chrome'});
 try{
  const context=persistent||await b.newContext(),p=await context.newPage();
  await p.goto(base+'/mobile_training_check.html');
  await p.evaluate(({base,spec,compression})=>{
   const code=`importScripts(${JSON.stringify(base+'/downloads.js')});
    let dir,root,name;
    onmessage=async e=>{try{
     root=await navigator.storage.getDirectory();name=name||'resume-regression-'+crypto.randomUUID();
     dir=await root.getDirectoryHandle(name,{create:true});const f=await dir.getFileHandle('input',{create:true});let reused=0;
     await downloadCheckpointFile(f,e.data.url,e.data.spec,{compression:e.data.compression,attempts:2,retryMs:0,progress:(n,cached)=>{if(cached)reused+=n}});
     const size=(await f.getFile()).size;await root.removeEntry(name,{recursive:true});postMessage({ok:true,reused,size});
    }catch(e){let size=0;try{size=(await(await dir.getFileHandle('input')).getFile()).size}catch(_){}postMessage({ok:false,error:String(e),size})}};`;
   window.testWorker=new Worker(URL.createObjectURL(new Blob([code],{type:'text/javascript'})));
   testWorker.onmessage=e=>window.testResult=e.data;
   testWorker.onerror=e=>window.testResult={ok:false,error:e.message,size:0};
   window.testInput={url:base+'/resume-fixture.bin',spec,compression};testWorker.postMessage(testInput);
  },{base,spec,compression});
  await p.waitForFunction(()=>window.testResult);let result=await p.evaluate(()=>testResult);
  assert.equal(result.ok,false);assert.equal(result.size,4096,JSON.stringify({result,calls}));assert.deepEqual(calls,[0,4096,4096]);
  failing=false;calls=[];
  await p.evaluate(()=>{window.testResult=null;testWorker.postMessage(testInput)});
  await p.waitForFunction(()=>window.testResult);result=await p.evaluate(()=>testResult);
  assert.deepEqual(result,{ok:true,reused:4096,size:10000});assert.deepEqual(calls,[4096,8192]);
  await p.evaluate(()=>testWorker.terminate());
  console.log('PASS: '+engine+' '+(compression||'raw')+' Worker/OPFS retains verified first chunk and resumes only missing ranges after injected HTTP failure.');
 }finally{await b.close();server.close();if(profile)fs.rmSync(profile,{recursive:true,force:true})}
})().catch(e=>{console.error(e);process.exit(1)});
