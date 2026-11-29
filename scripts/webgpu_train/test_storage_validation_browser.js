// Real browser Worker + OPFS file hashing, with whole-file reads prohibited.
const {chromium} = require('playwright');
const http = require('node:http'), fs = require('node:fs'), path = require('node:path');
const assert = require('node:assert/strict'), {createHash} = require('node:crypto');
const routes = new Map(['agent_package.js','byte_sources.js','vendor/hash-wasm/sha256.umd.min.js']
  .map(n=>['/static/'+n,fs.readFileSync(path.join(__dirname,'../../crowd/static',n))]));
routes.set('/worker.js',`importScripts('/static/agent_package.js');
        onmessage=async e=>{
          const root=await navigator.storage.getDirectory(),name='storage-verify-'+crypto.randomUUID();
          let h,result;
          try{
            const dir=await root.getDirectoryHandle(name,{create:true}),f=await dir.getFileHandle('data',{create:true});
            h=await f.createSyncAccessHandle();
            for(let start=0;start<e.data;start+=65536){
              const bytes=Uint8Array.from({length:Math.min(65536,e.data-start)},(_,i)=>(start+i)%251);
              h.write(bytes,{at:start});
            }
            h.close();h=null;
            const file=await f.getFile(),slice=file.slice.bind(file);let largest=0;
            file.arrayBuffer=()=>{throw Error('whole-file read prohibited')};
            file.slice=(a,b)=>{largest=Math.max(largest,b-a);return slice(a,b)};
            const hashes=await AgentPackage.files(new Map([['data.bin',file]]));
            result={ok:true,hash:hashes['data.bin'],largest};
          }catch(e){result={ok:false,error:String(e)}}
          finally{h?.close();await root.removeEntry(name,{recursive:true})}
          postMessage(result);
        };`);
(async()=>{
  const server=http.createServer((req,res)=>{
    res.setHeader('Cross-Origin-Opener-Policy','same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy','require-corp');
    if(req.url==='/'){res.setHeader('Content-Type','text/html');res.end('<!doctype html><title>Storage validator test</title>');return}
    if(!routes.has(req.url)){res.writeHead(404);res.end();return}
    res.setHeader('Content-Type','text/javascript');res.end(routes.get(req.url));
  });
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  let browser;
  try{
    browser=await chromium.launch({channel:'chrome'});
    const page=await browser.newPage();
    await page.goto('http://127.0.0.1:'+server.address().port+'/');
    const n=9*1024*1024+7;
    const result=await page.evaluate(n=>new Promise((resolve,reject)=>{
      const worker=new Worker('/worker.js');
      worker.onmessage=e=>{worker.terminate();resolve(e.data)};
      worker.onerror=e=>{worker.terminate();reject(Error(e.message))};worker.postMessage(n);
    }),n);
    const hash=createHash('sha256');
    for(let start=0;start<n;start+=65536)hash.update(Uint8Array.from({length:Math.min(65536,n-start)},(_,i)=>(start+i)%251));
    assert.deepEqual(result,{ok:true,hash:{size:n,sha256:hash.digest('hex')},largest:4*1024*1024});
    console.log(JSON.stringify({ok:true,...result,scope:'Chrome Worker + OPFS, no model training'}));
  }finally{await browser?.close();await new Promise(resolve=>server.close(resolve))}
})().catch(e=>{console.error(e);process.exitCode=1});
