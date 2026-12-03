// Real browser Worker + OPFS file hashing, with whole-file reads prohibited.
const {chromium} = require('playwright');
const http = require('node:http'), fs = require('node:fs'), path = require('node:path');
const assert = require('node:assert/strict'), {createHash} = require('node:crypto');
const routes = new Map(['agent_package.js','byte_sources.js','storage_transport.js','opfs_store.js','paged_job.js','vendor/hash-wasm/sha256.umd.min.js']
  .map(n=>['/static/'+n,fs.readFileSync(path.join(__dirname,'../../crowd/static',n))]));
routes.set('/open-files.js',`importScripts('/static/byte_sources.js','/static/paged_job.js');
 onmessage=async e=>{try{
  const {files}=await AgentOpenTrainingFiles(e.data.directoryName,e.data.fileRefs);
  const hashes=[];for(const [p,b] of files)hashes.push([p,await AgentBytes.sha256(b)]);
  postMessage({ok:true,hashes});
 }catch(e){postMessage({ok:false,error:String(e)})}};`);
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
            importScripts('/static/storage_transport.js');
            let largestWrite=0;
            const write=async(chunks)=>{
              const target=await dir.getFileHandle('part-'+crypto.randomUUID(),{create:true}),out=await target.createSyncAccessHandle();
              let offset=0;
              try{for await(const chunk of chunks){largestWrite=Math.max(largestWrite,chunk.length);
                if(out.write(chunk,{at:offset})!==chunk.length)throw Error('short write');offset+=chunk.length;}}
              finally{out.close()}
              return target.getFile();
            };
            const wire=await write(AgentTransport.chunksOf(AgentTransport.readable(AgentTransport.delta('data.bin',file))
              .pipeThrough(new CompressionStream('gzip'))));
            const restored=await AgentTransport.importState(wire.stream(),null,(n,chunks)=>write(chunks));
            const transported=await AgentPackage.files(restored);
            importScripts('/static/opfs_store.js');
            const store=await AgentOPFS.create();
            try {
              await store.writeFile('/state/x',file);
              const old=await store.readFile('/state/x');
              const message={directoryName:store.directoryName,fileRefs:store.references()};
              if(JSON.stringify(message)!==JSON.stringify(structuredClone(message)))throw Error('non-plain worker handoff');
              const opened=await new Promise((resolve,reject)=>{
                const w=new Worker('/open-files.js');w.onmessage=e=>{w.terminate();resolve(e.data)};
                w.onerror=e=>{w.terminate();reject(Error(e.message))};w.postMessage(message);
              });
              if(!opened.ok||opened.hashes[0][1]!==hashes['data.bin'].sha256)throw Error('worker failed to reopen storage');
              importScripts('/static/paged_job.js');
              let denied=0;
              for(const bad of [
                [['/state/../x','input-0',0,0]],
                [['/state/x','../file',0,0]],
                [['/state/x',message.fileRefs[0][1],0,e.data+1]],
                [message.fileRefs[0],message.fileRefs[0]]
              ])try{await AgentOpenTrainingFiles(store.directoryName,bad)}catch(e){denied++}
              if(denied!==4)throw Error('malformed references accepted');
              await store.writeFile('/state/x',new Uint8Array([3,4]));
              if(await AgentBytes.sha256(old)!==hashes['data.bin'].sha256)throw Error('replacement invalidated old snapshot');
              const other=await AgentOPFS.create();
              await other.close(); // must not delete the live first store
              if((await store.readFile('/state/x')).size!==2)throw Error('another worker removed live state');
              await store.collect();
              let count=0;for await(const _ of store.directory.entries())count++;
              if(count!==1)throw Error('orphan versions not collected');
              const id='result-'+crypto.randomUUID(),target=await store.directory.getFileHandle(id,{create:true});
              const access=await target.createSyncAccessHandle();access.write(new Uint8Array([8,9,10,11]),{at:0});access.close();
              await store.adopt(id,[['/run/a',0,2],['/run/b',2,2]]);
              if((await AgentBytes.small(await store.readFile('/run/b')))[0]!==10)throw Error('bad result slice');
              let refused=false;try{await store.adopt(id,[['/run/a',0,3],['/run/b',2,2]])}catch(e){refused=true}
              if(!refused)throw Error('overlapping slices accepted');
              await store.rmrf('/run');await store.collect();
              count=0;for await(const _ of store.directory.entries())count++;
              if(count!==1)throw Error('result backing file leaked');
            } finally {await store.close()}
            const stale='tern-donor-'+crypto.randomUUID();await root.getDirectoryHandle(stale,{create:true});
            const cleanup=await AgentOPFS.create();await cleanup.close();
            let staleFound=false;for await(const [n] of root.entries())if(n===stale)staleFound=true;
            if(staleFound)throw Error('abandoned donor directory leaked');
            result={ok:true,hash:hashes['data.bin'],largest,transported:transported['data.bin'],largestWrite,storeLifecycle:true};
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
    const expected={size:n,sha256:hash.digest('hex')};
    assert.deepEqual(result,{ok:true,hash:expected,largest:4*1024*1024,transported:expected,largestWrite:4*1024*1024,storeLifecycle:true});
    console.log(JSON.stringify({ok:true,...result,scope:'Chrome Worker + OPFS verification and streamed transport, no model training'}));
  }finally{await browser?.close();await new Promise(resolve=>server.close(resolve))}
})().catch(e=>{console.error(e);process.exitCode=1});
