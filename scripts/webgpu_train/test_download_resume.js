// node scripts/webgpu_train/test_download_resume.js
const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
const {webcrypto}=require('node:crypto');
(async()=>{
 const data=Uint8Array.from({length:10000},(_,i)=>i%251),chunkBytes=4096;
 const digest=async a=>Buffer.from(await webcrypto.subtle.digest('SHA-256',a)).toString('hex');
 const spec={size:data.length,chunkBytes,sha256:[]};
 for(let i=0;i<data.length;i+=chunkBytes)spec.sha256.push(await digest(data.slice(i,i+chunkBytes)));
 let disk=new Uint8Array(),closed=0,calls=[],failing=true,corruptOnce=false;
 const file={createSyncAccessHandle:async()=>({getSize:()=>disk.length,
  read:(a,{at})=>{a.set(disk.slice(at,at+a.length));return a.length},
  write:(a,{at})=>{const next=new Uint8Array(Math.max(disk.length,at+a.length));next.set(disk);next.set(a,at);disk=next;return a.length},
  flush(){},close(){closed++},truncate:n=>{disk=disk.slice(0,n)}}),getFile:async()=>({size:disk.length})};
 const c={crypto:webcrypto,Uint8Array,Array,Number,Math,Error,Promise,setTimeout,clearTimeout,AbortController,
  fetch:async(url,opts)=>{const [a,b]=opts.headers.Range.slice(6).split('-').map(Number);calls.push(a);
   if(failing&&a===4096)throw TypeError('Load failed');
   const bytes=data.slice(a,b+1);if(corruptOnce){bytes[0]^=1;corruptOnce=false}
   return{status:206,headers:{get:()=>`bytes ${a}-${b}/${data.length}`},arrayBuffer:async()=>bytes.buffer};}};
 vm.createContext(c);vm.runInContext(fs.readFileSync(__dirname+'/downloads.js','utf8'),c);
 await assert.rejects(c.downloadCheckpointFile(file,'weights.npy',spec,{retryMs:0,attempts:3}),e=>e.download.offset===4096&&e.download.attempts===3);
 assert.deepEqual(calls,[0,4096,4096,4096]);assert.equal(closed,1);assert.equal(disk.length,4096);
 failing=false;calls=[];let reused=0;
 await c.downloadCheckpointFile(file,'weights.npy',spec,{retryMs:0,progress:(n,cache)=>{if(cache)reused+=n}});
 assert.deepEqual(calls,[4096,8192]);assert.equal(reused,4096);assert.deepEqual(disk,data);
 // Corrupt cached bytes and then a response: both must be detected and repaired.
 disk[3]^=1;calls=[];corruptOnce=true;
 await c.downloadCheckpointFile(file,'weights.npy',spec,{retryMs:0});
 assert.deepEqual(calls,[0,0]);assert.deepEqual(disk,data);
 calls=[];await c.downloadCheckpointFile(file,'weights.npy',spec,{retryMs:0});assert.deepEqual(calls,[]);
 assert.equal(closed,4);
 console.log('PASS: bounded retry, partial retention, resume, corrupt cache/response repair, full-cache reuse.');
})().catch(e=>{console.error(e);process.exit(1)});
