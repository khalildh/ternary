const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
const {webcrypto,createHash}=require('node:crypto'),{gzipSync}=require('node:zlib');
(async()=>{
 const data=Uint8Array.from({length:10000},(_,i)=>i%251),spec={size:10000,chunkBytes:4096,sha256:[]};
 for(let i=0;i<data.length;i+=4096)spec.sha256.push(createHash('sha256').update(data.subarray(i,i+4096)).digest('hex'));
 let disk=new Uint8Array(),calls=[],mode='valid',closed=0;
 const file={createSyncAccessHandle:async()=>({getSize:()=>disk.length,
  read:(bytes,{at})=>{bytes.set(disk.subarray(at,at+bytes.length));return bytes.length},
  write:(bytes,{at})=>{const n=new Uint8Array(Math.max(disk.length,at+bytes.length));n.set(disk);n.set(bytes,at);disk=n;return bytes.length},
  flush(){},close(){closed++},truncate:n=>{disk=disk.slice(0,n)}}),getFile:async()=>({size:disk.length})};
 const c={crypto:webcrypto,Uint8Array,AbortController,setTimeout,clearTimeout,
  fetch:async(url,options)=>{
   assert.deepEqual(Object.keys(options.headers),[]);const index=Number(url.split('chunk=')[1]);calls.push(index);
   const start=index*4096,end=Math.min(start+4096,data.length);
   if(mode==='fail'&&index===1)throw Error('network interrupted');
   const bytes=mode==='oversize'?new Uint8Array(5000):data.slice(start,end);
   const packed=gzipSync(bytes);if(mode==='corrupt')throw Error('HTTP content decoding failed');
   // Fetch exposes decoded bytes, while Content-Length describes wire bytes.
   return new Response(bytes,{headers:{'Content-Length':String(packed.length),'Content-Encoding':'gzip','X-Tern-Chunk-Range':`bytes ${start}-${end-1}/${data.length}`}});
  }};
 vm.createContext(c);vm.runInContext(fs.readFileSync(__dirname+'/downloads.js','utf8'),c);
 const options={compression:'gzip',attempts:1,retryMs:0};
 mode='fail';await assert.rejects(c.downloadCheckpointFile(file,'weights.npy',spec,options),e=>e.download.offset===4096);
 assert.equal(disk.length,4096);assert.equal(closed,1);
 calls=[];mode='valid';let reused=0,wire=0;
 await c.downloadCheckpointFile(file,'weights.npy',spec,{...options,progress:(n,cached,detail)=>{if(cached)reused+=n;wire+=detail.transferBytes}});
 assert.equal(reused,4096);assert.deepEqual(calls,[1,2]);assert(wire<1000);assert.deepEqual(disk,data);
 for(const bad of ['oversize','corrupt']){
  disk=new Uint8Array();mode=bad;
  await assert.rejects(c.downloadCheckpointFile(file,'weights.npy',spec,options));assert.equal(disk.length,0);
 }
 console.log('PASS: compressed chunk resume, exact original bytes, transfer accounting, invalid decoded size and network decoding failure rejection');
})().catch(e=>{console.error(e);process.exit(1)});
