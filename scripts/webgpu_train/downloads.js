// Exact, bounded checkpoint transport. No model computation lives here.
async function downloadCheckpointFile(fileHandle,url,spec,options={}) {
 const {notify=()=>{},progress=()=>{},attempts=4,timeoutMs=45000,retryMs=500}=options;
 if(!spec||!Number.isSafeInteger(spec.size)||spec.size<0||
    !Number.isSafeInteger(spec.chunkBytes)||spec.chunkBytes<1||spec.chunkBytes>4*1048576||
    !Array.isArray(spec.sha256)||spec.sha256.length!==Math.ceil(spec.size/spec.chunkBytes)||
    spec.sha256.some(h=>!/^[0-9a-f]{64}$/.test(h)))throw Error('Invalid download metadata: '+url);
 const hash=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
 const handle=await fileHandle.createSyncAccessHandle();
 try {
  for(let i=0,offset=0;offset<spec.size;i++,offset+=spec.chunkBytes){
   const length=Math.min(spec.chunkBytes,spec.size-offset),end=offset+length-1;
   if(handle.getSize()>=offset+length){
    const cached=new Uint8Array(length);
    if(handle.read(cached,{at:offset})===length&&await hash(cached)===spec.sha256[i]){
     progress(length,true);continue;
    }
   }
   let bytes;
   for(let attempt=1;attempt<=attempts;attempt++){
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),timeoutMs);
    try{
     const response=await fetch(url,{cache:'no-store',headers:{Range:`bytes=${offset}-${end}`},signal:controller.signal});
     if(response.status!==206||response.headers.get('Content-Range')!==`bytes ${offset}-${end}/${spec.size}`){
      await response.body?.cancel();throw Error('Invalid range response ('+response.status+')');
     }
     bytes=new Uint8Array(await response.arrayBuffer());
     if(bytes.length!==length||await hash(bytes)!==spec.sha256[i])throw Error('Chunk length or SHA-256 mismatch');
     break;
    }catch(error){
     if(attempt===attempts){const e=Error(`Download failed: ${url}, bytes ${offset}-${end}, after ${attempts} attempts: ${error}`);e.download={url,offset,length,attempts};throw e}
     notify(`Retrying ${url.split('/').pop()} at ${Math.round(offset/1048576)} MiB (${attempt+1}/${attempts}).`);
     await new Promise(resolve=>setTimeout(resolve,retryMs*2**(attempt-1)));
    }finally{clearTimeout(timer)}
   }
   let written=0;
   while(written<length){const n=handle.write(bytes.subarray(written),{at:offset+written});if(n<=0)throw Error('Checkpoint storage write failed');written+=n}
   handle.flush();progress(length,false);
  }
  handle.truncate(spec.size);handle.flush();
 }finally{handle.close()}
 return await fileHandle.getFile();
}
