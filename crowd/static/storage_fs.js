// Host I/O only. Existing compiled Tern code still performs every numerical op.
// Must run in a dedicated worker: FileReaderSync and SyncAccessHandle are worker APIs.
self.TernStorageFile = (() => {
 const reader=new FileReaderSync(), staging=new Uint8Array(1<<20);
 return function(mod, path, source, writable=false) {
  const FS=mod.FS;
  FS.mkdirTree(path.slice(0,path.lastIndexOf('/')));
  FS.writeFile(path,new Uint8Array());
  const node=FS.lookupPath(path).node, original=node.node_ops;
  const size=()=>writable?source.getSize():source.size;
  let readStarted=false, writeStarted=false;
  const read=(buffer,offset,length,position)=>{
    if(!readStarted){readStarted=true;mod.ternStorageTrace?.(path,length,mod.ternMemoryBytes());}
    let done=0;
    while(done<length) {
      const n=Math.min(staging.length,length-done);
      const view=writable?staging.subarray(0,n):new Uint8Array(reader.readAsArrayBuffer(source.slice(position+done,position+done+n)));
      const got=writable?source.read(view,{at:position+done}):view.length;
      try {
        if(!got)break;
        buffer.set(view.subarray(0,got),offset+done);done+=got;
      } finally {
        // FileReaderSync owns a fresh buffer per chunk. Release its backing
        // store now, rather than waiting for JS GC during synchronous WASM.
        // Never detach the reusable staging buffer or the WASM destination.
        if(!writable&&typeof view.buffer.transfer==='function')view.buffer.transfer(0);
      }
    }
    return done;
  };
  const write=(buffer,offset,length,position)=>{
    if(!writable)throw new FS.ErrnoError(69);
    if(!writeStarted){writeStarted=true;mod.ternStorageWriteTrace?.(path,mod.ternMemoryBytes());}
    let done=0;
    while(done<length) {
      const n=Math.min(staging.length,length-done);
      staging.set(buffer.subarray(offset+done,offset+done+n));
      const put=source.write(staging.subarray(0,n),{at:position+done});
      if(!put)throw new FS.ErrnoError(29);
      done+=put;
    }
    return done;
  };
  node.node_ops={...original,
    getattr(n){const a=original.getattr(n);a.size=size();a.blocks=Math.ceil(a.size/4096);return a;},
    setattr(n,a){if(a.size!==undefined){if(!writable)throw new FS.ErrnoError(69);source.truncate(a.size);}const rest={...a};delete rest.size;original.setattr(n,rest);}
  };
  node.stream_ops={
    read:(s,b,o,l,p)=>read(b,o,l,p),write:(s,b,o,l,p)=>write(b,o,l,p),
    llseek(s,o,w){const p=o+(w===1?s.position:w===2?size():0);if(p<0)throw new FS.ErrnoError(28);return p;},
    mmap(s,length,position,prot,flags){
      const ptr=mod.ternMmapAlloc(length);if(!ptr)throw new FS.ErrnoError(48);
      read(mod.ternHeapU8(),ptr,length,position);return {ptr,allocated:true};
    },
    msync(s,buffer,offset,length,flags){if(!(flags&2))write(buffer,0,length,offset);return 0;},
    fsync(){if(writable)source.flush();return 0;}
  };
 };
})();

// Many simultaneous OPFS SyncAccessHandles fail on some WebKit versions.
// Bound each output to its reference size, using one shared backing handle.
self.TernStorageSlice=(handle,start,capacity)=>{
 let length=0;
 const valid=n=>Number.isSafeInteger(n)&&n>=0&&n<=capacity;
 if(!Number.isSafeInteger(start)||start<0||!valid(capacity))throw RangeError('Invalid output storage slice');
 const fill=(from,to)=>{
  const zeros=new Uint8Array(Math.min(1048576,to-from));
  while(from<to){const n=handle.write(zeros.subarray(0,Math.min(zeros.length,to-from)),{at:start+from});if(n<=0)throw Error('Output storage write failed');from+=n}
 };
 return {
  getSize:()=>length,
  read(bytes,{at=0}={}){if(!valid(at))throw RangeError('Output read offset');return handle.read(bytes.subarray(0,Math.max(0,Math.min(bytes.length,length-at))),{at:start+at})},
  write(bytes,{at=0}={}){if(!valid(at)||!valid(at+bytes.length))throw RangeError('Checkpoint output exceeds its reference size');if(at>length)fill(length,at);const n=handle.write(bytes,{at:start+at});length=Math.max(length,at+n);return n},
  truncate(size){if(!valid(size))throw RangeError('Output truncate size');if(size>length)fill(length,size);length=size},
  flush:()=>handle.flush()
 };
};

// Exact byte comparison against native file chunks, without a whole-file buffer.
self.TernVerifyStorage=async(source,spec,buffer)=>{
 if(!spec||!Number.isSafeInteger(spec.size)||spec.size<0||
    !Number.isSafeInteger(spec.chunkBytes)||spec.chunkBytes<1||spec.chunkBytes>buffer.length||
    !Array.isArray(spec.sha256)||spec.sha256.length!==Math.ceil(spec.size/spec.chunkBytes)||
    spec.sha256.some(h=>!/^[0-9a-f]{64}$/.test(h)))throw Error('Invalid reference chunk hashes');
 if(source.getSize()!==spec.size)return false;
 for(let i=0,pos=0;pos<spec.size;i++,pos+=spec.chunkBytes){
  const bytes=buffer.subarray(0,Math.min(spec.chunkBytes,spec.size-pos));
  if(source.read(bytes,{at:pos})!==bytes.length)return false;
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  if(hash!==spec.sha256[i])return false;
 }
 return true;
};

// The caller must terminate the trainer first. Copy already serialized checkpoint bytes
// after its WASM heap/GPU are released, then discard scratch and compact logs.
// Only host file I/O moves here; the compiled trainer produced all new values.
self.TernFinishCheckpoint=async(directory,result)=>{
 if(!result.compact)return; // Compatible with trainers predating deferred copies.
 const need=(ok,message)=>{if(!ok)throw Error(message)};
 const integer=n=>Number.isSafeInteger(n)&&n>=0;
 const {from,to}=result.compact;
 need(/^result-[a-f0-9-]+$/.test(result.backing)&&integer(from)&&integer(to)&&from>=to&&
   Array.isArray(result.copies)&&result.copies.length<=4096,'invalid checkpoint assembly');
 let backing,source;
 try {
  backing=await(await directory.getFileHandle(result.backing)).createSyncAccessHandle();
  const size=backing.getSize(),tail=size-from;
  need(tail>=0&&tail<=16*1048576,'invalid checkpoint metadata range');
  let end=0;
  const copies=[...result.copies].sort((a,b)=>a.target-b.target);
  for(const c of copies){
   need(typeof c.id==='string'&&/^(file-[a-f0-9-]+|result-[a-f0-9-]+|input-[0-9]+)$/.test(c.id)&&
     [c.offset,c.size,c.target].every(integer)&&c.target>=end&&c.target+c.size<=to,
     'invalid checkpoint copy range');
   if(c.id===result.backing)need(c.offset>=to&&c.offset+c.size<=from,'checkpoint copy overlaps output');
   end=c.target+c.size;
  }
  const buffer=new Uint8Array(1048576);
  async function copy(handle,start,target,length){
   for(let pos=0;pos<length;){
    const bytes=buffer.subarray(0,Math.min(buffer.length,length-pos));
    need(handle.read(bytes,{at:start+pos})===bytes.length,'short checkpoint copy read');
    for(let n=0;n<bytes.length;){
     const wrote=backing.write(bytes.subarray(n),{at:target+pos+n});
     need(wrote>0,'short checkpoint copy write');n+=wrote;
    }
    pos+=bytes.length;
    if(pos%(4*1048576)===0)await new Promise(resolve=>setTimeout(resolve,0));
   }
  }
  for(const c of copies){
   source=c.id===result.backing?backing:await(await directory.getFileHandle(c.id)).createSyncAccessHandle();
   need(c.offset+c.size<=source.getSize(),'checkpoint copy exceeds source');
   await copy(source,c.offset,c.target,c.size);
   if(source!==backing)source.close();source=null;
  }
  await copy(backing,from,to,tail);
  for(const record of result.records)if(record[1]>=from)record[1]-=from-to;
  result.records.sort((a,b)=>a[1]-b[1]);
  backing.truncate(to+tail);backing.flush();
 } finally {
  if(source&&source!==backing)source.close();
  backing?.close();
 }
};
