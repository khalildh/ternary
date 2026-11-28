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
  let readStarted=false;
  const read=(buffer,offset,length,position)=>{
    if(!readStarted){readStarted=true;mod.ternStorageTrace?.(path,length,mod.ternMemoryBytes());}
    let done=0;
    while(done<length) {
      const n=Math.min(staging.length,length-done);
      const view=writable?staging.subarray(0,n):new Uint8Array(reader.readAsArrayBuffer(source.slice(position+done,position+done+n)));
      const got=writable?source.read(view,{at:position+done}):view.length;
      if(!got)break;
      buffer.set(view.subarray(0,got),offset+done);done+=got;
    }
    return done;
  };
  const write=(buffer,offset,length,position)=>{
    if(!writable)throw new FS.ErrnoError(69);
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
