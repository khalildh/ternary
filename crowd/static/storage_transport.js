// Storage-backed implementation of the existing crowd checkpoint wire format.
// Callers supply writeChunks(path, asyncIterable) -> immutable Blob/File. They
// must write a fresh file, so applying a delta never invalidates its old input.
(function (g) {
  'use strict';
  const B = typeof module !== 'undefined' && module.exports ? require('./byte_sources.js') : g.AgentBytes;
  const enc = new TextEncoder(), dec = new TextDecoder();
  const need = (v, message) => {if (!v) throw Error(message)};
  const nameOK = n => typeof n === 'string' && n && !/[\/\\\s\x00-\x1f]/.test(n) && !n.startsWith('.');
  const same = (a,b) => a.length === b.length && a.every((x,i)=>x===b[i]);

  function reader(stream) {
    const input=stream.getReader(); let chunk=new Uint8Array(0), offset=0;
    async function more() {
      while(offset===chunk.length) {
        const next=await input.read(); if(next.done)return false;
        need(next.value instanceof Uint8Array,'non-byte bundle stream');
        chunk=next.value;offset=0;
      }
      return true;
    }
    return {
      async line() {
        const line=[];
        while(await more()) {
          const b=chunk[offset++];
          if(b===10)return dec.decode(new Uint8Array(line));
          need(line.length<4096,'bundle header too long');line.push(b);
        }
        need(line.length===0,'truncated bundle header');return null;
      },
      async bytes(n) {
        need(Number.isSafeInteger(n)&&n>=0&&n<=B.CHUNK_BYTES,'bundle read budget exceeded');
        const out=new Uint8Array(n);let written=0;
        while(written<n) {
          need(await more(),'truncated bundle payload');
          const count=Math.min(n-written,chunk.length-offset);
          out.set(chunk.subarray(offset,offset+count),written);offset+=count;written+=count;
        }
        return out;
      },
      async close() {try{await input.cancel()}finally{input.releaseLock()}},
    };
  }

  // Each body must be consumed before requesting the next entry. Size and
  // inventory budgets reject malformed streams before allocating their body.
  async function* entries(stream, {maxFileBytes=1073741824,maxTotalBytes=2147483648,maxFiles=4096}={}) {
    const r=reader(stream);let total=0,count=0;const seen=new Set();
    try {
      for(;;) {
        const line=await r.line();if(line===null)return;
        const parts=line.split(' '),[name,length,kind='raw']=parts,size=Number(length);
        need(parts.length>=2&&parts.length<=3&&nameOK(name)&&/^\d+$/.test(length)&&
          Number.isSafeInteger(size)&&size>=0&&size<=maxFileBytes,'invalid bundle entry');
        need(['raw','same','d8','d16','d32','d64'].includes(kind)&&!(kind==='same'&&size!==0),'invalid delta kind/size');
        need(!seen.has(name),'duplicate bundle file');seen.add(name);
        total+=size;count++;need(total<=maxTotalBytes&&count<=maxFiles,'bundle storage budget exceeded');
        let remaining=size;
        const body=(async function*(){
          while(remaining) {
            const bytes=await r.bytes(Math.min(remaining,B.CHUNK_BYTES));remaining-=bytes.length;yield bytes;
          }
        })();
        yield {name,size,kind,body};
        need(remaining===0,'bundle body was not consumed');
      }
    } finally {await r.close()}
  }

  async function npy(source) {
    if(!source||B.size(source)<12)return null;
    const p=await B.read(source,0,12);
    if(p[0]!==147||dec.decode(p.subarray(1,6))!=='NUMPY'||![1,2,3].includes(p[6]))return null;
    const view=new DataView(p.buffer,p.byteOffset,p.byteLength),start=p[6]===1?10:12;
    const n=start+(p[6]===1?view.getUint16(8,true):view.getUint32(8,true));
    if(n>65536||n>B.size(source))return null;
    const bytes=await B.read(source,0,n),text=dec.decode(bytes.subarray(start));
    const dtype=/'descr':\s*'([<|=])([iu])([1248])'/.exec(text);
    if(!dtype)return null;
    const bits=Number(dtype[3])*8;
    if((B.size(source)-n)%(bits/8)!==0)return null;
    return {bytes,start:n,bits};
  }
  const constructors={8:Int8Array,16:Int16Array,32:Int32Array,64:BigInt64Array};
  function arithmetic(a,b,bits,subtract) {
    need(a.length===b.length&&a.length%(bits/8)===0,'misaligned delta payload');
    const C=constructors[bits],x=new C(new Uint8Array(a).buffer),y=new C(new Uint8Array(b).buffer);
    for(let i=0;i<x.length;i++)x[i]=subtract?x[i]-y[i]:x[i]+y[i];
    return new Uint8Array(x.buffer);
  }
  async function* applyBody(entry,old) {
    if(entry.kind==='raw'){yield* entry.body;return}
    const header=await npy(old);
    need(header&&entry.kind==='d'+header.bits&&B.size(old)-header.start===entry.size,'bad stored delta');
    yield header.bytes;let offset=header.start;
    for await(const bytes of entry.body) {
      yield arithmetic(await B.read(old,offset,offset+bytes.length),bytes,header.bits,false);
      offset+=bytes.length;
    }
  }
  async function importState(gzipStream,old,write,limits) {
    const next=new Map();let logicalBytes=0;
    for await(const e of entries(gzipStream.pipeThrough(new DecompressionStream('gzip')),limits)) {
      const prior=old?.get(e.name);let file;
      if(e.kind==='same') {need(prior,'same entry has no previous file');file=prior}
      else file=await write(e.name,applyBody(e,prior));
      need(B.size(file)===(e.kind==='raw'?e.size:B.size(prior)), 'stored writer returned the wrong file size');
      logicalBytes+=B.size(file);
      need(logicalBytes<=(limits?.maxTotalBytes??2147483648),'checkpoint storage budget exceeded');
      next.set(e.name,file);
    }
    return next;
  }
  // Emit the same bytes as llm_core.deltaEntry, including its integer wrapping.
  async function* delta(name,current,old,currentHash) {
    need(nameOK(name),'invalid delta file name');
    if(old&&B.size(current)===B.size(old)&&
      (currentHash||await B.sha256(current))===await B.sha256(old)) {
      yield enc.encode(name+' 0 same\n');return;
    }
    const a=old&&await npy(current),b=old&&await npy(old);
    if(a&&b&&a.bits===b.bits&&a.start===b.start&&B.size(current)===B.size(old)&&same(a.bytes,b.bytes)) {
      yield enc.encode(`${name} ${B.size(current)-a.start} d${a.bits}\n`);
      for(let offset=a.start;offset<B.size(current);offset+=B.CHUNK_BYTES) {
        const end=Math.min(offset+B.CHUNK_BYTES,B.size(current));
        yield arithmetic(await B.read(current,offset,end),await B.read(old,offset,end),a.bits,true);
      }
    } else {
      yield enc.encode(`${name} ${B.size(current)} raw\n`);yield* B.chunks(current);
    }
  }
  function readable(chunks) {
    const iterator=chunks[Symbol.asyncIterator]();
    return new ReadableStream({
      async pull(controller) {try{const r=await iterator.next();if(r.done)controller.close();else controller.enqueue(r.value)}catch(e){controller.error(e)}},
      async cancel() {await iterator.return?.()},
    },{highWaterMark:0});
  }
  async function* chunksOf(stream) {
    const r=stream.getReader();try{for(;;){const x=await r.read();if(x.done)return;yield x.value}}
    finally{try{await r.cancel()}finally{r.releaseLock()}}
  }
  const api={entries,importState,delta,readable,chunksOf};
  g.AgentTransport=api;
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
})(typeof self!=='undefined'?self:globalThis);
