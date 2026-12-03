const assert=require('node:assert/strict');
const C=require('../crowd/static/llm_core.js'),T=require('../crowd/static/storage_transport.js'),B=require('../crowd/static/byte_sources.js');
const enc=new TextEncoder();let largest=0;
class Stored extends Blob {
  arrayBuffer(){throw Error('whole input read prohibited')}
  slice(a,b){largest=Math.max(largest,b-a);assert.ok(b-a<=B.CHUNK_BYTES);return super.slice(a,b)}
}
function npy(bits,count,delta=0) {
  const head=new Uint8Array(128);head.fill(32);head.set([147,78,85,77,80,89,1,0,118,0]);head[127]=10;
  head.set(enc.encode(`{'descr': '<i${bits/8}', 'fortran_order': False, 'shape': (${count},), }`),10);
  const Kind={8:Int8Array,16:Int16Array,32:Int32Array,64:BigInt64Array}[bits],values=new Kind(count);
  for(let i=0;i<count;i++)values[i]=bits===64?BigInt.asIntN(64,(1n<<63n)-1n-BigInt(i)+BigInt(delta)):2**(bits-1)-1-i+delta;
  const out=new Uint8Array(head.length+values.byteLength);out.set(head);out.set(new Uint8Array(values.buffer),128);return out;
}
async function collect(chunks){const parts=[];for await(const b of chunks)parts.push(b);return new Uint8Array(await new Blob(parts).arrayBuffer())}
async function* split(bytes){let i=0,k=0;const sizes=[1,127,4093,65537];while(i<bytes.length){const end=Math.min(i+sizes[k++%sizes.length],bytes.length);yield bytes.subarray(i,end);i=end}}
async function importBytes(bytes,old,limits){
  return T.importState(T.readable(split(bytes)).pipeThrough(new CompressionStream('gzip')),old,
    async(name,chunks)=>new Blob([await collect(chunks)]),limits);
}
(async()=>{
  const old=new Map(),current=new Map();
  for(const bits of [8,16,32,64]) {
    const n=bits===16?B.CHUNK_BYTES/2+7:19;
    old.set('i'+bits+'.npy',npy(bits,n));current.set('i'+bits+'.npy',npy(bits,n,5));
  }
  old.set('same',enc.encode('unchanged'));current.set('same',old.get('same'));
  old.set('raw',enc.encode('old'));current.set('raw',enc.encode('new payload'));
  old.set('shape.npy',npy(16,3));current.set('shape.npy',npy(16,4));
  current.set('empty',new Uint8Array());
  const prior=new Map([...old].map(([n,b])=>[n,new Stored([b])])),next=new Map([...current].map(([n,b])=>[n,new Stored([b])]));
  async function* generated(){for(const n of [...next.keys()].sort())yield* T.delta(n,next.get(n),prior.get(n))}
  const wire=await collect(generated());
  assert.deepEqual(wire,C.deltaBundle(current,old));
  const restored=await importBytes(wire,prior);
  for(const [n,b] of current)assert.equal(await B.sha256(restored.get(n)),await B.sha256(b));
  assert.strictEqual(restored.get('same'),prior.get('same'));
  const full=await importBytes(C.bundle(current),null);
  assert.equal(await C.manifestSha(full),await C.manifestSha(current));
  assert.equal(largest,B.CHUNK_BYTES);
  await assert.rejects(T.importState(new Blob([enc.encode('x 3 raw\nabc')]).stream().pipeThrough(new CompressionStream('gzip')),
    null,async(n,chunks)=>{await collect(chunks);return new Blob(['ab'])}),/wrong file size/);
  for(const text of ['../bad 0 raw\n','x 1 same\na','x -1 raw\n','x 2 d7\nab','x 0 raw\nx 0 raw\n',
    'x 4 raw\nabc','x 0 same\n','x 1 d16\na','x 999999999999999999999 raw\n','x 0 raw'])
    await assert.rejects(importBytes(enc.encode(text),null));
  await assert.rejects(importBytes(enc.encode('x 3 raw\nabc'),null,{maxFileBytes:2}),/invalid bundle/);
  await assert.rejects(importBytes(enc.encode('x 3 raw\nabc'),null,{maxTotalBytes:2}),/budget/);
  await assert.rejects(importBytes(enc.encode('x 0 raw\ny 0 raw\n'),null,{maxFiles:1}),/budget/);
  const hugeOld=new Map([['x',new Blob(['123'])]]);
  await assert.rejects(importBytes(enc.encode('x 0 same\n'),hugeOld,{maxTotalBytes:2}),/budget/);
  console.log('PASS: streamed raw/same/d8/d16/d32/d64 match existing bytes; wrapped values, chunk boundaries and malformed streams checked.');
})().catch(e=>{console.error(e);process.exitCode=1});
