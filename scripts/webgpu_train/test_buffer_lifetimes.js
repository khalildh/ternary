// node scripts/webgpu_train/test_buffer_lifetimes.js
// Exercise ownership at the storage/GPU boundary, including shared WASM,
// memory growth while awaiting the GPU, EOF, missing transfer(), and errors.
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const gpuSource=fs.readFileSync(__dirname+'/../../tern/wasm_webgpu.js','utf8');
const storageSource=fs.readFileSync(__dirname+'/../../crowd/static/storage_fs.js','utf8');

function storage(transfer) {
 const buffers=[],source=Uint8Array.from({length:2*1048576+7},(_,i)=>i%251);
 const node={node_ops:{getattr:()=>({}),setattr(){}}};
 const c={self:{},Uint8Array,FileReaderSync:class{
  readAsArrayBuffer(bytes){const b=bytes.buffer;buffers.push(b);
   if(!transfer)Object.defineProperty(b,'transfer',{value:undefined});return b;}
 }};vm.createContext(c);vm.runInContext(storageSource,c);
 const mod={FS:{mkdirTree(){},writeFile(){},lookupPath:()=>({node})},ternMemoryBytes:()=>0};
 c.self.TernStorageFile(mod,'/input/data',{size:source.length,slice:(a,b)=>source.slice(a,b)});
 const out=new Uint8Array(source.length+20);
 assert.equal(node.stream_ops.read(null,out,3,source.length+10,0),source.length);
 assert.deepEqual(out.subarray(3,3+source.length),source);
 assert.ok(buffers.length>=4);
 if(transfer)assert.ok(buffers.every(b=>b.byteLength===0),'read chunks must be detached, including EOF');
 else assert.ok(buffers[0].byteLength>0,'fallback remains readable');
 assert.throws(()=>node.stream_ops.read(null,new Uint8Array(1),0,8,0),RangeError);
 if(transfer)assert.equal(buffers.at(-1).byteLength,0,'error path releases read buffer');
 // The writable path must keep its shared staging buffer reusable.
 const writes=[],handle={getSize:()=>source.length,
  read:(dst,{at})=>{const part=source.subarray(at,at+dst.length);dst.set(part);return part.length},
  write:(src,{at})=>{writes.push([at,src.slice()]);return src.length}};
 c.self.TernStorageFile(mod,'/output/data',handle,true);
 out.fill(0);assert.equal(node.stream_ops.read(null,out,0,source.length,0),source.length);
 assert.deepEqual(out.subarray(0,source.length),source);
 assert.equal(node.stream_ops.write(null,source,0,source.length,0),source.length);
 assert.equal(writes.reduce((n,[,s])=>n+s.length,0),source.length);
}

async function gpu(shared,failMap=false,invalidDestination=false) {
 const memory=new WebAssembly.Memory({initial:1,maximum:2,shared});
 const old=memory.buffer,buffers=[],uploads=[];
 const c={Module:{},wasmMemory:memory,Uint8Array,Uint32Array,SharedArrayBuffer,
  GPUBufferUsage:{STORAGE:1,COPY_DST:2,COPY_SRC:4,MAP_READ:8,UNIFORM:16},GPUMapMode:{READ:1}};
 vm.createContext(c);vm.runInContext(gpuSource,c);
 const g=c.Module.ternGPU;
 g.device={
  createBuffer:({size,usage})=>{const b={size,usage,data:new ArrayBuffer(size),destroyed:false,unmapped:false,
   mapAsync:async()=>{if(failMap)throw Error('map failed');memory.grow(1);new Uint32Array(b.data).set([123,456]);},
   getMappedRange:()=>b.data,unmap:()=>{b.unmapped=true;b.data.transfer(0)},destroy:()=>{b.destroyed=true}};
   buffers.push(b);return b;},
  queue:{writeBuffer:(b,offset,src)=>{uploads.push(src.buffer);new Uint8Array(b.data).set(new Uint8Array(src.buffer,src.byteOffset,src.byteLength),offset)},submit(){}},
  createBindGroup:()=>({}),createCommandEncoder:()=>({beginComputePass:()=>({setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},end(){}}),copyBufferToBuffer(){},finish:()=>({})})};
 g.pipeline={getBindGroupLayout:()=>({})};g.maxBinding=1048576;
 new Uint8Array(memory.buffer).set([1,2,3,4,5,6,7,8]);
 const call=g.mm(0,4,1,1,1,1,1,1,invalidDestination?200000:16);
 if(failMap||invalidDestination)await assert.rejects(call,failMap?/map failed/:/length|bounds|offset/i);
 else {assert.equal(await call,1);assert.deepEqual([...new Uint32Array(memory.buffer,16,2)],[123,456]);}
 assert.equal(uploads[0]===old,!shared,'only shared WASM needs an upload copy');
 assert.equal(uploads[1]===old,!shared);
 assert.ok(buffers.every(b=>b.destroyed),'GPU buffers released even on failure');
 if(!failMap)assert.ok(buffers.find(b=>b.usage===10).unmapped,'mapped readback released');
 assert.equal(g.calls,failMap||invalidDestination?0:1);
}

(async()=>{
 assert.equal(typeof ArrayBuffer.prototype.transfer,'function','test requires modern Node');
 storage(true);storage(false);
 await gpu(false);await gpu(true);await gpu(false,true);await gpu(false,false,true);
 console.log('PASS: bounded storage chunk lifetime; shared/unshared uploads; readback after memory growth; error cleanup.');
})().catch(e=>{console.error(e);process.exit(1)});
