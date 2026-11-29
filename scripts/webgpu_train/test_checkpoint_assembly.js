const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const c={self:{},FileReaderSync:class{},Uint8Array,setTimeout};vm.createContext(c);
vm.runInContext(fs.readFileSync(__dirname+'/../../crowd/static/storage_fs.js','utf8'),c);
function fixture(){
 const input=Uint8Array.from({length:5*1048576+7},(_,i)=>(i*13)%251);
 const start=input.length+20,scratch=Uint8Array.from([5,6,7,8]),tail=Uint8Array.from([9,10,11]);
 const backing=new Uint8Array(start+scratch.length+tail.length);
 backing.set(scratch,start);backing.set(tail,start+scratch.length);
 const data=new Map([['input-0',input],['result-abc',backing]]),closed=[];
 let maxRead=0,maxWrite=0,writes=0;
 const directory={async getFileHandle(id){assert(data.has(id));return {async createSyncAccessHandle(){
  let live=true;
  return {getSize:()=>data.get(id).length,
   read(dst,{at}){assert(live);maxRead=Math.max(maxRead,dst.length);const bytes=data.get(id).subarray(at,at+dst.length);dst.set(bytes);return bytes.length},
   write(src,{at}){assert(live);maxWrite=Math.max(maxWrite,src.length);writes++;const n=Math.min(src.length,65537);data.get(id).set(src.subarray(0,n),at);return n},
   truncate(n){data.set(id,data.get(id).slice(0,n))},flush(){assert(live)},close(){assert(live);live=false;closed.push(id)}};
 }}}};
 const result={backing:'result-abc',compact:{from:start+4,to:start},
  copies:[{id:'input-0',offset:0,size:input.length,target:0},{id:'result-abc',offset:start,size:4,target:input.length}],
  records:[['/run/large',0,input.length],['/run/small',input.length,4],['/run/log',start+4,3]]};
 return {directory,result,data,input,scratch,tail,start,closed,stats:()=>({maxRead,maxWrite,writes})};
}
(async()=>{
 let f=fixture();await c.self.TernFinishCheckpoint(f.directory,f.result);
 const saved=f.data.get('result-abc');
 assert.deepEqual(saved.subarray(0,f.input.length),f.input);
 assert.deepEqual(saved.subarray(f.input.length,f.input.length+4),f.scratch);
 assert.deepEqual(saved.subarray(f.start),f.tail);
 assert.equal(f.result.records[2][1],f.start);
 assert.equal(saved.length,f.start+3);
 assert(f.stats().maxRead<=1048576&&f.stats().maxWrite<=1048576);
 assert.deepEqual(f.closed,['input-0','result-abc']);
 f=fixture();f.result.copies[1].offset=0;
 await assert.rejects(c.self.TernFinishCheckpoint(f.directory,f.result),/overlaps output/);
 assert.equal(f.stats().writes,0);assert.deepEqual(f.closed,['result-abc']);
 f=fixture();f.result.copies[0].offset=1;
 await assert.rejects(c.self.TernFinishCheckpoint(f.directory,f.result),/exceeds source/);
 assert.equal(f.stats().writes,0);assert.deepEqual(f.closed,['input-0','result-abc']);
 f=fixture();f.result.copies[0].id='../outside';
 await assert.rejects(c.self.TernFinishCheckpoint(f.directory,f.result),/copy range/);
 assert.equal(f.stats().writes,0);
 await c.self.TernFinishCheckpoint({},{});
 console.log('PASS: exact bounded checkpoint assembly, partial writes, metadata relocation, scratch truncation, invalid ranges, and handle cleanup');
})().catch(e=>{console.error(e);process.exit(1)});
