const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const B = require('../crowd/static/byte_sources.js');
const A = require('../crowd/static/agent_package.js');

let largest = 0;
class SlicedBlob extends Blob {
  arrayBuffer() { throw Error('whole-file read prohibited'); }
  slice(start, end) {
    largest = Math.max(largest, end - start);
    assert.ok(end - start <= B.CHUNK_BYTES);
    return super.slice(start, end);
  }
}

(async () => {
  for (const n of [0, 1, 55, 56, 63, 64, 65, B.CHUNK_BYTES - 1, B.CHUNK_BYTES, B.CHUNK_BYTES + 7]) {
    const bytes = Uint8Array.from({length:n}, (_, i) => (i * 13 + (i >>> 8)) & 255);
    const expected = createHash('sha256').update(bytes).digest('hex');
    const file = new SlicedBlob([bytes]);
    assert.equal(await B.sha256(file), expected);
    assert.equal(await B.sha256(bytes), expected);
    assert.deepEqual(await A.files(new Map([['tensor.npy',file]])),
      Object.assign(Object.create(null), {'tensor.npy':{size:n,sha256:expected}}));
  }
  assert.equal(largest, B.CHUNK_BYTES);
  await assert.rejects(B.read(new Blob(['abc']), -1, 2), /bounds/);
  await assert.rejects(B.read(new Blob(['abc']), 0, 4), /bounds/);
  await assert.rejects(B.small(new Blob(['abc']), 2), /budget/);
  await assert.rejects(B.sha256({size:1}), /unsupported/);
  // Numpy shape checks consume a bounded header, then hash the exact payload.
  const headerText = "{'descr': '<i2', 'fortran_order': False, 'shape': (2097153,), }";
  const header = Buffer.alloc(128, 32);
  header.set([147,78,85,77,80,89,1,0]);header.writeUInt16LE(118,8);header.write(headerText,10);header[127]=10;
  const payload = Buffer.alloc(2097153*2, 17), original = new SlicedBlob([header,payload]);
  const changed = Buffer.from(payload); changed[1]++;
  const update = new SlicedBlob([header,changed]);
  const job = {allowed_files:['W.npy']};
  const receipt = await A.validateUpdate(job,new Map([['W.npy',original]]),new Map([['W.npy',update]]));
  assert.equal(receipt.updateSha256,await A.digest(await A.files(new Map([['W.npy',new Uint8Array(Buffer.concat([header,changed]))]]))));
  await assert.rejects(A.validateUpdate(job,new Map([['W.npy',original]]),
    new Map([['W.npy',new SlicedBlob([header,changed.subarray(1)])]])),/numpy size/);
  const wrongShape=Buffer.from(header);wrongShape.write('(1, 2097153)',header.indexOf('(2097153,)'));
  await assert.rejects(A.validateUpdate(job,new Map([['W.npy',original]]),
    new Map([['W.npy',new SlicedBlob([wrongShape,changed])]])),/numpy format changed/);
  console.log('PASS: chunked SHA-256 matches native crypto; bounded header checks reject truncated/reshaped updates.');
})().catch(e=>{console.error(e);process.exitCode=1});
