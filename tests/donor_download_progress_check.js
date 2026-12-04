const assert = require('node:assert/strict');
const C = require('../crowd/static/llm_core.js');
const enc = new TextEncoder();
(async () => {
  const realNow = Date.now;
  let clock = 0;
  Date.now = () => clock;
  try {
  const bytes = Uint8Array.from({length: 8193}, (_, i) => (i * 137 + (i >> 3)) & 255);
  const files = new Map([['weights', bytes], ['config', enc.encode('fixture')]]);
  const compressed = await C.gzip(C.bundle(files));
  const stateHash = await C.manifestSha(files);
  const data = C.bundle(new Map([['train.bin', new Uint8Array([1, 2, 3])]]));
  const dataHash = await C.sha256hex(data);
  for (const storage of [false, true]) {
    for (const headerMode of ['length', 'unknown', 'encoded', 'proxy']) {
      const knownLength = headerMode === 'length' || headerMode === 'proxy';
      for (const corrupt of [false, true]) {
        const disk = new Map(), events = [];
        let trained = false;
        let requests = 0;
        const stop = new Error('stop after verified state reaches trainer');
        global.fetch = async url => {
          if (url.includes('/api/llm/job') && requests++ < 2) return new Response('wait 1\n');
          if (url.includes('/api/llm/job')) return new Response([
            'job fixture', 'mode full', 'state 0', 'steps 1',
            'state_sha ' + (corrupt ? '0'.repeat(64) : stateHash),
            'data /data', 'data_sha ' + dataHash, 'args fixture'
          ].join('\n'));
          if (url.endsWith('/data')) return new Response(data);
          assert.ok(url.includes('/llm/state/0'));
          let offset = 0;
          const headers = headerMode === 'unknown' ? {} : {'Content-Length': String(compressed.length)};
          if (headerMode === 'encoded') headers['Content-Encoding'] = 'gzip';
          if (headerMode === 'proxy') {
            headers['Content-Encoding'] = 'gzip';
            headers['Content-Length'] = '17'; // Proxy's wire length is not the decoded body's size.
            headers['X-Tern-Body-Bytes'] = String(compressed.length);
          }
          return new Response(new ReadableStream({pull(controller) {
            if (offset === compressed.length) return controller.close();
            clock += 500;
            const end = Math.min(offset + 17, compressed.length);
            controller.enqueue(compressed.slice(offset, end)); offset = end;
          }}), {headers});
        };
        const io = {
          storage,
          mkdir: async () => {},
          rmrf: async dir => {for (const key of disk.keys()) if (key.startsWith(dir + '/')) disk.delete(key)},
          writeFile: async (name, value) => disk.set(name, value),
          writeChunks: async (name, chunks) => {
            const parts = []; for await (const value of chunks) parts.push(value);
            const file = new Blob(parts); disk.set(name, file); return file;
          },
          readFile: async name => disk.get(name),
          say: (type, value) => events.push({type, ...value}),
          train: async () => {
            trained = true;
            for (const [name, expected] of files) {
              const actual = disk.get('/state/' + name);
              assert.deepEqual(storage ? new Uint8Array(await actual.arrayBuffer()) : actual, expected);
            }
            throw stop;
          }
        };
        await assert.rejects(C.run('http://fixture.invalid', 'fixture', io,
          {state:'/state', data:'/data', run:'/run', base:'/base'}),
          error => corrupt ? /state fails its SHA-256/.test(error.message) : error === stop);
        assert.equal(trained, !corrupt);
        assert.equal(events.filter(e => e.waitingForJob).length, 1);
        assert.match(events.find(e => e.waitingForJob).text, /has not assigned work/);
        assert.ok(events.some(e => e.text === 'Training job assigned; checking its instructions…'));
        const updates = events.filter(e => e.download);
        assert.ok(updates.length >= 2);
        assert.ok(updates[0].download.receivedBytes < compressed.length);
        assert.equal(updates.at(-1).download.receivedBytes, compressed.length);
        for (let i = 0; i < updates.length; i++) {
          assert.equal(updates[i].type, 'status');
          assert.equal(updates[i].download.totalBytes, knownLength ? compressed.length : null);
          assert.ok(updates[i].download.elapsedMs >= 0);
          const d = updates[i].download;
          if (knownLength) {
            assert.equal(d.percent, d.receivedBytes / compressed.length * 100);
            assert.ok(updates[i].text.includes(d.percent.toFixed(1) + '%'));
            if (d.remainingSeconds !== null && d.receivedBytes < compressed.length) {
              assert.equal(d.remainingSeconds,
                Math.ceil((compressed.length - d.receivedBytes) * d.elapsedMs / d.receivedBytes / 1000));
              assert.match(updates[i].text, /about .* left to download/);
            }
          } else {
            assert.equal(d.percent, null);
            assert.equal(d.remainingSeconds, null);
            assert.match(updates[i].text, /total size unknown/);
          }
          if (i) assert.ok(updates[i].download.receivedBytes >= updates[i-1].download.receivedBytes);
        }
        if (knownLength) {
          assert.match(updates[0].text, /estimating time left/);
          assert.ok(updates.some(e => e.download.remainingSeconds > 0));
          assert.equal(updates.at(-1).download.percent, 100);
          assert.equal(updates.at(-1).download.remainingSeconds, 0);
          assert.match(updates.at(-1).text, /download complete/);
        }
        if (storage) assert.ok(events.some(e => e.text?.includes('checking downloaded checkpoint: 2 / 2 files')));
      }
    }
  }
  console.log('PASS: download progress preserves exact state bytes and rejects corrupt manifests, with known/unknown/encoded lengths in both storage modes.');
  } finally { Date.now = realNow; }
})().catch(error => {console.error(error); process.exitCode = 1});
