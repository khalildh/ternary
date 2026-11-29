// callMain returns during Asyncify's first unwind. The browser must wait until
// every GPU suspension finishes before reading or transferring output files.
Module["callMain"] = function(args) {
  const result = callMain(args);
  // exit(status) during a resumed call is caught by Emscripten's callback
  // wrapper. whenDone can therefore resolve undefined even after exit(1).
  // Read the final runtime status after all suspensions, not that return value.
  return Asyncify.currData ? Asyncify.whenDone().then(value => value === undefined ? EXITSTATUS : value) : Promise.resolve(result);
};
Module["ternMemoryBytes"] = () => wasmMemory.buffer.byteLength;
// Bounded browser-storage adapters use the runtime's mmap allocator and a fresh
// heap view after growth; neither the checkpoint nor its outputs need MEMFS copies.
Module["ternMmapAlloc"] = size => mmapAlloc(size);
Module["ternHeapU8"] = () => new Uint8Array(wasmMemory.buffer);
