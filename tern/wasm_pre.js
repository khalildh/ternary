// Linked before every WebAssembly program's JavaScript (tern/wasm.py): under Node, the program sees the process's
// environment (TERN_GC_STRESS, TERN_SEED, ...), as a native program does. In a browser, a page sets Module.tern_env
// (an object of name -> value) before the script loads.
Module["preRun"] = [].concat(Module["preRun"] || [], function () {
    var src = typeof process !== "undefined" && process.env ? process.env : Module["tern_env"] || {};
    for (var k in src) ENV[k] = String(src[k]);
});
