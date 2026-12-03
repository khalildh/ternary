"""Memory32 GPU suspension must not silently fall back to a CPU-only runtime."""
import pytest
from tern import wasm
from test_wasm import memory_index_bits


def test_optional_unthreaded_flags(monkeypatch):
    monkeypatch.setenv("TERN_WASM_PTHREADS", "0")
    monkeypatch.setattr(wasm, "simd_lowers", lambda: True)
    for bits in (32, 64):
        assert "-pthread" not in wasm.compile_flags(bits)
        assert not any("PTHREAD" in f or f == "-pthread" for f in wasm.link_flags(bits))
    monkeypatch.setenv("TERN_WASM_PTHREADS", "1")
    assert "-pthread" in wasm.compile_flags(32)
    assert "-sPTHREAD_POOL_SIZE=8" in wasm.link_flags(32)
    monkeypatch.setenv("TERN_WASM_PTHREADS", "invalid")
    with pytest.raises(ValueError, match="TERN_WASM_PTHREADS"):
        wasm.compile_flags(32)


def test_asyncify_memory32_flags(monkeypatch):
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_MAX_MB", "4096")
    monkeypatch.setattr(wasm, "simd_lowers", lambda: True)
    assert "-DTERN_WASM_NO_JSPI" not in wasm.compile_flags(32)
    flags = wasm.link_flags(32)
    assert "-sMEMORY64=2" in flags and "-sMAXIMUM_MEMORY=4096MB" in flags
    assert "-sASYNCIFY=1" in flags and "-sJSPI=1" not in flags
    assert "-O2" in flags  # optimize Asyncify's generated control flow at link time
    monkeypatch.setenv("TERN_WASM_MAX_MB", "4097")
    with pytest.raises(ValueError, match="64..4096"): wasm.link_flags(32)


def test_legacy_defaults_and_invalid_mode(monkeypatch):
    monkeypatch.delenv("TERN_WASM_ASYNC", raising=False)
    monkeypatch.delenv("TERN_WASM_MAX_MB", raising=False)
    monkeypatch.setattr(wasm, "simd_lowers", lambda: True)
    assert "-DTERN_WASM_NO_JSPI" in wasm.compile_flags(32)
    assert "-sJSPI=1" in wasm.link_flags(64)
    assert "-sMAXIMUM_MEMORY=1024MB" in wasm.link_flags(32)
    monkeypatch.setenv("TERN_WASM_ASYNC", "typo")
    with pytest.raises(ValueError, match="TERN_WASM_ASYNC"): wasm.compile_flags(32)


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
@pytest.mark.parametrize("pthreads", ["0", "1"])
def test_memory32_repeated_async_returns(monkeypatch, tmp_path, pthreads):
    monkeypatch.setenv("TERN_WASM_PTHREADS", pthreads)
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", "256")
    js = wasm.link(["tests/wasm_async_smoke.c"], tmp_path / "probe.js", bits=32)
    assert memory_index_bits(js.with_suffix(".wasm")) == 32
    assert "WebAssembly.Suspending" not in js.read_text()
    code, out, err = wasm.run(js)
    assert code == 0, err
    assert out.strip() == "async result 3"


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
def test_browser_async_exit_status(monkeypatch, tmp_path):
    from test_wasm import in_chromium
    monkeypatch.setenv("TERN_WASM_PTHREADS", "0")
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", "256")
    wasm.link(["tests/wasm_async_smoke.c"], tmp_path / "probe.js", bits=32, env="web")
    runs = in_chromium(tmp_path, "probe.js", [
        "runIt(false, {})", "runIt(false, {ASYNC_EXIT_STATUS:'7'})",
        "runIt(false, {ASYNC_RETURN_STATUS:'9'})"])
    assert [r["code"] for r in runs] == [0, 7, 9]
    assert all(r["out"] == "async result 3\n" for r in runs)


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
def test_memory32_int8_packing(monkeypatch, tmp_path):
    from pathlib import Path
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", "256")
    path = Path("tests/wasm_pack_int8.tern").resolve()
    js = wasm.build(path.read_text(), tmp_path / "pack.js", path=path, bits=32)
    code, out, err = wasm.run(js)
    assert code == 0, err
    assert out == "int8 packing exact\n"


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
def test_memory32_full_trainer_error_exits_cleanly(monkeypatch, tmp_path):
    """A tiny probe misses V8 optimizer OOMs in the full Asyncify trainer."""
    from pathlib import Path
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", "256")
    path = Path("examples/hybrid_int_train.tern").resolve()
    js = wasm.build(path.read_text(), tmp_path / "trainer.js", path=path, bits=32)
    code, out, err = wasm.run(js, "train", str(tmp_path / "output"),
                              "from=/missing", "data=/missing", "tokens=1")
    assert code == 1, err[-2000:]
    assert "cannot open" in err and "Fatal" not in err


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
@pytest.mark.parametrize("heap_mb", [256, 3584])
def test_memory32_gpu_batches(monkeypatch, tmp_path, heap_mb):
    from pathlib import Path
    from test_wasm import in_chromium, interpret
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", str(heap_mb))
    monkeypatch.setenv("TERN_WASM_MAX_MB", "4096")
    path = Path("tests/wasm_gpu_batch.tern").resolve()
    source = path.read_text() + '\nprint("threads", parallel sum i in 0..100000 { i % 17 })\n'
    js = wasm.build(source, tmp_path / "b.js", path=path, bits=32, env="web")
    assert memory_index_bits(js.with_suffix(".wasm")) == 32
    runs = in_chromium(tmp_path, "b.js", [
        "(()=>{WebAssembly.Suspending=undefined;WebAssembly.promising=undefined;return runIt(true, {TERN_THREADS:'2'}, 32, 4096)})()"])
    result = runs[0]
    if not result["gpu"]: pytest.skip(result["reason"])
    assert result["code"] == 0, result["err"]
    assert result["out"] == interpret(source)[0]
    assert result["launches"] >= 25 and result["readback"]["memoryFlushes"] > 0


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
def test_worker_storage_libc_roundtrip(monkeypatch, tmp_path):
    import shutil
    from test_wasm import in_chromium
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", "256")
    wasm.link(["tests/wasm_storage_smoke.c"], tmp_path / "storage.js", bits=32, env="web")
    shutil.copy("crowd/static/storage_fs.js", tmp_path / "opfs.js")
    (tmp_path / "empty.js").write_text("")
    (tmp_path / "worker.js").write_text('''
importScripts('storage.js','opfs.js');
(async()=>{
 const root=await navigator.storage.getDirectory(), name='tern-test-'+crypto.randomUUID();
 const dir=await root.getDirectoryHandle(name,{create:true});let handle;
 try {
  const data=Uint8Array.from({length:3*1024*1024+7},(_,i)=>(i*13)&255);
  const file=await dir.getFileHandle('output',{create:true});handle=await file.createSyncAccessHandle();
  const mod=await TernProgram({noInitialRun:true,mainScriptUrlOrBlob:'storage.js'});
  TernStorageFile(mod,'/input/data',new File([data],'data'));
  TernStorageFile(mod,'/output/data',handle,true);
  const code=await mod.callMain([]);handle.close();handle=null;
  const out=new Uint8Array(await(await file.getFile()).arrayBuffer());
  data.set([97,98,99],10);
  postMessage({code,same:out.length===data.length-1&&out.every((x,i)=>x===data[i])});
 }catch(e){postMessage({error:String(e)})}
 finally {handle?.close();await root.removeEntry(name,{recursive:true})}
})();
''')
    [result] = in_chromium(tmp_path, "empty.js", ["new Promise((resolve,reject)=>{const w=new Worker('worker.js');w.onmessage=e=>{resolve(e.data);w.terminate()};w.onerror=e=>{reject(Error(e.message));w.terminate()}})"])
    assert result == {"code": 0, "same": True}


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
def test_memory32_high_address_pthread(monkeypatch, tmp_path):
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", "256")
    monkeypatch.setenv("TERN_WASM_MAX_MB", "4096")
    js = wasm.link(["tests/wasm_high_thread.c"], tmp_path / "thread.js", bits=32)
    code, out, err = wasm.run(js, timeout=60)
    assert code == 0, err
    assert out == "high-address pthread exact\n"


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
def test_portable_tensor_products_without_subgroups(monkeypatch, tmp_path):
    from pathlib import Path
    from test_wasm import in_chromium, interpret
    monkeypatch.setenv("TERN_WASM_ASYNC", "asyncify")
    monkeypatch.setenv("TERN_WASM_HEAP_MB", "256")
    path = Path("tests/wasm_gpu_mm.tern").resolve()
    wasm.build(path.read_text(), tmp_path / "mm.js", path=path, bits=32, env="web")
    [r] = in_chromium(tmp_path, "mm.js", [
        "runIt(true, {TERN_DEVICE:'cpu', TERN_WEBGPU_MIN:'0', TERN_WEBGPU_SUBGROUPS:'0', TERN_WEBGPU_MAX_BUFFER_MB:'1024'})"])
    if not r["gpu"]: pytest.skip(r["reason"])
    assert r["code"] == 0, r["err"]
    assert r["subgroups"] == "none" and r["maxBinding"] <= 1073741824
    assert r["calls"] >= 19 and r["launches"] == 0
    assert r["out"] == interpret(path.read_text())[0]
