"""Serve the WebGPU training check (docs/wasm.md "Training on WebGPU"): a page that runs a crowd job of the integer
hybrid trainer (examples/hybrid_int_train.tern's web build) on the browser's GPU and compares the trained checkpoint
with a native run's, file by file (SHA-256).

    uv run python scripts/webgpu_train/serve.py --build DIR --state runs/next6-l8/step_03973 --job JOBDIR \\
        [--steps 16] [--ref NATIVE_RUN/step_00016] [--port 8790] [--host 127.0.0.1]

then open http://HOST:PORT/ in Chrome (another machine: see docs/wasm.md, the page needs a secure context). DIR holds
the web build hybrid_int_train.{js,wasm} (python -m tern.wasm examples/hybrid_int_train.tern --web,
TERN_WASM_HEAP_MB=12288); the kernels' WGSL is generated here from this checkout's tern/gpuk_wgsl.py and given to the
page, so a build of an earlier checkout still runs today's kernels. JOBDIR is a job's data dir (crowd_llm_tool
jobdata). --ref: the native run's checkpoint to compare with (hashed here).

Python because tern can't listen on a socket.
"""

import argparse
import hashlib
import json
import sys
import threading
import uuid
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from downloads import describe_file, serve_file, serve_compressed_chunk

ROOT = Path(__file__).resolve().parents[2]
RUN_FILES = ["cfg.npy", "rope.npy", "qlevels.npy", "window.npy", "diffusion.npy", "ropeint.npy", "rope_glob.npy",
             "codegate.npy", "groups.npy"]


def wgsl():
    """the WGSL of the trainer's gpu kernels (what tern/wasm.py embeds in a build of this checkout)"""
    sys.path.insert(0, str(ROOT))
    from tern import compiler, gpuk_wgsl
    got = {}

    def hook(prog):
        got["src"] = gpuk_wgsl.source(prog, prefix="tk_")
        return got["src"]

    saved = compiler.GPU_SOURCE
    compiler.GPU_SOURCE = hook
    try:
        src = ROOT / "examples" / "hybrid_int_train.tern"
        compiler.compile_source(src.read_text(), path=src)
    finally:
        compiler.GPU_SOURCE = saved
    return got["src"]


def paging_files(state):
    """Bounded OPFS slots for train's layer payloads; never MEMFS spill files."""
    import io
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from tern.intref_hybrid import Cfg, mat_names
    cfg = Cfg.load(state)
    if getattr(cfg, "NE", 0) > 1:
        raise ValueError("paged browser training does not yet support expert matrices")
    slots = []
    for i, (name, rows, cols) in enumerate(mat_names(cfg)):
        if i == 0:
            continue
        for suffix, dtype in ((".npy", "<i2"), (".m.npy", "<i2"), (".grad.npy", "<i4")):
            header = io.BytesIO()
            np.lib.format.write_array_header_1_0(header, dict(descr=dtype, fortran_order=False, shape=(rows, cols)))
            size = header.tell() + rows * cols * np.dtype(dtype).itemsize
            if suffix != ".grad.npy":
                source = state / (name + suffix)
                a = np.load(source, mmap_mode="r")
                if a.shape != (rows, cols) or a.dtype != np.dtype(dtype):
                    raise ValueError(f"paged checkpoint shape/dtype mismatch: {source.name}")
            slots.append([f"/run/pages/{i}{suffix}", size])
    return slots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2, help="TERN_THREADS; use 1 for a build without pthreads")
    ap.add_argument("--opts", default="etrit=1 mixed=4 dlen=128 dblock=16 mask_id=8 lr=26843",
                    help="Explicit trainer options; use mixed=0 for autoregressive skill tapes")
    ap.add_argument("--ref", default="")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--resident", type=int, default=1, help="TERN_GPU_RESIDENT (1: device copies kept across steps)")
    ap.add_argument("--gc-max-mb", type=int, default=0)
    ap.add_argument("--gpu-batch-mb", type=int, default=0)
    ap.add_argument("--gpu-pool-mb", type=int, default=0)
    ap.add_argument("--low-memory", action="store_true", help="Reuse gathered-head halves and gradient storage")
    ap.add_argument("--compact-gradient", action="store_true", help="Compact vocabulary gradients for portable trit-E training")
    ap.add_argument("--stream-embedding", action="store_true", help="Stream redundant trit-E checkpoint tensors instead of retaining them")
    ap.add_argument("--paged-training", action="store_true", help="Page layer tensors and gradients through OPFS; recompute layer activations")
    ap.add_argument("--portable", action="store_true", help="Tensor trainer with WebGPU integer matmuls, no subgroup kernels")
    ap.add_argument("--no-subgroups", action="store_true", help="Do not request WebGPU subgroups (device qualification)")
    ap.add_argument("--max-buffer-mb", type=int, default=0, help="Cap requested WebGPU buffer limits")
    ap.add_argument("--reports", type=Path, help="Accept explicitly started phone qualification receipts")
    a = ap.parse_args()
    build, state, job = Path(a.build), Path(a.state), Path(a.job)
    js = next(build.glob("*.js"))   # (the build's script, and its .wasm under the name the script asks for)
    routes = {"/": Path(__file__).parent / ("mobile_training_check.html" if a.portable else "index.html"), "/hit.js": js, "/" + js.stem + ".wasm": js.with_suffix(".wasm")}
    for name in ("opfs_check.html", "opfs_worker.js", "downloads.js", "mobile_training_check.html"):
        routes["/" + name] = Path(__file__).parent / name
    routes["/opfs.js"] = ROOT / "crowd/static/storage_fs.js"
    routes["/web/hybrid_int_train.js"] = js
    routes["/hybrid_int_train.wasm"] = js.with_suffix(".wasm")
    routes["/web/hybrid_int_train.wasm"] = js.with_suffix(".wasm")
    for name in ("llm_trainer.js", "storage_fs.js", "paged_job.js", "agent_package.js", "byte_sources.js"):
        routes["/static/" + name] = ROOT / "crowd/static" / name
    files = []
    for p in sorted(state.iterdir()):
        if p.is_file():
            routes[f"/state/{p.name}"] = p
            files.append([f"/state/{p.name}", f"state/{p.name}"])
    for f in RUN_FILES:  # (a run's files beside its step dirs: into the state dir, which the trainer reads first)
        if not (state / f).exists() and (state.parent / f).exists():
            routes[f"/state/{f}"] = state.parent / f
            files.append([f"/state/{f}", f"state/{f}"])
    for p in sorted(job.iterdir()):
        if p.is_file():
            routes[f"/job/{p.name}"] = p
            files.append([f"/job/{p.name}", f"job/{p.name}"])
    s = a.steps
    sys.path.insert(0, str(ROOT))
    from crowd.llm_jobs import job_args
    if min(s, a.seq, a.seed, a.threads) < 1:
        ap.error("steps, seq, seed and threads must be positive")
    args = ["train", "/run"] + job_args("/state", "/job", s, a.seq, a.seed, a.opts)
    ref = {}
    ref_sizes = {}
    ref_info = {}
    if a.ref:
        ref = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(a.ref).iterdir()) if p.is_file()}
        ref_sizes = {p.name: p.stat().st_size for p in sorted(Path(a.ref).iterdir()) if p.is_file()}
        ref_info = {p.name: describe_file(p) for p in sorted(Path(a.ref).iterdir()) if p.is_file()}
    env = {"TERN_DEVICE": "gpu", "TERN_THREADS": str(a.threads)}
    if a.portable: env["TERN_DEVICE"] = "cpu"  # WASM tensor matmuls independently route to initialized WebGPU.
    if a.no_subgroups: env["TERN_WEBGPU_SUBGROUPS"] = "0"
    if a.max_buffer_mb: env["TERN_WEBGPU_MAX_BUFFER_MB"] = str(a.max_buffer_mb)
    if a.low_memory: env.update(TERN_H2_LOW_MEMORY="1", TERN_TENSOR_STREAM_LOAD="1")
    if a.compact_gradient:
        if not (a.low_memory and a.portable): ap.error("--compact-gradient requires --low-memory --portable")
        env["TERN_H2_COMPACT_GRAD"] = "1"
    if a.stream_embedding:
        if not a.compact_gradient: ap.error("--stream-embedding requires --compact-gradient")
        env["TERN_H2_STREAM_E"] = "1"
    scratch = []
    if a.paged_training:
        if not a.stream_embedding: ap.error("--paged-training requires --stream-embedding")
        env["TERN_H2_PAGED"] = "1"
        scratch = paging_files(state)
    if a.gc_max_mb:
        env.update(TERN_GC_MAX_MB=str(a.gc_max_mb), TERN_GC_GROWTH="2", TERN_GC_STATS="1")
    if a.gpu_batch_mb: env["TERN_GPU_BATCH_MB"] = str(a.gpu_batch_mb)
    if a.gpu_pool_mb: env["TERN_GPU_POOL_MB"] = str(a.gpu_pool_mb)
    if a.resident:
        env["TERN_GPU_RESIDENT"] = "1"
    input_bytes = sum(routes['/' + url].stat().st_size for _, url in files)
    file_info = {path: describe_file(routes['/' + url]) for path, url in files}
    manifest = json.dumps({"chunkCompression": "gzip", "fileInfo": file_info, "files": files, "inputBytes": input_bytes, "args": args, "env": env, "out": f"/run/step_{s:05d}", "ref": ref, "refSizes": ref_sizes, "refInfo": ref_info,
                           "steps": s, "seq": a.seq, "scratch": scratch,
                           "scratchBytes": sum(size for _, size in scratch)}).encode()
    print("generating the kernels' WGSL ...", flush=True)
    kernels = wgsl().encode()

    class H(SimpleHTTPRequestHandler):
        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = 0
            if self.path != "/report" or not a.reports or not 0 < n <= 262144 or self.headers.get("Transfer-Encoding"):
                self.send_error(400)
                return
            self.connection.settimeout(15)
            try:
                result = json.loads(self.rfile.read(n))
                if not isinstance(result, dict): raise ValueError("object required")
            except (ValueError, OSError):
                self.send_error(400)
                return
            a.reports.mkdir(parents=True, exist_ok=True)
            receipt = uuid.uuid4().hex
            (a.reports / (receipt + ".json")).write_text(json.dumps(result, indent=2))
            body = json.dumps({"receipt": receipt}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            query = parse_qs(parsed.query, keep_blank_values=True)
            if path == '/opfs_check.html' and 'auto' not in query:
                # Human links use the resumable page; ?auto retains the harness.
                serve_file(self, Path(__file__).parent / 'mobile_training_check.html')
                return
            if 'chunk' in query:
                if path not in routes or not path.startswith(('/state/', '/job/')) or len(query['chunk']) != 1:
                    self.send_error(400, 'Invalid checkpoint request')
                    return
                serve_compressed_chunk(self, routes[path], query['chunk'][0])
                return
            if path == "/manifest.json":
                body, ctype = manifest, "application/json"
            elif path == "/hit.wgsl":
                body, ctype = kernels, "text/plain"
            elif path in routes:
                serve_file(self, routes[path])
                return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")  # (cross-origin isolated: the threads)
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *x):
            pass

    httpd = ThreadingHTTPServer((a.host, a.port), partial(H))
    print(f"serving http://{a.host}:{a.port}/ ({len(files)} files, {s} steps, reference: {len(ref)} files)", flush=True)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    t.join()


if __name__ == "__main__":
    main()
