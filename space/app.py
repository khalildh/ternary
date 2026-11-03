"""The Hugging Face Space: the chat harness (chat/) over the integer hybrid next6-l8, on the CPU (docs/hf_space.md).

    python space/app.py                      # in the Space's container (space/Dockerfile): port 7860

On start it fetches the model unless MODEL_DIR already holds it: the slim export (next6-l8-final-slim/*.tar.xz of the
private model repo, read with the HF_TOKEN secret), unpacked by bin/slim_ckpt into an inference checkpoint. Then it
serves chat/static/index.html and chat/server.py's /api/info, /api/generate and /v1/chat/completions over
chat/engine.py's HybridBackend: bin/hybrid_int_gen (examples/hybrid_int_gen.tern compiled for x86-64 Linux), one
persistent decoder with its K / V cache. The inspector, steering and the other lens/ endpoints are not served (too
heavy for 2 vCPUs). Limits for the free CPU tier: the context (TMAX), the new tokens per reply (MAX_NEW), one reply
at a time with at most QUEUE requests waiting.

Python, not tern: an HTTP server that spawns the decoder process and calls huggingface_hub (tern has no process
builtin).
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "chat").is_dir() else HERE      # the repository, or the Space's /app
sys.path.insert(0, str(ROOT))

REPO = os.environ.get("MODEL_REPO", "loveofdoing/tern-int-hybrid-114m-mix")
SLIM = os.environ.get("MODEL_FILE", "next6-l8-final-slim/next6-l8-final.tar.xz")
MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(ROOT / "model")))       # the unpacked run: MODEL_DIR/step_NNNNN
BIN = Path(os.environ.get("TERN_BIN", str(ROOT / "bin")))
TMAX = int(os.environ.get("TMAX", "2048"))
MAX_NEW = int(os.environ.get("MAX_NEW", "256"))
QUEUE = int(os.environ.get("QUEUE", "4"))
DEFAULTS = {"max_new": min(160, MAX_NEW), "temp": 0.7, "top_k": 40}


def find_step(run):
    steps = sorted(d for d in run.glob("step_*") if (d / "E.npy").exists())
    return steps[-1] if steps else None


def fetch_model():
    """MODEL_DIR/step_NNNNN, downloaded and unpacked on first start (the private repo: HF_TOKEN)."""
    step = find_step(MODEL_DIR) if MODEL_DIR.is_dir() else None
    if step is not None:
        return step
    archive = os.environ.get("MODEL_ARCHIVE")            # (tests: a local copy of the archive)
    if not archive:
        from huggingface_hub import hf_hub_download
        print(f"fetching {REPO}/{SLIM}", flush=True)
        archive = hf_hub_download(REPO, SLIM, token=os.environ.get("HF_TOKEN") or None)
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=MODEL_DIR.parent))
    with tarfile.open(archive) as t:
        t.extractall(tmp, filter="data")
    (src,) = list(tmp.iterdir())
    (sstep,) = [d.name for d in src.glob("step_*")]
    out = MODEL_DIR.with_name(MODEL_DIR.name + ".part")
    shutil.rmtree(out, ignore_errors=True)
    (out / sstep).mkdir(parents=True)
    print(f"unpacking {sstep}", flush=True)
    subprocess.run([str(BIN / "slim_ckpt"), "unpack", str(src), sstep[len("step_"):], str(out)], check=True)
    shutil.rmtree(tmp)
    out.rename(MODEL_DIR)
    return find_step(MODEL_DIR)


def lite_page(html):
    """chat/static/index.html without the inspector, steering and the sampler settings the hybrid ignores."""
    edits = [
        ('<a class="btn ghost" id="open-inspect"', '<a class="btn ghost" hidden id="open-inspect"'),
        ("  if (!m.error) {\n    const insp", "  if (false) {\n    const insp"),
        ("<h2>Steering</h2>", ""),
        ('id="max_new" min="8" max="4096"', f'id="max_new" min="8" max="{MAX_NEW}"'),
        ("<h1>Ternary Chat</h1>", '<h1>Ternary Chat</h1><span class="hint" style="font-size:12px">integer-only '
         'ternary hybrid, 225M params, base model (research demo: not factual, not safe for advice)</span>'),
        ("</style>", "#open-inspect, label:has(#steer-on), #steer-panel, label:has(#top_p), label:has(#penalty) "
                     "{ display: none !important; }\n</style>"),
    ]
    for a, b in edits:
        if a not in html:
            raise SystemExit(f"space/app.py: chat/static/index.html changed, no {a!r}")
        html = html.replace(a, b, 1)
    return html.encode()


def main():
    step = fetch_model()
    defaults = step / "chat_defaults.json"                   # chat/server.py model_defaults reads it
    defaults.write_text(json.dumps(DEFAULTS))
    os.environ.setdefault("TERN_HYBRID_ARGS", f"tmax={TMAX}")
    os.environ.setdefault("TERN_DEVICE", "cpu")

    from chat import server
    from chat.engine import HybridBackend
    from ternary.tokens import Tokenizer

    backend = HybridBackend(str(step), compiled=True, binary=BIN / "hybrid_int_gen")
    chat = server.Chat(backend, Tokenizer(step.parent / "tokenizer.json"), name="next6-l8")
    page = lite_page((ROOT / "chat" / "static" / "index.html").read_text())
    base = server.make_handler(chat)
    slots = threading.BoundedSemaphore(QUEUE + 1)             # the reply running and those waiting for chat.lock

    def clamp(body):
        p = body.setdefault("params", {}) or {}
        body["params"] = p
        p["max_new"] = max(1, min(int(p.get("max_new") or DEFAULTS["max_new"]), MAX_NEW))
        body.pop("steer", None)
        if body.get("max_tokens") is not None:
            body["max_tokens"] = min(int(body["max_tokens"]), MAX_NEW)
        body["max_completion_tokens"] = None
        return body

    class Handler(base):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif path in ("/api/info", "/v1/models"):
                super().do_GET()
            else:
                self._json({"error": "not served here"}, 404)

        def _body(self):
            return clamp(super()._body())

        def do_POST(self):
            path = self.path.split("?")[0]
            if path not in ("/api/generate", "/v1/chat/completions"):
                return self._json({"error": "not served here"}, 404)
            if not slots.acquire(blocking=False):
                return self._json({"error": "busy: too many requests waiting, try again in a minute"}, 503)
            try:
                super().do_POST()
            finally:
                slots.release()

    info = chat.info()
    print(f"{info['model']} ({info['params']:,} params) context {info['max_len']}, max new {MAX_NEW}, "
          f"{backend.name}", flush=True)
    httpd = server.ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "7860"))), Handler)
    httpd.daemon_threads = True
    print(f"serving on :{httpd.server_address[1]}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
