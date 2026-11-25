"""Model backends and text streaming for the chat harness.

A backend turns prompt token ids into a stream of events:

    {"type": "prefill", "tokens": n, "ms": t}     the prompt was fed (n tokens kept: a longer prompt keeps its end)
    {"type": "token", "id": t}                    one generated token
    {"type": "end", "reason": r, "tokens": n, "ms": t}   r: stop (a stop token), max (max_new), length (context full),
                                                  cancelled

- TernBackend runs examples/chat_int.tern: compiled (ARM64 macOS: built once into build/chat_int) or in the
  interpreter. One process per reply; the program prints a line per token and the backend reads them as they come.
- HybridBackend runs examples/hybrid_int_gen.tern on an integer hybrid checkpoint (a RUN/step_NNNNN directory of
  examples/hybrid_int_train.tern), steered turns too (steer= / start=): one persistent decoder per model (HybridServer,
  serve=1) that keeps the conversation's K / V cache between turns (docs/chat.md "Long conversations").
  HybridRefBackend is its numpy reference
  (tern/intref_hybrid_decode.py).
- RefBackend is the integer reference in numpy (tern/intref.py) with the same sampler (chat/sampling.py). It needs no
  compiler, and for the same seed it draws the tokens the interpreter draws.
- AttnBackend runs examples/chat_attn.tern: an attention model of triadic/train_memory.py (a run directory: args.json,
  model.safetensors) on the GPU in tern (examples/attn_model.tern, with its KV cache), compiled into build/chat_attn
  or in the interpreter. The run is exported once into build/chat_attn_models/ (triadic/export_attn.py). The
  sampler is chat_int's, on the logits rounded to 1/65536.
- MLXRunBackend is the same run in MLX (the reference for AttnBackend), with the same sampler on its logits rounded
  the same way. No KV cache: each token re-runs the context, which is at most the training length.
"""

import atexit
import hashlib
import json
import os
import platform
import pty
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from .sampling import Params, Sampler

PROGRAM = ROOT / "examples" / "chat_int.tern"
SOURCES = [PROGRAM, ROOT / "examples" / "int_decode.tern", ROOT / "examples" / "chat_gen.tern"]
ATTN_PROGRAM = ROOT / "examples" / "chat_attn.tern"
ATTN_SOURCES = [ATTN_PROGRAM, ROOT / "examples" / "attn_model.tern", ROOT / "examples" / "chat_gen.tern"]


def native_ok():
    """The compiler targets ARM64 macOS."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def build_binary(out=ROOT / "build" / "chat_int", program=PROGRAM, sources=SOURCES):
    """Compile a chat program (examples/chat_int.tern) unless the binary is newer than its sources."""
    from tern.compiler import build
    out = Path(out)
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        out.parent.mkdir(parents=True, exist_ok=True)
        build(program.read_text(), str(out), str(program))
    return out


def model_info(model_path, vocab, max_len, dim, layers, heads, params):
    return {"model": f"int-ternary-transformer d{dim} L{layers} H{heads}", "path": str(model_path), "vocab": vocab,
            "max_len": max_len, "dim": dim, "layers": layers, "heads": heads, "params": params}


class TernBackend:
    """A chat program in tern (examples/chat_int.tern; subclasses: other programs with the same protocol)."""
    program, sources, binary_path = PROGRAM, SOURCES, ROOT / "build" / "chat_int"
    args = ()                  # options before the prompt's (after the model path)
    env = {}

    def __init__(self, model_path, compiled=None, binary=None):
        self.model_path = str(model_path)
        self.compiled = native_ok() if compiled is None else compiled
        if self.compiled:
            self.cmd = [str(binary or build_binary(self.binary_path, self.program, self.sources))]
        else:
            self.cmd = [sys.executable, "-u", "-m", "tern", str(self.program)]
        self.name = "tern-compiled" if self.compiled else "tern-interpreter"
        self.info = self._info()

    def _run_info(self):
        r = subprocess.run([*self.cmd, self.model_path, *self.args, "--info"], capture_output=True, text=True,
                           cwd=ROOT, timeout=600, env={**os.environ, **self.env})
        if r.returncode != 0:
            raise RuntimeError(f"{self.name} --info failed: {r.stderr or r.stdout}")
        kv = dict(f.split("=", 1) for f in r.stdout.split("info", 1)[1].split())
        return {k: int(v) for k, v in kv.items()}

    def _info(self):
        n = self._run_info()
        return model_info(self.model_path, n["vocab"], n["max_len"], n["dim"], n["layers"], n["heads"], n["params"])

    def generate(self, prompt, params: Params, cancel=None):
        argv = [*self.cmd, self.model_path, *self.args, "--prompt", ",".join(map(str, prompt)), *params.argv()]
        env = {**os.environ, **self.env}
        # compiled stdout is block-buffered on a pipe: a pseudo-terminal makes it line-buffered
        if self.compiled:
            master, slave = pty.openpty()
            proc = subprocess.Popen(argv, stdout=slave, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, cwd=ROOT,
                                    env=env)
            os.close(slave)
            out = os.fdopen(master, "rb", buffering=0)
        else:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                    cwd=ROOT, env=env)
            out = proc.stdout
        ended = False
        try:
            for line in _lines(out):
                if cancel is not None and cancel.is_set():
                    break
                f = line.split()
                if not f:
                    continue
                if f[0] == "t":
                    yield {"type": "token", "id": int(f[1])}
                elif f[0] == "prefill":
                    yield {"type": "prefill", "tokens": int(f[1]), "ms": int(f[2])}
                elif f[0] == "end":
                    ended = True
                    yield {"type": "end", "reason": f[1], "tokens": int(f[2]), "ms": int(f[3])}
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            out.close()
            err = proc.stderr.read().decode(errors="replace")
            proc.stderr.close()
        if not ended:
            if cancel is not None and cancel.is_set():
                yield {"type": "end", "reason": "cancelled", "tokens": None, "ms": None}
            else:
                raise RuntimeError(f"{self.name} exited with {proc.returncode}: {err.strip()}")


def run_info(run, args):
    """The info of a train_memory.py run as the mlx and tern backends report it (params: their own count)."""
    return {"model": f"{Path(run).name}: {args['mixer']}+{args['ffn']} d{args['dim']} L{args['layers']} "
                     f"H{args['heads']} kv{args['kv_bits']}",
            "path": str(run), "max_len": args["seq_len"], "dim": args["dim"], "layers": args["layers"],
            "heads": args["heads"]}


def is_tern_run(run):
    """A run directory of examples/hybrid_train.tern (cfg.npy and the flat parameters), not of train_memory.py."""
    run = Path(run)
    return (run / "cfg.npy").exists() and not (run / "args.json").exists()


def run_tokenizer(run):
    """The tokenizer a run was trained with: a tern run's copy (RUN/tokenizer.json, or next to an integer hybrid
    checkpoint RUN/step_NNNNN), a Python run's corpus (args.json / config.json "corpus"), else TinyStories' (None for
    a model file)."""
    run = Path(run)
    if not run.is_dir():
        return None
    for d in (run, run.parent) if is_hybrid(run) else (run,):
        if (d / "tokenizer.json").exists():
            return d / "tokenizer.json"
    for f in ("args.json", "config.json"):
        if (run / f).exists():
            corpus = json.load(open(run / f)).get("corpus")
            if corpus:
                from ternary.corpus import tokenizer_path
                return tokenizer_path(corpus)
    return None


def export_run(run, cache=ROOT / "build" / "chat_attn_models"):
    """The examples/attn_model.tern model file of a run directory, exported once per weights file into cache."""
    run = Path(run).resolve()
    st = (run / "model.safetensors").stat()
    key = hashlib.sha1(f"{run}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
    out = Path(cache) / f"{run.name}-{key}" / "model.npz"
    if not out.exists():
        from triadic import export_attn
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"model.{os.getpid()}.npz")
        export_attn.save_model(*export_attn.load(run), tmp)
        os.replace(tmp, out)
    return out


class AttnBackend(TernBackend):
    """examples/chat_attn.tern on a train_memory.py attention run (a directory) or an exported model.npz (then
    max_len, the context, is given: the run's seq_len)."""
    program, sources, binary_path = ATTN_PROGRAM, ATTN_SOURCES, ROOT / "build" / "chat_attn"
    env = {"TERN_DEVICE": "auto"}          # each forward pass's kernel launches share command buffers

    def __init__(self, model, compiled=None, binary=None, max_len=None, cache=ROOT / "build" / "chat_attn_models"):
        model = Path(model)
        tern_run = is_tern_run(model)       # examples/hybrid_train.tern's: chat_attn.tern reads it as it is
        self.run_args = json.load(open(model / "args.json")) if model.is_dir() and not tern_run else None
        if max_len is None:
            max_len = (self.run_args["seq_len"] if self.run_args else
                       int(np.load(model / "cfg.npy")[7]) if tern_run else 256)
        self.args = ("--max-len", str(max_len))
        self.run = model
        super().__init__(export_run(model, cache) if model.is_dir() and not tern_run else model, compiled, binary)

    def _info(self):
        n = self._run_info()
        kv = "" if n["kv_bits"] == 0 else f" kv{n['kv_bits']}"
        info = {"model": f"{self.run.name}: attn+{'tri' if n['ffn'] else 'mlp'} d{n['dim']} L{n['layers']} "
                         f"H{n['heads']}{kv}", "path": str(self.run)}
        if self.run_args:
            info = run_info(self.run, self.run_args)
        return {**info, "vocab": n["vocab"], "max_len": n["max_len"], "dim": n["dim"], "layers": n["layers"],
                "heads": n["heads"], "params": n["params"]}


def _lines(f):
    """Lines of a pipe or a pty master (which raises EIO once the child has exited)."""
    buf = b""
    while True:
        try:
            chunk = os.read(f.fileno(), 4096)
        except OSError:
            chunk = b""
        if not chunk:
            break
        buf += chunk
        *done, buf = buf.split(b"\n")
        for line in done:
            yield line.decode().rstrip("\r")
    if buf.strip():
        yield buf.decode().rstrip("\r")


class RefBackend:
    name = "reference-numpy"

    def __init__(self, model_path):
        from tern import intref as R
        self.R = R
        self.M = R.IntModel(dict(np.load(model_path)))
        M = self.M
        self.vocab, dim, heads = M.E8.shape[0], M.D, M.n_heads
        self.max_len = len(M["rope"]) // dim * heads
        # as examples/chat_int.tern --info counts them: trits, the embedding, its row scales, the gains
        trits, gains = 0, dim
        for i in range(M.n_layers):
            trits += sum(M[f"layers.{i}.{k}.codes"].size for k in ("q", "k", "v", "o", "gate", "up", "down"))
            gains += sum(M[f"layers.{i}.{k}"].size for k in ("attn_norm", "attn_subln", "mlp_norm", "mlp_subln")) + 7
        params = trits + self.vocab * dim + self.vocab + gains
        self.info = model_info(model_path, self.vocab, self.max_len, dim, M.n_layers, heads, params)

    steers = True              # generate's steer (lens/steer.py)

    def generate(self, prompt, params: Params, cancel=None, steer=None):
        """steer: activation steering, None or ({layer: (D,) int64}, start): added to the residual from prompt
        position start on (lens/steer.py)."""
        dec = self.R.Decoder(self.M)
        sample = Sampler(params, self.vocab)
        cut = max(0, len(prompt) - (self.max_len - 1))
        prompt = list(prompt)[cut:]
        t0 = time.perf_counter()
        for i, t in enumerate(prompt):
            steer_at(dec, steer, i + cut)
            logits = dec.step(int(t))
        ctx = list(prompt)
        yield {"type": "prefill", "tokens": len(ctx), "ms": int((time.perf_counter() - t0) * 1000)}
        t1 = time.perf_counter()
        n, reason = 0, "max"
        while n < params.max_new:
            if cancel is not None and cancel.is_set():
                yield {"type": "end", "reason": "cancelled", "tokens": n, "ms": None}
                return
            tok = sample(logits, ctx)
            if tok in params.stop:
                reason = "stop"
                break
            yield {"type": "token", "id": tok}
            n += 1
            ctx.append(tok)
            if dec.pos >= self.max_len:
                reason = "length"
                break
            if n < params.max_new:
                logits = dec.step(tok)
        yield {"type": "end", "reason": reason, "tokens": n, "ms": int((time.perf_counter() - t1) * 1000)}


class MLXRunBackend:
    name = "mlx"

    def __init__(self, run):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from triadic import export_attn
        self.mx = mx
        self.m, args, cfg = export_attn.load(run)
        self.vocab, self.max_len = cfg.vocab_size, args["seq_len"]
        params = sum(v.size for _, v in tree_flatten(self.m.parameters()))
        self.info = {**run_info(run, args), "vocab": self.vocab, "params": params}

    def _logits(self, ctx):
        mx = self.mx
        lg = self.m(mx.array([ctx], dtype=mx.int32))[0, -1].astype(mx.float32)
        return np.rint(np.array(lg, dtype=np.float64) * 65536.0).astype(np.int64)

    def generate(self, prompt, params: Params, cancel=None):
        sample = Sampler(params, self.vocab)
        ctx = list(prompt)[max(0, len(prompt) - (self.max_len - 1)):]
        t0 = time.perf_counter()
        logits = self._logits(ctx)
        yield {"type": "prefill", "tokens": len(ctx), "ms": int((time.perf_counter() - t0) * 1000)}
        t1 = time.perf_counter()
        n, reason = 0, "max"
        while n < params.max_new:
            if cancel is not None and cancel.is_set():
                yield {"type": "end", "reason": "cancelled", "tokens": n, "ms": None}
                return
            tok = sample(logits, ctx)
            if tok in params.stop:
                reason = "stop"
                break
            yield {"type": "token", "id": tok}
            n += 1
            ctx.append(tok)
            if len(ctx) >= self.max_len:
                reason = "length"
                break
            if n < params.max_new:
                logits = self._logits(ctx)
        yield {"type": "end", "reason": reason, "tokens": n, "ms": int((time.perf_counter() - t1) * 1000)}


def run_stream(name, compiled, argv, cancel=None):
    """Run a model program that prints the event lines (prefill / t / end) and yield the events."""
    # compiled stdout is block-buffered on a pipe: a pseudo-terminal makes it line-buffered
    if compiled:
        master, slave = pty.openpty()
        proc = subprocess.Popen(argv, stdout=slave, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, cwd=ROOT)
        os.close(slave)
        out = os.fdopen(master, "rb", buffering=0)
    else:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                cwd=ROOT)
        out = proc.stdout
    ended = False
    try:
        for line in _lines(out):
            if cancel is not None and cancel.is_set():
                break
            f = line.split()
            if not f:
                continue
            if f[0] == "t":
                yield {"type": "token", "id": int(f[1])}
            elif f[0] == "prefill":
                yield {"type": "prefill", "tokens": int(f[1]), "ms": int(f[2])}
            elif f[0] == "end":
                ended = True
                yield {"type": "end", "reason": f[1], "tokens": int(f[2]), "ms": int(f[3])}
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        out.close()
        err = proc.stderr.read().decode(errors="replace")
        proc.stderr.close()
    if not ended:
        if cancel is not None and cancel.is_set():
            yield {"type": "end", "reason": "cancelled", "tokens": None, "ms": None}
        else:
            raise RuntimeError(f"{name} exited with {proc.returncode}: {err.strip()}")



HYBRID_PROGRAM = ROOT / "examples" / "hybrid_int_gen.tern"
HYBRID_SOURCES = [HYBRID_PROGRAM] + [ROOT / "examples" / f for f in ("hybrid_int_decode.tern", "hybrid_int_model.tern",
                                                                     "hybrid_int_kernels.tern", "int_params.tern")]


def is_hybrid(path):
    """An integer hybrid checkpoint: RUN/step_NNNNN (examples/hybrid_int_train.tern) with RUN/cfg.npy."""
    p = Path(path)
    return p.is_dir() and (p / "E.npy").exists() and (p.parent / "cfg.npy").exists()


def hybrid_info(ckpt):
    cfg = np.load(Path(ckpt).parent / "cfg.npy").astype(int)
    V, D, NL, H, F, KVQ, _, T = (int(x) for x in cfg[:8])          # (cfg[8]: the codes' levels, if not 127)
    params = V * D + NL * (3 * D * D + D * D + 2 * F * D + D * F * F) + (2 * NL + 1) * D
    info = model_info(ckpt, V, T, D, NL, H, params)
    kv = "ternary" if KVQ == 1 else f"{2 * KVQ + 1}-level"
    info["model"] = f"int-hybrid ({kv} K/V, triadic FFN) d{D} L{NL} H{H} F{F}"
    return info


def hybrid_seed(params: Params):
    return params.seed if params.seed is not None else int.from_bytes(os.urandom(4), "little")


def common_prefix(a, b):
    """The length of the longest common prefix of two id sequences."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    d = np.flatnonzero(np.asarray(a[:n], np.int64) != np.asarray(b[:n], np.int64))
    return int(d[0]) if len(d) else n


class KVDisk:
    """Saved K / V caches of one checkpoint and its decoder options (hybrid_int_gen kv_save / serve=1 save: PRE_meta,
    PRE_ids and per layer PRE_k / v / ks / vs .npy) in DIR/<key>/, PRE a hash of the ids. A save supersedes the
    caches whose ids are a prefix of its own (a conversation keeps one file: its latest), and the oldest (by last
    use) go once the directory is over max_gb (TERN_HYBRID_KVCACHE_MAX_GB, default 16)."""

    def __init__(self, root, key, max_gb=None):
        self.dir = Path(root) / key
        self.dir.mkdir(parents=True, exist_ok=True)
        gb = max_gb if max_gb is not None else float(os.environ.get("TERN_HYBRID_KVCACHE_MAX_GB", "16"))
        self.max_bytes = int(gb * 2 ** 30)

    def entries(self):
        """(PRE, ids) of every complete save, the ids memory-mapped."""
        out = []
        for f in self.dir.glob("*_ids.npy"):
            pre = str(f)[:-len("_ids.npy")]
            if Path(pre + "_meta.npy").exists():
                try:
                    out.append((pre, np.load(f, mmap_mode="r")))
                except (OSError, ValueError):
                    pass
        return out

    def best(self, prompt, below=None):
        """(n, PRE): the longest save whose ids are a prefix of prompt, at most `below` ids (default all); (0, None)."""
        top = len(prompt) if below is None else below
        best, pre = 0, None
        for p, ids in self.entries():
            n = len(ids)
            if best < n <= top and common_prefix(ids, prompt) == n:
                best, pre = n, p
        return best, pre

    def covered(self, ids):
        """Whether a save already holds ids (its own ids extend them)."""
        return any(len(e) >= len(ids) and common_prefix(e, ids) == len(ids) for _, e in self.entries())

    def path(self, ids):
        return str(self.dir / hashlib.sha1(np.asarray(ids, np.int64).tobytes()).hexdigest()[:16])

    def files(self, pre):
        name = Path(pre).name
        return [f for f in self.dir.glob(name + "_*.npy")]

    def remove(self, pre):
        for f in self.files(pre):
            f.unlink(missing_ok=True)

    def touch(self, pre):
        try:
            os.utime(pre + "_meta.npy")
        except OSError:
            pass

    def tidy(self, keep=None):
        """After a save (keep: its PRE): the saves it supersedes removed, then the least recently used while the
        directory is over the cap."""
        ents = self.entries()
        mine = next((ids for p, ids in ents if p == keep), None)
        if mine is not None:
            for p, ids in ents:
                if p != keep and len(ids) <= len(mine) and common_prefix(ids, mine) == len(ids):
                    self.remove(p)
        ents = [(p, os.path.getmtime(p + "_meta.npy"), sum(f.stat().st_size for f in self.files(p)))
                for p, _ in self.entries()]
        total = sum(s for _, _, s in ents)
        for p, _, s in sorted(ents, key=lambda e: e[1]):
            if total <= self.max_bytes:
                break
            if p != keep:
                self.remove(p)
                total -= s


class HybridServer:
    """One persistent decoder: hybrid_int_gen serve=1 (examples/hybrid_int_gen.tern), the model loaded once and its
    K / V cache kept between turns. It mirrors the ids of the positions the decoder has cached (ids) and how they
    were steered (steer: (key, start) or None). A turn sends only what follows the longest common prefix of those
    ids and its prompt: the decoder truncates its cache there (append-only: a regenerated or edited turn rolls back)
    and feeds the rest, then the reply joins the cache. The tokens are those of one run on the whole prompt."""

    def __init__(self, argv, name):
        self.argv, self.name = list(argv), name
        self.proc, self.ids, self.steer = None, [], None
        self.tmp = tempfile.mkdtemp(prefix="hybrid-serve-")
        self.cancel_path = os.path.join(self.tmp, "cancel")
        self.lock = threading.Lock()
        self._fin = weakref.finalize(self, HybridServer._stop, [None], self.tmp)

    @staticmethod
    def _stop(box, tmp):
        proc = box[0]
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(b"quit\n")
                proc.stdin.close()
                proc.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.err = open(os.path.join(self.tmp, "stderr"), "w+b")  # noqa: SIM115 (kept open: the process's stderr)
        # its own session: a Ctrl-C of the chat server reaches the server only (which then saves the cache, close)
        self.proc = subprocess.Popen([*self.argv, "serve=1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err, cwd=ROOT, env=dict(os.environ, TERN_LINE_BUFFERED="1"),
                                     start_new_session=True)
        self._fin.detach()
        self._fin = weakref.finalize(self, HybridServer._stop, [self.proc], self.tmp)
        self.ids, self.steer = [], None
        while not self._line().startswith("ready"):      # (notes before it: the options' tables)
            pass

    def _died(self):
        rc = self.proc.wait()
        self.err.seek(0)
        err = self.err.read().decode(errors="replace").strip()
        self.proc, self.ids, self.steer = None, [], None
        raise RuntimeError(f"{self.name} exited with {rc}: {err[-3000:]}")

    def _line(self):
        line = self.proc.stdout.readline()
        if not line:
            self._died()
        return line.decode().rstrip("\r\n")

    def _send(self, line):
        try:
            self.proc.stdin.write((line + "\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._died()

    def request(self, line):
        """A save / load / reset request: its reply line's fields (an `error` reply raises)."""
        self.start()
        self._send(line)
        f = self._line().split()
        if f[0] == "error":
            raise ValueError(f"{self.name}: {' '.join(f[1:])}")
        return f

    def reset(self):
        """The cache emptied."""
        self.request("reset")
        self.ids, self.steer = [], None

    def keep_for(self, prompt, steer):
        """The cached positions a prompt reuses: the common prefix of the cache's ids and the prompt, at most where
        either is steered unless both are steered alike, and short of the prompt's last token (a turn feeds one at
        least)."""
        n = common_prefix(self.ids, prompt)
        if self.steer != steer:
            n = min([n] + [s[1] for s in (self.steer, steer) if s is not None])
        return max(0, min(n, len(prompt) - 1))

    def clean(self):
        """The cached positions no steering touched (what a save keeps)."""
        return len(self.ids) if self.steer is None else min(len(self.ids), self.steer[1])

    def save(self, pre, upto=None):
        n = self.clean() if upto is None else upto
        self.request(f"save pre={pre} upto={n}")
        return n

    def load(self, pre):
        self.steer = None
        f = self.request(f"load pre={pre}")
        self.ids = [int(i) for i in np.load(pre + "_ids.npy")]
        assert len(self.ids) == int(f[1])
        return int(f[2])

    def generate(self, prompt, params, cancel=None, steer=None):
        """Stream one turn's events (as run_stream: prefill, token..., end). steer: None or (key, start, path of the
        (NL, D) vectors). Closing the generator early (a stop string) cancels the reply and reads it to its end, so
        the cache and its mirror stay in step."""
        with self.lock:
            self.start()
            prompt = [int(t) for t in prompt]
            state = None if steer is None else (steer[0], steer[1])
            keep = self.keep_for(prompt, state)
            try:
                os.unlink(self.cancel_path)
            except FileNotFoundError:
                pass
            line = (f"gen keep={keep} ids={','.join(map(str, prompt[keep:]))} n={params.max_new} "
                    f"temp={float(params.temp):.6f} topk={params.top_k} seed={hybrid_seed(params)} "
                    f"stop={','.join(map(str, params.stop)) or '-1'} cancel={self.cancel_path}")
            if steer is not None:
                line += f" steer={steer[2]} start={steer[1]}"
            self._send(line)
            toks, ended, cancelled = [], False, False
            try:
                while True:
                    f = self._line().split()
                    if not f:
                        continue
                    if f[0] == "t":
                        toks.append(int(f[1]))
                        if cancel is not None and cancel.is_set() and not cancelled:
                            Path(self.cancel_path).touch()
                            cancelled = True
                        if not cancelled:
                            yield {"type": "token", "id": int(f[1])}
                    elif f[0] == "prefill":
                        yield {"type": "prefill", "tokens": len(prompt), "ms": int(f[2]), "fed": int(f[1]),
                               "cached": keep}
                    elif f[0] == "end":
                        ended = True
                        self.ids = (prompt + toks)[:int(f[4])]
                        self.steer = state
                        yield {"type": "end", "reason": "cancelled" if cancelled else f[1], "tokens": int(f[2]),
                               "ms": int(f[3])}
                        return
                    elif f[0] == "error":
                        ended = True
                        raise ValueError(f"{self.name}: {' '.join(f[1:])}")
            finally:
                if not ended and self.proc is not None:     # closed early: cancel, and read up to the end line
                    Path(self.cancel_path).touch()
                    try:
                        while True:
                            f = self._line().split()
                            if f and f[0] == "t":
                                toks.append(int(f[1]))
                            elif f and f[0] in ("end", "error"):
                                if f[0] == "end":
                                    self.ids = (prompt + toks)[:int(f[4])]
                                    self.steer = state
                                break
                    except RuntimeError:
                        pass

    def close(self):
        self._fin()


class HybridBackend:
    """examples/hybrid_int_gen.tern on an integer hybrid checkpoint: incremental decoding with the ternary K / V cache
    and the integer sampler (temperature, top-k; top-p and the penalty are not used).

    By default one persistent decoder (HybridServer: serve=1) keeps the conversation's cache in memory, so a turn
    costs its new tokens only (docs/chat.md "Long conversations"); TERN_HYBRID_SERVE=0 (or a block decoder in
    TERN_HYBRID_ARGS: diffusion=1, spec=1, remask=) runs one process per reply (stream=1)."""

    prefix_cache = True        # (the chat server cuts an overlong conversation in blocks: build_prompt's block)

    def __init__(self, ckpt, compiled=None, binary=None, sparse=None):
        """sparse: a .npy of the cube's pair thresholds (NL, F^2) int64 (docs/integer_hybrid.md "Sparse pairs")."""
        self.model_path = str(ckpt)
        self.sparse = [f"sparse={sparse}"] if sparse else []
        self.compiled = native_ok() if compiled is None else compiled
        if self.compiled:
            self.cmd = [str(binary or build_binary(ROOT / "build" / "hybrid_int_gen", HYBRID_PROGRAM, HYBRID_SOURCES))]
        else:
            self.cmd = [sys.executable, "-u", "-m", "tern", str(HYBRID_PROGRAM)]
        self.name = "tern-hybrid-compiled" if self.compiled else "tern-hybrid-interpreter"
        self.info = hybrid_info(self.model_path)
        # TERN_HYBRID_ARGS: extra decoder options, e.g. "tmax=8192 rope=yarn" (docs/long_context.md); tmax= sets the
        # context the chat keeps
        self.extra = os.environ.get("TERN_HYBRID_ARGS", "").split()
        for a in self.extra:
            if a.startswith("tmax="):
                self.info = dict(self.info, max_len=int(a[5:]))
        # the block decoders (diffusion=1, spec=1, remask=R) don't steer: steered turns then go to the reference
        block = any(a.partition("=")[0] in ("diffusion", "spec", "remask") and a.partition("=")[2] != "0"
                    for a in self.extra)
        self.steers = not block
        self.serves = not block and os.environ.get("TERN_HYBRID_SERVE", "1") != "0"
        self.prefix_cache = self.serves
        self.server = None
        root = os.environ.get("TERN_HYBRID_KVCACHE", "")
        key = hashlib.sha1(f"{self.model_path}:{' '.join(self.sparse + self.extra)}".encode()).hexdigest()[:12]
        self.disk = KVDisk(root, key) if root else None
        self.kv_min = int(os.environ.get("TERN_HYBRID_KVCACHE_MIN", "4096"))
        self.save_each = os.environ.get("TERN_HYBRID_KVCACHE_SAVE", "switch") == "reply"
        if self.serves and self.disk is not None:
            atexit.register(self.close)

    steers = True              # generate's steer: the program's steer= / start= (lens/steer.py)

    def generate(self, prompt, params: Params, cancel=None, steer=None):
        """steer: as RefBackend's, None or ({layer: (D,) int64}, start): the vectors written to a temporary (NL, D)
        .npy for the program's steer= (zero rows: layers not steered), start counted in the prompt as given (the
        same positions as HybridRefBackend's when the prompt's start is cut to fit the context)."""
        cut = max(0, len(prompt) - (self.info["max_len"] - 1))
        prompt = list(prompt)[cut:]
        if self.serves:
            return self._served(prompt, params, cancel, steer, cut)
        fed, kv = self._kv_cache(prompt) if steer is None or not steer[0] else (prompt, [])
        argv = [*self.cmd, self.model_path, "ids=" + ",".join(map(str, fed)), f"n={params.max_new}",
                f"temp={float(params.temp):.6f}", f"topk={params.top_k}", f"seed={hybrid_seed(params)}",
                "stop=" + (",".join(map(str, params.stop)) or "-1"), "stream=1", *self.sparse, *self.extra, *kv]
        if steer is None or not steer[0]:
            return run_stream(self.name, self.compiled, argv, cancel)
        return self._steered(argv, steer, cut, cancel)

    def _server(self):
        if self.server is None:
            self.server = HybridServer([*self.cmd, self.model_path, *self.sparse, *self.extra], self.name)
        return self.server

    def _served(self, prompt, params, cancel, steer, cut):
        srv = self._server()
        path = None
        try:
            st = None
            if steer is not None and steer[0]:
                V = self._steer_matrix(steer)
                fd, path = tempfile.mkstemp(suffix=".npy", prefix="steer-", dir=srv.tmp)
                os.close(fd)
                np.save(path, V)
                st = (hashlib.sha1(V.tobytes()).hexdigest(), max(0, int(steer[1]) - cut), path)
            if self.disk is not None:
                with srv.lock:
                    self._disk_plan(srv, prompt, None if st is None else st[:2])
            yield from srv.generate(prompt, params, cancel, st)
            if self.disk is not None and self.save_each:
                with srv.lock:
                    self._save(srv)
        finally:
            if path:
                os.unlink(path)

    def _save(self, srv):
        """The in-memory cache's unsteered positions saved to the disk cache (if at least kv_min and not saved)."""
        n = srv.clean()
        if n < self.kv_min or self.disk.covered(srv.ids[:n]):
            return
        pre = self.disk.path(srv.ids[:n])
        srv.save(pre, n)
        self.disk.tidy(keep=pre)

    def _disk_plan(self, srv, prompt, state):
        """Before a turn: when it would discard at least kv_min cached positions (another conversation, an early
        turn edited), save them first; when a saved cache covers kv_min more of the prompt than memory does, load it."""
        srv.start()
        keep = srv.keep_for(prompt, state)
        if srv.clean() - keep >= self.kv_min:
            self._save(srv)
        n, pre = self.disk.best(prompt, len(prompt) - 1)
        if pre is not None and n - keep >= self.kv_min:
            srv.load(pre)
            self.disk.touch(pre)

    def close(self):
        """Save the conversation's cache (TERN_HYBRID_KVCACHE) and stop the decoder."""
        srv = self.server
        if srv is None:
            return
        try:
            if self.disk is not None and srv.proc is not None and srv.proc.poll() is None:
                with srv.lock:
                    self._save(srv)
        finally:
            srv.close()
            self.server = None

    def _kv_cache(self, prompt):
        """(one process per reply) TERN_HYBRID_KVCACHE=DIR: prefill a long document once (hybrid_int_gen kv_save /
        kv_load; docs/long_context.md "Saving the cache"). The longest cache saved in DIR (for this checkpoint and
        these options) whose ids are a proper prefix of the prompt is loaded and only the rest fed; a prompt of at
        least TERN_HYBRID_KVCACHE_MIN tokens (default 4096) saves its own cache for the next turn, superseding the
        saves it extends (KVDisk.tidy). Returns (the ids to feed, the extra options)."""
        if self.disk is None:
            return prompt, []
        self.disk.tidy()
        best, pre = self.disk.best(prompt, len(prompt) - 1)
        fed, kv = (prompt[best:], [f"kv_load={pre}"]) if pre else (prompt, [])
        if len(prompt) >= self.kv_min and len(prompt) > best:
            kv.append(f"kv_save={self.disk.path(prompt)}")
        return fed, kv

    def _steer_matrix(self, steer):
        cfg = np.load(Path(self.model_path).parent / "cfg.npy")
        NL, D = int(cfg[2]), int(cfg[1])
        V = np.zeros((NL, D), np.int64)
        for layer, v in steer[0].items():
            if not 0 <= int(layer) < NL:
                raise ValueError(f"steering layer {layer}: the model has {NL} layers")
            V[int(layer)] += np.asarray(v, np.int64).reshape(D)
        return V

    def _steered(self, argv, steer, cut, cancel):
        V = self._steer_matrix(steer)
        fd, path = tempfile.mkstemp(suffix=".npy", prefix="steer-")
        os.close(fd)
        try:
            np.save(path, V)
            start = max(0, int(steer[1]) - cut)
            yield from run_stream(self.name, self.compiled, [*argv, f"steer={path}", f"start={start}"], cancel)
        finally:
            os.unlink(path)


class HybridRefBackend:
    """The numpy reference of the hybrid decoder and sampler (tern/intref_hybrid_decode.py): the same tokens."""
    name = "reference-numpy-hybrid"

    def __init__(self, ckpt, sparse=None):
        from tern import intref_hybrid as IH
        from tern import intref_hybrid_decode as HD
        self.HD = HD
        self.cfg, self.par = HD.load_params(str(ckpt))
        self.thr = IH.load_thr(sparse, self.cfg) if sparse else None
        self.yarn, self.yarn_t0 = HD.rope_of(str(ckpt))    # a YaRN fine-tune's tables (rope.npy), as hybrid_int_gen
        self.qlevels = HD.qlevels_of(str(ckpt))            # quantized queries (qlevels.npy), as hybrid_int_gen
        self.window = HD.window_of(str(ckpt))              # local / global attention (window.npy), as hybrid_int_gen
        self.info = hybrid_info(str(ckpt))

    steers = True

    def generate(self, prompt, params: Params, cancel=None, steer=None):
        """steer: as RefBackend's."""
        HD, T = self.HD, self.info["max_len"]
        cut = max(0, len(prompt) - (T - 1))
        prompt = list(prompt)[cut:]
        tq = HD.q16(f"{float(params.temp):.6f}")
        seed = hybrid_seed(params)
        # yarn=None: the checkpoint's tables (cfg.yarn, cfg.ropeint of load_params; past its YaRN length L = tmax,
        # IH.yarn_at), as hybrid_int_gen
        dec = HD.Decoder(self.cfg, self.par, thr=self.thr, qlevels=self.qlevels, window=self.window)
        groups = getattr(self.cfg, "groups", None)
        if groups is not None:
            from tern import intref_head2 as H2
            members = H2.check_groups(groups, self.cfg.V)[2]
        t0 = time.perf_counter()
        for i, t in enumerate(prompt):
            steer_at(dec, steer, i + cut)
            logits = dec.step([t])[0]
        yield {"type": "prefill", "tokens": len(prompt), "ms": int((time.perf_counter() - t0) * 1000)}
        t1 = time.perf_counter()
        n, reason = 0, "max"
        while n < params.max_new:
            if cancel is not None and cancel.is_set():
                yield {"type": "end", "reason": "cancelled", "tokens": n, "ms": None}
                return
            if groups is not None:          # a two-level head: the group, then the token (HD.generate's draw)
                tok = H2.sample(dec.gl[0], lambda g: logits[members[g]], members, tq, params.top_k, seed, dec.pos,
                                0, 1)
            else:
                tok = HD.sample(logits, tq, params.top_k, seed, dec.pos)
            if tok in params.stop:
                reason = "stop"
                break
            yield {"type": "token", "id": tok}
            n += 1
            if n == params.max_new:
                break
            if dec.pos >= T:
                reason = "length"
                break
            logits = dec.step([tok])[0]
        yield {"type": "end", "reason": reason, "tokens": n, "ms": int((time.perf_counter() - t1) * 1000)}


def steer_at(dec, steer, i):
    """Set a reference decoder's steering for prompt position i: on from steer's start (the vectors then stay on for
    the reply)."""
    if steer is not None and i >= steer[1] and dec.steer is None:
        dec.steer = steer[0]


def steering_backend(backend):
    """A backend that steers (generate's steer) for the model of backend: itself (the references, and HybridBackend:
    the tern hybrid decoder steers, tests/test_steer.py), or the numpy reference of its model, opened once and kept
    on it (TernBackend: the same tokens as the compiled decoder, tests/test_chat.py). None when the model has no
    reference here (the attention runs)."""
    if getattr(backend, "steers", False):
        return backend
    ref = getattr(backend, "_steering_ref", None)
    if ref is None:
        path = backend.info.get("path") or getattr(backend, "model_path", None)
        if isinstance(backend, HybridBackend):
            ref = HybridRefBackend(path, sparse=next((a[7:] for a in backend.sparse), None))
        elif isinstance(backend, TernBackend) and not isinstance(backend, AttnBackend):
            ref = RefBackend(path)
        else:
            return None
        backend._steering_ref = ref
    return ref


def open_backend(kind, model_path, fs_image=None, fs_persist=False, fs_dir=None, fetch=None, ask=None, msg=None):
    """kind: auto (compiled on ARM64 macOS, else the numpy reference, or mlx for a run directory), compiled, interp
    (tern: examples/chat_int.tern, or examples/chat_attn.tern for a triadic/train_memory.py attention run
    directory), ref (an integer model), mlx (a run directory). An integer hybrid checkpoint (RUN/step_NNNNN with E.npy,
    RUN/cfg.npy) opens HybridBackend (compiled, interp) or HybridRefBackend (ref); one merged with the filesystem net
    (STEP/tfs/, tfs/merge.py) opens tfs/chat.py's TfsBackend (auto, ref; fs_image: a disk image mounted per conversation,
    fs_dir: one image per user, fs_persist: the files written back after every reply; docs/tfs.md; fetch: the fetch
    tool's {allow, cache, log}, off without it, docs/tfs_fetch.md; ask: the self-call tool's budget {calls, tokens,
    max_answer, log}, off without it, docs/tfs_ask.md; msg: agent messaging's {me, allow, spool, keys, ...}, off without
    it, docs/tfs_msg.md)."""
    merged_tools = ((Path(model_path) / "tools.json").exists() or
                    (Path(model_path) / "tfs" / "meta.npy").exists())
    if is_hybrid(model_path) and merged_tools:
        if kind not in ("auto", "ref"):
            raise NotImplementedError("merged skill checkpoint: the compiled model backend does not yet execute "
                                      "its skill circuits; use the reference backend until native integration lands")
        from tfs.chat import TfsBackend
        return TfsBackend(model_path, fs_image, persist=fs_persist, image_dir=fs_dir, fetch=fetch, ask=ask, msg=msg)
    if is_hybrid(model_path):
        if kind == "auto":
            kind = "compiled" if native_ok() else "ref"
        if kind == "ref":
            return HybridRefBackend(model_path)
        return HybridBackend(model_path, compiled=kind == "compiled")
    run = Path(model_path).is_dir()
    if kind == "mlx":
        return MLXRunBackend(model_path)
    if kind == "auto":
        kind = "compiled" if native_ok() or is_tern_run(model_path) else ("mlx" if run else "ref")
        if kind == "mlx":
            return MLXRunBackend(model_path)
    if kind in ("compiled", "interp"):
        return (AttnBackend if run else TernBackend)(model_path, compiled=kind == "compiled")
    if kind == "ref":
        return RefBackend(model_path)
    raise ValueError(f"unknown backend {kind!r}")


class TextStream:
    """Generated token ids -> text deltas. Holds back an incomplete UTF-8 character (byte-level BPE splits them
    across tokens), trailing whitespace and any tail that could be the start of a stop string; reports a stop string
    when one appears. A reply never ends in whitespace."""

    def __init__(self, decode, stop_strings=(), strip_leading=False):
        self.decode, self.stops = decode, [s for s in stop_strings if s]
        self.ids, self.sent, self.strip = [], "", strip_leading
        self.stopped = False

    def _text(self):
        t = self.decode(self.ids)
        return t.lstrip() if self.strip else t

    def push(self, tok):
        """The new text to show after token tok ("" while held back)."""
        self.ids.append(tok)
        text = self._text()
        for s in self.stops:
            i = text.find(s, max(0, len(self.sent) - len(s)))
            if i >= 0:
                self.stopped = True
                return self._emit(text[:i].rstrip())
        if text.endswith("�"):
            return ""
        hold = len(text) - len(text.rstrip())          # trailing whitespace: shown once text follows it
        for s in self.stops:
            for k in range(min(len(s) - 1, len(text)), 0, -1):
                if text.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        return self._emit(text[:len(text) - hold])

    def flush(self):
        """The text held back, at the end of a reply that did not stop on a stop string (trailing whitespace dropped)."""
        if self.stopped:
            return ""
        return self._emit(self._text().rstrip())

    def _emit(self, text):
        # decoded text only grows (byte-level BPE; an incomplete character is held back above)
        if not text.startswith(self.sent):
            return ""
        delta = text[len(self.sent):]
        self.sent = text
        return delta

    @property
    def text(self):
        return self.sent
