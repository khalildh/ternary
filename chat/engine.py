"""Model backends and text streaming for the chat harness.

A backend turns prompt token ids into a stream of events:

    {"type": "prefill", "tokens": n, "ms": t}     the prompt was fed (n tokens kept: a longer prompt keeps its end)
    {"type": "token", "id": t}                    one generated token
    {"type": "end", "reason": r, "tokens": n, "ms": t}   r: stop (a stop token), max (max_new), length (context full),
                                                  cancelled

- TernBackend runs examples/chat_int.tern: compiled (ARM64 macOS: built once into build/chat_int) or in the
  interpreter. One process per reply; the program prints a line per token and the backend reads them as they come.
- HybridBackend runs examples/hybrid_int_gen.tern on an integer hybrid checkpoint (a RUN/step_NNNNN directory of
  examples/hybrid_int_train.tern), HybridRefBackend its numpy reference (tern/intref_hybrid_decode.py).
- RefBackend is the integer reference in numpy (tern/intref.py) with the same sampler (chat/sampling.py). It needs no
  compiler, and for the same seed it draws the tokens the interpreter draws.
"""

import os
import platform
import pty
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .sampling import Params, Sampler

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = ROOT / "examples" / "chat_int.tern"
SOURCES = [PROGRAM, ROOT / "examples" / "int_decode.tern"]


def native_ok():
    """The compiler targets ARM64 macOS."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def build_binary(out=ROOT / "build" / "chat_int", program=PROGRAM, sources=SOURCES):
    """Compile program (examples/chat_int.tern) unless the binary is newer than its sources."""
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
    def __init__(self, model_path, compiled=None, binary=None):
        self.model_path = str(model_path)
        self.compiled = native_ok() if compiled is None else compiled
        if self.compiled:
            self.cmd = [str(binary or build_binary())]
        else:
            self.cmd = [sys.executable, "-u", "-m", "tern", str(PROGRAM)]
        self.name = "tern-compiled" if self.compiled else "tern-interpreter"
        self.info = self._info()

    def _info(self):
        r = subprocess.run([*self.cmd, self.model_path, "--info"], capture_output=True, text=True, cwd=ROOT,
                           timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"{self.name} --info failed: {r.stderr or r.stdout}")
        kv = dict(f.split("=", 1) for f in r.stdout.split("info", 1)[1].split())
        n = {k: int(v) for k, v in kv.items()}
        return model_info(self.model_path, n["vocab"], n["max_len"], n["dim"], n["layers"], n["heads"], n["params"])

    def generate(self, prompt, params: Params, cancel=None):
        argv = [*self.cmd, self.model_path, "--prompt", ",".join(map(str, prompt)), *params.argv()]
        return run_stream(self.name, self.compiled, argv, cancel)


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

    def generate(self, prompt, params: Params, cancel=None):
        dec = self.R.Decoder(self.M)
        sample = Sampler(params, self.vocab)
        prompt = list(prompt)[max(0, len(prompt) - (self.max_len - 1)):]
        t0 = time.perf_counter()
        for t in prompt:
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


HYBRID_PROGRAM = ROOT / "examples" / "hybrid_int_gen.tern"
HYBRID_SOURCES = [HYBRID_PROGRAM] + [ROOT / "examples" / f for f in ("hybrid_int_decode.tern", "hybrid_int_model.tern",
                                                                     "hybrid_int_kernels.tern", "int_params.tern")]


def is_hybrid(path):
    """An integer hybrid checkpoint: RUN/step_NNNNN (examples/hybrid_int_train.tern) with RUN/cfg.npy."""
    p = Path(path)
    return p.is_dir() and (p / "E.npy").exists() and (p.parent / "cfg.npy").exists()


def hybrid_info(ckpt):
    cfg = np.load(Path(ckpt).parent / "cfg.npy").astype(int)
    V, D, NL, H, F, _, _, T = (int(x) for x in cfg)
    params = V * D + NL * (3 * D * D + D * D + 2 * F * D + D * F * F) + (2 * NL + 1) * D
    info = model_info(ckpt, V, T, D, NL, H, params)
    info["model"] = f"int-hybrid (ternary K/V, triadic FFN) d{D} L{NL} H{H} F{F}"
    return info


def hybrid_seed(params: Params):
    return params.seed if params.seed is not None else int.from_bytes(os.urandom(4), "little")


class HybridBackend:
    """examples/hybrid_int_gen.tern (stream=1) on an integer hybrid checkpoint: incremental decoding with the
    ternary K / V cache and the integer sampler (temperature, top-k; top-p and the penalty are not used)."""

    def __init__(self, ckpt, compiled=None, binary=None):
        self.model_path = str(ckpt)
        self.compiled = native_ok() if compiled is None else compiled
        if self.compiled:
            self.cmd = [str(binary or build_binary(ROOT / "build" / "hybrid_int_gen", HYBRID_PROGRAM, HYBRID_SOURCES))]
        else:
            self.cmd = [sys.executable, "-u", "-m", "tern", str(HYBRID_PROGRAM)]
        self.name = "tern-hybrid-compiled" if self.compiled else "tern-hybrid-interpreter"
        self.info = hybrid_info(self.model_path)

    def generate(self, prompt, params: Params, cancel=None):
        prompt = list(prompt)[max(0, len(prompt) - (self.info["max_len"] - 1)):]
        argv = [*self.cmd, self.model_path, "ids=" + ",".join(map(str, prompt)), f"n={params.max_new}",
                f"temp={float(params.temp):.6f}", f"topk={params.top_k}", f"seed={hybrid_seed(params)}",
                "stop=" + (",".join(map(str, params.stop)) or "-1"), "stream=1"]
        return run_stream(self.name, self.compiled, argv, cancel)


class HybridRefBackend:
    """The numpy reference of the hybrid decoder and sampler (tern/intref_hybrid_decode.py): the same tokens."""
    name = "reference-numpy-hybrid"

    def __init__(self, ckpt):
        from tern import intref_hybrid_decode as HD
        self.HD = HD
        self.cfg, self.par = HD.load_params(str(ckpt))
        self.info = hybrid_info(str(ckpt))

    def generate(self, prompt, params: Params, cancel=None):
        HD, T = self.HD, self.info["max_len"]
        prompt = list(prompt)[max(0, len(prompt) - (T - 1)):]
        tq = HD.q16(f"{float(params.temp):.6f}")
        seed = hybrid_seed(params)
        dec = HD.Decoder(self.cfg, self.par)
        t0 = time.perf_counter()
        for t in prompt:
            logits = dec.step([t])[0]
        yield {"type": "prefill", "tokens": len(prompt), "ms": int((time.perf_counter() - t0) * 1000)}
        t1 = time.perf_counter()
        n, reason = 0, "max"
        while n < params.max_new:
            if cancel is not None and cancel.is_set():
                yield {"type": "end", "reason": "cancelled", "tokens": n, "ms": None}
                return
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


def open_backend(kind, model_path):
    """kind: auto (compiled on ARM64 macOS, else the numpy reference), compiled, interp, ref. A directory with E.npy
    (an integer hybrid checkpoint, RUN/step_NNNNN) opens the hybrid's backends."""
    if kind == "auto":
        kind = "compiled" if native_ok() else "ref"
    if is_hybrid(model_path):
        if kind == "ref":
            return HybridRefBackend(model_path)
        return HybridBackend(model_path, compiled=kind == "compiled")
    if kind == "compiled":
        return TernBackend(model_path, compiled=True)
    if kind == "interp":
        return TernBackend(model_path, compiled=False)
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
