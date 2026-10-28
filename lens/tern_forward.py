"""The integer hybrid's hookable whole-sequence forward in tern (lens/tern/hybrid_forward.tern; docs/lens_tern.md),
behind the interface of lens/patching.py HybridRef: TernHybridRef(ckpt).forward(toks, edits, start, x0, want, record,
keep) -> (logits, rec), the same integers bit for bit, 6-10x faster than numpy on the 114M model (docs/lens_tern.md).

The program runs compiled (built once per version of its sources and of tern into build/lens_tern/), or in the
interpreter where compiling isn't possible (compiled=False, or the build failed), as one process per TernHybridRef that
keeps the model loaded and serves the forwards (serve=FIFO). Python here only spawns that process and moves arrays
through .npy files: tern has no process builtin.

Edits are declarative dicts (the program reads them as JSON), applied at their site in list order:

    {"site": "3.resid", "rows": [0] | None, "pos": [5, 6] | None, "cols": [0, 1] | None,
     "op": "set", "values": ints or an array}                  block := values (broadcast, numpy's rules)
     "op": "add", "values": ...                                 block := clip(block + values, +-(2^31 - 1))
     "op": "scale", "alpha": 2.0, "clip": 127                   block := clip(rint(block alpha), +-clip)

rows / pos / cols: index lists (None: all), each along its own axis: the block is arr[np.ix_(rows, pos, cols)] of the
site's (B, T, width) integers. lens/patching.py's tuple form {key: [(row, pos, cols, val), ...]} maps to it entry by
entry (from_patching): row an int b -> [b], a slice -> the indices it selects, an index array -> its list, slice(None)
-> None; val an array -> "set" with those values; a callable has no declarative form (use "add" / "scale"). Two index
arrays in one tuple index pointwise in numpy (arr[[0, 1], [3, 4]] is two cells) but as a block here: give one of them
as a list of one, or split the edit. to_patching gives the tuple form of declarative edits (callables for add /
scale), so HybridRef runs the same edits (the tests' oracle).

TernIntRef is the same for the integer transformer (lens/tern/int_forward.tern, lens/patching.py IntRef's interface;
docs/lens_tern.md "The integer transformer"): its op add saturates as the model's iadd, to -2^31 .. 2^31 - 1.
"""

import atexit
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import weakref
from pathlib import Path

import numpy as np

from ternary.paths import BUILD, ROOT

I64 = np.int64
I32MAX = (1 << 31) - 1
PROGRAM = ROOT / "lens" / "tern" / "hybrid_forward.tern"
EXAMPLES = ROOT / "examples"
SOURCES = [PROGRAM, ROOT / "lens" / "tern" / "hooks.tern", EXAMPLES / "hybrid_int_model.tern",
           EXAMPLES / "hybrid_int_kernels.tern", EXAMPLES / "int_params.tern", EXAMPLES / "trit_update.tern",
           ROOT / "tern" / "std" / "json.tern"]
INT_PROGRAM = ROOT / "lens" / "tern" / "int_forward.tern"          # the integer transformer's (TernIntRef)
INT_SOURCES = [INT_PROGRAM, ROOT / "lens" / "tern" / "hooks.tern", EXAMPLES / "int_tensor.tern",
               ROOT / "tern" / "std" / "json.tern"]
I32MIN = -(1 << 31)
INLINE_MAX = 64            # values with more elements go to the program as an .npy file (values_file)
_LOCK = threading.Lock()
_LIVE = weakref.WeakSet()       # the TernHybridRefs / TernIntRefs with a server process: stopped at exit


@atexit.register
def _close_all():
    for r in list(_LIVE):
        r.close()


def _die_with_parent():
    """(Linux, in the child before exec) SIGTERM when the parent dies: a server never outlives its Python process,
    even one killed without its atexit (elsewhere close() and atexit stop it)."""
    import ctypes
    import signal
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)          # PR_SET_PDEATHSIG


_SPAWN = []                     # (Linux) the thread that starts the servers, and its queue


def _popen(argv, **kw):
    """subprocess.Popen of a server. On Linux from one daemon thread that lives as long as the process: the parent
    death signal follows the thread that forked, so a server started by a short-lived thread (a request handler)
    would end with it."""
    if not sys.platform.startswith("linux"):
        return subprocess.Popen(argv, **kw)
    import queue
    with _LOCK:
        if not _SPAWN:
            q = queue.Queue()

            def loop():
                while True:
                    a, k, box = q.get()
                    try:
                        box.put((subprocess.Popen(a, preexec_fn=_die_with_parent, **k), None))
                    except Exception as e:           # noqa: BLE001 - handed to the caller
                        box.put((None, e))
            threading.Thread(target=loop, name="lens-tern-spawn", daemon=True).start()
            _SPAWN.append(q)
    box = queue.Queue()
    _SPAWN[0].put((argv, kw, box))
    proc, err = box.get()
    if err is not None:
        raise err
    return proc


def env():
    """The environment the program runs in: its imports (TERN_PATH=examples), the CPU, and threads only for kernels
    of at least 1 ms of work (TERN_PAR_MIN; most of this forward's tensors are small, (T, D), and threads that wake
    for them cost more than they save, the more so on a loaded machine: 25% of the time on the 114M model)."""
    e = dict(os.environ)
    e["TERN_PATH"] = os.pathsep.join([str(EXAMPLES)] + [p for p in e.get("TERN_PATH", "").split(os.pathsep) if p])
    e["TERN_DEVICE"] = "cpu"
    e.setdefault("TERN_PAR_MIN", "1000000")
    return e


def scratch_dir():
    """Where a forward's arrays go: /dev/shm (memory) where there is one (a 114M model's logits for 60 tokens are
    85 MB), else the default temporary directory."""
    return "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None


def binary_path(program=PROGRAM, sources=SOURCES):
    """build/lens_tern/<program>-<hash> (hybrid_forward by default): one binary per version of the sources and of
    tern's compiler, runtime and std (worktrees share build/)."""
    h = hashlib.sha256()
    tern = ROOT / "tern"
    for p in list(sources) + sorted([*tern.glob("*.py"), *tern.glob("*.c"), *tern.glob("*.h"), *tern.glob("*.m"),
                               *(tern / "std").glob("*.tern")]):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return BUILD / "lens_tern" / f"{Path(program).stem}-{h.hexdigest()[:16]}"


def build_binary(program=PROGRAM, sources=SOURCES):
    """Compile the program (hybrid_forward.tern by default) unless this version is built; the binary's path."""
    out = binary_path(program, sources)
    with _LOCK:
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        r = subprocess.run([sys.executable, "-c", "import sys; from tern.compiler import build; "
                            "build(open(sys.argv[1]).read(), sys.argv[2], sys.argv[1])", str(program), str(tmp)],
                           cwd=ROOT, env=env(), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"building {Path(program).name} failed:\n{r.stderr[-3000:]}")
        os.replace(tmp, out)
    return out


# ------------------------------------------------------------------ edits

def _idx(v):
    if v is None:
        return None
    if isinstance(v, slice):
        raise ValueError("an index slice: give a list (or None for all)")
    return [int(i) for i in np.atleast_1d(np.asarray(v)).reshape(-1)]


def check_edit(e):
    """A declarative edit, checked and normalized (lists of ints, op, values as an int64 array)."""
    if not isinstance(e, dict) or "site" not in e:
        raise ValueError(f"edit {e!r}: a dict with a site")
    op = e.get("op", "set")
    out = {"site": str(e["site"]), "rows": _idx(e.get("rows")), "pos": _idx(e.get("pos")),
           "cols": _idx(e.get("cols")), "op": op}
    if op in ("set", "add"):
        if "values" not in e:
            raise ValueError(f"edit {e['site']} {op}: needs values")
        v = np.asarray(e["values"])
        if not np.issubdtype(v.dtype, np.integer):
            raise ValueError(f"edit {e['site']} {op}: integer values (the site's own format)")
        if v.ndim > 3:
            raise ValueError(f"edit {e['site']}: values of rank {v.ndim} > 3")
        out["values"] = v.astype(I64)
    elif op == "scale":
        out["alpha"] = float(e["alpha"])
        out["clip"] = int(e.get("clip", I32MAX))
    else:
        raise ValueError(f"op {op!r}: set, add or scale")
    return out


def to_json(edits, tmp):
    """The JSON the program reads; large values go to .npy files in tmp (rank 3, values_file)."""
    out = []
    for i, e in enumerate(edits):
        d = {k: e[k] for k in ("site", "rows", "pos", "cols", "op")}
        if e["op"] == "scale":
            d["alpha"], d["clip"] = e["alpha"], e["clip"]
        else:
            v = e["values"]
            if v.size > INLINE_MAX:
                f = Path(tmp) / f"values_{i}.npy"
                np.save(f, np.ascontiguousarray(v.reshape((1,) * (3 - v.ndim) + v.shape)))   # (a broadcast view: C order)
                d["values_file"] = str(f)
            else:
                d["values"] = v.tolist()
        out.append(d)
    return json.dumps(out)


def _ix(lst, n, shape):
    return (np.arange(n) if lst is None else np.asarray(lst, I64)).reshape(shape)


def to_patching(edits, B, T, D, F2, add_lo=-I32MAX):
    """lens/patching.py's tuple form of declarative edits, {key: [(rows, pos, cols, val)]}, for a batch (B, T) of a
    model of width D and L.hidden of width F2 (the hybrid's 2F codes, the integer transformer's F): the indices as
    broadcasting arrays (nr, 1, 1), (1, np, 1), (1, 1, nc) (so numpy selects the block) and val a callable on the
    block. HybridRef.forward (IntRef.forward) runs them at the same hooks (the tests' oracle). add_lo: op add's lower
    bound, -(2^31 - 1) (the hybrid's clampc), or -2^31 for the integer transformer (its iadd, I32MIN)."""
    out = {}
    for e in map(check_edit, edits or ()):
        W = F2 if e["site"].endswith(".hidden") else D

        def val(cur, e=e):
            if e["op"] == "set":
                return np.broadcast_to(e["values"], cur.shape)
            if e["op"] == "add":
                return np.clip(cur + e["values"], add_lo, I32MAX)
            return np.clip(np.rint(cur * e["alpha"]), -e["clip"], e["clip"]).astype(I64)
        out.setdefault(e["site"], []).append((_ix(e["rows"], B, (-1, 1, 1)), _ix(e["pos"], T, (1, -1, 1)),
                                              _ix(e["cols"], W, (1, 1, -1)), val))
    return out


def from_patching(edits, B=None, T=None, D=None, F2=None):
    """Declarative edits of lens/patching.py's tuple form {key: [(row, pos, cols, values)]} (values arrays; see the
    module docstring for the indexing). B, T, D, F2: the batch's rows and positions and the sites' widths (L.hidden:
    F2), which resolve slices (slice(a, None) selects up to the axis's end); a slice other than slice(None) needs its
    axis' size."""
    out = []
    for key, es in (edits or {}).items():
        W = F2 if key.endswith(".hidden") else D
        for b, pos, cols, val in es:
            if callable(val):
                raise ValueError(f"{key}: a callable edit has no declarative form (use op add / scale)")

            def lst(i, n, axis):
                if isinstance(i, slice):
                    if i == slice(None):
                        return None
                    if n is None:
                        raise ValueError(f"{key}: a {axis} slice {i} needs the axis' size (from_patching(..., B, T, "
                                         f"D, F2))")
                    return list(range(*i.indices(n)))
                return _idx(i)
            out.append({"site": key, "rows": lst(b, B, "row"), "pos": lst(pos, T, "position"),
                        "cols": lst(cols, W, "column"), "op": "set", "values": np.asarray(val, I64)})
    return out


# ------------------------------------------------------------------ the forward

class _TernRef:
    """What TernHybridRef and TernIntRef share: the program's process (a server per instance, or one per forward), the
    arrays through .npy files, the forward's options. A subclass sets program, ckpt (the model's path, the program's
    first argument), cmd, opts, dim, persistent and the server's fields (_init_server)."""
    program = PROGRAM

    def _command(self, compiled, program, sources):
        """The program's command: its binary (built when needed), or the interpreter where compiling fails
        (compiled=False asks for it)."""
        self.cmd = None
        if compiled is None or compiled:
            try:
                self.cmd = [str(build_binary(program, sources))]
            except (RuntimeError, OSError) as err:
                if compiled:
                    raise
                print(f"lens.tern_forward: compiling failed, using the interpreter ({str(err)[:200]})",
                      file=sys.stderr)
        if self.cmd is None:
            self.cmd = [sys.executable, "-m", "tern", str(program)]
        self.compiled = self.cmd[0] != sys.executable

    def _init_server(self, persistent):
        self.persistent = persistent
        self._proc = self._dir = self._err = None
        self._lines, self.ran_on = [], None
        self._lock = threading.Lock()

    # -------------------------------------------------------------- the server process

    def _start(self):
        self._dir = tempfile.TemporaryDirectory(prefix="lens_tern_srv_")
        fifo = f"{self._dir.name}/req"
        os.mkfifo(fifo)
        self._err = open(f"{self._dir.name}/stderr", "w+")
        self._fifo = fifo
        self._proc = _popen([*self.cmd, self.ckpt, f"serve={fifo}", *self.opts], cwd=ROOT,
                            env=dict(env(), TERN_LINE_BUFFERED="1"), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=self._err, text=True)
        _LIVE.add(self)
        self._wait("ready")

    def _died(self):
        self._err.seek(0)
        err = self._err.read()[-3000:]
        self.close()
        return RuntimeError(f"{self.program.name} (serve) ended:\n{err}")

    def _wait(self, word):
        """Read the server's stdout up to the line word; the lines before it (notes, times=1) -> self._lines."""
        self._lines = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise self._died()
            if line.strip() == word:
                return
            self._lines.append(line.rstrip("\n"))

    def _send(self, text):
        """Write one request into the FIFO (waiting for the server to open it; it may have died)."""
        import errno
        import time
        while True:
            try:
                fd = os.open(self._fifo, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError as e:
                if e.errno != errno.ENXIO:
                    raise
                if self._proc.poll() is not None:
                    return False
                time.sleep(0.0005)
        try:
            os.set_blocking(fd, True)
            os.write(fd, text.encode())
        finally:
            os.close(fd)
        return True

    def close(self):
        """Stop the server process (a later forward starts another)."""
        p, self._proc = self._proc, None
        if p is not None and p.poll() is None:
            try:
                self._send_quit(p)
            except OSError:
                pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if p is not None and p.stdout:
            p.stdout.close()
        if self._err is not None:
            self._err.close()
            self._err = None
        if self._dir is not None:
            self._dir.cleanup()
            self._dir = None

    def _send_quit(self, p):
        fd = os.open(self._fifo, os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(fd, b"quit")
        finally:
            os.close(fd)

    def __del__(self):
        try:
            self.close()
        except BaseException:           # (also an interrupt while it waits, e.g. a test worker stopped)
            pass

    def _run(self, opts):
        if not self.persistent:
            r = subprocess.run([*self.cmd, self.ckpt, *opts, *self.opts], cwd=ROOT, env=env(), capture_output=True, text=True, check=False)
            if r.returncode != 0:
                raise RuntimeError(f"{self.program.name} failed ({r.returncode}):\n{r.stderr[-3000:]}")
            self._lines = r.stdout.splitlines()
            return
        with self._lock:
            # a server that ended between requests (e.g. with the thread that started it: Linux's PDEATHSIG follows
            # the thread) is replaced; the request was not read, so it is sent again
            for _ in range(2):
                if self._proc is None or self._proc.poll() is not None:
                    self.close()
                    self._start()
                if self._send("\n".join(opts)):
                    break
            else:
                raise self._died()
            self._wait("done")

    # -------------------------------------------------------------- the forward

    def forward(self, toks, edits=None, start=0, x0=None, want=None, record=False, keep=(), head=True, mmap=False):
        """Logits (B, T or len(want), V) int64 Q16 (None with head=False) and the recorded sites {key: (B, T, width)}
        (record: every site but L.hidden; keep: sites named, e.g. "L.hidden"). edits: declarative dicts (module
        docstring; a dict in patching's tuple form is converted by from_patching). start > 0: begin at layer start
        from x0 (B, T, D), the residual entering it. mmap: the arrays memory-mapped read-only from their files (which
        are already removed: the mappings keep them; no copy, for large recordings such as the trace's logit lens)."""
        toks = np.asarray(toks, I64)
        if toks.ndim != 2 or toks.shape[1] == 0:
            raise ValueError("toks: (B, T) with T >= 1")
        if isinstance(edits, dict):
            edits = from_patching(edits, toks.shape[0], toks.shape[1], self.dim, self.hidden_width)
        edits = [check_edit(e) for e in edits or ()]
        rec_sites = (["all"] if record else []) + list(keep)
        if want is not None and len(want) == 0:
            raise ValueError("want: at least one position")
        with tempfile.TemporaryDirectory(prefix="lens_tern_", dir=scratch_dir()) as tmp:
            out = f"{tmp}/out"
            os.mkdir(out)
            np.save(f"{tmp}/ids.npy", toks)
            opts = [f"ids={tmp}/ids.npy", f"out={out}", f"head={'full' if head else 'none'}"]
            if edits:
                Path(f"{tmp}/edits.json").write_text(to_json(edits, tmp))
                opts.append(f"edits={tmp}/edits.json")
            if rec_sites:
                opts.append("record=" + ",".join(rec_sites))
            if want is not None:
                opts.append("want=" + ",".join(str(int(p)) for p in want))
            if start:
                np.save(f"{tmp}/x0.npy", np.ascontiguousarray(np.asarray(x0, I64).reshape(toks.shape + (self.dim,))))
                opts += [f"start={int(start)}", f"x0={tmp}/x0.npy"]
            self._run(opts)
            # where the forward ran: the device, or "cpu" when an edit left the GPU's formats (the program's note)
            self.ran_on = "cpu" if any(ln.startswith("note:") for ln in self._lines) else self.device
            mm = "r" if mmap else None
            lg = np.load(f"{out}/logits.npy", mmap_mode=mm) if head else None
            rec = {f.stem: np.load(f, mmap_mode=mm) for f in Path(out).glob("*.npy") if f.stem != "logits"}
        return lg, rec


class TernHybridRef(_TernRef):
    """lens/patching.py HybridRef's interface on lens/tern/hybrid_forward.tern. ckpt: a checkpoint directory
    (RUN/step_NNNNN, cfg.npy in RUN). compiled: None = compiled when the build works, else the interpreter.
    persistent: keep one process with the model loaded (serve=FIFO) for every forward (default), else a process per
    forward (the one-shot command line). device: "gpu" (the trainer's Metal kernels; in the interpreter their
    simulation, slow: tiny models), "cpu" (the tensor code, the reference), or "auto" (default): the GPU when the
    program runs compiled and Metal is there (macOS on Apple Silicon), else the CPU. The integers are the same.
    gpu_attn: the GPU's attention "stored" (B H T T probabilities), "recompute" (by chunks of queries, nothing
    stored) or "auto" (stored up to T = 1024); gpu_chunk: the recomputed attention's chunk of query rows (a multiple of 32;
    0: auto)."""
    kind = "hybrid"

    def __init__(self, ckpt, compiled=None, persistent=True, device="auto", gpu_attn="auto", gpu_chunk=0):
        from tern import intref_hybrid as IH
        self.ckpt = str(Path(ckpt).resolve())
        cfg = IH.Cfg.load(str(Path(self.ckpt).parent))
        self.cfg = cfg
        from tern import intref_hybrid_decode as HD
        self.qlevels = HD.qlevels_of(self.ckpt)             # quantized queries (the trace's qlevels)
        self.n_layers, self.n_heads, self.dim = cfg.NL, cfg.H, cfg.D
        self.head_dim, self.vocab, self.max_len = cfg.DH, cfg.V, cfg.T
        self.hidden_width = 2 * cfg.F                       # L.hidden: the codes x, y
        self._command(compiled, PROGRAM, SOURCES)
        if device not in ("auto", "gpu", "cpu"):
            raise ValueError(f"device {device!r}: auto, gpu or cpu")
        if device == "auto":
            from tern import target
            device = "gpu" if self.compiled and target.METAL else "cpu"
        self.device = device
        self.opts = [f"device={device}", f"gpu_attn={gpu_attn}", f"gpu_chunk={int(gpu_chunk)}"]
        self.name = ("tern-compiled" if self.compiled else "tern-interpreter") + f"-{device}"
        self._init_server(persistent)


class TernIntRef(_TernRef):
    """lens/patching.py IntRef's interface on lens/tern/int_forward.tern (the integer transformer, tern/intref.py
    forward_seq; docs/lens_tern.md "The integer transformer"). model: a backend (chat.engine RefBackend: its
    model_path and info["max_len"], as patching.reference builds IntRef), the path of a quantize_model .npz, or the
    model in memory (an R.IntModel or its dict: written to a temporary .npz the program reads). max_len: the longest
    context (default: the backend's, else the RoPE table's positions). compiled, persistent: as TernHybridRef. The
    forward is the CPU's. Edits as TernHybridRef's, but op add saturates as the model's iadd does: to
    -2^31 .. 2^31 - 1 (to_patching(..., add_lo=I32MIN) gives IntRef the same)."""
    kind = "int"
    program = INT_PROGRAM

    def __init__(self, model, max_len=None, compiled=None, persistent=True):
        self._npz = None
        path = getattr(model, "model_path", None)
        if path is None and isinstance(model, (str, os.PathLike)):
            path = model
        if path is None:                      # in memory: an IntModel (or a backend holding one, .M) or its dict
            m = getattr(model, "M", model)
            m = getattr(m, "m", m)
            self._npz = tempfile.TemporaryDirectory(prefix="lens_tern_int_")
            path = f"{self._npz.name}/model.npz"
            np.savez(path, **{k: np.asarray(v) for k, v in m.items()})
        self.ckpt = str(Path(path).resolve())
        z = np.load(self.ckpt)
        self.n_layers, self.n_heads = int(z["n_layers"]), int(z["n_heads"])
        self.vocab, self.dim = z["embed.q"].shape
        self.head_dim = self.dim // self.n_heads
        self.ffn = z["layers.0.gate.codes"].shape[0] if self.n_layers else 0
        self.hidden_width = self.ffn                        # L.hidden: SiLU(gate) * up
        positions = z["rope"].size // self.head_dim
        info = getattr(model, "info", None)
        if max_len is None:
            max_len = int(info["max_len"]) if isinstance(info, dict) and "max_len" in info else positions
        self.max_len = int(max_len)
        self._command(compiled, INT_PROGRAM, INT_SOURCES)
        self.device = "cpu"
        self.opts = []
        self.name = "tern-compiled-cpu" if self.compiled else "tern-interpreter-cpu"
        self._init_server(persistent)

    @property
    def M(self):
        """The model's tern/intref.py IntModel (lens/explain.py reads the MLP's weights off the reference), loaded on
        first use."""
        if getattr(self, "_M", None) is None:
            from tern import intref as R
            self._M = R.IntModel(dict(np.load(self.ckpt)))
        return self._M

    def __del__(self):
        try:
            self.close()
            if self._npz is not None:
                self._npz.cleanup()
        except BaseException:
            pass
