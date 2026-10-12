"""Packed trit matrices and int vectors, and the multiplication-free matvec.

A TritMatrix stores each row in the (p, n) bit-pair encoding from the brief:
bit j of p is set where the weight is +, bit j of n where it is -, neither for 0.
matvec splits int8 activations into 8 two's-complement bit-planes, so each dot
product is AND + popcount per plane:

    dot = sum_b w_b * (popcount(p & x_b) - popcount(n & x_b)),  w_b = 2^b, w_7 = -128

which is the add/subtract/skip product done 64 (or 128 with NEON) lanes at a time.
"""

import numpy as np

from . import storage
from .runtime import TernError


class TritMatrix:
    """rows: list of (p, n) int bitmasks. A matrix shared with a `ptrit` tensor (packed(w), to_trits of a
    whole ptrit matrix: tern/tensor.py) is backed by that tensor's int8 array `arr` instead: the rows are
    derived from it (recomputed when its bytes change), and the tensor's writes (the trit update) change it, so the
    tensor and the builtins see one matrix, as the compiled runtime's shared kernel layout does."""

    def __init__(self, rows, cols, arr=None):
        self._rows, self.cols, self.arr, self._key = rows, cols, arr, None

    @property
    def rows(self):
        if self.arr is not None:
            b = self.arr.tobytes()
            if b != self._key:
                self._rows = [(_mask(r == 1), _mask(r == -1)) for r in self.arr]
                self._key = b
        return self._rows

    @rows.setter
    def rows(self, v):
        self._rows = v

    @property
    def shape(self):
        if self.arr is not None:
            return self.arr.shape
        return (len(self.rows), self.cols)

    def __repr__(self):
        return f"<trits {len(self.rows)}x{self.cols}>"


class IntVector:
    def __init__(self, values):
        self.values = list(values)

    def __repr__(self):
        head = ", ".join(map(str, self.values[:4]))
        return f"<ints [{head}{', ...' if len(self.values) > 4 else ''}] len {len(self.values)}>"


def _mask(bits):
    return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder="little").tobytes(), "little")


def load_trits(path):
    """A 2-D trit matrix from a `.npy` of -1/0/+1 or a `.t5` file (see storage.py).
    A multi-tensor `.t5` needs the entry named: "model.t5#layers.0.attn.q_proj"."""
    path = str(path)
    file, name = path, None
    if ".t5#" in path:
        head, _, name = path.rpartition(".t5#")
        file = head + ".t5"
    if file.endswith(".t5") or storage.is_t5(file):
        try:
            entries = storage.load(file)
        except (OSError, ValueError) as e:
            raise TernError(f"{file}: {e}") from None
        if name is None:
            if len(entries) != 1:
                raise TernError(f"{file} holds {len(entries)} tensors; name one as {file}#<name>")
            name = next(iter(entries))
        if name not in entries:
            raise TernError(f"{file}: no tensor named {name!r}")
        codes = entries[name][0]
    else:
        codes = np.load(path)
    if codes.ndim != 2 or not np.isin(codes, (-1, 0, 1)).all():
        raise TernError(f"{path}: expected a 2-D array of -1/0/+1")
    return TritMatrix([(_mask(r == 1), _mask(r == -1)) for r in codes], codes.shape[1])


def load_ints(path):
    return IntVector(int(v) for v in np.load(path).reshape(-1))


def save_ints(path, v):
    values = v.values if isinstance(v, IntVector) else v
    if not all(type(i) is int for i in values):
        raise TernError("save_ints needs ints or a list of ints")
    np.save(path, np.asarray(values, dtype=np.int64))


def matvec(w, x):
    if not isinstance(w, TritMatrix) or not isinstance(x, IntVector):
        raise TernError("matvec(trits, ints)")
    if len(x.values) != w.cols:
        raise TernError(f"matvec: {w.shape} matrix with length-{len(x.values)} vector")
    xs = np.asarray(x.values)
    if xs.min(initial=0) < -128 or xs.max(initial=0) > 127:
        raise TernError("matvec: activations must be int8")
    planes = [_mask((xs.astype(np.int64) & 0xFF) >> b & 1) for b in range(8)]
    weights = [1 << b for b in range(7)] + [-128]
    return IntVector(
        sum(wb * ((p & xb).bit_count() - (n & xb).bit_count()) for wb, xb in zip(weights, planes))
        for p, n in w.rows
    )


def _dense(w):
    """The trit matrix as a rows x cols int64 array."""
    if w.arr is not None:
        return w.arr.astype(np.int64)
    def bits(m):
        return np.unpackbits(np.frombuffer(m.to_bytes((w.cols + 7) // 8 or 1, "little"), np.uint8),
                             bitorder="little")[:w.cols].astype(np.int64)
    return np.array([bits(p) - bits(n) for p, n in w.rows], np.int64).reshape(len(w.rows), w.cols)


def _batched(name, w, x, transposed):
    """matmul / matmul_t: x holds T vectors back to back (token t at [t*n, (t+1)*n)), the
    result T output vectors the same way. Same values on CPU and GPU (exact integers)."""
    if not isinstance(w, TritMatrix) or not isinstance(x, IntVector):
        raise TernError(f"{name}(trits, ints)")
    rows, cols = w.shape
    n = rows if transposed else cols
    if n == 0 or len(x.values) % n:
        need = "row" if transposed else "column"
        raise TernError(f"{name}: ({rows}, {cols}) matrix with ints of length {len(x.values)} "
                        f"(need a multiple of the {need} count)")
    xs = np.asarray(x.values, np.int64).reshape(-1, n)
    if xs.min(initial=0) < -128 or xs.max(initial=0) > 127:
        raise TernError(f"{name}: activations must be int8")
    d = _dense(w)
    return IntVector((xs @ (d if transposed else d.T)).reshape(-1).tolist())


def matmul(w, x):
    return _batched("matmul", w, x, False)


def matmul_t(w, e):
    return _batched("matmul_t", w, e, True)


# ------------------------------------------------- float vectors and the model


class FloatVector:
    """A vector of hardware f64s (the brief's `float`), backed by numpy."""

    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float64)

    def __repr__(self):
        head = ", ".join(f"{v:.4g}" for v in self.data[:4])
        return f"<floats [{head}{', ...' if len(self.data) > 4 else ''}] len {len(self.data)}>"


class FloatMatrix:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float64)

    def __repr__(self):
        return f"<floats {self.data.shape[0]}x{self.data.shape[1]}>"


class Record:
    """Named fields, read with `r.name`."""

    def __init__(self, **fields):
        self.fields = fields

    def __repr__(self):
        return "<record " + " ".join(self.fields) + ">"


def _floats(name, v):
    if not isinstance(v, FloatVector):
        raise TernError(f"{name}() needs floats, got {type(v).__name__}")
    return v.data


def vector_op(op, a, b):
    """Elementwise + - * / between float vectors, or with a float scalar."""
    for v in (a, b):
        if not isinstance(v, (FloatVector, float)) or isinstance(v, bool):
            raise TernError(f"'{op}' between {type(a).__name__} and {type(b).__name__}")
    x = a.data if isinstance(a, FloatVector) else a
    y = b.data if isinstance(b, FloatVector) else b
    if isinstance(a, FloatVector) and isinstance(b, FloatVector) and x.shape != y.shape:
        raise TernError(f"'{op}' on vectors of length {len(x)} and {len(y)}")
    if op not in ("+", "-", "*", "/"):
        raise TernError(f"'{op}' is not defined on float vectors")
    with np.errstate(all="ignore"):  # IEEE results (inf, nan) without warnings, as compiled
        return FloatVector({"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}[op](x, y))


def load_model(path):
    """Read an export from phase0.check_forward into nested records:
    embed, norm, n_heads, layers[i].{attn_norm, q, k, v, o, attn_subln,
    mlp_norm, gate, up, down, mlp_subln}; each BitLinear is {w: trits, scale: float}."""
    z = np.load(path)

    def bitlinear(name):
        codes = z[f"{name}.codes"]
        return Record(w=TritMatrix([(_mask(r == 1), _mask(r == -1)) for r in codes], codes.shape[1]),
                      scale=float(z[f"{name}.scale"]))

    def vec(name):
        return FloatVector(z[name])

    layers = []
    for i in range(int(z["n_layers"])):
        p = f"layers.{i}"
        layers.append(Record(
            attn_norm=vec(f"{p}.attn_norm.weight"),
            q=bitlinear(f"{p}.attn.q_proj"), k=bitlinear(f"{p}.attn.k_proj"),
            v=bitlinear(f"{p}.attn.v_proj"), o=bitlinear(f"{p}.attn.o_proj"),
            attn_subln=vec(f"{p}.attn.subln.weight"),
            mlp_norm=vec(f"{p}.mlp_norm.weight"),
            gate=bitlinear(f"{p}.mlp.gate_proj"), up=bitlinear(f"{p}.mlp.up_proj"),
            down=bitlinear(f"{p}.mlp.down_proj"),
            mlp_subln=vec(f"{p}.mlp.subln.weight"),
        ))
    return Record(embed=FloatMatrix(z["embed.weight"]), norm=vec("norm.weight"),
                  n_heads=int(z["n_heads"]), layers=layers)


def row(m, i):
    if not isinstance(m, FloatMatrix) or not isinstance(i, int):
        raise TernError("row(floats matrix, int)")
    return FloatVector(m.data[i])


def fmatvec(m, x):
    if not isinstance(m, FloatMatrix):
        raise TernError("fmatvec(floats matrix, floats)")
    return FloatVector(m.data @ _floats("fmatvec", x))


def rmsnorm(x, w, eps=1e-5):
    v = _floats("rmsnorm", x)
    return FloatVector(v / np.sqrt(np.mean(v * v) + eps) * _floats("rmsnorm", w))


def quantize(x, eps=1e-5):
    """Absmax int8 quantization: {ints, scale} with x ~= ints / scale."""
    v = _floats("quantize", x)
    scale = 127.0 / max(float(np.max(np.abs(v))), eps)
    return Record(ints=IntVector(np.clip(np.round(v * scale), -128, 127).astype(np.int64).tolist()),
                  scale=scale)


def rescale(x, s):
    if not isinstance(x, IntVector) or not isinstance(s, float):
        raise TernError("rescale(ints, float)")
    return FloatVector(np.asarray(x.values, dtype=np.float64) * s)


def rope(x, pos, n_heads, base=10000.0):
    """Rotary embedding at one position, per head, rotating halves (MLX's non-traditional RoPE)."""
    v = _floats("rope", x).reshape(n_heads, -1)
    half = v.shape[1] // 2
    theta = pos * base ** (-np.arange(half) * 2.0 / v.shape[1])
    cos, sin = np.cos(theta), np.sin(theta)
    x1, x2 = v[:, :half], v[:, half:]
    return FloatVector(np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=1).reshape(-1))


def attend(q, keys, values, n_heads):
    """Softmax attention of one query over cached keys/values (lists of vectors)."""
    qs = _floats("attend", q).reshape(n_heads, -1)
    k = np.stack([_floats("attend", v) for v in keys]).reshape(len(keys), n_heads, -1)
    vv = np.stack([_floats("attend", v) for v in values]).reshape(len(values), n_heads, -1)
    scores = np.einsum("hd,thd->ht", qs, k) / np.sqrt(qs.shape[1])
    w = np.exp(scores - scores.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return FloatVector(np.einsum("ht,thd->hd", w, vv).reshape(-1))


def silu(x):
    v = _floats("silu", x)
    return FloatVector(v / (1 + np.exp(-v)))


def argmax(x):
    return int(np.argmax(_floats("argmax", x)))


def save_floats(path, vectors):
    np.save(path, np.stack([_floats("save_floats", v) for v in vectors]))
