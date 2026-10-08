"""The storage encoding: 5 trits per byte, and the `.t5` file format.

Packing
-------
A flat run of trits t0, t1, t2, ... (each -1/0/+1) is cut into groups of five.
Group k = (t[5k], ..., t[5k+4]) becomes one byte

    byte = sum_i (t[5k+i] + 1) * 3**i          (i = 0..4)

i.e. the trits are the digits of a little-endian base-3 number with digit
d = t + 1 in {0, 1, 2}: the *first* trit is the least significant digit.
Equivalently byte - 121 is the balanced-ternary value of the 5 trits read
little-endian (121 = 11111 in base 3). Bytes are 0..242; 243..255 are invalid.
A tail shorter than five trits is padded with 0-trits (digit 1). Multi-dim
arrays are flattened in C (row-major) order. 3^5 = 243 of 256 states is
log2(243)/8 = 99.06% of the bits used, i.e. 1.6 bits per trit.

File format (`.t5`, version 1, all integers little-endian)
---------------------------------------------------------
Every file is a container of named tensors; a single-tensor file is simply a
container with one entry (conventionally named "").

    magic    4 bytes  b"TRT5"
    version  u16      1
    reserved u16      0
    count    u32      number of entries
    then `count` entries, back to back:
      name_len u16, name (utf-8, name_len bytes)
      ndim     u8
      flags    u8     bit 0: a float32 per-tensor scale follows the shape
      shape    ndim x u64
      scale    f32    (only if flags & 1)
      nbytes   u64    = ceil(prod(shape) / 5)
      payload  nbytes packed bytes

Names are unique within a file. The dequantized tensor is codes * scale.
"""

import struct

import numpy as np

from .runtime import TernError

MAGIC = b"TRT5"
VERSION = 1
FLAG_SCALE = 1

_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
# _UNPACK[b] = the 5 trits of byte b (rows 0..242)
_UNPACK = (np.arange(243)[:, None] // _POW3.astype(np.int64) % 3 - 1).astype(np.int8)


def packed_size(n):
    return -(-n // 5)


def pack(trits):
    """Flatten an array of -1/0/+1 and pack it 5 trits per byte (see module doc)."""
    t = np.asarray(trits)
    if t.size and not np.isin(t, (-1, 0, 1)).all():
        raise ValueError("pack: values must be -1, 0 or +1")
    flat = t.reshape(-1).astype(np.int8)
    pad = (-flat.size) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.int8)])
    digits = (flat + 1).astype(np.uint8).reshape(-1, 5)
    return (digits * _POW3).sum(axis=1, dtype=np.uint8).tobytes()  # max 242: no overflow


def unpack(data, shape):
    """Inverse of pack: bytes -> int8 array of -1/0/+1 with the given shape."""
    shape = tuple(int(s) for s in shape)
    n = int(np.prod(shape, dtype=np.int64))
    b = np.frombuffer(data, dtype=np.uint8)
    if b.size != packed_size(n):
        raise ValueError(f"unpack: {b.size} bytes for {n} trits (want {packed_size(n)})")
    if b.size and b.max() > 242:
        raise ValueError("unpack: byte > 242 is not a valid 5-trit group")
    trits = _UNPACK[b].reshape(-1)
    if trits[n:].any():
        raise ValueError("unpack: padding trits must be 0")
    return trits[:n].reshape(shape)


def dumps(tensors):
    """Serialize {name: codes} or {name: (codes, scale or None)} to .t5 bytes."""
    out = [MAGIC, struct.pack("<HHI", VERSION, 0, len(tensors))]
    for name, value in tensors.items():
        codes, scale = value if isinstance(value, tuple) else (value, None)
        codes = np.asarray(codes)
        if codes.ndim > 255:
            raise ValueError("too many dimensions")
        nb = name.encode()
        out.append(struct.pack("<H", len(nb)) + nb)
        out.append(struct.pack("<BB", codes.ndim, FLAG_SCALE if scale is not None else 0))
        out.append(struct.pack(f"<{codes.ndim}Q", *codes.shape))
        if scale is not None:
            out.append(struct.pack("<f", float(scale)))
        payload = pack(codes)
        out.append(struct.pack("<Q", len(payload)) + payload)
    return b"".join(out)


def loads(data):
    """Parse .t5 bytes into {name: (codes int8 array, scale float or None)}, in file order."""
    view = memoryview(data)
    if bytes(view[:4]) != MAGIC:
        raise ValueError("not a .t5 file (bad magic)")
    pos = 4

    def take(fmt):
        nonlocal pos
        vals = struct.unpack_from(fmt, view, pos)
        pos += struct.calcsize(fmt)
        return vals

    version, _, count = take("<HHI")
    if version != VERSION:
        raise ValueError(f".t5 version {version} not supported")
    result = {}
    for _ in range(count):
        (name_len,) = take("<H")
        name = bytes(view[pos : pos + name_len]).decode()
        pos += name_len
        ndim, flags = take("<BB")
        shape = take(f"<{ndim}Q")
        scale = float(take("<f")[0]) if flags & FLAG_SCALE else None
        (nbytes,) = take("<Q")
        if pos + nbytes > len(view):
            raise ValueError(".t5 file truncated")
        if name in result:
            raise ValueError(f"duplicate tensor name {name!r}")
        result[name] = (unpack(view[pos : pos + nbytes], shape), scale)
        pos += nbytes
    if pos != len(view):
        raise ValueError(".t5 file has trailing bytes")
    return result


def save(path, tensors):
    with open(path, "wb") as f:
        f.write(dumps(tensors))


def load(path):
    with open(path, "rb") as f:
        return loads(f.read())


def is_t5(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == MAGIC
    except OSError:
        return False


# ---------------------------------------------- interpreter trit matrices


def _unmask(m, cols):
    raw = m.to_bytes(max(1, -(-cols // 8)), "little")
    return np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")[:cols].astype(np.int8)


def trit_codes(w):
    """An interpreter TritMatrix ((p, n) bitmask rows) back to an int8 array of -1/0/+1."""
    from .tensors import TritMatrix

    if not isinstance(w, TritMatrix):
        raise TernError(f"expected trits, got {type(w).__name__}")
    codes = np.zeros(w.shape, dtype=np.int8)
    for i, (p, n) in enumerate(w.rows):
        codes[i] = _unmask(p, w.cols) - _unmask(n, w.cols)
    return codes


def save_trits(path, w, scale=None):
    """The `save_trits` builtin: a trit matrix as a single-tensor .t5 (optional float scale)."""
    if scale is not None and (not isinstance(scale, float) or isinstance(scale, bool)):
        raise TernError("save_trits(path, trits[, float scale])")
    save(path, {"": (trit_codes(w), scale)})
