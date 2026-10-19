"""Edits as exact integer deltas: save, apply, revert, compose (docs/fact_editing.md, "Exact undo").

An edit changes integers only: the int16 masters P of the edited cubes and, for a row whose master would leave
+-32512, its Q32 row scale e (edit/model.py apply_delta). A delta is, per changed array of the checkpoint (any .npy
file of the step directory: masters, scales, gains, momenta, rule states), the integer difference edited - base in
the narrowest signed type that holds it, with the SHA-256 of the base and the edited array. Applying adds it,
reverting subtracts it, both in int64 and range-checked against the file's dtype and the trainer's bounds (|P| <=
32512, 1 <= e < 2^29): nothing is clipped, so revert(apply(x)) == x bit for bit, and since integer addition
commutes, deltas compose in any order (apply A, apply B, revert A == apply B to the original) as long as every
intermediate stays in range. The hashes tell whether a delta is being applied to the arrays it was made from
(strict, the default) or out of order (--any-order; a warning names the arrays).

A semantic note for out-of-order reverts: a master delta is in units of its row's scale e at the time of the write.
Where an earlier delta rescaled a row (e changed) and a later one also wrote that row, removing the earlier one
leaves the later one's integers on the old scale: the later edit's real change on those rows is scaled by
e_old / e_new. `overlap` counts such rows.

Files written by `apply_ckpt` reuse the header bytes of the files they replace, so a reverted checkpoint is
byte-identical to the original, not only equal in values.

    uv run python -m edit CKPT --facts counter --n 10 --method rome --pos subject --out OUT --delta D.npz
    uv run python -m edit diff BASE EDITED D.npz                 # the delta between two checkpoints
    uv run python -m edit apply CKPT D.npz --out RUN             # RUN/<CKPT's step name> = CKPT + D
    uv run python -m edit revert EDITED D.npz --out RUN          # RUN/<step name> = EDITED - D
    uv run python -m edit compare A B                            # every .npy of two checkpoints, bit for bit
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from tern import intref_hybrid as H

I64 = np.int64
RUN_FILES = ("cfg.npy", "tokenizer.json", "sched.npy")


def sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


def arrays(ckpt):
    """{name: array (memory-mapped)} of every .npy file of a checkpoint directory."""
    return {p.name[:-4]: np.load(p, mmap_mode="r") for p in sorted(Path(ckpt).glob("*.npy"))}


def narrow(d):
    for t in (np.int8, np.int16, np.int32):
        if d.size == 0 or (d.min() >= np.iinfo(t).min and d.max() <= np.iinfo(t).max):
            return d.astype(t)
    return d.astype(I64)


def make(base, edited, meta=None):
    """The delta edited - base: base {name: array} (every array of the checkpoint, e.g. arrays(ckpt)), edited
    {name: array} (the changed ones, or all; values must fit the base arrays' dtypes exactly)."""
    d = {"names": [], "meta": dict(meta or {})}
    for n in sorted(edited):
        b = np.asarray(base[n])
        e = np.asarray(edited[n])
        if e.shape != b.shape:
            raise ValueError(f"{n}: shape {e.shape} vs {b.shape}")
        if not np.issubdtype(b.dtype, np.integer):
            raise ValueError(f"{n}: {b.dtype} is not an integer array")
        e_cast = e.astype(b.dtype)
        if not (e_cast.astype(I64) == e.astype(I64)).all():
            raise ValueError(f"{n}: values do not fit {b.dtype}")
        diff = e_cast.astype(I64) - b.astype(I64)
        if not diff.any():
            continue
        d["names"].append(n)
        d[n] = narrow(diff)
        d[n + "@base"] = sha(b)
        d[n + "@edited"] = sha(e_cast)
    return d


def save(path, d):
    out = {"__names__": np.array(json.dumps(d["names"])), "__meta__": np.array(json.dumps(d["meta"]))}
    for n in d["names"]:
        out["d:" + n] = d[n]
        out["h:" + n] = np.array([d[n + "@base"], d[n + "@edited"]])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def load(path):
    z = np.load(path)
    d = {"names": json.loads(str(z["__names__"])), "meta": json.loads(str(z["__meta__"]))}
    for n in d["names"]:
        d[n] = z["d:" + n]
        d[n + "@base"], d[n + "@edited"] = (str(h) for h in z["h:" + n])
    return d


def bounds(name, dtype):
    """(lo, hi) a value of the array may take: the trainer's bounds for masters and row scales, else the dtype's."""
    info = np.iinfo(dtype)
    lo, hi = int(info.min), int(info.max)
    if name.endswith(".e"):
        return 1, H.E_MAX - 1
    if dtype == np.int16 and not name.endswith((".m",)):
        return -H.QMAX16, H.QMAX16
    return lo, hi


def apply(par, d, sign=1, strict=True, warn=print):
    """{name: new array} for the arrays the delta changes: par[name] + sign * delta (sign -1: revert). strict: the
    arrays must be the ones the delta was made from (sign 1) or produced (sign -1); else a warning names them."""
    odd = [n for n in d["names"] if sha(np.asarray(par[n])) != (d[n + "@base"] if sign > 0 else d[n + "@edited"])]
    if odd:
        msg = f"{'revert' if sign < 0 else 'apply'}: {len(odd)} arrays are not the ones this delta was " \
              f"{'made from' if sign > 0 else 'written to'} ({', '.join(odd[:6])}{'...' if len(odd) > 6 else ''})"
        if strict:
            raise ValueError(msg + " (--any-order to apply as an integer difference anyway)")
        warn("warning: " + msg)
    out = {}
    for n in d["names"]:
        a = np.asarray(par[n])
        v = a.astype(I64) + sign * d[n].astype(I64)
        lo, hi = bounds(n, a.dtype)
        if v.min() < lo or v.max() > hi:
            raise ValueError(f"{n}: the result leaves [{lo}, {hi}] ({v.min()}..{v.max()}): not applied")
        out[n] = v.astype(a.dtype)
    return out


def overlap(d1, d2):
    """Rows where d1 changed a row scale e and d2 wrote the same row's master (the out-of-order caveat above)."""
    n = 0
    for name in d1["names"]:
        if name.endswith(".e") and name[:-2] in d2["names"]:
            rows = np.nonzero(d1[name])[0]
            n += int((d2[name[:-2]][rows] != 0).any(axis=1).sum())
    return n


def write_like(src_file, dst_file, a):
    """a written to dst_file with src_file's .npy header (same dtype and shape): byte-identical to src_file when the
    values are."""
    with open(src_file, "rb") as f:
        v = np.lib.format.read_magic(f)
        rd = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        off = f.tell()
        f.seek(0)
        head = f.read(off)
    a = np.asarray(a)
    if tuple(shape) != a.shape or dtype != a.dtype or fortran:
        np.save(dst_file, np.ascontiguousarray(a))
        return
    with open(dst_file, "wb") as f:
        f.write(head)
        f.write(np.ascontiguousarray(a).tobytes())


def copy_ckpt(src, dst):
    """dst: a copy of checkpoint directory src; dst's parent gets src's run files (cfg.npy, tokenizer.json, ...)."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for f in RUN_FILES:
        if (src.parent / f).exists() and src.parent.resolve() != dst.parent.resolve():
            shutil.copy(src.parent / f, dst.parent / f)
    return dst


def apply_ckpt(src, d, dst, sign=1, strict=True, warn=print):
    """Checkpoint dst = src + sign * delta (every other file copied as it is)."""
    src = Path(src)
    new = apply(arrays(src), d, sign, strict, warn)
    dst = copy_ckpt(src, dst)
    for n, a in new.items():
        write_like(src / f"{n}.npy", dst / f"{n}.npy", a)
    return dst


def diff_ckpt(base, edited, meta=None):
    a, b = arrays(base), arrays(edited)
    if set(a) != set(b):
        raise ValueError(f"different files: {sorted(set(a) ^ set(b))[:8]}")
    changed = {n: b[n] for n in b if a[n].shape != b[n].shape or not np.array_equal(a[n], b[n])}
    return make(a, changed, meta)


def compare(a, b):
    """(arrays differing in value, files differing in bytes, number of files) of two checkpoint directories."""
    A, B = Path(a), Path(b)
    fa, fb = sorted(p.name for p in A.glob("*.npy")), sorted(p.name for p in B.glob("*.npy"))
    if fa != fb:
        return sorted(set(fa) ^ set(fb)), [], len(fa)
    val, byt = [], []
    for f in fa:
        x, y = np.load(A / f, mmap_mode="r"), np.load(B / f, mmap_mode="r")
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
            val.append(f)
        if (A / f).read_bytes() != (B / f).read_bytes():
            byt.append(f)
    return val, byt, len(fa)


def summary(d):
    tot = sum(int((d[n] != 0).sum()) for n in d["names"])
    return f"{len(d['names'])} arrays, {tot} integers changed ({', '.join(d['names'][:8])})"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m edit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("diff", help="the delta EDITED - BASE")
    p.add_argument("base")
    p.add_argument("edited")
    p.add_argument("delta")
    for c in ("apply", "revert"):
        p = sub.add_parser(c, help=f"{c} a delta to a checkpoint")
        p.add_argument("ckpt")
        p.add_argument("delta")
        p.add_argument("--out", required=True, help="run directory: writes OUT/<the checkpoint's step name>")
        p.add_argument("--any-order", action="store_true", help="allow arrays the delta was not made for")
    p = sub.add_parser("compare", help="compare every .npy of two checkpoints")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "diff":
        d = diff_ckpt(a.base, a.edited, dict(base=str(a.base), edited=str(a.edited)))
        save(a.delta, d)
        print(f"{a.delta}: {summary(d)}")
    elif a.cmd in ("apply", "revert"):
        d = load(a.delta)
        dst = apply_ckpt(a.ckpt, d, Path(a.out) / Path(a.ckpt).name, 1 if a.cmd == "apply" else -1,
                         strict=not a.any_order)
        print(f"{dst}: {a.cmd} {summary(d)}")
    else:
        val, byt, n = compare(a.a, a.b)
        print(f"{n} files: {len(val)} differ in value, {len(byt)} in bytes")
        for f in val[:20]:
            print("  value:", f)
        for f in byt[:20]:
            print("  bytes:", f)
        sys.exit(1 if val or byt else 0)


if __name__ == "__main__":
    main()
