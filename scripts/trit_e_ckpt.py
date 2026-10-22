"""Make a trit-E checkpoint of the integer hybrid (docs/integer_hybrid.md "Trit E and distillation").

    uv run python scripts/trit_e_ckpt.py SRC OUT                       # ternarize SRC's E
    uv run python scripts/trit_e_ckpt.py SRC OUT --trits T.npy --scales S.npy   # import trits and scales

SRC: a checkpoint dir (RUN/step_NNNNN). OUT gets E.npy (the int16 master t << 8: its int8 copy rshr(P, 8) = t) and
E.e.npy (the Q32 row scales: real row = t e / 2^32), and symlinks to every other file of SRC (plus cfg.npy, rope.npy
and tokenizer.json of SRC's run when SRC has none), so the trainer (from=OUT etrit=1), the decoders and eval read
it as any checkpoint. Ternarize: tern/intref_hybrid.py ternarize_rows on the int8 copy of each row (|w| > 0.7 mean
|w|, least-squares row scale), the trainer's own rule (etrit=1 on a non-ternary E). Import: T int8 (V, D) in
{-1, 0, 1} and S float (V,) or (V, 1) with real row = t s (e.g. runs/tritE/ft_t_*.npy, ft_s_*.npy): e = round(s 2^32).
Row scales past the model's bound (E_MAX: 0.125 real per trit) are clamped to it, with a line saying how many.
E's optimizer files (E.m.npy, E.r2*.npy, E.ct.npy) are linked unchanged; from= starts a fresh optimizer anyway."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tern import intref_hybrid as IH  # noqa: E402

E_FILES = ("E.npy", "E.e.npy")
TRIT_STATE = ("E.tacc.npy", "E.tst.npy", "E.tr2hi.npy", "E.tr2lo.npy", "E.tset.txt")   # (an etrit run's: not carried over)


def clamp_scales(e2):
    """The row scales clamped to the model's range 1 .. E_MAX - 1 (Q32: a trit's real value at most 2^29 / 2^32 =
    0.125; the bound the trainer's products are proved with, tern/intref_hybrid.py E_MAX), reporting the rows moved.
    A row whose least-squares scale (or imported one) is past it gets the largest allowed scale (a smaller embedding
    row, which the trit update and the gains then adjust); a scale <= 0 (a row of zeros) gets 1."""
    lo, hi = 1, IH.E_MAX - 1
    over, under = int((e2 > hi).sum()), int((e2 < lo).sum())
    if over or under:
        print(f"row scales: {over} rows above 2^29 / 2^32 = 0.125 (largest {e2.max() / 2**32:.4g}) clamped to it, "
              f"{under} rows <= 0 set to 2^-32: the model's row scale bound E_MAX (tern/intref_hybrid.py)")
    return np.clip(e2, lo, hi).astype(np.int64)


def make(src, out, trits=None, scales=None):
    src, out = Path(src).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    P, e = np.load(src / "E.npy").astype(np.int64), np.load(src / "E.e.npy").astype(np.int64)
    if trits is not None:
        t = np.load(trits).astype(np.int64)
        s = np.load(scales).astype(np.float64).reshape(-1)
        if t.shape != P.shape or s.shape != (P.shape[0],):
            raise SystemExit(f"trits {t.shape} / scales {s.shape}: want {P.shape} / ({P.shape[0]},)")
        if not np.isin(t, (-1, 0, 1)).all():
            raise SystemExit("trits: values outside {-1, 0, 1}")
        e2 = np.round(s * 2.0**32).astype(np.int64)
        T = t << 8
    else:
        T, e2 = IH.ternarize_rows_unchecked(P, e)
    e2 = clamp_scales(e2)
    for f in src.iterdir():
        if f.name in E_FILES or f.name in TRIT_STATE:
            continue
        dst = out / f.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(f, dst)
    for name in ("cfg.npy", "rope.npy", "tokenizer.json"):    # the run's, for a checkpoint without its own
        if not (src / name).exists() and (src.parent / name).exists() and not (out / name).exists():
            os.symlink(src.parent / name, out / name)
    np.save(out / "E.npy", T.astype(np.int16))
    np.save(out / "E.e.npy", e2)
    t = T >> 8
    print(f"{out}: E ternary ({int((t != 0).sum())} of {t.size} nonzero, {(t != 0).mean():.3f}), row scales "
          f"{e2.min() / 2**32:.4g} .. {e2.max() / 2**32:.4g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--trits")
    ap.add_argument("--scales")
    a = ap.parse_args()
    if (a.trits is None) != (a.scales is None):
        ap.error("--trits and --scales go together")
    make(a.src, a.out, a.trits, a.scales)


if __name__ == "__main__":
    main()
