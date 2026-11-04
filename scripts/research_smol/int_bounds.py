"""Stage 3's overflow check on a hybrid trainer state (docs/smollm_conversion.md "Stage 3: measured in the integer
trainer", "Bounds"): the spec's forward (tern/intref_hybrid.py, the trainer's integers) of a converted / healed SmolLM2
state on the first windows of next6's evaluation set, reporting per layer the residual's largest |x| (in units of
Q16's +-2^31 range) and the row it sits in (the first-token sink: position 0), the largest q / k / v / gate / up before
their Q12 clamp (+-2^20), the largest logit (Q16 of +-2^31) and every clamp counted (SAT["fwd"]).

    uv run python scripts/research_smol/int_bounds.py runs/smol-int/RUN/step_NNNNN [--n 4] [--T 512]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tern import intref_hybrid as IH  # noqa: E402
from ternary.paths import DATA  # noqa: E402

I64 = np.int64


def run_file(d, name):
    d = Path(d)
    for p in (d / name, d.parent / name):
        if p.exists():
            return p
    return None


def load_state(d, T):
    cfg = IH.Cfg(*[int(x) for x in np.load(run_file(d, "cfg.npy"))])
    cfg = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, KV=cfg.KV, FK=cfg.FK)
    par = {}
    for n, _, _ in IH.mat_names(cfg):
        par[n] = np.load(Path(d) / f"{n}.npy").astype(I64)
        par[n + ".e"] = np.load(Path(d) / f"{n}.e.npy").astype(I64)
    for n in IH.gain_names(cfg):
        par[n] = np.load(Path(d) / f"{n}.npy").astype(I64)
    r = run_file(d, "rot.npy")
    rot = None if r is None else (np.load(r)[:cfg.D], np.load(r)[cfg.D:])
    ql = run_file(d, "qlevels.npy")
    rg = run_file(d, "rope_glob.npy")
    tr = IH.Trainer(cfg, par, qlevels=int(np.load(ql)[0]) if ql else 0,
                    rope_glob=tuple(int(v) for v in np.load(rg)) if rg else IH.ROPE_GLOB_DEFAULT, rot=rot)
    return cfg, tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--T", type=int, default=512)
    a = ap.parse_args()
    cfg, tr = load_state(a.state, a.T)
    v = np.fromfile(DATA / "smol-int" / "valid.bin", np.uint16).astype(I64)
    seen = {}
    orig = IH.clampc

    def spy(x, lim):                         # (the largest |.| before every clamp, by bound)
        x = np.asarray(x, I64)
        key = {IH.QKV_MAX: "q/k/v/gate/up (Q12, 2^20)", IH.I32MAX: "int32 (Q16, 2^31)"}.get(lim, str(lim))
        seen[key] = max(seen.get(key, 0), int(np.abs(x).max(initial=0)))
        return orig(x, lim)
    IH.clampc = spy
    xs = np.zeros(cfg.NL + 1)
    rows = np.zeros(cfg.NL + 1, I64)
    lmax = 0
    IH.SAT["fwd"] = 0
    for w in range(a.n):
        tok = v[w * a.T: (w + 1) * a.T]
        f = tr.forward(tok, np.full(a.T, -1, I64))
        for l, L in enumerate(f["layers"] + [{"x": f["x"]}]):
            m = np.abs(L["x"]).max(axis=1)
            if m.max() / 2**31 > xs[l]:
                xs[l], rows[l] = m.max() / 2**31, int(m.argmax())
        lmax = max(lmax, int(np.abs(f["logits"]).max()))
    IH.clampc = orig
    print(f"{a.state}: {a.n} windows of {a.T}")
    print("residual max |x| / 2^31 per layer (row):", " ".join(f"{l}:{xs[l]:.3f}({rows[l]})" for l in range(cfg.NL + 1)))
    print("largest before the clamps:", {k: f"{v_} = 2^{np.log2(max(v_, 1)):.1f}" for k, v_ in seen.items()})
    print(f"largest |logit| {lmax} = 2^{np.log2(max(lmax, 1)):.1f} (Q16; bound 2^31)")
    print("forward clamps counted:", IH.SAT["fwd"])


if __name__ == "__main__":
    main()
