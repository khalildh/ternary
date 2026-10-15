"""The LM loss with a layer's residual stream replaced by an SAE's reconstruction, in the integer model itself.

    uv run python -m sae.splice --sae runs/sae/l6-trit-k32.npz --acts runs/acts/mix-l6-valid --windows 64

The dump (examples/hybrid_int_train.tern `acts` of site resid, skip=0; its bin is the token file, e.g. valid.bin)
gives the rows after block L of its windows. This writes them reconstructed by the SAE (rows at positions below the
SAE's min_pos are kept), and their mean (mean ablation), as int32 Q16 in the dump's layout, then runs the trainer's
`splice` mode on each: layers L+1.. and the head of the integer model on the injected rows, integers only (exact
injection, no float model). Reports the clean loss (the whole model), the loss on the dump's own rows (== clean
for an int32 dump; an i16s dump's rounding otherwise), the spliced and the mean-ablated loss, and the fraction of
the loss recovered, (L_mean - L_sae) / (L_mean - L_clean). Results go to --out (json, default SAE.splice.json).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import model as SM
from .acts import Dump, write_like

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "hybrid_int_train.tern"


def command(exe):
    if exe == "interp":
        return [sys.executable, "-m", "tern", str(PROG)]
    return [str(exe)]


def run_splice(exe, ckpt, inp, bin_path, windows, clean=False, device=None, timeout=None, batch=None):
    """[(kind, loss, sum)] of the trainer's splice lines ('splice', and 'clean' with clean)."""
    cmd = command(exe) + ["splice", str(ckpt), f"in={inp}", f"bin={bin_path}", f"windows={windows}"]
    if batch:
        cmd.append(f"batch={batch}")
    if clean:
        cmd.append("clean=1")
    env = dict(os.environ)
    if device:
        env["TERN_DEVICE"] = device
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    out = {}
    for ln in r.stdout.splitlines():
        w = ln.split()
        if w and w[0] in ("splice", "clean"):
            out[w[0]] = dict(loss=float(w[w.index("loss") + 1]), sum=int(w[-1]), tokens=int(w[w.index("tokens") + 1]))
    return out


def recon_shards(p, cfg, dump, windows, min_pos=0, batch=4096):
    """The dump's first `windows` windows reconstructed (Q16 int64 per shard; rows at positions < min_pos kept) and
    the mean of the original rows."""
    rec, tot, n = [], 0.0, 0
    need = windows * dump.T
    for i in range(dump.n_shards):
        if need <= 0:
            break
        x = dump.real(i)
        q = dump.q16(i)
        pos = dump.pos(i)
        out = q.copy()
        for a in range(0, len(x), batch):
            xh = SM.reconstruct(p, cfg, x[a:a + batch])
            sel = pos[a:a + batch] >= min_pos
            out[a:a + batch][sel] = np.round(xh[sel].astype(np.float64) * 65536.0).astype(np.int64)
        rec.append(out)
        tot = tot + x.astype(np.float64).sum(axis=0)
        n += len(x)
        need -= len(x)
    return rec, tot / max(n, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sae", required=True)
    ap.add_argument("--acts", required=True, help="a dump of site resid with skip=0 (e.g. of valid.bin)")
    ap.add_argument("--ckpt", help="the checkpoint (default: the dump's)")
    ap.add_argument("--bin", help="the dump's token file (default: its meta's bin)")
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--exe", default=str(ROOT / "examples" / "hybrid_int_train"),
                    help="the compiled trainer, or 'interp' for the interpreter")
    ap.add_argument("--device", default=None, help="TERN_DEVICE for the trainer (default: its own, auto)")
    ap.add_argument("--batch", type=int, default=None, help="windows per GPU batch (default: the checkpoint's)")
    ap.add_argument("--min-pos", type=int, default=None, help="keep rows below this position (default: the SAE's)")
    ap.add_argument("--work", help="where the spliced rows go (default: a temporary directory)")
    ap.add_argument("--mlx-device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    import mlx.core as mx
    mx.set_default_device(mx.gpu if a.mlx_device == "gpu" else mx.cpu)
    dump = Dump(a.acts)
    assert dump.site == "resid" and dump.skip == 0, "splice needs a resid dump with skip=0"
    p, cfg, meta = SM.load(a.sae)
    min_pos = meta.get("min_pos", 0) if a.min_pos is None else a.min_pos
    windows = min(a.windows, dump.windows)
    ckpt = a.ckpt or dump.meta["checkpoint"]
    binp = a.bin or dump.meta["bin"]
    rec, mean = recon_shards(p, cfg, dump, windows, min_pos)
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="sae-splice-"))
    write_like(dump, work / "sae", rec)
    meanq = np.round(mean * 65536.0).astype(np.int64)
    ablated = []
    for i in range(len(rec)):
        q = dump.q16(i)
        keep = dump.pos(i) < min_pos
        ab = np.broadcast_to(meanq, q.shape).copy()
        ab[keep] = q[keep]
        ablated.append(ab)
    write_like(dump, work / "mean", ablated)
    res = {}

    def spl(inp, clean=False):
        return run_splice(a.exe, ckpt, inp, binp, windows, clean=clean, device=a.device, batch=a.batch)

    r = spl(dump.dir, clean=True)
    res["clean"], res["dump"] = r["clean"]["loss"], r["splice"]["loss"]
    res["sae"] = spl(work / "sae")["splice"]["loss"]
    res["mean_ablation"] = spl(work / "mean")["splice"]["loss"]
    res["tokens"] = r["clean"]["tokens"]
    res["delta"] = res["sae"] - res["clean"]
    den = res["mean_ablation"] - res["clean"]
    res["loss_recovered"] = (res["mean_ablation"] - res["sae"]) / den if den != 0 else None
    res.update(sae_file=str(a.sae), acts=str(a.acts), ckpt=str(ckpt), layer=dump.layer, windows=windows,
               min_pos=min_pos, kind=cfg.kind, m=cfg.m, k=cfg.k)
    out = Path(a.out or str(a.sae) + ".splice.json")
    out.write_text(json.dumps(res, indent=2) + "\n")
    rec_s = "n/a" if res["loss_recovered"] is None else f"{res['loss_recovered']:.4f}"
    print(f"splice layer {dump.layer} ({res['tokens']} tokens): clean {res['clean']:.4f}, dump rows {res['dump']:.4f}, "
          f"sae {res['sae']:.4f} ({res['delta']:+.4f}), mean ablation {res['mean_ablation']:.4f}, "
          f"loss recovered {rec_s}")


if __name__ == "__main__":
    main()
