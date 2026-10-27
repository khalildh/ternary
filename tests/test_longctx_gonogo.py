"""examples/longctx_gonogo.tern, the long-context phase's go / no-go criteria (docs/long_context_phase.md §5), on
synthetic measurement dirs: every criterion passing gives GO (exit 0), one short-context regression NO-GO (exit 1), a
missing measurement INCOMPLETE (exit 2)."""

import json
import subprocess
import sys

from ternary.paths import ROOT

PROG = ROOT / "examples" / "longctx_gonogo.tern"
SRC = ["valid.bin", "valid_gutenberg.bin", "valid_wikipedia.bin", "valid_math.bin", "valid_fineweb-edu.bin",
       "valid_python.bin", "valid_chat.bin", "valid_passkey.bin", "valid_mqar.bin", "valid_bookqa.bin"]


def make(d, loss=3.0, long_last=3.0, delta=-0.1, passkey=0.9, mqar=0.4, eff=8192, chat=0.5, errs=None):
    d.mkdir()
    (d / "eval.txt").write_text("".join(f"eval1024 {d} /data/{f} {loss}\n" for f in SRC))
    (d / "vald.txt").write_text(f"eval-diffusion {d} /data 4.0\neval {d} /data 3.0\n")
    for src in ("gutenberg", "wikipedia", "math"):
        m = {}
        for T, lo in ((4096, 2048), (8192, 6144)):
            for mode in ("own", "yarn"):
                m[f"longctx.{mode}.{T}.nll@{lo}-{T}"] = long_last
                m[f"longctx.{mode}.{T}.delta"] = delta
        (d / f"bench_long_{src}.jsonl").write_text(json.dumps({"metrics": m, "series": {}}) + "\n")
    m = {"needle.effective_len": eff, "tasks.hella.acc": 0.3, "tasks.hella.acc_norm": 0.3}
    for k in ("passkey", "locks", "mqar", "bookqa"):
        for L in (1024, 2048, 4096, 8192):
            m[f"tasks.next_recall_{k}_{L}.acc"] = {"passkey": passkey, "mqar": mqar}.get(k, 0.1)
    s = {"tasks.hella.err": errs or [0, 1, 0, 1, 1, 0, 0, 1]}
    (d / "bench_main.jsonl").write_text("{}\n" + json.dumps({"metrics": m, "series": s}) + "\n")
    (d / "chat.json").write_text(json.dumps({"metrics": {"chat.acc": chat}}))
    return d


def gonogo(*dirs, st="l8"):
    return subprocess.run([sys.executable, "-m", "tern", str(PROG), st, *map(str, dirs)], capture_output=True,
                          text=True, timeout=600, cwd=ROOT)


def test_gonogo(tmp_path):
    before = make(tmp_path / "before", passkey=0.0, mqar=0.0, eff=1024)
    control = make(tmp_path / "control", long_last=3.2, passkey=0.0, mqar=0.0, eff=1024)
    after = make(tmp_path / "after", loss=3.005)
    r = gonogo(before, after, control)
    assert r.returncode == 0 and r.stdout.strip().endswith("GO"), r.stdout + r.stderr
    assert r.stdout.count("PASS ") == 20 and "FAIL" not in r.stdout
    worse = make(tmp_path / "worse", loss=3.02)
    r = gonogo(before, worse, control)
    assert r.returncode == 1 and "NO-GO: 1" in r.stdout and "FAIL val (seq 1024)" in r.stdout, r.stdout
    (after / "vald.txt").unlink()
    r = gonogo(before, after, control, st="l4")
    assert r.returncode == 2 and "MISSING vald" in r.stdout and "INCOMPLETE" in r.stdout, r.stdout
