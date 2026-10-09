"""triadic/tofu: the TOFU pipeline on a tiny random Llama and synthetic data (mechanics only). Erasing an
author's independent write gives the retrained memory bit for bit; sequential writes are not erased exactly;
eval runs end to end. Needs mlx-lm (skipped without it)."""

import json

import numpy as np
import pytest

pytest.importorskip("mlx_lm")

from triadic.tofu import run  # noqa: E402

TINY = ["--model", "tiny", "--data", "synthetic", "--n", "16", "--p", "2", "--steps", "5", "--lr", "3e-2", "--layer", "1"]
EVAL = ["--forget", "forget10", "--max-new", "4", "--gen-limit", "2", "--attack-steps", "2"]


def test_independent_erase_is_exact(tmp_path):
    r = tmp_path / "ind"
    run.main(["write", "--run", str(r), *TINY])
    run.main(["eval", "--run", str(r), *EVAL])
    res = json.loads((r / "eval_forget10.json").read_text())["results"]
    erase, retrained = res["unlearned: erase"], res["retrained (retain authors only)"]
    assert erase["note"] == "bit-identical to retrained"
    assert erase["forget_quality"] == 1.0
    assert {k: v for k, v in erase.items() if k != "note"} == {k: v for k, v in retrained.items() if k != "note"}


def test_sequential_subtract_is_not_exact(tmp_path):
    cfg = {"n": 16, "frac_bits": 16, "seed": 0, "mode": "sequential"}
    seq = tmp_path / "seq"
    ref = tmp_path / "ref"
    run.main(["write", "--run", str(seq), *TINY, "--mode", "sequential"])
    run.main(["write", "--run", str(ref), *TINY, "--mode", "sequential", "--exclude", "forget10"])
    order = run.write_order(cfg, 10)
    assert order != list(range(10))           # the forget author (9) is not simply written last
    retain = [a for a in range(10) if a != 9]
    sub = run.memory_of(seq, cfg, 64, range(10))
    sub.add(*run.load_delta(seq, 9), sign=-1)
    assert sub.digest() != run.memory_of(ref, cfg, 64, retain).digest()
    run.main(["eval", "--run", str(seq), "--reference", str(ref), "--methods", "ga", "--unlearn-epochs", "1", *EVAL])
    res = json.loads((seq / "eval_forget10.json").read_text())["results"]
    assert res["retrained (retain authors only)"]["forget_quality"] == 1.0
    assert all(np.isfinite(v["forget_prob"]) for v in res.values())
