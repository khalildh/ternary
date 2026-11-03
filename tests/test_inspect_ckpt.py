"""scripts/inspect_ckpt.py (docs/integer_hybrid.md "Checkpoint inspection"): the trainer's eval over several valid
files in one process (valid=) gives each file's own eval line; the script's per-source evals, its lens probes (target
log p / rank / score and per-layer DLA through lens/dla.py on a two-level checkpoint) and the comparison end in a
report with the change vs --prev, reusing --prev's own report; the suggestion rule flags late-layer fact losses."""

import json
import sys

import numpy as np
import pytest

from test_hybrid_int import exe, needs_metal, run  # noqa: F401
from test_lens_two_level import ckpt  # noqa: F401  (the two-level checkpoint fixture)
from ternary.paths import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import inspect_ckpt as IC  # noqa: E402

CAP = ["perl", "-e", "alarm 300; exec @ARGV"]


class CharTok:
    """A stand-in tokenizer: one token per byte, mod the model's vocabulary."""

    def __init__(self, V):
        self.V = V

    def encode(self, text):
        return [1 + b % (self.V - 1) for b in text.encode()]

    def pieces(self, ids):
        return [str(i) for i in ids]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, exe):  # noqa: F811
    """A 6-step run (checkpoints at 3 and 6) and a data dir with two sources (one with a loss mask)."""
    t = tmp_path_factory.mktemp("insp")
    data = t / "data"
    data.mkdir()
    rng = np.random.default_rng(3)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    rng.integers(0, 70, 3000).astype(np.uint16).tofile(data / "valid_a.bin")
    rng.integers(0, 70, 3000).astype(np.uint16).tofile(data / "valid_b.bin")
    (rng.random(3000) < 0.5).astype(np.uint8).tofile(data / "valid_b.mask.bin")
    r = t / "run"
    run(CAP + [str(exe), "train", str(r), "vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32",
               "eval_tokens=128", f"data={data}", "tokens=384", "ckpt_every=3"], {"TERN_DEVICE": "gpu"})
    return r, data


@needs_metal
def test_eval_valid_files(run_dir, exe):  # noqa: F811
    """eval valid=a,b: a line per file, each the loss of eval data=<a dir with that file as valid.bin>."""
    r, data = run_dir
    ck = r / "step_00006"
    out = run(CAP + [str(exe), "eval", str(ck), f"valid={data / 'valid_a.bin'},{data / 'valid_b.bin'}",
                     "eval_tokens=256"], {"TERN_DEVICE": "gpu"})
    lines = [ln.split() for ln in out.splitlines() if ln.startswith("eval ")]
    assert [ln[2] for ln in lines] == [str(data / "valid_a.bin"), str(data / "valid_b.bin")]
    assert lines[1][4] == "masked"
    for name, ln in zip("ab", lines):
        d = data.parent / f"only_{name}"
        d.mkdir(exist_ok=True)
        for suf in (".bin", ".mask.bin"):
            src = data / f"valid_{name}{suf}"
            if src.exists() and not (d / f"valid{suf}").exists():
                (d / f"valid{suf}").symlink_to(src)          # (symlinked, as data/next-pile-vs/)
        one = run(CAP + [str(exe), "eval", str(ck), f"data={d}", "eval_tokens=256"], {"TERN_DEVICE": "gpu"})
        assert next(x.split() for x in one.splitlines() if x.startswith("eval "))[3] == ln[3]
    assert [s for s, _ in IC.sources(data)] == ["a", "b"]


@needs_metal
def test_report(run_dir, exe, tmp_path, monkeypatch):  # noqa: F811
    """The script's evals (vs --prev, whose own report is reused) on the tiny run, probes off."""
    r, data = run_dir
    monkeypatch.setattr(IC, "trainer_exe", lambda rebuild=False: exe)
    out = tmp_path / "out"
    IC.main([str(r / "step_00003"), "--out", str(out), "--data", str(data), "--eval-tokens", "256", "--no-probes"])
    first = json.loads((out / "step_00003.json").read_text())
    IC.main([str(r / "step_00006"), "--prev", str(r / "step_00003"), "--out", str(out), "--data", str(data),
             "--eval-tokens", "256", "--no-probes"])
    rep = json.loads((out / "step_00006.json").read_text())
    assert set(rep["cur"]["evals"]) == {"a", "b"} and rep["prev"]["evals"] == first["cur"]["evals"]
    for s in ("a", "b"):
        assert rep["delta"]["evals"][s] == pytest.approx(rep["cur"]["evals"][s]["loss"] - rep["prev"]["evals"][s]["loss"])
    assert rep["cost"]["eval_s"] > 0
    md = (out / "step_00006.md").read_text()
    assert "## Validation loss per source" in md and "| a |" in md and "## Suggestions" in md


def test_probes_two_level(ckpt):  # noqa: F811
    """The lens part on a two-level checkpoint (tests/test_lens_two_level.py's): each probe's log p is the trace's
    exact two-level log-probability of the target, the DLA's layers sum (with the embedding) to the score s_v."""
    from chat.engine import HybridRefBackend
    b = HybridRefBackend(ckpt)
    tok = CharTok(b.cfg.V)
    probes = [("p1", "fact", "abcde", "f"), ("p2", "lang", "xyz", " w"), ("p3", "code", "a+b", "=")]
    res = IC.score_probes(b, tok, probes)
    for pid, _, prompt, comp in probes:
        v = res[pid]
        assert v["target_id"] == tok.encode(prompt + comp)[len(tok.encode(prompt))]
        total = v["embed"] + sum(v["attn"]) + sum(v["ffn"])
        assert abs(total - v["score"]) < 0.05, (total, v["score"])
        assert len(v["heads"]) == b.cfg.NL and v["rank"] >= 0 and v["logp"] <= 0
    nu = IC.numerics_of(b, tok, "abc def")
    assert "worst_headroom_bits" in nu["summary"] and nu["sites"]


def rec(score_by_layer, cat="fact"):
    NL = len(score_by_layer)
    return {"cat": cat, "logp": 0.0, "rank": 0, "score": float(sum(a + f for a, f in score_by_layer)),
            "attn": [a for a, _ in score_by_layer], "ffn": [f for _, f in score_by_layer],
            "heads": [[a / 2, a / 2] for a, _ in score_by_layer], "embed": 0.0, "top": [], "target": "x"}


def test_suggestion_rule():
    """Fact scores lost in the last layers (language probes up) -> lr_layers= for those layers; spread out -> lr=."""
    base = [(1.0, 1.0)] * 6
    late = base[:4] + [(0.0, 0.0), (-1.0, 0.0)]
    cur = {"evals": {}, "probes": {"f": rec(late), "l": rec([(1.0, 2.0)] * 6, "lang")}, "numerics": None}
    prev = {"evals": {}, "probes": {"f": rec(base), "l": rec(base, "lang")}, "numerics": None}
    d = IC.compare(cur, prev)
    lines, sugg = IC.summarize(cur, prev, d, 6)
    assert any("consider lr_layers=4:0.5,5:0.5" in s for s in sugg), sugg
    spread = [(0.5, 0.5)] * 6
    cur["probes"]["f"] = rec(spread)
    _, sugg = IC.summarize(cur, prev, IC.compare(cur, prev), 6)
    assert any("global lr=" in s for s in sugg) and not any("lr_layers" in s for s in sugg), sugg
