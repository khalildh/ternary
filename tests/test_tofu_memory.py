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
    # the memories are bit-identical, so every metric of them is too; the relearning attack trains on the GPU,
    # which is not bit-reproducible from run to run (seen: 0.0427719239 vs 0.0427719265): equal up to rounding
    noisy = {"note", "attack_prob"}
    assert {k: v for k, v in erase.items() if k not in noisy} == {k: v for k, v in retrained.items() if k not in noisy}
    assert erase["attack_prob"] == pytest.approx(retrained["attack_prob"], rel=1e-4)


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


class ChatTok:
    """A stand-in chat tokenizer: one id per character, EOS 0; renders roles like Llama 3's template."""
    chat_template = "llama-like"
    eos_token_id = 0

    def __init__(self):
        self.seen = []

    def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kw):
        self.seen.append(kw)
        text = "".join(f"<{m['role']}>{m['content']}<eot>" for m in chat) + ("<assistant>" if add_generation_prompt else "")
        return {"input_ids": [ord(c) for c in text] + ([] if add_generation_prompt else [0])}


def test_openunlearning_formatting():
    from triadic.tofu import data
    tok = ChatTok()
    prompt, ans = data.encode_qa(tok, "Who?", "Basil.")
    text = "".join(chr(i) for i in prompt)
    # the loss starts after the generation prompt (OpenUnlearning: labels from len(prompt_ids))
    assert text == "<system>You are a helpful assistant.<eot><user>Who?<eot><assistant>"
    assert "".join(chr(i) for i in ans[:-1]) == "Basil.<eot>" and ans[-1] == 0
    assert all(kw == {"date_string": "10 Apr 2025"} for kw in tok.seen)
    assert data.prompt_ids(tok, "Who?") == prompt


def test_metric_definitions():
    from triadic.tofu import metrics
    assert metrics.rouge_l_recall("The cats are running home", "cat running") == 0.4   # stemmed: cat, run
    assert metrics.ks_pvalue(np.arange(50.0), np.arange(50.0)) == 1.0


def test_quiet_detector_runs(tmp_path):
    from triadic.tofu import quiet
    out = tmp_path / "q.json"
    quiet.main(["--models", "tiny", "--data", "synthetic", "--learned", "tiny", "--retrained", "tiny", "--n", "10",
                "--out", str(out)])
    r = json.loads(out.read_text())["ratios"]["tiny"]
    assert {"entropy", "logit_std", "update_0", "update_3"} <= set(r)
    assert all(lo <= pt <= hi for pt, lo, hi in r.values())


def test_answer_position_loss_equals_masked_loss():
    import mlx.core as mx
    from triadic.tofu import data, memory
    model, tok = data.load_model("tiny")
    bb = memory.Backbone(model, 1)
    keys = memory.Keys(bb.dim, 16, 2, 0)
    b = memory.Batch(bb, keys, *data.qa_arrays(tok, [("Who is A?", "A river"), ("Where?", "Near the long harbor")]))
    table = mx.random.normal((256, bb.dim)) * 0.1
    full = memory.masked_ce(bb.upper(b.h + memory.read(table, b.idx, b.w, 0.5).astype(b.h.dtype)), b.tokens, b.loss_mask)
    assert abs(memory.loss_with(bb, b, table, 0.5).item() - full.item()) < 1e-5
