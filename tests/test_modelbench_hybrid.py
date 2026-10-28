"""The integer hybrid under the model benchmarks (examples/modelbench_hybrid.tern) on a tiny random checkpoint: the
suite's losses equal the spec's (tern/intref_hybrid_decode.py train_logits, the training forward of
tern/intref_hybrid.py) to 1e-9, scoring padded batches gives the numbers of one sequence at a time, the decoder agrees
with score bit for bit, compiled (CPU and GPU) equals the interpreter; the task kinds (partial scoring, LAMBADA-style
targets) equal a numpy computation on the bigram."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from test_modelbench import bigram_logp, records, text_setup

from ternary.paths import ROOT

EX = ROOT / "examples"
PROG = EX / "modelbench_hybrid.tern"
on_metal = target.METAL


def make_ckpt(run, V=70, cfg_rest=(32, 2, 2, 6, 4, 1, 32, 45), seed=3):
    """RUN/cfg.npy and RUN/step_00001 of a random float model's integer parameters (as tests/test_hybrid_decode.py)."""
    cfgv = [V, *cfg_rest]
    _, D, NL, H, F = cfgv[:5]
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    run.mkdir(parents=True, exist_ok=True)
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


def tern(*argv, binary=None, dev="cpu"):
    cmd = [str(binary)] if binary else [sys.executable, "-m", "tern", str(PROG)]
    r = subprocess.run([*cmd, *map(str, argv)], capture_output=True, text=True, cwd=ROOT, timeout=900,
                       env={**__import__("os").environ, "TERN_DEVICE": dev})
    assert r.returncode == 0, r.stderr[-3000:] + r.stdout[-2000:]
    return r.stdout


def nll_rows(q16, targets):
    lg = (q16.astype(np.float32) / np.float32(65536)).astype(np.float64)
    m = lg.max(1)
    lse = m + np.log(np.exp(lg - m[:, None]).sum(1))
    return (lse - lg[np.arange(len(targets)), targets]).mean()


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return make_ckpt(tmp_path_factory.mktemp("hyb") / "run")


def test_matches_the_spec(ckpt, tmp_path):
    data = np.random.default_rng(2).integers(0, 70, (3, 21))
    np.save(tmp_path / "d.npy", data)
    out = tmp_path / "r.jsonl"
    tern(ckpt, "--data", tmp_path / "d.npy", "--tokenizer", "none", "--seqs", 3, "--len", 20,
         "--only", "lm,consistency,memory", "--out", out)
    (rec,) = records(out)
    cfg, par = HD.load_params(str(ckpt))
    per_seq = [nll_rows(HD.train_logits(cfg, par, row[:-1]), row[1:]) for row in data]
    assert np.allclose(rec["series"]["lm.nll"], per_seq, rtol=1e-9)
    m = rec["metrics"]
    assert m["consistency.decoder_max_abs_diff"] == 0.0 and m["consistency.repeat_identical"] == 1.0
    # parameters: E (V x D), per layer qkv (3D x D), o (D x D), xy (2F x D), C (D x F^2), and 2 NL + 1 gains of D
    D, NL, F = 32, 2, 6
    assert m["memory.params"] == 70 * D + NL * (3 * D * D + D * D + 2 * F * D + D * F * F) + (2 * NL + 1) * D
    assert rec["model_info"]["max_len"] == 32 and rec["model_info"]["vocab"] == 70


def task_files(tmp_path):
    """BLiMP, generic, partial (WinoGrande) and target (LAMBADA) items over text_setup's vocabulary."""
    tok, eot, train, valid, items = text_setup(tmp_path)
    gen = [{"context": "Tom saw", "choices": [" a dog.", " a cat.", " dog a"], "gold": 1},
           {"context": "Lily liked a", "choices": [" ball.", " box."], "gold": 0}]
    part = [{"contexts": ["Tom saw a dog and", "Tom saw a cat and"], "continuation": " Ben had a cake.", "gold": 0},
            {"contexts": ["Sue", "Ben"], "continuation": " liked a ball.", "gold": 1}]
    tgt = [{"context": "Tom saw a", "target": " dog"}, {"context": "Lily had a cake. Ben", "target": " found"},
           {"context": "Sue liked", "target": " a ball"}]
    files = {}
    for name, its in (("gen", gen), ("part", part), ("tgt", tgt)):
        files[name] = tmp_path / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(x) + "\n" for x in its))
    return tok, eot, train, gen, part, tgt, files


def test_task_kinds_match_numpy(tmp_path):
    tok, eot, train, gen, part, tgt, files = task_files(tmp_path)
    V = tok.get_vocab_size()
    out = tmp_path / "r.jsonl"
    r = subprocess.run([sys.executable, "-m", "tern", str(EX / "modelbench_bigram.tern"), str(tmp_path / "train.bin"),
                        "--train-tokens", "12000", "--vocab", str(V), "--tokenizer", str(tmp_path / "tok.json"),
                        "--data", str(tmp_path / "valid.bin"), "--seqs", "2", "--len", "20", "--only", "tasks",
                        "--tasks", ",".join(str(files[k]) for k in ("gen", "part", "tgt")), "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr + r.stdout
    (rec,) = records(out)
    m = rec["metrics"]
    L = bigram_logp(train, V).astype(np.float64)
    lsm = L - np.log(np.exp(L).sum(1, keepdims=True))

    def ll(ctx, cont):
        c = tok.encode(ctx).ids or [eot]
        s = c + tok.encode(cont).ids
        return sum(lsm[s[j - 1], s[j]] for j in range(len(c), len(s))), \
            all(L[s[j - 1]].argmax() == s[j] and (L[s[j - 1]] == L[s[j - 1], s[j]]).sum() == 1 for j in range(len(c), len(s)))

    def pick(scores, gold):
        best = max(scores)
        return 0.0 if scores[gold] < best else 1.0 / sum(1 for x in scores if x == best)

    acc = np.mean([pick([ll(it["context"], ch)[0] for ch in it["choices"]], it["gold"]) for it in gen])
    assert math.isclose(m["tasks.gen.acc"], acc, rel_tol=1e-9)
    assert math.isclose(m["tasks.gen.chance"], (1 / 3 + 1 / 2) / 2, rel_tol=1e-12)
    acc = np.mean([pick([ll(c, it["continuation"])[0] for c in it["contexts"]], it["gold"]) for it in part])
    assert math.isclose(m["tasks.part.acc"], acc, rel_tol=1e-9) and m["tasks.part.items"] == 2
    res = [ll(it["context"], it["target"]) for it in tgt]
    assert math.isclose(m["tasks.tgt.nll"], -np.mean([x for x, _ in res]), rel_tol=1e-9)
    assert math.isclose(m["tasks.tgt.ppl"], math.exp(-np.mean([x for x, _ in res])), rel_tol=1e-9)
    assert math.isclose(m["tasks.tgt.acc"], np.mean([g for _, g in res]), rel_tol=1e-9)
    assert "tasks.tgt.acc_norm" not in m and m["tasks.tgt.items"] == 3


def test_batched_scoring_equals_one_by_one(tmp_path):
    """score_many (the options of several items as rows of one zero-padded batch) gives what score gives per sequence;
    the tasks on the hybrid with a real BPE."""
    tok, eot, train, gen, part, tgt, files = task_files(tmp_path)
    ck = make_ckpt(tmp_path / "run", V=tok.get_vocab_size())
    blimp = tmp_path / "blimp.jsonl"
    common = [ck, "--tokenizer", tmp_path / "tok.json", "--data", tmp_path / "valid.bin", "--seqs", 1, "--len", 16,
              "--only", "tasks", "--tasks", ",".join(str(f) for f in (files["gen"], files["part"], files["tgt"], blimp))]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    tern(*common, "--batch", 1, "--task-batch", 1, "--out", a)
    tern(*common, "--batch", 8, "--task-batch", 8, "--out", b)
    (ra,), (rb,) = records(a), records(b)
    assert ra["metrics"] == rb["metrics"] and ra["series"] == rb["series"]
    assert rb["metrics"]["tasks.blimp.items"] == 6


@pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")
def test_compiled_cpu_and_gpu_equal_interpreter(ckpt, tmp_path):
    np.save(tmp_path / "d.npy", np.random.default_rng(3).integers(0, 70, (2, 33)))
    exe = tmp_path / "bench"
    build(PROG.read_text(), str(exe), str(PROG))
    args = [ckpt, "--data", tmp_path / "d.npy", "--tokenizer", "none", "--seqs", 2, "--len", 32, "--reps", 1,
            "--only", "lm,induction,recall,consistency,memory"]
    tern(*args, "--out", tmp_path / "i.jsonl")
    tern(*args, "--out", tmp_path / "c.jsonl", binary=exe)
    tern(*args, "--out", tmp_path / "g.jsonl", binary=exe, dev="gpu")
    (a,), (b,), (g,) = records(tmp_path / "i.jsonl"), records(tmp_path / "c.jsonl"), records(tmp_path / "g.jsonl")
    for r in (b, g):
        assert r["metrics"] == a["metrics"] and r["series"] == a["series"] and r["data"] == a["data"]


@pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")
def test_longctx(ckpt, tmp_path):
    """longctx (opt-in): windows of a uint16 .bin past the trained window (T = 32) scored by the decoder at tmax = T,
    plain RoPE and YaRN; every bucket's NLL and the delta equal the reference decoder's log-probabilities
    (tests/test_hybrid_decode.py ref_logprobs) at the reported offsets; compiled CPU == GPU."""
    from test_hybrid_decode import ref_logprobs
    toks = np.random.default_rng(5).integers(0, 70, 3000).astype(np.uint16)
    toks.tofile(tmp_path / "long.bin")
    exe = tmp_path / "bench"
    build(PROG.read_text(), str(exe), str(PROG))
    args = [ckpt, "--tokenizer", "none", "--data", tmp_path / "long.bin", "--longctx-data", tmp_path / "long.bin",
            "--seqs", 1, "--len", 32, "--only", "longctx", "--longctx-lens", "64,300", "--longctx-seqs", 2]
    tern(*args, "--out", tmp_path / "c.jsonl", binary=exe)
    tern(*args, "--out", tmp_path / "g.jsonl", binary=exe, dev="gpu")
    (c,), (g,) = records(tmp_path / "c.jsonl"), records(tmp_path / "g.jsonl")
    m = c["metrics"]

    def drop(d):
        return {k: v for k, v in d.items() if "secs" not in k}
    assert drop(m) == drop(g["metrics"]) and c["series"] == g["series"]
    offs = [int(m[f"longctx.offset.{i}"]) for i in range(2)]
    assert len(offs) == 2 and m["longctx.seqs"] == 2
    cfg, par = HD.load_params(str(ckpt))
    for mode in ("plain", "yarn"):
        for T, edges in ((64, [(0, 64)]), (300, [(0, 256), (256, 300)])):
            nll = []
            for o in offs:
                w = [int(x) for x in toks[o:o + T + 1]]
                dec = HD.Decoder(cfg, par, tmax=T, yarn=T if mode == "yarn" else 0)
                lg = np.stack([dec.step([t])[0] for t in w[:-1]])
                nll.append(-ref_logprobs(lg, w)[0])
            nll = np.array(nll)
            key = f"longctx.{mode}.{T}"
            for a, b in edges:
                assert math.isclose(m[f"{key}.nll@{a}-{b}"], nll[:, a:b].mean(), rel_tol=1e-12), (key, a)
            assert math.isclose(m[f"{key}.nll"], nll.mean(), rel_tol=1e-12)
            assert np.allclose(c["series"][f"{key}.nll"], nll.mean(1), rtol=1e-12)
            assert math.isclose(m[f"{key}.delta"], nll[:, edges[-1][0]:].mean() - nll.mean(), rel_tol=1e-9,
                                abs_tol=1e-12)


@pytest.fixture(scope="module")
def yarn_ckpt(tmp_path_factory):
    """A YaRN fine-tune's checkpoint: the window T = 32 of a model trained on T0 = 16 (RUN/rope.npy = [16, 32], as
    examples/hybrid_int_train.tern rope=yarn writes it)."""
    d = make_ckpt(tmp_path_factory.mktemp("hyb_yarn") / "run")
    np.save(d.parent / "rope.npy", np.array([16, 32], np.int64))
    return d


def test_yarn_checkpoint_scores_with_its_tables(yarn_ckpt, tmp_path):
    """With rope.npy every scored forward uses YaRN's tables (L = 32 over T0 = 16): the suite's losses are the
    training forward's with those tables (tern/intref_hybrid.py Trainer yarn=32 yarn_t0=16, whose logits equal the
    decoder's bit for bit), not the plain table's; the suite's decoder agrees with its score bit for bit."""
    assert HD.rope_of(yarn_ckpt) == (32, 16)
    data = np.random.default_rng(4).integers(0, 70, (3, 25))
    np.save(tmp_path / "d.npy", data)
    out = tmp_path / "r.jsonl"
    tern(yarn_ckpt, "--data", tmp_path / "d.npy", "--tokenizer", "none", "--seqs", 3, "--len", 24,
         "--only", "lm,consistency", "--out", out)
    (rec,) = records(out)
    cfg, par = HD.load_params(str(yarn_ckpt))
    assert cfg.yarn == (32, 16)
    yarn = [HD.train_logits(cfg, par, row[:-1], yarn=32, yarn_t0=16) for row in data]
    plain = [HD.train_logits(cfg, par, row[:-1], yarn=0) for row in data]
    for lg, row in zip(yarn, data):                     # the spec: the training forward == the decoder, bit for bit
        dec = HD.Decoder(cfg, par, yarn=32, yarn_t0=16)
        assert np.array_equal(np.stack([dec.step([t])[0] for t in row[:-1]]), lg)
        assert np.array_equal(HD.train_logits(cfg, par, row[:-1]), lg)      # (the checkpoint's tables by default)
    per_seq = [nll_rows(lg, row[1:]) for lg, row in zip(yarn, data)]
    assert np.allclose(rec["series"]["lm.nll"], per_seq, rtol=1e-12, atol=0)
    assert not np.allclose(rec["series"]["lm.nll"], [nll_rows(lg, row[1:]) for lg, row in zip(plain, data)],
                           rtol=1e-6)
    assert rec["metrics"]["consistency.decoder_max_abs_diff"] == 0.0
    assert "YaRN 32 over 16" in rec["model"]


def test_yarn_checkpoint_longctx(yarn_ckpt, tmp_path):
    """longctx on a YaRN fine-tune: "plain" is the plain table, "yarn" at target T is YaRN over the base T0 = 16 of
    rope.npy (not over the cfg's T = 32); the rows differ (the interpreter, CPU)."""
    from test_hybrid_decode import ref_logprobs
    toks = np.random.default_rng(6).integers(0, 70, 400).astype(np.uint16)
    toks.tofile(tmp_path / "long.bin")
    out = tmp_path / "r.jsonl"
    tern(yarn_ckpt, "--tokenizer", "none", "--data", tmp_path / "long.bin", "--longctx-data", tmp_path / "long.bin",
         "--seqs", 1, "--len", 16, "--only", "longctx", "--longctx-lens", "48", "--longctx-seqs", 1, "--out", out)
    (rec,) = records(out)
    m = rec["metrics"]
    o = int(m["longctx.offset.0"])
    w = [int(x) for x in toks[o:o + 49]]
    cfg, par = HD.load_params(str(yarn_ckpt))
    for mode, kw in (("plain", dict(yarn=0)), ("yarn", dict(yarn=48, yarn_t0=16))):
        dec = HD.Decoder(cfg, par, tmax=48, **kw)
        lg = np.stack([dec.step([t])[0] for t in w[:-1]])
        assert math.isclose(m[f"longctx.{mode}.48.nll"], -ref_logprobs(lg, w)[0].mean(), rel_tol=1e-12), mode
    assert m["longctx.plain.48.nll"] != m["longctx.yarn.48.nll"]


def make_two_level_ckpt(run, V=300, NG=10, seed=11, T=32):
    """A two-level checkpoint (cfg NG > 0, groups.npy, grp: as tests/test_head2_decode.py) of a random model, T = 32;
    the group scorer random, so that some targets are their group's top token and the greedy credit has to look at
    other groups."""
    from tern import intref_head2 as H2
    cfgv = [V, 32, 2, 2, 6, 1, 1, T, 127, 0, 32, NG]
    D, NL, F = 32, 2, 6
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.6, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    groups = H2.balanced_groups(V, NG, rng.permutation(V))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32), groups=groups)
    par["grp"] = rng.integers(-32512, 32513, (NG, D))
    par["grp.e"] = par["E.e"][:NG] * 2
    run.mkdir(parents=True, exist_ok=True)
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    np.save(d / "groups.npy", groups)
    return d


def test_two_level_target_scoring_equals_full_rows(tmp_path):
    """A two-level head: the target-only scorer (B.set_score_targets: log p(g(v)) + log p(v | g(v)) from the target
    group's members only, and the exact greedy credit) gives the full two_level rows' entries bit for bit (consistency),
    and tasks / induction / recall / needle give what the full rows give (--full-dist 1: the suite's token_stats on
    every V-entry row): the same accuracies and greedy credits, the log-likelihoods up to the full rows' logsumexp
    (ulp-level: the rows are normalized)."""
    tok, eot, train, gen, part, tgt, files = task_files(tmp_path)
    ck = make_two_level_ckpt(tmp_path / "run")
    tasks = [files["gen"], files["part"], files["tgt"], tmp_path / "blimp.jsonl", tmp_path / "hella.jsonl"]
    common = [ck, "--tokenizer", tmp_path / "tok.json", "--data", tmp_path / "valid.bin", "--seqs", 1, "--len", 32,
              "--only", "tasks,induction,recall,needle,consistency", "--induction-seqs", 2, "--recall-seqs", 2,
              "--needle-seqs", 2, "--tasks", ",".join(map(str, tasks))]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    checks = [ln for ln in tern(*common, "--check-targets", 1, "--out", a).splitlines() if "check-targets" in ln]
    assert checks and all(ln.endswith("full row| 0.0, max |greedy - full row| 0.0") for ln in checks), checks[:3]
    tern(*common, "--full-dist", 1, "--out", b)
    (ra,), (rb,) = records(a), records(b)
    m, f = ra["metrics"], rb["metrics"]
    assert m["consistency.targets_raw_max_abs_diff"] == 0.0
    assert m["consistency.targets_greedy_max_abs_diff"] == 0.0
    assert m["consistency.targets_lp_max_abs_diff"] < 1e-5
    assert set(m) - set(f) == {k for k in m if k.startswith("consistency.targets_")}
    exact = ("acc", "items", "skipped", "hash", "chance", "effective_len", "fingerprint", "repeat", "decoder", "top1")
    for k, v in f.items():
        if any(s in k for s in exact):
            assert m[k] == v, k
        else:
            assert math.isclose(m[k], v, rel_tol=1e-6, abs_tol=1e-6), k
    for k, xs in rb["series"].items():
        if k.endswith(".err"):
            assert ra["series"][k] == xs, k
        assert np.allclose(ra["series"][k], xs, rtol=1e-6, atol=1e-6), k
    assert m["tasks.tgt.items"] == 3 and m["tasks.hella.items"] == 6


def test_yarn_checkpoint_longctx_own_tables(yarn_ckpt, tmp_path):
    """longctx mode "own": the checkpoint's own tables (rope.npy's YaRN 32 over 16) at a longer T = 48, what the
    trainer's eval uses there (docs/long_context_phase.md)."""
    from test_hybrid_decode import ref_logprobs
    toks = np.random.default_rng(6).integers(0, 70, 400).astype(np.uint16)
    toks.tofile(tmp_path / "long.bin")
    out = tmp_path / "r.jsonl"
    tern(yarn_ckpt, "--tokenizer", "none", "--data", tmp_path / "long.bin", "--longctx-data", tmp_path / "long.bin",
         "--seqs", 1, "--len", 16, "--only", "longctx", "--longctx-lens", "48", "--longctx-seqs", 1,
         "--longctx-modes", "own", "--out", out)
    (rec,) = records(out)
    m = rec["metrics"]
    o = int(m["longctx.offset.0"])
    w = [int(x) for x in toks[o:o + 49]]
    cfg, par = HD.load_params(str(yarn_ckpt))
    dec = HD.Decoder(cfg, par, tmax=48, yarn=32, yarn_t0=16)
    lg = np.stack([dec.step([t])[0] for t in w[:-1]])
    assert math.isclose(m["longctx.own.48.nll"], -ref_logprobs(lg, w)[0].mean(), rel_tol=1e-12)


def test_long_sequences_through_the_decoder(tmp_path):
    """--max-len / --tail-from (docs/long_context_phase.md): sequences longer than --tail-from tokens are scored by the
    decoder at their target positions only (the long-context phase's 4k / 8k scoring of a 1k checkpoint); below the
    window the decoder's rows are the training forward's, so every metric equals the batched forward's (accuracies
    and greedy credits exactly, log-likelihoods to the target-only scorer's ulps). --needle-lens picks the needle's
    lengths, and --max-len 64 on a 32-token model scores the 64-token needle (cut to the window without it)."""
    tok, eot, train, gen, part, tgt, files = task_files(tmp_path)
    ck = make_two_level_ckpt(tmp_path / "run")
    tasks = [files["gen"], files["part"], files["tgt"], tmp_path / "hella.jsonl"]
    common = [ck, "--tokenizer", tmp_path / "tok.json", "--data", tmp_path / "valid.bin", "--seqs", 1, "--len", 32,
              "--only", "tasks,needle", "--needle-seqs", 2, "--needle-lens", "16,32",
              "--tasks", ",".join(map(str, tasks))]
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    tern(*common, "--out", a)
    tern(*common, "--tail-from", 8, "--out", b)
    (ra,), (rb,) = records(a), records(b)
    m, f = ra["metrics"], rb["metrics"]
    assert "needle.16.acc" in m and "needle.32.acc" in m and "needle.64.acc" not in m
    assert set(m) == set(f)
    for k, v in m.items():
        if any(s in k for s in ("acc", "items", "skipped", "hash", "effective_len")):
            assert f[k] == v, k
        else:
            assert math.isclose(f[k], v, rel_tol=1e-6, abs_tol=1e-6), k
    c = tmp_path / "c.jsonl"
    tern(ck, "--tokenizer", tmp_path / "tok.json", "--data", tmp_path / "valid.bin", "--seqs", 4, "--len", 32,
         "--only", "needle", "--needle-seqs", 2, "--needle-lens", "32,64", "--max-len", 64, "--out", c)
    (rc,) = records(c)
    assert "needle.64.acc" in rc["metrics"] and math.isfinite(rc["metrics"]["needle.64.nll"])
    assert rc["model_info"]["max_len"] == 64


@pytest.fixture(scope="module")
def long_ckpt(tmp_path_factory):
    """A window T = 128 checkpoint with local / global heads (RUN/window.npy: 2 sinks, layer 0 one local head of 24,
    layer 1 one of 16) and YaRN's tables (RUN/rope.npy = [64, 128]), as the long-context runs (next6) have."""
    d = make_ckpt(tmp_path_factory.mktemp("hyb_long") / "run", cfg_rest=(32, 2, 2, 6, 4, 1, 128, 45), seed=7)
    np.save(d.parent / "window.npy", np.array([2, 0, 24, 16, 0], np.int64))
    np.save(d.parent / "rope.npy", np.array([64, 128], np.int64))
    return d


def long_attn_runs(ckpt, tmp_path, binary=None, dev="cpu"):
    """--attn stored, recompute by chunks of 32 query rows (4 per window), auto above T 64 (one chunk of 128)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(8).integers(0, 70, (2, 121))
    np.save(tmp_path / "d.npy", data)
    common = [ckpt, "--data", tmp_path / "d.npy", "--tokenizer", "none", "--seqs", 2, "--len", 120,
              "--only", "lm,induction,consistency", "--induction-seqs", 1]
    recs = {}
    for name, extra in (("stored", ["--attn", "stored"]), ("chunks", ["--attn", "recompute", "--attn-chunk", 32]),
                        ("auto", ["--attn-from", 64])):
        out = tmp_path / f"{name}.jsonl"
        tern(*common, *extra, "--out", out, binary=binary, dev=dev)
        (recs[name],) = records(out)
    return recs


def same_scores(a, b):
    def drop(d):
        return {k: v for k, v in d.items() if "secs" not in k and "per_s" not in k}
    assert drop(a["metrics"]) == drop(b["metrics"]) and a["series"] == b["series"]


def test_recomputed_attention_scores_as_stored(long_ckpt, tmp_path):
    """--attn recompute / auto (the score forward's attention by chunks of query rows, no T x T tensor:
    HM.set_infer_attn, the CPU's attend_rows) gives the stored attention's numbers exactly, with windows and YaRN, and
    the decoder agrees with it bit for bit (consistency); the interpreter."""
    r = long_attn_runs(long_ckpt, tmp_path)
    assert "local attention" in r["stored"]["model"] and "YaRN 128 over 64" in r["stored"]["model"]
    same_scores(r["stored"], r["chunks"])
    same_scores(r["stored"], r["auto"])
    assert r["chunks"]["metrics"]["consistency.decoder_max_abs_diff"] == 0.0


@pytest.mark.skipif(not target.RUNS_COMPILED, reason="compiled programs do not run here")
def test_recomputed_attention_compiled_cpu(long_ckpt, tmp_path):
    """The same on the compiled program (TERN_DEVICE=cpu), and compiled == the interpreter."""
    exe = tmp_path / "bench"
    build(PROG.read_text(), str(exe), str(PROG))
    c = long_attn_runs(long_ckpt, tmp_path / "c", binary=exe)
    i = long_attn_runs(long_ckpt, tmp_path / "i")
    for k in c:
        same_scores(c["stored"], c[k])
        same_scores(i[k], c[k])


@pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")
def test_recomputed_attention_gpu(long_ckpt, tmp_path):
    """The GPU path (TERN_DEVICE=gpu: the attn=recompute forward kernels in a forward-only context, chunks of 32 and
    auto) == stored on the GPU == the CPU's numbers."""
    exe = tmp_path / "bench"
    build(PROG.read_text(), str(exe), str(PROG))
    g = long_attn_runs(long_ckpt, tmp_path / "g", binary=exe, dev="gpu")
    c = long_attn_runs(long_ckpt, tmp_path / "c", binary=exe)
    for k in g:
        same_scores(g["stored"], g[k])
        same_scores(c[k], g[k])


def windowed(d, t0):
    """d's run with local / global heads (2 sinks, a local head of 24 in layer 0, of 16 in layer 1) and YaRN's tables for
    its window over T0 = t0 (rope.npy)."""
    cfg = np.load(d.parent / "cfg.npy")
    np.save(d.parent / "window.npy", np.array([2, 0, 24, 16, 0], np.int64))
    np.save(d.parent / "rope.npy", np.array([t0, cfg[7]], np.int64))
    return d


def long_task_files(tmp_path):
    """text_setup's vocabulary, multiple-choice and target items with contexts of ~2-4x a 64-token window."""
    tok, eot, train, gen, part, tgt, files = task_files(tmp_path)
    story = "Tom saw a dog. Lily had a cake. Ben liked a ball. Sue found a box. "
    gen = [{"context": story * k + "Tom saw", "choices": [" a dog.", " a cat.", " dog a"], "gold": k % 3}
           for k in (3, 5)]
    tgt = [{"context": story * k + "Lily had a", "target": " cake"} for k in (3, 5, 7)]
    for name, its in (("lgen", gen), ("ltgt", tgt)):
        files[name] = tmp_path / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(x) + "\n" for x in its))
    lens = [len(tok.encode(it["context"]).ids) for it in gen + tgt]
    assert max(lens) > 2 * 64 and min(lens) > 64, lens
    return tok, files


def long_plain_ckpt(tmp_path):
    """A 64-token checkpoint over text_setup's vocabulary with windows and YaRN 64 over 32."""
    (tmp_path / "v").mkdir()
    V = task_files(tmp_path / "v")[0].get_vocab_size()
    return windowed(make_ckpt(tmp_path / "run", V=V, cfg_rest=(32, 2, 2, 6, 4, 1, 64, 45), seed=9), 32)


def long_path_runs(ck, tmp_path, only, extra=(), binary=None):
    """--max-len 256 on a 64-token checkpoint: the sequences past the window by the batched forward and by the decoder."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    tok, files = long_task_files(tmp_path)
    common = [ck, "--tokenizer", tmp_path / "tok.json", "--data", tmp_path / "valid.bin", "--seqs", 2, "--len", 200,
              "--only", only, "--needle-seqs", 1, "--needle-lens", "128,256", "--max-len", 256,
              "--tasks", ",".join(str(files[k]) for k in ("lgen", "ltgt", "gen")), *extra]
    recs = {}
    for path in ("batched", "decoder"):
        out = tmp_path / f"{path}.jsonl"
        tern(*common, "--long-path", path, "--out", out, binary=binary)
        (recs[path],) = records(out)
    m = recs["batched"]["metrics"]
    assert m["tasks.ltgt.items"] == 3 and "needle.256.acc" in m and "local attention" in recs["batched"]["model"]
    return recs


def test_long_sequences_batched_equal_the_decoder(tmp_path):
    """--max-len past the trained window (T 64, windows, YaRN 64 over 32): the batched training forward on windows of
    up to 256 rows (lm on 200-token sequences, needle at 128 / 256, tasks with 100-250-token contexts) gives the
    decoder's numbers exactly (--long-path decoder: one step per token); the interpreter."""
    ck = long_plain_ckpt(tmp_path)
    r = long_path_runs(ck, tmp_path, "lm,needle,tasks")
    same_scores(r["batched"], r["decoder"])


def test_long_sequences_batched_two_level(tmp_path):
    """The same with a two-level head: the full rows exactly (--full-dist 1); the target scorer (the default) against
    the decoder's full rows to their logsumexp's ulps, the accuracies exactly (as test_long_sequences_through_the_decoder)."""
    ck = windowed(make_two_level_ckpt(tmp_path / "run", T=64), 32)
    r = long_path_runs(ck, tmp_path, "needle,tasks", ["--full-dist", 1])
    same_scores(r["batched"], r["decoder"])
    t = long_path_runs(ck, tmp_path / "t", "needle,tasks")
    m, f = t["batched"]["metrics"], t["decoder"]["metrics"]
    assert set(m) == set(f)
    for k, v in m.items():
        if any(s in k for s in ("acc", "items", "skipped", "hash", "effective_len")):
            assert f[k] == v, k
        elif "secs" not in k:
            assert math.isclose(f[k], v, rel_tol=1e-6, abs_tol=1e-6), k


@pytest.mark.skipif(not target.RUNS_COMPILED, reason="compiled programs do not run here")
def test_long_sequences_batched_compiled_cpu(tmp_path):
    """Compiled (TERN_DEVICE=cpu): batched == decoder past the window, and == the interpreter."""
    ck = long_plain_ckpt(tmp_path)
    exe = tmp_path / "bench"
    build(PROG.read_text(), str(exe), str(PROG))
    c = long_path_runs(ck, tmp_path / "c", "lm,needle,tasks", binary=exe)
    i = long_path_runs(ck, tmp_path / "i", "lm,needle,tasks")
    same_scores(c["batched"], c["decoder"])
    same_scores(c["batched"], i["batched"])
