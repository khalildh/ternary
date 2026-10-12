"""The model benchmarks (tern/std/modelbench.tern, docs/modelbench.md): the suite's numbers equal an independent
numpy computation from each adapter's logits, the JSON record holds what comparisons need, the compare tool pairs
runs on the same data only, and compiled runs give the interpreter's numbers."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from test_int_forward import random_float_model
from test_train_int import native
from tern import intref as R
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"
TIMING = ("speed.", )   # wall-clock metrics differ between runs


def tern(prog, *argv, binary=None):
    cmd = [str(binary)] if binary else [sys.executable, "-m", "tern", str(prog)]
    if prog is not None and prog.name.startswith("modelbench_compare"):
        extra = []
    elif "--tokenizer" in map(str, argv):
        extra = []
    else:
        extra = ["--tokenizer", "none"]   # not data/tokenizer.json, which exists on the development machine
    r = subprocess.run([*cmd, *map(str, argv), *extra], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr + r.stdout
    return r.stdout


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def nll_of(logits, targets):
    """Mean NLL (float64) and exact tie-aware top-1 of float32 logits (T, V) for targets (T)."""
    lg = logits.astype(np.float64)
    m = lg.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(lg - m).sum(1))
    lt = lg[np.arange(len(targets)), targets]
    above = (lg > lt[:, None]).sum(1)
    equal = (lg == lt[:, None]).sum(1)
    top1 = np.where(above >= 1, 0.0, 1.0 / equal)
    return (lse - lt).mean(), top1.mean()


UNIFORM = """
import modelbench as B
from modelbench import Model, Decoder
let cfg = B.config(args())
let V = parse_int(B.opt(cfg, "vocab", "30"))
fn score(tok: tensor[int64, 1]) -> tensor[float32, 2] { return zeros("float32", [len(tok), V]) }
fn state(n: int) -> int { return 8 * n }
B.run(Model { name: "uniform", vocab: V, max_len: 0, params: 0, weight_bits: 0, state_bits: state, score: score,
              decoder: None }, cfg)
"""


def test_uniform_model_and_record(tmp_path):
    prog = tmp_path / "uniform.tern"
    prog.write_text(UNIFORM)
    data = np.random.default_rng(0).integers(0, 30, (5, 21))
    np.save(tmp_path / "d.npy", data)
    out = tmp_path / "r.jsonl"
    tern(prog, "uniform", "--data", tmp_path / "d.npy", "--seqs", 4, "--len", 20, "--reps", 1, "--out", out)
    (rec,) = records(out)
    m = rec["metrics"]
    assert rec["suite"] == "modelbench/2" and rec["model"] == "uniform"
    assert rec["data"]["seqs"] == 4 and rec["data"]["len"] == 20
    assert math.isclose(m["lm.nll"], math.log(30), rel_tol=1e-12)
    assert math.isclose(m["lm.top1"], 1 / 30, rel_tol=1e-9) and math.isclose(m["lm.top5"], 5 / 30, rel_tol=1e-9)
    assert math.isclose(m["recall.4.acc"], 1 / 30, rel_tol=1e-9)
    assert math.isclose(m["needle.64.acc"], 1 / 30, rel_tol=1e-9) and m["needle.effective_len"] == 0.0
    assert abs(m["lm.ece"]) < 1e-12                          # confidence 1/V equals accuracy 1/V
    assert "lm.bpb" not in m and "kl.mean" not in m and not any(k.startswith("tasks.") for k in m)
    assert m["induction.16.gain"] == 0.0 and m["lm.nll_se"] == 0.0
    assert m["memory.state_kib@1024"] == 1.0 and m["consistency.repeat_identical"] == 1.0
    assert "consistency.decoder_max_abs_diff" not in m        # no decoder
    assert len(rec["series"]["lm.nll"]) == 4
    # the data hash depends on the tokens: another file gives another hash
    data[2, 3] = (data[2, 3] + 1) % 30
    np.save(tmp_path / "e.npy", data)
    tern(prog, "uniform", "--data", tmp_path / "e.npy", "--seqs", 4, "--len", 20, "--only", "lm", "--out", out)
    a, b = records(out)
    assert a["data"]["hash"] != b["data"]["hash"]
    table = tern(EX / "modelbench_compare.tern", out)
    assert "not comparable: different evaluation data" in table


def markov_files(tmp_path, V=24, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.full(V, 0.2), V)
    x = [0]
    for _ in range(n - 1):
        x.append(rng.choice(V, p=P[x[-1]]))
    x = np.asarray(x, dtype=np.uint16)
    x[:4000].tofile(tmp_path / "train.bin")
    x[4000:].tofile(tmp_path / "valid.bin")
    return x[:4000].astype(np.int64), x[4000:].astype(np.int64)


def test_bigram_matches_numpy(tmp_path):
    V = 24
    train, valid = markov_files(tmp_path, V)
    out = tmp_path / "r.jsonl"
    tern(EX / "modelbench_bigram.tern", tmp_path / "train.bin", "--vocab", V, "--train-tokens", 4000,
         "--data", tmp_path / "valid.bin", "--seqs", 6, "--len", 40, "--only", "lm,consistency", "--out", out)
    (rec,) = records(out)
    uni = np.bincount(train, minlength=V)
    p1 = (uni + 1) / (len(train) + V)
    C = np.zeros((V, V))
    np.add.at(C, (train[:-1], train[1:]), 1)
    nv, cv = (C > 0).sum(1), C.sum(1)
    P = np.where(nv[:, None] > 0, (C + nv[:, None] * p1) / np.maximum(cv + nv, 1)[:, None], p1)
    win = valid[:6 * 41].reshape(6, 41)
    per_seq = []
    top1 = []
    for row in win:
        lg = np.log(P[row[:-1]]).astype(np.float32)
        nll, t1 = nll_of(lg, row[1:])
        per_seq.append(nll)
        top1.append(t1)
    assert np.allclose(rec["series"]["lm.nll"], per_seq, rtol=1e-6)
    assert math.isclose(rec["metrics"]["lm.top1"], np.mean(top1), rel_tol=1e-9)
    assert rec["metrics"]["consistency.decoder_max_abs_diff"] == 0.0


def int_model(tmp_path, vocab=37, seed=4):
    m = R.quantize_model(random_float_model(seed, vocab=vocab))
    np.savez(tmp_path / "m.npz", **m)
    return m


def test_int_transformer_matches_reference(tmp_path):
    m = int_model(tmp_path)
    data = np.random.default_rng(2).integers(0, 37, (3, 25))
    np.save(tmp_path / "d.npy", data)
    out = tmp_path / "r.jsonl"
    tern(EX / "modelbench_int.tern", tmp_path / "m.npz", "--data", tmp_path / "d.npy", "--seqs", 3, "--len", 24,
         "--only", "lm,consistency,memory", "--out", out)
    (rec,) = records(out)
    M = R.IntModel(m)
    per_seq = [nll_of((R.forward_seq(M, row[:-1]).astype(np.float32) / np.float32(65536)), row[1:])[0] for row in data]
    assert np.allclose(rec["series"]["lm.nll"], per_seq, rtol=1e-9)
    mt = rec["metrics"]
    assert mt["consistency.decoder_max_abs_diff"] == 0.0 and mt["consistency.repeat_identical"] == 1.0
    # parameters: 2 layers of 4 (64 x 64) + 3 (96 x 64) trit matrices, the embedding, its scales, the gains
    trits = 2 * (4 * 64 * 64 + 3 * 96 * 64)
    gains = 64 + 2 * (3 * 64 + 96 + 7)
    assert mt["memory.params"] == trits + 37 * 64 + 37 + gains


@native
def test_compiled_equals_interpreter(tmp_path):
    int_model(tmp_path)
    np.save(tmp_path / "d.npy", np.random.default_rng(3).integers(0, 37, (2, 65)))
    prog = EX / "modelbench_int.tern"
    build(prog.read_text(), str(tmp_path / "bench"), str(prog))
    args = [tmp_path / "m.npz", "--data", tmp_path / "d.npy", "--seqs", 2, "--len", 64, "--reps", 1]
    tern(prog, *args, "--out", tmp_path / "i.jsonl")
    tern(None, *args, "--out", tmp_path / "c.jsonl", binary=tmp_path / "bench")
    (a,), (b,) = records(tmp_path / "i.jsonl"), records(tmp_path / "c.jsonl")
    strip = lambda r: {k: v for k, v in r["metrics"].items() if not k.startswith(TIMING)}  # noqa: E731
    assert strip(a) == strip(b) and a["series"] == b["series"] and a["data"] == b["data"]


def test_files_type_check():
    """The suite and its programs pass the compiler's checker on their own (the module too, not only through an
    importer: a std module's type names must not clash with the prelude's)."""
    files = [ROOT / "tern" / "std" / "modelbench.tern", *sorted(EX.glob("modelbench_*.tern"))]
    r = subprocess.run([sys.executable, "-m", "tern.check", *map(str, files)], capture_output=True, text=True,
                       cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr


# ---- metrics that need text: bits per byte, calibration, multiple-choice tasks, KL to a reference

def _byte_decoder():
    """GPT-2's byte-level alphabet: the character of each byte -> the byte."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def text_setup(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    rng = np.random.default_rng(0)
    names, verbs = ["Tom", "Lily", "Ben", "Sue"], ["saw", "liked", "found", "had"]
    things = ["a dog", "a cat", "a ball", "a cake", "a box"]
    stories = [" ".join(f"{rng.choice(names)} {rng.choice(verbs)} {rng.choice(things)}." for _ in range(rng.integers(2, 5)))
               for _ in range(1500)]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(stories, trainers.BpeTrainer(vocab_size=290, special_tokens=["<|endoftext|>"],
                                                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(tmp_path / "tok.json"))
    eot = tok.token_to_id("<|endoftext|>")
    ids = np.asarray([i for s in stories for i in (*tok.encode(s).ids, eot)], dtype=np.uint16)
    ids[:12000].tofile(tmp_path / "train.bin")
    ids[12000:].tofile(tmp_path / "valid.bin")
    items = []
    with open(tmp_path / "blimp.jsonl", "w") as f:
        for i in range(6):
            n, t = names[i % 4], things[i % 5]
            f.write(json.dumps({"sentence_good": f"{n} saw {t}.", "sentence_bad": f"{n} {t} saw."}) + "\n")
            items.append(("", [f"{n} saw {t}.", f"{n} {t} saw."], 0))
    with open(tmp_path / "hella.jsonl", "w") as f:
        for i in range(6):
            ends = ["a dog.", "dog a.", "Tom Tom", "cat the"]
            f.write(json.dumps({"ctx": f"{names[i % 4]} liked", "endings": ends, "label": str(i % 2)}) + "\n")
            items.append((f"{names[i % 4]} liked", [" " + e for e in ends], i % 2))
        f.write("not json\n")   # skipped
    return tok, eot, ids[:12000].astype(np.int64), ids[12000:].astype(np.int64), items


def bigram_logp(train, V):
    """The Witten-Bell bigram of examples/modelbench_bigram.tern as a (V, V) table of float32 log-probabilities."""
    uni = np.bincount(train, minlength=V)
    p1 = (uni + 1) / (len(train) + V)
    C = np.zeros((V, V))
    np.add.at(C, (train[:-1], train[1:]), 1)
    nv, cv = (C > 0).sum(1), C.sum(1)
    P = np.where(nv[:, None] > 0, (C + nv[:, None] * p1) / np.maximum(cv + nv, 1)[:, None], p1)
    return np.log(P).astype(np.float32)


def test_text_metrics_match_numpy(tmp_path):
    import pytest
    pytest.importorskip("tokenizers")
    tok, eot, train, valid, items = text_setup(tmp_path)
    V = tok.get_vocab_size()
    S, T = 6, 40
    common = ["--vocab", V, "--tokenizer", tmp_path / "tok.json", "--data", tmp_path / "valid.bin", "--seqs", S,
              "--len", T, "--only", "lm,tasks,kl", "--tasks", f"{tmp_path / 'blimp.jsonl'},{tmp_path / 'hella.jsonl'}"]
    # the reference: a bigram on fewer tokens; the model: on all of them
    tern(EX / "modelbench_bigram.tern", tmp_path / "train.bin", "--train-tokens", 2000, *common,
         "--save-logprobs", tmp_path / "ref.npy", "--kl-seqs", 4)
    out = tmp_path / "r.jsonl"
    tern(EX / "modelbench_bigram.tern", tmp_path / "train.bin", "--train-tokens", 12000, *common,
         "--kl-ref", tmp_path / "ref.npy", "--kl-seqs", 4, "--out", out)
    (rec,) = records(out)
    m = rec["metrics"]
    L, Lref = bigram_logp(train, V), bigram_logp(train[:2000], V)
    win = valid[:S * (T + 1)].reshape(S, T + 1)

    # bits per byte: the bytes each target token stands for (special tokens: 1)
    dec = _byte_decoder()
    nbytes = np.array([1 if tok.id_to_token(i) == "<|endoftext|>" else len(tok.id_to_token(i)) for i in range(V)])
    assert all(len(bytes(dec[ch] for ch in tok.id_to_token(i))) == nbytes[i] for i in range(V) if i != eot)
    lg = np.concatenate([L[row[:-1]] for row in win]).astype(np.float64)
    tg = win[:, 1:].reshape(-1)
    lse = np.log(np.exp(lg).sum(1))
    nll = lse - lg[np.arange(len(tg)), tg]
    assert math.isclose(m["lm.bpb"], nll.sum() / math.log(2) / nbytes[tg].sum(), rel_tol=1e-6)

    # calibration: 10 bins of the top token's probability, |accuracy - confidence| weighted by the bin's share
    conf = np.exp(lg.max(1) - lse)
    lt = lg[np.arange(len(tg)), tg]
    hit = np.where((lg > lt[:, None]).sum(1) >= 1, 0.0, 1.0 / (lg == lt[:, None]).sum(1))
    b = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(hit[b == k].sum() - conf[b == k].sum()) for k in range(10)) / len(tg)
    assert math.isclose(m["lm.ece"], ece, rel_tol=1e-6, abs_tol=1e-9)

    # tasks: log-likelihood of each choice's tokens after the context's (an empty context starts at <|endoftext|>)
    def pick(scores, gold):
        best = max(scores)
        return 0.0 if scores[gold] < best else 1.0 / sum(1 for x in scores if x == best)
    for name, its in (("blimp", items[:6]), ("hella", items[6:])):
        acc = accn = 0.0
        for ctx, choices, gold in its:
            c = tok.encode(ctx).ids or [eot]
            ll = []
            for ch in choices:
                seq = c + tok.encode(ch).ids
                ll.append(sum(float(L[seq[j - 1]].astype(np.float64)[seq[j]] - np.log(np.exp(L[seq[j - 1]].astype(np.float64)).sum()))
                              for j in range(len(c), len(seq))))
            acc += pick(ll, gold)
            accn += pick([x / len(ch.encode()) for x, ch in zip(ll, choices)], gold)
        assert math.isclose(m[f"tasks.{name}.acc"], acc / len(its), rel_tol=1e-9), name
        assert math.isclose(m[f"tasks.{name}.acc_norm"], accn / len(its), rel_tol=1e-9), name
        assert m[f"tasks.{name}.items"] == len(its)
    assert m["tasks.hella.skipped"] == 1
    assert 0.0 < m["tasks.hella.acc"] < 1.0                   # not a trivial task

    # KL(reference || model) per token over the first 4 windows, same top token, delta p
    def logsm(x):
        x = x.astype(np.float32).astype(np.float64)
        return (x - np.log(np.exp(x).sum(1, keepdims=True))).astype(np.float32).astype(np.float64)
    rows = win[:4]
    a = np.concatenate([logsm(Lref[r[:-1]]) for r in rows])
    bm = np.concatenate([logsm(L[r[:-1]]) for r in rows])
    kl = (np.exp(a) * (a - bm)).sum(1)
    t4 = rows[:, 1:].reshape(-1)
    assert kl.mean() > 0.01 and math.isclose(m["kl.mean"], kl.mean(), rel_tol=1e-5)
    assert math.isclose(m["kl.same_top"], (a.argmax(1) == bm.argmax(1)).mean(), rel_tol=1e-9)
    dp = np.exp(bm[np.arange(len(t4)), t4]) - np.exp(a[np.arange(len(t4)), t4])
    assert math.isclose(m["kl.dp_mean"], dp.mean(), rel_tol=1e-5, abs_tol=1e-9)

    # a reference saved for other data is refused
    r = subprocess.run([sys.executable, "-m", "tern", str(EX / "modelbench_bigram.tern"), str(tmp_path / "train.bin"),
                        *map(str, common[:-2]), "--seqs", "5", "--kl-ref", str(tmp_path / "ref.npy"), "--kl-seqs", "4",
                        "--only", "kl"], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode != 0 and "was saved for" in r.stderr + r.stdout
