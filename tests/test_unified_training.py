"""Unified training (docs/unified_training.md): the puzzles with oracle solutions (examples/puzzles.tern), the MaxRL
data helpers (examples/maxrl.tern: task files, the strict check, keep=one / all), rejection sampling into a masked data
dir (examples/hybrid_int_gen.tern tasks=), and the trainer's data sources (examples/hybrid_int_train.tern sources=:
shares and their schedules, per-source masks, val_sources=, resume bit for bit)."""

import os
import re
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern.compiler import build

from test_hybrid_int import ROOT, run

EX = ROOT / "examples"
needs_compiled = pytest.mark.skipif(not target.RUNS_COMPILED, reason="compiled programs do not run here")
CAP = ["perl", "-e", "alarm 600; exec @ARGV"]


def tern(prog, *args, env=None):
    return run([sys.executable, "-m", "tern", str(prog), *map(str, args)], env)


def maxrl_script(tmp_path, body):
    p = tmp_path / "t.tern"
    p.write_text("import maxrl\n" + body)
    return tern(p, env={"TERN_PATH": str(EX)})


# ---------------------------------------------------------------- maxrl.tern

def test_check_and_tasks(tmp_path):
    out = maxrl_script(tmp_path, r'''
let t = maxrl.parse_task(maxrl.task_line("Q: a\tb\\c\nAnswer:", "the hall", "track", 3))
print(t.prompt == "Q: a\tb\\c\nAnswer:", t.answer, t.family, t.size)
print(maxrl.check(" Anna moves.  So the Answer is The  hall.", "the hall", true))
print(maxrl.check(" So the answer is the hall. extra", "the hall", true))
print(maxrl.check(" So the answer is the hall.", "the hall", false))
print(maxrl.check("answer is the hall.", "the hall", true))
let m = maxrl.parse_task("P\tA")
print(m.family == "", m.size)
''').splitlines()
    assert out == ["true the hall track 3", "true", "false", "false", "false", "true 0"]


def test_kept_rows(tmp_path):
    """keep=one: one of the correct rows, each about equally often (the MaxRL target's uniform choice); all: every one."""
    out = maxrl_script(tmp_path, '''
rand_seed(3)
let c = [0, 0, 0, 0]
for _ in 0..3000 {
    let k = maxrl.kept_rows([false, true, true, false, true], "one")
    if len(k) != 1 { panic("one row") }
    if k[0] == 1 { c[0] = c[0] + 1 } else if k[0] == 2 { c[1] = c[1] + 1 } else if k[0] == 4 { c[2] = c[2] + 1 } else { c[3] = c[3] + 1 }
}
print(c[0], c[1], c[2], c[3])
print(maxrl.kept_rows([false, true, true], "all"), maxrl.kept_rows([false, false], "one"), maxrl.kept_rows([false], "all"))
''').splitlines()
    counts = [int(x) for x in out[0].split()]
    assert counts[3] == 0 and all(abs(n - 1000) < 120 for n in counts[:3])
    assert out[1] == "[1, 2] [] []"


# ---------------------------------------------------------------- puzzles.tern

DOC = re.compile(r"Question: (.*)\nAnswer: (.*) So the answer is (.*)\.$", re.S)


def solve(q):
    """The answer of a puzzle's question, computed in Python."""
    if m := re.fullmatch(r"What is (\d+) \+ (\d+)\?", q):
        return str(int(m[1]) + int(m[2]))
    if m := re.fullmatch(r"Start with (\d+)\. Then (.*)\. What is the result\?", q):
        v = int(m[1])
        for op in m[2].split(", then "):
            k = int(op.split()[-1])
            v = v + k if op.startswith("add") else v - k if op.startswith("subtract") else v * k
        return str(v)
    if m := re.fullmatch(r"(.*) Where is (\w+)\?", q):
        where = {}
        for s in re.findall(r"(\w+) (?:is in|moves to) the (\w+)\.", m[1]):
            where[s[0]] = s[1]
        return "the " + where[m[2]]
    raise AssertionError(q)


def test_puzzles_show():
    docs = tern(EX / "puzzles.tern", "show", "n=60", "lo=1", "hi=6", "seed=4").strip().split("\n\n")
    fams = set()
    for d in docs:
        m = DOC.fullmatch(d)
        assert m, d
        assert solve(m[1]) == m[3], d
        fams.add(m[1].split()[0])
    assert {"What", "Start"} <= fams and len(fams) >= 3      # (track questions start with a name)


def test_puzzles_tasks(tmp_path):
    f = tmp_path / "t.tsv"
    tern(EX / "puzzles.tern", "tasks", f, "n=40", "lo=2", "hi=3", "family=add,chain")
    lines = f.read_text().splitlines()
    assert len(lines) == 40
    for ln in lines:
        p, a, fam, size = ln.split("\t")
        assert p.endswith("\\nAnswer:") and fam in ("add", "chain") and size in ("2", "3")
        assert solve(p[len("Question: "):-len("\\nAnswer:")]) == a


# ---------------------------------------------------------------- compiled: trainer sources=, sampling tasks=

@pytest.fixture(scope="module")
def exes(tmp_path_factory):
    if not target.RUNS_COMPILED:
        pytest.skip("compiled programs do not run here")
    d = tmp_path_factory.mktemp("bin")
    out = {}
    for name in ("hybrid_int_train", "hybrid_int_gen", "puzzles"):
        src = EX / f"{name}.tern"
        build(src.read_text(), d / name, src)
        out[name] = d / name
    return out


SHAPE = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "eval_tokens=128"]
CPU = {"TERN_DEVICE": "cpu"}


def data_dir(d, seed, n=9000, mask=None):
    d.mkdir()
    rng = np.random.default_rng(seed)
    rng.integers(0, 70, n).astype(np.uint16).tofile(d / "train.bin")
    rng.integers(0, 70, 2000).astype(np.uint16).tofile(d / "valid.bin")
    if mask is not None:
        np.full(n, mask, np.uint8).tofile(d / "train.mask.bin")
    return d


def log_lines(run_dir, kind):
    return [ln.split() for ln in (run_dir / "log.txt").read_text().splitlines() if ln.startswith(kind + " ")]


@needs_compiled
def test_sources_schedule_and_resume(tmp_path, exes):
    """Windows come from the sources in proportion to their scheduled shares (a share falling to 0 is never drawn
    after); RUN/sources.txt keeps them; a run stopped and resumed (sources= not given again) ends with the same
    checkpoint bytes and log as one session; val_sources=1 logs each source's val loss."""
    a, b = data_dir(tmp_path / "a", 1), data_dir(tmp_path / "b", 2)
    tr = str(exes["hybrid_int_train"])
    args = SHAPE + ["tokens=1280", "ckpt_every=5", f"sources={a}:1,{b}:1~0~0", "val_sources=1"]
    one, two = tmp_path / "one", tmp_path / "two"
    out = run(CAP + [tr, "train", str(one)] + args, CPU)
    assert "sources: 2 over steps 1..20" in out
    assert (one / "sources.txt").read_text() == f"span 0 20\n{a} 1\n{b} 1~0~0\n"
    src = log_lines(one, "sources")
    assert [int(x[1]) for x in src] == [5, 10, 15, 20]
    assert all(int(x[2]) + int(x[3]) == 10 for x in src)          # B windows per step, 5 steps per line
    assert int(src[2][3]) == int(src[3][3]) == 0                   # share 0 from halfway (steps 11..20)
    assert int(src[0][3]) > 0
    assert len(log_lines(one, "valsrc")) == 8
    run(CAP + [tr, "train", str(two)] + args + ["stop=10"], CPU)
    run(CAP + [tr, "train", str(two)] + SHAPE + ["tokens=1280", "ckpt_every=5", "val_sources=1"], CPU)
    for f in sorted((one / "step_00020").iterdir()):
        assert f.read_bytes() == (two / "step_00020" / f.name).read_bytes(), f.name
    strip = lambda p: [" ".join(ln.split()[:4]) for ln in (p / "log.txt").read_text().splitlines()]
    assert strip(one) == strip(two)


@needs_compiled
def test_sources_masks(tmp_path, exes):
    """Each window takes its source's loss mask: a source whose mask is all 0 trains no target (train loss 0 when it
    is the only one drawn); mixed with an unmasked source the trained count is that source's windows' only."""
    z = data_dir(tmp_path / "z", 3, mask=0)
    a = data_dir(tmp_path / "a", 4)
    tr = str(exes["hybrid_int_train"])
    run(CAP + [tr, "train", str(tmp_path / "r0"), f"sources={z}:1", f"data={a}"] + SHAPE + ["tokens=640"], CPU)
    assert all(float(x[3]) == 0.0 for x in log_lines(tmp_path / "r0", "train"))
    run(CAP + [tr, "train", str(tmp_path / "r1"), f"sources={z}:0,{a}:1"] + SHAPE + ["tokens=640"], CPU)
    assert all(float(x[3]) > 0.0 for x in log_lines(tmp_path / "r1", "train"))
    assert [x[2:] for x in log_lines(tmp_path / "r1", "sources")][-1] == ["0", "2"]


def tiny_tokenizer(path, texts):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(path))
    return tok


@needs_compiled
@pytest.mark.parametrize("keep", ["one", "all"])
def test_tasks_rejection_sampling(tmp_path, exes, keep):
    """tasks=: puzzles' traces -> a checkpoint -> rows samples per task, checked (reward=parity: an untrained model
    earns it), the kept ones written as [<|endoftext|>, prompt, reply, <|endoftext|>] with mask 1 on the reply and its
    closing <|endoftext|>; keep=one keeps one per solved task, keep=all every correct row; the data dir trains."""
    pz, gen, tr = (str(exes[k]) for k in ("puzzles", "hybrid_int_gen", "hybrid_int_train"))
    shown = run([pz, "show", "n=400", "lo=1", "hi=3"]).split("\n\n")
    tok = tiny_tokenizer(tmp_path / "tok.json", shown)
    V = tok.get_vocab_size()
    run([pz, "traces", str(tmp_path / "tr"), f"tokenizer={tmp_path / 'tok.json'}", "n=300", "valid=20"])
    run([pz, "tasks", str(tmp_path / "t.tsv"), "n=12", "lo=1", "hi=2"])
    shape = [f"vocab={V}", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=64", "eval_tokens=256"]
    run(CAP + [tr, "train", str(tmp_path / "m"), f"data={tmp_path / 'tr'}", "tokens=1280"] + shape, CPU)
    ck = tmp_path / "m" / "step_00010"
    out_d = tmp_path / "rl"
    out = run(CAP + [gen, str(ck), f"tasks={tmp_path / 't.tsv'}", f"out={out_d}", "rows=4", "n=12", "reward=parity",
                     f"keep={keep}", "samples=3", "valid=2"], CPU)
    assert "pass@1" in out and "pass@4" in out
    stats = [ln.split("\t") for ln in (out_d / "stats.tsv").read_text().splitlines()[1:]]
    assert len(stats) == 12
    correct = [int(s[3]) for s in stats]
    assert 0 < sum(correct) < 48
    kept_docs = sum(min(c, 1) if keep == "one" else c for c in correct)
    ids = np.fromfile(out_d / "train.bin", np.uint16).tolist() + np.fromfile(out_d / "valid.bin", np.uint16).tolist()
    mask = np.fromfile(out_d / "train.mask.bin", np.uint8).tolist() + np.fromfile(out_d / "valid.mask.bin", np.uint8).tolist()
    assert len(ids) == len(mask)
    # documents: 0, prompt (mask 0), reply (mask 1, first token odd), 0 (mask 1)
    starts = [i for i in range(len(ids)) if ids[i] == 0 and mask[i] == 0]
    assert len(starts) == kept_docs
    for s, e in zip(starts, starts[1:] + [len(ids)]):
        doc, m = ids[s:e], mask[s:e]
        assert doc[-1] == 0 and m[-1] == 1
        j = m.index(1)
        assert all(x == 0 for x in m[:j]) and all(x == 1 for x in m[j:])
        prompt = tok.decode(doc[1:j])
        assert prompt.startswith("Question: ") and prompt.endswith("\nAnswer:")
        if j < len(doc) - 1:
            assert doc[j] % 2 == 1
    assert sum(int(s[5]) for s in stats) == sum(mask)
    assert (out_d / "samples.txt").read_text().count("=== task") == 3
    # the data dir trains, mixed with the traces
    run(CAP + [tr, "train", str(tmp_path / "u"), f"from={ck}", f"sources={tmp_path / 'tr'}:1,{out_d}:1",
               "tokens=640"] + shape[6:], CPU)
    assert (tmp_path / "u" / "step_00005").exists()
