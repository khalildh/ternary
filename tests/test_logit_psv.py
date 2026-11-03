"""Logit perturb-select-vote (docs/logit_psv.md): maxrl.answer_of (the answer a reply states, for voting),
examples/psv.tern (selection on val, majority vote with rank tie-breaks), and hybrid_int_gen bias= (per-row fixed
logit biases: deterministic per member, bias=0 the unbiased greedy decoder, rows independent of their batch)."""

import sys

import pytest

from tern import target

from test_hybrid_int import run
from test_unified_training import CAP, CPU, EX, SHAPE, data_dir, exes, maxrl_script, needs_compiled, tern  # noqa: F401


def test_answer_of(tmp_path):
    out = maxrl_script(tmp_path, r'''
let replies = [" 2 + 3 = 5. So the answer is 5.", "So the answer is The  Hall.", "So the answer is 5", "no answer.",
               "So the answer is 4. So the answer is 7.", ""]
for r in replies { print(format("[{}]", maxrl.answer_of(r, true))) }
print(format("[{}]", maxrl.answer_of(replies[0], false)))
# answer_of agrees with check
print(maxrl.check(replies[1], "the hall", true), maxrl.answer_of(replies[1], true) == "the hall")
''')
    assert out.strip().split("\n") == ["[5]", "[the hall]", "[]", "[]", "[7]", "[]", "[]", "true true"]


def write_run(d, rows, fams):
    """rows: {(task, member): (correct, answer)}; fams: task -> family"""
    d.mkdir()
    lines = ["task\trow\tmember\tcorrect\tanswer"]
    for (t, m), (c, a) in sorted(rows.items()):
        lines.append(f"{t}\t{m}\t{m}\t{c}\t{a}")
    (d / "rows.tsv").write_text("\n".join(lines) + "\n")
    st = ["task\tfamily\tsize\tcorrect\trows\treply_tokens"] + [f"{t}\t{f}\t1\t0\t0\t0" for t, f in sorted(fams.items())]
    (d / "stats.tsv").write_text("\n".join(st) + "\n")


def test_psv_select_vote(tmp_path):
    # val: member 2 solves both tasks, member 1 one, member 0 none -> rank 2, 1, 0
    write_run(tmp_path / "val", {(0, 0): (0, "x"), (0, 1): (1, "a"), (0, 2): (1, "a"),
                                 (1, 0): (0, ""), (1, 1): (0, "y"), (1, 2): (1, "b")}, {0: "add", 1: "add"})
    # test task 0: members 0, 1 say "p" (wrong), 2 says "q" (right); task 1: a 1-1 tie between 2 ("r", right) and
    # 1 ("s", wrong), 0 states nothing; task 2: nobody answers
    write_run(tmp_path / "test", {(0, 0): (0, "p"), (0, 1): (0, "p"), (0, 2): (1, "q"),
                                  (1, 0): (0, ""), (1, 1): (0, "s"), (1, 2): (1, "r"),
                                  (2, 0): (0, ""), (2, 1): (0, ""), (2, 2): (0, "")}, {0: "add", 1: "track", 2: "add"})
    sel = tern(EX / "psv.tern", f"test={tmp_path / 'test'}", f"val={tmp_path / 'val'}", "k=1,2,3")
    assert "top member: id 2, val correct 2" in sel
    accs = {ln.split(":")[0]: ln for ln in sel.splitlines() if ln.startswith("K=")}
    assert "acc 0.6666666666666666" in accs["K=1"]          # member 2 alone: tasks 0, 1
    assert "acc 0.6666666666666666" in accs["K=2"]          # 2 and 1: 1-1 ties go to member 2
    assert "acc 0.3333333333333333" in accs["K=3"]          # task 0 outvoted, task 1 still member 2's
    assert "add 0.0, track 1.0" in accs["K=3"]
    # no selection: id order 0, 1, 2
    raw = tern(EX / "psv.tern", f"test={tmp_path / 'test'}", "k=1,2,3", "by=none")
    accs = {ln.split(":")[0]: ln for ln in raw.splitlines() if ln.startswith("K=")}
    # task 1's tie now goes to member 1 ("s")
    assert all("acc 0.0 " in accs[k] for k in ("K=1", "K=2", "K=3"))
    assert "best member on test (oracle) 0.6666666666666666" in raw


@needs_compiled
def test_gen_bias(tmp_path, exes):
    """bias=: bias=0 rows are the unbiased greedy decoder's; members are reproducible and independent of the batch
    (rows=2 bias_from=1 are rows 1, 2 of rows=3); a bias changes the outputs; rows.tsv has a row per (task, row)."""
    pz, gen, tr = (str(exes[k]) for k in ("puzzles", "hybrid_int_gen", "hybrid_int_train"))
    data_dir(tmp_path / "d", 1)
    run(CAP + [tr, "train", str(tmp_path / "m"), f"data={tmp_path / 'd'}", "tokens=640"] + SHAPE, CPU)
    ck = str(tmp_path / "m" / "step_00010")
    ids = "ids=0,5,9,13"
    base = ["n=12", "temp=0", "out=ids", "stop=-1", ids]

    def outs(*a):
        o = run(CAP + [gen, ck] + base + list(a), CPU)
        return [ln.split("] ", 1)[1] for ln in o.splitlines() if ln.startswith("[")]

    greedy = outs("rows=1")
    assert outs("rows=3", "bias=0") == greedy * 3
    three = outs("rows=3", "bias=4.0", "bias_seed=7")
    assert outs("rows=2", "bias=4.0", "bias_seed=7", "bias_from=1") == three[1:]
    assert outs("rows=3", "bias=4.0", "bias_seed=7") == three
    assert len(set(three) | set(greedy)) > 1
    trit = outs("rows=2", "bias=4.0", "bias_dist=trit")
    assert len(trit) == 2


@needs_compiled
def test_tasks_rows_log(tmp_path, exes):
    pz, gen, tr = (str(exes[k]) for k in ("puzzles", "hybrid_int_gen", "hybrid_int_train"))
    from test_unified_training import tiny_tokenizer
    shown = run([pz, "show", "n=200", "lo=1", "hi=2"]).split("\n\n")
    tok = tiny_tokenizer(tmp_path / "tok.json", shown)
    run([pz, "traces", str(tmp_path / "tr"), f"tokenizer={tmp_path / 'tok.json'}", "n=100", "valid=10"])
    run([pz, "tasks", str(tmp_path / "t.tsv"), "n=5", "lo=1", "hi=1"])
    shape = [f"vocab={tok.get_vocab_size()}", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=64",
             "eval_tokens=256"]
    run(CAP + [tr, "train", str(tmp_path / "m"), f"data={tmp_path / 'tr'}", "tokens=640"] + shape, CPU)
    out_d = tmp_path / "o"
    run(CAP + [gen, str(tmp_path / "m" / "step_00005"), f"tasks={tmp_path / 't.tsv'}", f"out={out_d}", "rows=3",
               "n=8", "temp=0", "eval=1", "bias=1.0", "bias_from=10"], CPU)
    rows = [ln.split("\t") for ln in (out_d / "rows.tsv").read_text().splitlines()]
    assert rows[0] == ["task", "row", "member", "correct", "answer"]
    assert [(int(r[0]), int(r[1]), int(r[2])) for r in rows[1:]] == [(t, r, 10 + r) for t in range(5) for r in range(3)]
    stats = [ln.split("\t") for ln in (out_d / "stats.tsv").read_text().splitlines()[1:]]
    for t in range(5):
        assert int(stats[t][3]) == sum(int(r[3]) for r in rows[1:] if int(r[0]) == t)
    psv = run([sys.executable, "-m", "tern", str(EX / "psv.tern"), f"test={out_d}", f"val={out_d}", "k=1,3"])
    assert "3 members, 5 test tasks" in psv
