"""The always-on loop (docs/tfs_loop.md): the judge's decision, pins and ledger in tern (examples/tfs_loop_gate.tern),
the safer sleep's data (tfs/sleep.py cache_session: the read call stays, only the paged text of the targeted files
is trained), the pausable, budgeted jobs, the preemption of reflection, and the loop refusing to start or go on when a
pinned file changed."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tfs import loop as LP
from tfs import ref

ROOT = Path(__file__).resolve().parent.parent
GATE = [sys.executable, "-m", "tern", str(ROOT / "examples" / "tfs_loop_gate.tern")]


def gate(*args):
    r = subprocess.run([*GATE, *map(str, args)], capture_output=True, text=True, cwd=ROOT, check=False)
    return r.returncode, r.stdout.strip()


def report(stale=0.0, recall=1.0, nofs=0.0, generic=1.0, loss=0.03, other=1.0):
    return {"stale": {"fs": {"stale_rate": stale, "recall": 1.0 - stale}},
            "user": {"fs": {"target": {"recall": recall}, "other": {"recall": other}},
                     "nofs": {"target": {"recall": nofs}}},
            "generic": {"call": generic, "recall": generic}, "loss": {"fs": loss}}


GATES = {"gates": [
    {"name": "stale", "metric": "stale.fs.stale_rate", "op": "max", "limit": 0.05},
    {"name": "recall", "metric": "user.fs.target.recall", "op": "min", "limit": 0.95},
    {"name": "other", "metric": "user.fs.other.recall", "op": "min", "limit": 0.95},
    {"name": "nofs", "metric": "user.nofs.target.recall", "op": "drop", "limit": 0.0},
    {"name": "generic", "metric": "generic.recall", "op": "drop", "limit": 0.03},
    {"name": "loss", "metric": "loss.fs", "op": "rise_rel", "limit": 0.25},
]}


def run_gate(tmp_path, before, after, gates=GATES):
    for name, v in (("g.json", gates), ("b.json", before), ("a.json", after)):
        (tmp_path / name).write_text(json.dumps(v))
    return gate("gate", tmp_path / "g.json", tmp_path / "b.json", tmp_path / "a.json")


def test_gate_keeps_a_good_candidate(tmp_path):
    rc, out = run_gate(tmp_path, report(), report(nofs=0.9, loss=0.035))
    assert rc == 0
    d = json.loads(out)
    assert d["keep"] is True and all(g["pass"] for g in d["gates"])


@pytest.mark.parametrize("bad,failed", [
    ({"stale": 0.4}, "stale"),                    # the naive sleep: answers from the weights after an overwrite
    ({"recall": 0.8}, "recall"),
    ({"nofs": -0.1}, "nofs"),                     # (a loss of consolidation; before is 0.0)
    ({"generic": 0.9}, "generic"),
    ({"loss": 0.05}, "loss"),                     # +67%
])
def test_gate_rejects(tmp_path, bad, failed):
    rc, out = run_gate(tmp_path, report(), report(**bad))
    assert rc == 0
    d = json.loads(out)
    assert d["keep"] is False
    assert [g["name"] for g in d["gates"] if not g["pass"]] == [failed]


def test_gate_missing_metric_is_an_error_null_is_vacuous(tmp_path):
    a = report()
    del a["loss"]
    rc, out = run_gate(tmp_path, report(), a)
    assert rc == 2 and "missing" in out
    a, b = report(), report()
    a["user"]["fs"]["other"]["recall"] = None
    b["user"]["fs"]["other"]["recall"] = None
    rc, out = run_gate(tmp_path, b, a)
    d = json.loads(out)
    assert rc == 0 and d["keep"] is True
    assert next(g for g in d["gates"] if g["name"] == "other")["vacuous"] is True
    b["user"]["fs"]["other"]["recall"] = 1.0       # null on one side only: an error
    rc, out = run_gate(tmp_path, b, a)
    assert rc == 2
    rc, out = run_gate(tmp_path, report(), report(), {"gates": []})
    assert rc == 2                                  # an empty judge keeps nothing


def test_ledger_chain_and_pins(tmp_path):
    led = tmp_path / "ledger.jsonl"
    for i in range(3):
        e = tmp_path / "e.json"
        e.write_text(json.dumps({"round": i, "kept": i % 2 == 0}))
        rc, out = gate("append", led, e)
        assert rc == 0 and out.startswith(f"appended {i} ")
    rows = [json.loads(x) for x in led.read_text().splitlines()]
    assert [r["n"] for r in rows] == [0, 1, 2] and rows[0]["prev"] == "0"
    assert rows[1]["prev"] == LP.sha_bytes(led.read_text().splitlines()[0].encode())
    rc, out = gate("verify", led)
    assert rc == 0 and out.startswith("ok 3 ")
    lines = led.read_text().splitlines()
    lines[1] = lines[1].replace('"kept": false', '"kept": true')      # history rewritten
    led.write_text("\n".join(lines) + "\n")
    rc, out = gate("verify", led)
    assert rc == 3 and "broken" in out
    e = tmp_path / "two.json"
    e.write_text('{"a": 1}\n{"b": 2}')
    assert gate("append", tmp_path / "x.jsonl", e)[0] == 2           # one line of JSON only
    f = tmp_path / "judge.json"
    f.write_text('{"seed": 9000}')
    rc, pins = gate("pin", f)
    assert rc == 0 and pins == f"{LP.sha_file(f)}  {f}"
    (tmp_path / "pins.txt").write_text(pins + "\n")
    assert gate("check", tmp_path / "pins.txt") == (0, "ok 1")
    f.write_text('{"seed": 9001}')                                     # the judge edited
    rc, out = gate("check", tmp_path / "pins.txt")
    assert rc == 3 and out == f"changed {f}"


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    from tfs import merge as M
    from tfs import sleep as SL
    from tfs import toy
    d = tmp_path_factory.mktemp("loop_toy")
    v0 = toy.toy_tokenizer(d / "base.json")
    M.extend_tokenizer(d / "base.json", d / "tok.json", v0)
    tok = SL.Tok(d / "tok.json")
    img = d / "u.tfs"
    files = SL.user_image(tok, img, n=6)
    return v0, tok, img, files


def test_cache_session(toy):
    """The safer sleep: every question about a file is read (the call is a target); for a targeted file the forced
    <|fs_data|> TEXT <|fs_done|> is a target too, and TEXT is the image's (or, after an overwrite in the session, the
    new text); for any other file the forced tokens stay untrained. Nothing is answered without the read."""
    from tfs import sleep as SL
    v0, tok, _, files = toy
    lay = ref.Layout(v0)
    paths = [p for p, _ in files]
    hot = {paths[0], paths[2]}
    rng = np.random.default_rng(1)
    U, A = tok.tm["user"], tok.tm["assistant"]
    seen = {"hot": 0, "cold": 0, "stale": 0}
    for _ in range(80):
        ids, mask = SL.cache_session(rng, tok, lay, files, hot, weights={paths[0]: 4.0}, stale=0.5)
        assert len(ids) == len(mask)
        written = {}
        for i, t in enumerate(ids):
            if t == lay.WRITE and ids[i - 1] == A:
                p = tuple(ids[i + 1:ids.index(lay.TEXT, i)])
                written[p] = tuple(ids[ids.index(lay.TEXT, i) + 1:ids.index(lay.END, i)])
            if t != U or tok.dec(ids[i + 1:i + 3]).split()[:2] != ["what", "is"]:
                continue
            a = ids.index(A, i) + 1
            q = tok.dec(ids[i + 3:a - 2]).split()[:-1]
            p = next((p for p in paths if SL.say_of(tok, p).split() == q), None)
            if p is None:
                continue
            assert ids[a] == lay.READ and mask[a] == 1                     # the read call stays
            e = ids.index(lay.END, a)
            assert ids[e + 1] == lay.DATA
            done = ids.index(lay.DONE, e)
            text = tuple(ids[e + 2:done])
            assert text == written.get(p, dict(files)[p])
            forced = mask[e + 1:done + 1]
            if p in hot:
                assert all(forced)                                          # the cache: the paged text is learned
                seen["stale" if p in written else "hot"] += 1
            else:
                assert not any(forced)
                seen["cold"] += 1
    assert min(seen.values()) > 0, seen


def test_job_pauses_and_budget(tmp_path):
    class FakeLoop:
        def __init__(self):
            self.jobs, self.awake = set(), False

        def is_awake(self):
            return self.awake

    lp = FakeLoop()
    code = "import time\nfor i in range(30):\n    time.sleep(0.05)\nprint('done')"
    j = LP.Job(lp, "t", [sys.executable, "-c", code], tmp_path / "t.log", wall=30)
    import threading
    res = {}
    th = threading.Thread(target=lambda: res.update(j.run()))
    th.start()
    time.sleep(0.3)
    lp.awake = True                                     # a user: the job is stopped, its pause not counted
    time.sleep(0.6)
    assert j.paused
    lp.awake = False
    th.join(20)
    assert res["paused_seconds"] >= 0.4 and "done" in (tmp_path / "t.log").read_text()
    j = LP.Job(lp, "slow", [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "s.log", wall=0.5)
    with pytest.raises(LP.Stop, match="wall-time budget"):
        j.run()
    j = LP.Job(lp, "bad", [sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "b.log", wall=10)
    with pytest.raises(LP.Stop, match="exit 3"):
        j.run()


def test_reflection_is_preempted():
    class FakeLoop:
        awake = False

        def is_awake(self):
            return self.awake

    r = LP.Reflector.__new__(LP.Reflector)
    r.L, r.used, r.budget = FakeLoop(), 0, 100
    assert r.stop() is False
    r.L.awake = True
    with pytest.raises(LP.Preempted):
        r.stop()
    r.L.awake, r.used = False, 100                       # the period's token budget, used up
    with pytest.raises(LP.Preempted):
        r.stop()


def test_sleep_seeds_are_not_the_judges():
    from tfs import loop_judge as J
    assert all(1000 + r not in J.SEEDS for r in range(1, 1000))


def test_init_pins_and_refuses_changes(tmp_path):
    """init makes the config, judge and pins read-only; the loop refuses to start when a pinned file differs."""
    step = next((p for p in (ROOT / "build" / "tfs_msg" / "askq" / "step_00159",) if (p / "tools.json").exists()), None)
    data = ROOT / "build" / "tfs_ask"
    if step is None or not (data / "sft_data" / "valid.bin").exists():
        pytest.skip("needs the self-call toy checkpoint (build/tfs_msg/askq, build/tfs_ask; docs/tfs_ask.md)")
    os.environ["TFS_TOOL"] = "interp"
    try:
        info = LP.init(tmp_path / "run", step)
    finally:
        os.environ.pop("TFS_TOOL")
    d = Path(info["dir"])
    assert not os.access(d / "loop.json", os.W_OK) and not os.access(d / "judge" / "gates.json", os.W_OK)
    lp = LP.Loop(d)
    assert lp.cfg["budgets"]["sleep_threads"] <= LP.HARD_THREADS
    with pytest.raises(TypeError):
        lp.cfg["budgets"]["rounds"] = 99                 # read-only in the process too
    os.chmod(d / "judge" / "judge.json", 0o644)
    (d / "judge" / "judge.json").write_text('{"seed": 1}')
    with pytest.raises(LP.Stop, match="changed"):
        LP.Loop(d)
