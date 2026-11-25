"""Closed-loop act traces for SFT (docs/tfs_act.md "Training data"): an expert (a script, not a model) chooses the
model-side tokens while the real scheduler (tfs/act_rt.py) runs the actors and writes every runtime token: tool
results, child ids, inbox messages and `<|act_status|>` with the children's completion state. Tasks are
(a OP b) OP2 (c OP d); the expert solves them DIRECTLY (no spawn) or by delegating one side to a child, with varied
receive behaviour (wait at once; recv then wait on a running status; recv polling) and varied scheduling quanta, so
the timing of arrivals differs between traces and the model must read the observable state rather than copy a fixed
waiting pattern. These are training data only: nothing here claims a model trained on them succeeds. The
arithmetic here is the add / sub / mul families of tfs/act_tooldesc.py: do not mix these traces into training for a
tooldesc split that holds any of them out (`--split` refuses it).

    uv run python -m tfs.act_sft OUT_DIR --v0 V0 --n 400 [--seed 0]     # byte codec at offset 1 (toy checkpoints)
    uv run python -m tfs.act_sft OUT_DIR --step RUN-act/step_N          # the prepared step's tokenizer and layout
"""

import argparse
import json

import numpy as np

from . import act as A
from . import act_rt as RT

OPS = ("add", "sub", "mul")


def task_text(a, op, b, op2, c, op3, d):
    return f"solve: ({a} {op} {b}) {op2} ({c} {op3} {d})"


def parse_task(s):
    import re
    m = re.fullmatch(r"solve: \((\d+) (\w+) (\d+)\) (\w+) \((\d+) (\w+) (\d+)\)", s)
    if m:
        g = m.groups()
        return ("pair", int(g[0]), g[1], int(g[2]), g[3], int(g[4]), g[5], int(g[6]))
    m = re.fullmatch(r"solve: (\d+) (\w+) (\d+)", s)
    if m:
        return ("one", int(m.group(1)), m.group(2), int(m.group(3)))
    return None


def last_reply(lay, codec, actor):
    """(kind, text) of the runtime tokens after the actor's last model token."""
    ctx = actor.context
    j = len(ctx)
    while j > 0 and ctx[j - 1][1] == "runtime":
        j -= 1
    toks = [t for t, _ in ctx[j:]]
    if not toks:
        return None, ""
    return lay.name(toks[0]), codec.decode(toks[1:-1]) if lay.name(toks[0]) != "msg" else \
        codec.decode(toks[toks.index(lay.SEP) + 1:-1])


class Expert:
    """mode: "direct" | "actor"; recv: "wait" | "recv_wait" | "poll" (actor mode)."""

    def __init__(self, lay, codec, mode, recv, rng):
        self.lay, self.codec, self.mode, self.recv, self.rng = lay, codec, mode, recv, rng
        self.q, self.st = {}, {}

    def _say(self, aid, toks):
        self.q.setdefault(aid, []).extend(toks)

    def _call(self, aid, a, op, b):
        L, c = self.lay, self.codec
        self._say(aid, [L.CALL] + c.encode("calc") + [L.ARGS] + c.encode(json.dumps({"a": a, "op": op, "b": b}))
                  + [L.END])

    def _answer(self, aid, v):
        self._say(aid, [self.lay.ANSWER] + self.codec.encode(str(v)) + [self.lay.END])

    def __call__(self, actor):
        aid = actor.id
        if self.q.get(aid):
            return self.q[aid].pop(0)
        s = self.st.setdefault(aid, {"step": 0, "polls": 0})
        kind, text = last_reply(self.lay, self.codec, actor)
        t = parse_task(actor.task)
        L = self.lay
        if t[0] == "one":
            if s["step"] == 0:
                self._call(aid, t[1], t[2], t[3])
            else:
                self._answer(aid, text)
            s["step"] += 1
            return self.q[aid].pop(0)
        _, a, op, b, op2, c, op3, d = t
        if self.mode == "direct":
            plan = s["step"]
            if plan == 0:
                self._call(aid, a, op, b)
            elif plan == 1:
                s["r1"] = int(text)
                self._call(aid, c, op3, d)
            elif plan == 2:
                self._call(aid, s["r1"], op2, int(text))
            else:
                self._answer(aid, text)
            s["step"] += 1
            return self.q[aid].pop(0)
        # actor mode
        if s["step"] == 0:
            self._say(aid, [L.SPAWN] + self.codec.encode(f"solve: {c} {op3} {d}") + [L.END])
            s["step"] = 1
        elif s["step"] == 1:                          # got the child id
            self._call(aid, a, op, b)
            s["step"] = 2
        elif s["step"] == 2:                          # got r1: now receive the child's value
            s["r1"] = int(text)
            self._say(aid, [L.WAIT] if self.recv == "wait" else [L.RECV])
            s["step"] = 3
        elif s["step"] == 3:
            if kind == "msg":
                self._call(aid, s["r1"], op2, int(text))
                s["step"] = 4
            elif kind == "status" and "failed=0" not in text:
                self._call(aid, c, op3, d)            # the child failed: solve that side directly
                s["step"] = 5
            elif self.recv == "poll" and s["polls"] < 2:
                s["polls"] += 1
                self._say(aid, [L.RECV])
            else:
                self._say(aid, [L.WAIT])
        elif s["step"] == 5:
            self._call(aid, s["r1"], op2, int(text))
            s["step"] = 4
        else:
            self._answer(aid, text)
        return self.q[aid].pop(0)


def one(lay, codec, rng, mode=None, recv=None, limits=None, tools=None):
    f = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y}
    while True:        # the calculator spec's operands are non-negative: every intermediate value must be too
        vals = [int(rng.integers(0, 100)) for _ in range(4)]
        ops = [OPS[int(rng.integers(3))] for _ in range(3)]
        r1, r2 = f[ops[0]](vals[0], vals[1]), f[ops[2]](vals[2], vals[3])
        if r1 >= 0 and r2 >= 0:
            break
    task = task_text(vals[0], ops[0], vals[1], ops[1], vals[2], ops[2], vals[3])
    mode = mode or ("direct" if rng.random() < 0.5 else "actor")
    recv = recv or ["wait", "recv_wait", "poll"][int(rng.integers(3))]
    ex = Expert(lay, codec, mode, recv, rng)
    lim = limits or RT.Limits(quantum=int(rng.integers(1, 12)))
    reg = RT.Registry(tools or [RT.calc_tool()])
    res = RT.Scheduler(RT.ScriptPolicy(ex), reg, codec, lay, lim).run(task)
    want = f[ops[1]](f[ops[0]](vals[0], vals[1]), f[ops[2]](vals[2], vals[3]))
    return res, {"task": task, "mode": mode, "recv": recv, "quantum": lim.quantum, "want": want}


def main():
    ap = argparse.ArgumentParser(prog="python -m tfs.act_sft")
    ap.add_argument("out")
    ap.add_argument("--v0", type=int)
    ap.add_argument("--step", help="a prepared step (act.json + its run's tokenizer.json): its codec and layout")
    ap.add_argument("--split", help="a tfs.act_tooldesc split: refused if it holds out an arithmetic family (these "
                                    "traces call add / sub / mul through calc)")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.step:
        lay, codec = A.layout_of(a.step), A.codec_for(a.step)
    elif a.v0:
        lay, codec = A.Layout(a.v0), A.ByteCodec(1, a.v0)
    else:
        ap.error("--v0 or --step")
    if a.split:
        held = set(json.load(open(a.split))["heldout_families"]) & set(OPS)
        if held:
            ap.error(f"the split holds out {sorted(held)}: these traces would train them (cross-generator leak)")
    rng = np.random.default_rng(a.seed)
    runs, meta = [], []
    for _ in range(a.n):
        res, m = one(lay, codec, rng)
        assert res.status == "answered" and res.answer == str(m["want"]), (res.status, res.answer, m)
        runs.append(A.documents(res))
        meta.append(m)
    tr, va = A.split_runs(runs)
    A.write_sft(a.out, tr, va)
    docs = tr + va
    with open(f"{a.out}/act_meta.json", "w") as f:
        json.dump({"layout": lay.meta(), "runs": meta}, f)
    print(f"{a.out}: {len(docs)} documents from {a.n} runs")


if __name__ == "__main__":
    main()
