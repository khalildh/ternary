"""The unified tool evaluation (tfs/tooleval.py) on the full model: cases rendered as chat prompts for the real
tokenizer (ternary.tokens.build_prompt, the native corpus's framing), generated through the native Session2 runtime
(the compiled `generate` program of docs/skill_session2_generation.md: the full D768 model on Metal with the tool
nets as one int64 tensor; one process per case under a memory floor and a deadline), the trace read back as a
reply with its written / forced flags, and scored by tfs/tooleval.py's one scorer. docs/tools_unified.md (M3).

    uv run python -m tfs.tooleval_native STEP --out DIR --n 1000 --seed 11 --exclude keys.json [--budget 256]
    uv run python -m tfs.tooleval_native STEP --out DIR --score-only           # re-score saved traces

The toolset is the step's tools.json (layouts only: no net is loaded in Python; the runtime runs them). The
written / forced flags are the trace's role column (0: the model's sample, 1: a forced token); `forced_ok` is
checked by replaying the reply through the toolset's specs for the tools with a Python spec (calc, sort, echo).
Python because it spawns the native process per case and reads the tokenizer; the model and the tools run in tern.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from ternary.paths import MAIN, ROOT

from . import tooleval as TE
from . import tools as TL

I64 = np.int64
STAGE = MAIN / "build/stage1"
BINARY = STAGE / "raw_local_skill_eval_v1/generate"
PACKAGE = STAGE / "local_native_prepared_v2/step_00224"


def free_percent():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "free percentage" in line:
            return int(line.split(":")[1].strip().rstrip("%"))
    return 100


def layouts(step):
    """The step's toolset with layouts and specs but no nets (tools.json entries)."""
    ents, v0 = TL.entries(step)
    m = json.loads((Path(step) / "tools.json").read_text())
    tools = [TL.KINDS[e["kind"]](e["lo"], m["V"], **TL._cfg(e), v0=v0) for e in ents]
    return TL.Toolset(v0, tools, V=m["V"], padding=m.get("padding", []))


def chat_prompt(tok_path):
    from ternary.tokens import Tokenizer as CT, build_prompt
    ct = CT(str(tok_path))

    def render(case):
        return build_prompt(ct, [dict(role="user", content=case.text())])[0]
    return render


def export_prefixes(cases, render, out):
    rows = [render(c) for c in cases]
    L = max(len(r) for r in rows)
    pre = np.zeros((len(rows), L), I64)
    lens = np.zeros(len(rows), I64)
    for i, r in enumerate(rows):
        pre[i, :len(r)] = r
        lens[i] = len(r)
    np.save(out / "prefixes.npy", pre)
    np.save(out / "lengths.npy", lens)
    return rows


def run_case(step, out, i, budget, floor=35, deadline=240, runtime=PACKAGE, binary=BINARY):
    """One native generation: the trace at out/caseNNNN.npy (and .progress / .stopped); returns the receipt."""
    target = out / f"case{i:04d}.npy"
    receipt = out / f"case{i:04d}.json"
    if receipt.exists() and json.loads(receipt.read_text())["returncode"] == 0:
        return json.loads(receipt.read_text())
    for p in (target, Path(str(target) + ".partial.npy"), Path(str(target) + ".ledger.npy"),
              Path(str(target) + ".progress"), Path(str(target) + ".stopped")):
        if p.exists():
            p.unlink()
    while free_percent() < floor:
        time.sleep(1)
    cmd = [str(binary), str(step), str(runtime / "native_session"), str(runtime / "native_calls"),
           str(out / "prefixes.npy"), str(out / "lengths.npy"), str(i), str(target), str(budget)]
    env = {**os.environ, "TERN_DEVICE": "gpu", "TERN_NO_GPU": "0", "TERN_GC_MAX_MB": "256", "TERN_THREADS": "4"}
    t0 = time.monotonic()
    with (out / "run.log").open("a") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
        reason = None
        while proc.poll() is None:
            if free_percent() < 25:
                reason = "memory floor"
            elif time.monotonic() - t0 > deadline:
                reason = "deadline"
            if reason:
                os.killpg(proc.pid, 15)
                time.sleep(2)
                if proc.poll() is None:
                    os.killpg(proc.pid, 9)
                break
            time.sleep(0.25)
        code = proc.wait()
    rec = dict(case=i, returncode=code, stop_reason=reason, seconds=time.monotonic() - t0)
    receipt.write_text(json.dumps(rec))
    return rec


def read_trace(out, i, count):
    """(reply, written) of a case from its trace: the tokens after the prefix, written where the role is 0."""
    raw = np.load(out / f"case{i:04d}.npy", allow_pickle=False)
    n = int((out / f"case{i:04d}.npy.progress").read_text())
    rows = raw[count:n]
    return [int(t) for t in rows[:, 0]], [int(r) == 0 for r in rows[:, 1]]


def forced_check(ts, prompt_ids, reply, written):
    """(forced, forced_ok): the forced tokens of the reply against the toolset's Python specs (calc, sort, echo,
    bind: the tools whose spec is a function of the stream alone)."""
    kinds = {"calc", "sort", "echo", "bind", "spell", "big", "vm"}
    specs = [t.spec() for t in ts.tools if t.kind in kinds]
    nxt = None
    forced = ok = 0
    for x in prompt_ids:
        got = [s.feed(int(x)) for s in specs]
        nxt = next((g for g in got if g is not None), None)
    for t, w in zip(reply, written):
        if not w:
            forced += 1
            ok += int(nxt == t)
        got = [s.feed(int(t)) for s in specs]
        nxt = next((g for g in got if g is not None), None)
    return forced, ok


def evaluate(step, out, n=1000, seed=11, exclude=frozenset(), families=None, budget=256, score_only=False,
             runtime=PACKAGE, binary=BINARY, log=print):
    step, out = Path(step), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ts = layouts(step)
    tok_path = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    cases = TE.heldout(ts, n, seed, exclude, families)
    render = chat_prompt(tok_path)
    rows = export_prefixes(cases, render, out)
    (out / "cases.json").write_text(json.dumps([dict(id=c.id, family=c.family, question=c.text(), answer=c.answer,
                                                      calls=c.calls, keys=[[k[0], list(k[1])] for k in c.keys])
                                                 for c in cases]))
    results = []
    t0 = time.monotonic()
    for i, c in enumerate(cases):
        if not score_only:
            rec = run_case(step, out, i, budget, runtime=runtime, binary=binary)
            if rec["returncode"] != 0 or rec["stop_reason"]:
                log(f"case {i} {c.family}: failed ({rec})")
                results.append((c, [], [], dict(forced=0, forced_ok=0, failed=1)))
                continue
        try:
            reply, written = read_trace(out, i, len(rows[i]))
        except FileNotFoundError:
            results.append((c, [], [], dict(forced=0, forced_ok=0, failed=1)))
            continue
        forced, ok = forced_check(ts, rows[i], reply, written)
        results.append((c, reply, written, dict(forced=forced, forced_ok=ok)))
        if (i + 1) % 20 == 0:
            log(f"{i + 1} / {len(cases)} cases, {time.monotonic() - t0:.0f} s")
    # score with tooleval's scorer: a runner that replays the saved replies
    table = {tuple(rows[i]): r for i, r in enumerate(results)}

    def run(prompt_ids, max_new):
        c, reply, written, st = table[tuple(prompt_ids)]
        return reply, written, st

    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    res = TE.score(cases, run, ts, {"user": 2, "assistant": 3, "end": 4}, enc, tok=tok,
                   prompt_fn=lambda c: render(c))
    res["failed"] = sum(st.get("failed", 0) for _, _, _, st in results)
    (out / "score.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "table.md").write_text(TE.table(res, step.name) + f"\n\nfailed cases: {res['failed']}\n")
    return res




# ---- the training sets' operands: the held-out exclusions --------------------------------------------------------

def _task_keys(task):
    """Pairs and lists of a verified task graph (tfs/task_fuzz.py: nodes with literal / {"ref"} args)."""
    from . import task_fuzz as F
    out = set()
    try:
        vals = F.evaluate(task)
    except (ValueError, TypeError, KeyError):
        vals = {}
    for node in task.get("nodes", ()):
        try:
            args = F.resolve(node["args"], vals)
        except (ValueError, TypeError, KeyError):
            args = [a for a in node["args"] if not isinstance(a, dict)]
        if node["skill"] == "calc" and len(args) == 2 and all(isinstance(a, int) for a in args):
            out.add(TE.pair(*args))
        if node["skill"] == "sort" and args and isinstance(args[0], list):
            out.add(TE.lst(args[0]))
    return out


def record_keys(family, args):
    """The operand keys of one training record (a native corpus / curriculum row's family and arguments)."""
    out = set()
    if "task" in args:
        return _task_keys(args["task"])
    kind = family.split(".")[0]
    if kind == "calc":
        if "a" in args and "b" in args:
            out.add(TE.pair(args["a"], args["b"]))
        if "c" in args and "op1" in args:                         # a chained calculator: the second pair too
            from . import calc as C
            r = C.OPS[args["op1"]](args["a"], args["b"])
            if r is not None:
                out.add(TE.pair(r, args["c"]))
    elif kind == "sort" and "items" in args:
        out.add(TE.lst(args["items"]))
    return out


def training_keys(docs=(), plans=(), manifests=()):
    """Every operand pair and list in: native corpus / curriculum rows (documents.jsonl or train.jsonl with
    "family" and "arguments" / "task"), the provider line's plans (rows with a, b or values + factor; frozen
    workload cases) and dataset manifests (reserved_calc_pairs / reserved_sort_lists)."""
    keys = set()
    for p in docs:
        with Path(p).open() as f:
            for line in f:
                r = json.loads(line)
                keys |= record_keys(r.get("family", ""), r.get("arguments", r.get("task", {})))
    for p in plans:
        d = json.loads(Path(p).read_text())
        rows = list(d.get("rows", ())) + list(d.get("frozen_workload", {}).get("cases", ()))
        for r in rows:
            if "a" in r and "b" in r:
                keys.add(TE.pair(r["a"], r["b"]))
            if "values" in r:
                vs = sorted(int(x) for x in r["values"])
                keys.add(TE.lst(vs))
                if len(vs) >= 2:
                    keys.add(TE.pair(vs[0], vs[1]))
                    if "factor" in r:
                        keys.add(TE.pair(vs[0] + vs[1], r["factor"]))
    for p in manifests:
        m = json.loads(Path(p).read_text())
        keys |= {TE.pair(*x) for x in m.get("reserved_calc_pairs", ())}
        keys |= {TE.lst(x) for x in m.get("reserved_sort_lists", ())}
    return keys


def write_keys(keys, out):
    Path(out).write_text(json.dumps({"pairs": sorted(list(k) for t, k in keys if t == "pair"),
                                     "lists": sorted(list(k) for t, k in keys if t == "list")}))
    return dict(pairs=sum(t == "pair" for t, _ in keys), lists=sum(t == "list" for t, _ in keys))


def main():
    if len(os.sys.argv) > 1 and os.sys.argv[1] == "keys":
        kp = argparse.ArgumentParser(description="the training sets' operand keys -> JSON (tooleval --exclude)")
        kp.add_argument("out")
        kp.add_argument("--docs", nargs="*", default=())
        kp.add_argument("--plans", nargs="*", default=())
        kp.add_argument("--manifests", nargs="*", default=())
        k = kp.parse_args(os.sys.argv[2:])
        print(json.dumps(write_keys(training_keys(k.docs, k.plans, k.manifests), k.out)))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--exclude", help="JSON with the training sets' operand pairs and lists")
    ap.add_argument("--families")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    exclude = TE.keys_json(a.exclude) if a.exclude else frozenset()
    res = evaluate(a.step, a.out, a.n, a.seed, exclude, a.families.split(",") if a.families else None, a.budget,
                   a.score_only)
    print(TE.table(res, Path(a.step).name), f"\nfailed cases: {res['failed']}")


if __name__ == "__main__":
    main()
