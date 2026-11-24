"""The browser decoder against the tern decoder and the tool nets' Python reference (docs/hf_space.md "Exactness").

    uv run python space/web/check_exact.py base CKPT --hybrid build/hybrid_int_gen --run "./test_native BLOB"
    uv run python space/web/check_exact.py base CKPT --hybrid build/hybrid_int_gen --run "node wasm_cli.mjs DIR"
        For each case (a short chat prompt; a long prompt past the local heads' 512-token window; greedy, and
        sampled with temperature / top-k / seed) both decoders continue the same ids, and the new ids must be equal.
        --run is the command taking `ids= n= temp= topk= seed=` and printing "[0] id,...".

    uv run python space/web/check_exact.py streams CKPT --run "./test_native BLOB tools=TOOLS" --streams S.json \\
        --ref-dir DIR [--nets DIR] [--limit N] [--make ROWS.json CASES.json SCORE.json]
        Recorded streams (a tools checkpoint's evaluation replies after their prompts): the C runner's trace (every
        net's fire, notfire and code at every position, and the arbiter's forced token) must equal
        space/web/toolnets.py Reference.trace, tfs/circuit.py's nets teacher-forced. The reference traces are
        cached in --ref-dir (slow to compute: minutes per long stream). --make builds S.json from tfs.graphs rows
        with their cases and a tfs.tooleval_native score.json (its cases regenerated: seed 11, the exclusions).

    uv run python space/web/check_exact.py questions CKPT --run "node wasm_cli.mjs DIR tools=1" --questions Q.json \\
        [--serve build/tools_unified/hybrid_int_gen]
        A dozen tool questions (calculator, lists, chains of 3-5 calls): the browser's greedy reply with the nets must
        be the Mac's (tfs.tooleval_native.ServeRunner: hybrid_int_gen serve=1 on the CPU with the toolset's Python
        specs), token for token, forced where the Mac's was forced. --serve records Q.json when it is missing.

Python: it spawns the decoders and drives the Python references.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def q16(s):
    from tern.intref_hybrid_decode import q16 as f
    return f(s)


def line_of(out, tag):
    line = [x for x in out.splitlines() if x.startswith(tag)]
    assert line, out[-2000:]
    return [int(t) for t in line[0].split(" ", 1)[1].split(",") if t]


def run_cmd(cmd, args):
    r = subprocess.run([*shlex.split(cmd), *args], capture_output=True, text=True)
    if r.returncode != 0 and "[0]" not in r.stdout:
        raise RuntimeError(f"{cmd}: {r.stderr[-2000:]}")
    return r


# ---- base: the hybrid alone -------------------------------------------------------------------------------------

def base(a):
    from ternary.tokens import Tokenizer, build_prompt
    tok = Tokenizer(os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "tokenizer.json")
                    if not os.path.exists(os.path.join(a.ckpt, "tokenizer.json")) else os.path.join(a.ckpt, "tokenizer.json"))
    short = build_prompt(tok, [{"role": "user", "content": "What is the capital of France?"}])[0]
    text = open(os.path.join(ROOT, "docs", "linux.md")).read()
    long_ = [0] + tok.encode(text)[:900]
    cases = [("short greedy", short, "0", 0, 0), ("short sampled", short, "0.8", 40, 7),
             ("long greedy", long_, "0", 0, 0), ("long sampled", long_, "1.0", 0, 12345),
             ("short top-k 5", short, "0.5", 5, 99)]
    env = dict(os.environ, TERN_DEVICE=os.environ.get("TERN_DEVICE", "cpu"))
    bad = 0
    for name, ids, temp, k, seed in cases:
        args = [f"ids={','.join(map(str, ids))}", f"n={a.n}", f"topk={k}", f"seed={seed}"]
        ref = subprocess.run([a.hybrid, a.ckpt, *args, f"temp={temp}", "stop=-1", "out=ids", f"tmax={a.tmax}"],
                             capture_output=True, text=True, env=env)
        got = run_cmd(a.run, [*args, f"temp={q16(temp)}"])
        r, g = line_of(ref.stdout, "[0]"), line_of(got.stdout, "[0]")
        ok = r == g
        bad += not ok
        print(f"{name}: prompt {len(ids)}, {len(r)} tokens {'equal' if ok else 'DIFFER'}  {got.stderr.strip()}")
        if not ok:
            i = next(i for i in range(min(len(r), len(g))) if r[i] != g[i]) if r[:len(g)] != g[:len(r)] else -1
            print(f"  first difference at {i}: {r[i:i + 5]} vs {g[i:i + 5]}")
    return bad


# ---- streams: the nets on recorded streams ------------------------------------------------------------------------

def make_streams(ckpt, rows_path, cases_path, score_path, out):
    """name -> {ids, prompt (its length), forced (the runner's count)}: the graph rows after their cases' prompts
    (g*), and the tool evaluation's replies after the cases regenerated as tfs.tooleval_native drew them (t*)."""
    from tfs import tooleval as TE, tooleval_native as TN
    rows = json.load(open(rows_path))
    cases = {c["id"]: c for c in json.load(open(cases_path))}
    S = {}
    for i, r in enumerate(rows):
        S[f"g{i}"] = {"ids": cases[r["id"]]["prompt"] + r["reply"], "forced": r["forced"],
                      "prompt": len(cases[r["id"]]["prompt"])}
    if score_path:
        ts = TN.layouts(ckpt)
        score = json.load(open(score_path))
        tu = os.path.join(ROOT, "build", "tools_unified")
        excl = set()
        for p in ("heldout_exclusions.json", "m5_data/graphs/keys.json"):
            if os.path.exists(os.path.join(tu, p)):
                excl |= TE.keys_json(os.path.join(tu, p))
        cs = TE.heldout(ts, len(score["rows"]), 11, excl, None)
        tok_path = next(p for p in (Path(ckpt) / "tokenizer.json", Path(ckpt).parent / "tokenizer.json") if p.exists())
        render = TN.chat_prompt(tok_path)
        for i, (c, r) in enumerate(zip(cs, score["rows"])):
            assert c.id == r["id"], f"the score's cases are not seed 11's: {c.id} vs {r['id']}"
            reply = json.loads(r["reply"]) if isinstance(r["reply"], str) else r["reply"]
            pr = list(render(c))
            S[f"t{i}"] = {"ids": pr + reply, "forced": int(r["forced"]), "prompt": len(pr)}
    json.dump(S, open(out, "w"))
    return S


def streams(a):
    import toolnets as TW
    if a.make:
        S = make_streams(a.ckpt, *a.make, a.streams)
    else:
        S = json.load(open(a.streams))
    names = sorted(S, key=lambda n: len(S[n]["ids"]))
    if a.limit:
        names = names[:a.limit]
    os.makedirs(a.ref_dir, exist_ok=True)
    ref = None
    bad = positions = forced = 0
    t0 = time.time()
    for k, n in enumerate(names):
        ids = S[n]["ids"]
        f = os.path.join(a.ref_dir, n + ".txt")
        if not os.path.exists(f):
            if ref is None:
                ts, tools = TW.load(a.ckpt, nets=a.nets)
                ref = TW.Reference(ts, tools)
            lines = ref.trace(ids)
            with open(f + ".tmp", "w") as fh:
                fh.write("\n".join(lines) + "\n")
            os.replace(f + ".tmp", f)
        want = open(f).read().splitlines()
        got = run_cmd(a.run, [f"ids={','.join(map(str, ids))}", "trace=1"]).stdout.splitlines()
        positions += len(ids)
        nf = sum(1 for l in want if l.split()[1] != "-1")
        forced += nf
        if got != want:
            bad += 1
            i = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
            print(f"{n}: DIFFER at position {i} of {len(ids)} (token {ids[i] if i < len(ids) else '-'})")
        if (k + 1) % 100 == 0:
            print(f"{k + 1} / {len(names)} streams, {time.time() - t0:.0f} s", flush=True)
    print(f"streams: {len(names)} streams, {positions} positions, {forced} forced; {bad} differ")
    return bad


# ---- questions: the Mac's tokens on tool questions ------------------------------------------------------------------

def serve_questions(ckpt, binary, out, tmax):
    """The Mac's greedy replies (the serve runner: the compiled decoder on the CPU, the tools as Python specs) on a
    dozen tool questions: eight tfs.tooleval families (seed 5) and four task-graph chains of 3-5 calls."""
    os.environ.update(TERN_DEVICE="cpu", TERN_NO_GPU="1", TERN_THREADS=os.environ.get("TERN_THREADS", "2"))
    from tfs import tooleval as TE, tooleval_native as TN
    ts = TN.layouts(ckpt)
    tok_path = next(p for p in (Path(ckpt) / "tokenizer.json", Path(ckpt).parent / "tokenizer.json") if p.exists())
    render = TN.chat_prompt(tok_path)
    qs = []
    cases = TE.heldout(ts, 60, 5, frozenset(), None)
    for fam in ("calc.add", "calc.div", "calc.mul", "sort.sort", "sort.kth", "sort.max", "chain.sort_add_mul",
                "chain.calc_calc"):
        c = next(c for c in cases if c.family == fam)
        qs.append(dict(name=c.id, text=c.text(), prompt=list(render(c)), max_new=128 if "chain" in fam else 64))
    gp = os.path.join(ROOT, "build", "tools_unified", "m5_data", "eval_cases_m5b.json")
    if os.path.exists(gp):
        gc = json.load(open(gp))
        for L in (3, 4, 5, 5):
            c = next(c for c in gc if c["ncalls"] == L and c["id"] not in {q["name"] for q in qs})
            qs.append(dict(name=c["id"], text=c["text"], prompt=list(c["prompt"]), max_new=96 + 32 * L))
    run = TN.ServeRunner(ckpt, binary=binary, tmax=tmax, timeout=900)
    try:
        for q in qs:
            t0 = time.time()
            reply, written, st = run(q["prompt"], q["max_new"])
            q.update(reply=[int(t) for t in reply], written=[bool(w) for w in written], stats=st,
                     seconds=round(time.time() - t0, 1))
            print(f"{q['name']}: {len(reply)} tokens, {st}, {q['seconds']} s", flush=True)
            json.dump(qs, open(out, "w"), indent=1)
    finally:
        run.close()
    return qs


def questions(a):
    if not os.path.exists(a.questions):
        assert a.serve, f"{a.questions} missing: --serve BINARY records it"
        qs = serve_questions(a.ckpt, a.serve, a.questions, a.tmax)
    else:
        qs = json.load(open(a.questions))
    bad = 0
    tot = forced = 0
    for q in qs:
        want = q["reply"]
        got = run_cmd(a.run, [f"ids={','.join(map(str, q['prompt']))}", f"n={len(want)}", "temp=0"])
        ids, flags = line_of(got.stdout, "[0]"), line_of(got.stdout, "[f]")
        wf = [0 if w else 1 for w in q["written"]]
        ok = ids == want and flags == wf
        bad += not ok
        tot += len(want)
        forced += sum(wf)
        print(f"{q['name']}: {len(want)} tokens, {sum(wf)} forced: {'equal' if ok else 'DIFFER'}  {got.stderr.strip()[-80:]}")
        if not ok:
            i = next((i for i in range(min(len(ids), len(want))) if ids[i] != want[i] or flags[i] != wf[i]), -1)
            print(f"  first difference at {i}: {want[i:i + 5]} ({wf[i:i + 5]}) vs {ids[i:i + 5]} ({flags[i:i + 5]})")
    print(f"questions: {len(qs)} replies, {tot} tokens, {forced} forced; {bad} differ")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base")
    b.add_argument("ckpt")
    b.add_argument("--hybrid", required=True, help="the compiled examples/hybrid_int_gen.tern")
    b.add_argument("--run", required=True, help="the browser decoder's command line")
    b.add_argument("--tmax", type=int, default=2048)
    b.add_argument("--n", type=int, default=64)
    s = sub.add_parser("streams")
    s.add_argument("ckpt")
    s.add_argument("--run", required=True, help="the browser decoder with the nets (… tools=…)")
    s.add_argument("--streams", required=True)
    s.add_argument("--ref-dir", required=True)
    s.add_argument("--nets", action="append", default=[])
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--make", nargs=3, metavar=("ROWS", "CASES", "SCORE"))
    qq = sub.add_parser("questions")
    qq.add_argument("ckpt")
    qq.add_argument("--run", required=True)
    qq.add_argument("--questions", required=True)
    qq.add_argument("--serve", help="hybrid_int_gen for the serve runner, to record the questions")
    qq.add_argument("--tmax", type=int, default=2048)
    a = p.parse_args()
    bad = {"base": base, "streams": streams, "questions": questions}[a.cmd](a)
    print("RESULT:", "all equal" if not bad else f"{bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
