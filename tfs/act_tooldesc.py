"""Tool use from descriptions (docs/tfs_act.md "Tools from descriptions"): episodes whose tools are DEFINED IN THE
CONTEXT, not in the weights. Each episode builds a registry of a target tool and distractors with random names,
paraphrased descriptions and random argument names (a JSON Schema each, a stable id from the definition, a shuffled
listing order); the root lists the tools (`<|act_tools|>`, the JSON listing), calls the target in the common form
`{"tool": ID-or-NAME, "arguments": {...}}`, and answers with the result. The tools execute through the given backends
(the compiled calc / sort nets on tfs/circuit.py, or host functions), dispatched generically by the registry.

A split holds out ENTIRE tool families (and the groups they belong to): a held-out family is never a target nor a
distractor in a train episode. This is the data and the split for training and testing generalization to unseen
tools; nothing has been trained on it and no unseen-tool capability is claimed. Held-out episodes are written as an
evaluation-only dir (eval.bin / eval.mask.bin, no train.bin); train / valid are split by whole episodes.

    uv run python -m tfs.act_tooldesc split SPLIT.json --seed 0 --heldout-groups text
    uv run python -m tfs.act_tooldesc data OUT --split SPLIT.json --which train --n 2000 (--v0 V0 | --step STEP)
"""

import argparse
import json

import numpy as np

from . import act as A
from . import act_rt as RT

# family -> group, canonical params, task templates, description templates, backend, how it runs
FAMILIES = {
    "add": ("arith", {"x": "int", "y": "int"}, ["what is {x} plus {y}?", "add {x} and {y}", "the sum of {x} and {y}"],
            ["adds two non-negative integers", "returns x + y", "sum of two whole numbers"], "calc", "add"),
    "sub": ("arith", {"x": "int", "y": "int"}, ["what is {x} minus {y}?", "subtract {y} from {x}"],
            ["returns the difference x - y", "subtracts the second integer from the first"], "calc", "sub"),
    "mul": ("arith", {"x": "int", "y": "int"}, ["what is {x} times {y}?", "multiply {x} by {y}"],
            ["multiplies two integers", "returns the product x * y"], "calc", "mul"),
    "sort_asc": ("list", {"xs": "str"}, ["sort {xs} in ascending order", "order these numbers: {xs}"],
                 ["sorts a comma-separated list of numbers ascending", "returns the numbers in increasing order"],
                 "sort", "sort"),
    "max_of": ("list", {"xs": "str"}, ["which is the largest of {xs}?", "maximum of {xs}"],
               ["returns the largest number of a comma-separated list", "max of a list"], "sort", "max"),
    "rev_list": ("list", {"xs": "str"}, ["reverse the list {xs}", "{xs} backwards"],
                 ["returns the list in reverse order", "reverses a comma-separated list"], "sort", "rev"),
    "upper": ("text", {"s": "str"}, ["uppercase '{s}'", "write '{s}' in capitals"],
              ["converts text to upper case", "returns the text in capital letters"], "host", "upper"),
    "length": ("text", {"s": "str"}, ["how many characters in '{s}'?", "length of '{s}'"],
               ["counts the characters of a text", "returns the length of a string"], "host", "length"),
}
ARG_NAMES = ["a", "b", "u", "v", "left", "right", "first", "second", "n", "m", "value", "other", "items", "data",
             "text", "input", "arg0", "arg1", "p", "q"]
SYL = ["ka", "lo", "mi", "ten", "ru", "zo", "pa", "vex", "dor", "qi", "sel", "nu", "fa", "gri"]
WORDS = ["abc", "tern", "ok", "hello", "wire", "net", "trit", "go"]


def make_split(seed=0, heldout_groups=("text",), heldout_families=()):
    """A reproducible split: whole groups (and/or single families) held out; everything else trains."""
    held = sorted({f for f, v in FAMILIES.items() if v[0] in heldout_groups} | set(heldout_families))
    train = sorted(set(FAMILIES) - set(held))
    if not train or not held:
        raise ValueError("both sides of the split need a family")
    return {"version": 1, "seed": seed, "heldout_groups": sorted(heldout_groups), "train_families": train,
            "heldout_families": held}


def _impl(fam, backends):
    _, _, _, _, be, op = FAMILIES[fam]
    if be == "host":
        return {"upper": lambda s: s.upper(), "length": lambda s: str(len(s))}[op]
    t = backends[be]
    if be == "calc":
        return lambda x, y: t.fn(a=x, op=op, b=y)
    return lambda xs: t.fn(op=op, items=xs)


def _truth(fam, args):
    x = list(args.values())
    if fam in ("add", "sub", "mul"):
        return str({"add": x[0] + x[1], "sub": x[0] - x[1], "mul": x[0] * x[1]}[fam])
    if fam in ("sort_asc", "max_of", "rev_list"):
        xs = [int(v) for v in x[0].split(",")]
        return ",".join(map(str, {"sort_asc": sorted(xs), "max_of": [max(xs)], "rev_list": xs[::-1]}[fam]))
    return x[0].upper() if fam == "upper" else str(len(x[0]))


def _args(fam, rng):
    if fam in ("add", "mul"):
        return {"x": int(rng.integers(0, 1000)), "y": int(rng.integers(0, 1000))}
    if fam == "sub":
        y = int(rng.integers(0, 1000))
        return {"x": y + int(rng.integers(0, 1000)), "y": y}
    if FAMILIES[fam][0] == "list":
        return {"xs": ",".join(str(int(v)) for v in rng.integers(0, 1000, int(rng.integers(2, 7))))}
    return {"s": " ".join(WORDS[int(i)] for i in rng.integers(0, len(WORDS), int(rng.integers(1, 3))))}


def tool_for(fam, rng, backends, taken):
    """A randomized definition of family fam: name, description, argument names; the canonical arguments mapped."""
    while True:
        name = "".join(SYL[int(i)] for i in rng.integers(0, len(SYL), int(rng.integers(2, 4))))
        name += "_" + str(int(rng.integers(0, 100)))
        if name not in taken:
            break
    _, params, _, descs, _, _ = FAMILIES[fam]
    names = [ARG_NAMES[int(i)] for i in rng.permutation(len(ARG_NAMES))[:len(params)]]
    amap = dict(zip(params, names))
    impl = _impl(fam, backends)
    spec = RT.ToolSpec(name, descs[int(rng.integers(len(descs)))], {amap[k]: v for k, v in params.items()},
                       "int" if FAMILIES[fam][0] == "arith" else "str",
                       lambda _impl=impl, _inv={v: k for k, v in amap.items()}, **kw: _impl(**{_inv[k]: v
                                                                                                  for k, v in kw.items()}),
                       where=getattr(backends.get(FAMILIES[fam][4]), "where", "host"))
    return spec, amap


def episode(lay, codec, rng, split, which, backends, n_distract=(1, 3)):
    fams = split["train_families" if which == "train" else "heldout_families"]
    target = fams[int(rng.integers(len(fams)))]
    others = [f for f in fams if f != target]
    k = min(len(others), int(rng.integers(n_distract[0], n_distract[1] + 1)))
    distract = [others[int(i)] for i in rng.permutation(len(others))[:k]]
    tools, taken, amaps = [], set(), {}
    for f in [target] + distract:
        t, am = tool_for(f, rng, backends, taken)
        taken.add(t.name)
        tools.append(t)
        amaps[f] = (t, am)
    order = [tools[int(i)].name for i in rng.permutation(len(tools))]
    reg = RT.Registry(tools, order=order)
    tgt, amap = amaps[target]
    cargs = _args(target, rng)
    task = FAMILIES[target][2][int(rng.integers(len(FAMILIES[target][2])))].format(**cargs)
    by = "id" if rng.random() < 0.5 else "name"
    call = {"tool": RT.tool_id(tgt) if by == "id" else tgt.name, "arguments": {amap[k]: v for k, v in cargs.items()}}
    q = {}

    def expert(actor):
        if actor.id not in q:
            q[actor.id] = [lay.TOOLS]
        if not q[actor.id]:
            ctx = actor.context
            j = len(ctx)
            while ctx[j - 1][1] == "runtime":
                j -= 1
            kind = lay.name(ctx[j][0])
            body = codec.decode([t for t, _ in ctx[j + 1:-1]])
            if kind == "ret" and body.startswith("["):
                q[actor.id] += [lay.CALL] + codec.encode(json.dumps(call, separators=(",", ":"))) + [lay.END]
            else:
                q[actor.id] += [lay.ANSWER] + codec.encode(body) + [lay.END]
        return q[actor.id].pop(0)
    res = RT.Scheduler(RT.ScriptPolicy(expert), reg, codec, lay, RT.Limits(max_field=512, max_reply=1024,
                                                                           max_context=4096)).run(task)
    meta = {"which": which, "target": target, "distractors": distract, "families": [target] + distract,
            "task": task, "call_by": by, "tool": tgt.name, "id": RT.tool_id(tgt), "want": _truth(target, cargs)}
    return res, meta


def backends_default():
    return {"calc": RT.calc_tool(), "sort": _host_sort()}


def _host_sort():
    def fn(op, items, arg=None):
        xs = [int(x) for x in items.split(",")]
        return ",".join(map(str, {"sort": sorted(xs), "max": [max(xs)], "rev": xs[::-1]}[op]))
    return RT.ToolSpec("sort", "host list ops", {"op": "enum:sort|max|rev", "items": "str", "arg": "?int"}, "str", fn)


def main():
    ap = argparse.ArgumentParser(prog="python -m tfs.act_tooldesc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("out")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--heldout-groups", default="text")
    s.add_argument("--heldout-families", default="")
    d = sub.add_parser("data")
    d.add_argument("out")
    d.add_argument("--split", required=True)
    d.add_argument("--which", choices=["train", "heldout"], default="train")
    d.add_argument("--n", type=int, default=2000)
    d.add_argument("--v0", type=int)
    d.add_argument("--step")
    d.add_argument("--nets", help="a dir for the compiled calc / sort nets (exported once); default: host backends")
    a = ap.parse_args()
    if a.cmd == "split":
        sp = make_split(a.seed, [g for g in a.heldout_groups.split(",") if g],
                        [f for f in a.heldout_families.split(",") if f])
        json.dump(sp, open(a.out, "w"), indent=1)
        print(json.dumps(sp))
        return
    sp = json.load(open(a.split))
    lay, codec = (A.layout_of(a.step), A.codec_for(a.step)) if a.step else (A.Layout(a.v0), A.ByteCodec(1, a.v0))
    be = ({"calc": RT.calc_net_tool(f"{a.nets}/calc"), "sort": RT.sort_net_tool(f"{a.nets}/sort")} if a.nets
          else backends_default())
    rng = np.random.default_rng([sp["seed"], 0 if a.which == "train" else 1])
    runs, metas = [], []
    for _ in range(a.n):
        res, m = episode(lay, codec, rng, sp, a.which, be)
        assert res.status == "answered" and res.answer == m["want"], (res.answer, m)
        runs.append(A.documents(res))
        metas.append(m)
    if a.which == "heldout":            # evaluation only: eval.bin, never train.bin / valid.bin
        docs = [d for r in runs for d in r]
        A.write_eval(a.out, docs)
    else:
        tr, va = A.split_runs(runs)
        A.write_sft(a.out, tr, va)
        docs = tr + va
    json.dump({"split": sp, "layout": lay.meta(), "episodes": metas}, open(f"{a.out}/tooldesc_meta.json", "w"))
    print(f"{a.out}: {len(docs)} documents ({a.which})")


if __name__ == "__main__":
    main()
