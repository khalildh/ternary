"""Teaching a merged model to answer in JSON, and measuring what the mask buys (docs/tfs_json.md "A toy run"): SFT data
in the trainer's format and an evaluation with and without the JSON mask, like tfs/calc_sft.py.

A turn: the user lists facts in words, the reply is the same facts as one JSON value in a region:

    <|user|> list color red , city paris . <|end|>
    <|assistant|> <|json|> { "color" : "red" , "city" : "paris" } <|json_end|> <|end|>
    <|user|> list sam color red blue and kim pet nothing . <|end|>
    <|assistant|> <|json|> { "sam" : { "color" : [ "red" , "blue" ] } , "kim" : { "pet" : null } } <|json_end|> <|end|>

(the brackets are the depth-tagged tokens, the quotes the role-tagged ones; a value word "nothing" is null). Small-talk
turns make no region. The evaluation writes every reply greedily, or sampled at a temperature, with the mask (the
merged model's logits) and without it (the same model, the JSON tokens lifted out of the reserved mask and nothing
denied), and scores: the region opened and closed within the budget, its text parses as JSON (`json.loads` of the
rendered tokens), the depth tags are right (the grammar), and the content (the parsed value equals the facts). At
every position where the mask is active it checks that the allowed tokens' logits are the base's, bit for bit.

Python because it encodes with the run's Hugging Face tokenizer and runs the numpy decoders (as tfs/calc_sft.py).

    uv run python -m tfs.json_sft data --tokenizer RUN/tokenizer.json --out DIR --sessions 12000
    uv run python -m tfs.json_sft score RUN/step_N --n 200 [--temp 1.0] [--ood]
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from tern import intref as R

from . import jsonmask as JM
from . import sft
from . import tools as TL

ATTRS = sft.ATTRS
PEOPLE = sft.PEOPLE
VALUES = sft.VALUES


def facts(rng, ood=False):
    """A random fact list: (words of the prompt, the JSON value). ood: more pairs, people and list items than in
    training."""
    def pairs(n):
        out, words = {}, []
        for a in rng.choice(ATTRS, n, replace=False):
            a = str(a)
            k = int(rng.integers(1, 5 if ood else 4))
            vs = [str(v) for v in rng.choice(VALUES, k, replace=False)] if rng.random() < 0.3 else \
                ["nothing" if rng.random() < 0.1 else str(rng.choice(VALUES))]
            val = None if vs == ["nothing"] else vs[0] if len(vs) == 1 else vs
            out[a] = val
            if words:
                words.append(",")
            words += [a, *vs]
        return out, words
    lo, hi = (3, 6) if ood else (1, 4)
    if rng.random() < 0.6:
        v, w = pairs(int(rng.integers(lo, hi)))
        return ["list", *w, "."], v
    np_ = int(rng.integers(3, 4)) if ood else int(rng.integers(1, 3))
    val, words = {}, ["list"]
    for i, p in enumerate(rng.choice(PEOPLE, np_, replace=False)):
        v, w = pairs(int(rng.integers(lo, hi - 1)))
        if i:
            words.append("and")
        words += [str(p), *w]
        val[str(p)] = v
    return words + ["."], val


def encode_value(lay, enc, v, depth=0):
    """A JSON value (str, None, list, dict of str) as the block's tokens at `depth`."""
    if v is None:
        return [lay.NULL]
    if v is True or v is False:
        return [lay.TRUE if v else lay.FALSE]
    if isinstance(v, str):
        return [lay.STR, *enc(" " + v), lay.Q]
    out = []
    if isinstance(v, list):
        for i, x in enumerate(v):
            out += ([lay.COMMA] if i else []) + encode_value(lay, enc, x, depth + 1)
        return [lay.AO[depth + 1], *out, lay.AC[depth + 1]]
    for i, (k, x) in enumerate(v.items()):
        out += ([lay.COMMA] if i else []) + [lay.KEY, *enc(" " + k), lay.Q, lay.COLON]
        out += encode_value(lay, enc, x, depth + 1)
    return [lay.OO[depth + 1], *out, lay.OC[depth + 1]]


def turn(lay, enc, tm, rng, ood=False):
    words, v = facts(rng, ood)
    user = [tm["user"], *enc(" " + " ".join(words)), tm["end"], tm["assistant"]]
    reply = [lay.BEGIN, *encode_value(lay, enc, v), lay.END, tm["end"]]
    return user, reply, v


def session(rng, lay, enc, tm):
    ids, mask = [0], [0]
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.8:
            u, r, _ = turn(lay, enc, tm, rng)
        else:
            q, a = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            u = [tm["user"], *enc(" " + q), tm["end"], tm["assistant"]]
            r = enc(" " + a) + [tm["end"]]
        ids += u + r
        mask += [0] * len(u) + [1] * len(r)
    return ids, mask


def _tok(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    return tok, (lambda s: tok.encode(s, add_special_tokens=False).ids)


def build(tokenizer_path, step, out, sessions, valid, seed=0):
    tok, enc = _tok(tokenizer_path)
    lay = TL.Toolset.load(step).get("json").lay
    tm = sft.template(tok)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask = [], []
        for _ in range(n):
            a, m = session(rng, lay, enc, tm)
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tokenizer_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "json-sft", "lo": lay.lo, **stats}, indent=1))
    return stats


def region_of(lay, reply):
    """The tokens between <|json|> and <|json_end|> (None if the reply has no closed region)."""
    if lay.BEGIN not in reply:
        return None
    i = reply.index(lay.BEGIN)
    if lay.END not in reply[i:]:
        return None
    return reply[i + 1:reply.index(lay.END, i)]


def prefix_valid(lay, reply):
    """The reply's region so far (from <|json|>, closed or not) is a prefix the grammar allows."""
    if lay.BEGIN not in reply:
        return False
    g = JM.Grammar(lay)
    for t in reply[reply.index(lay.BEGIN) + 1:]:
        if g.expect == "done":
            break
        if not g.feed_cls(lay.cls(t)):
            return False
    return True


def score_reply(lay, tok, reply, want):
    r = region_of(lay, reply)
    out = dict(opened=lay.BEGIN in reply, prefix_valid=prefix_valid(lay, reply), closed=r is not None,
               text_valid=False, tags_valid=False, content=False)
    if r is None:
        return out
    out["tags_valid"] = JM.valid_region(lay, r + [lay.END])
    try:
        v = json.loads(lay.render(r, lambda t: tok.decode([t]).strip()))
        out["text_valid"] = True
        out["content"] = v == want
    except (ValueError, TypeError):
        pass
    return out


def evaluate(step, n=200, temp=0.0, ood=False, seed=12345, budget=96):
    """Every prompt answered with the mask and without it (the same model and sampling seed)."""
    from .model import ToolModel
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok, enc = _tok(tj)
    m = ToolModel(step)
    ts = m.tools
    jt = ts.get("json")
    lay, tm = jt.lay, sft.template(tok)
    E = tm["end"]
    U = ts.U["json"]
    rng = np.random.default_rng(seed)
    keys = ("opened", "prefix_valid", "closed", "text_valid", "tags_valid", "content")
    tot = {mode: dict.fromkeys(keys, 0) for mode in ("mask", "nomask")}
    tot.update(prompts=0, same_when_valid=0, valid_nomask=0, active=0, active_exact=0, tokens={"mask": 0, "nomask": 0})
    samples = []
    for s in range(n):
        user, want_reply, want = turn(lay, enc, tm, rng, ood)
        prefix = [0, *user]
        got = {}
        for mode in ("mask", "nomask"):
            d = m.decoder(tmax=len(prefix) + budget + 2)
            lg = d.feed(prefix)
            srng = np.random.default_rng(seed * 7 + s)
            reply = []
            for _ in range(budget):
                if mode == "nomask":
                    outs = [d.outs[t.kind] for t in ts.tools]
                    gate = max(1 - sum(f for _, f in outs), 0)
                    lg = R.sat(d.last[0] + ts.bump(outs) + TL.B * ts.nb * gate * U, 32)
                elif d.masks["json"][1]:
                    tot["active"] += 1
                    ok = ts.allowed([d.masks.get(t.kind) for t in ts.tools])
                    tot["active_exact"] += int(np.array_equal(lg[ok], d.last[0][ok]))
                t = pick(lg, temp, srng)
                reply.append(t)
                lg = d.step(t)
                if t == E:
                    break
            got[mode] = reply
            tot["tokens"][mode] += len(reply)
            sc = score_reply(lay, tok, reply, want)
            for k in keys:
                tot[mode][k] += int(sc[k])
            if mode == "nomask":
                v = sc["tags_valid"] and reply[-1] == E
                tot["valid_nomask"] += int(v)
                tot["same_when_valid"] += int(v and got["mask"] == reply)
        tot["prompts"] += 1
        if len(samples) < 4:
            samples.append({"prompt": tok.decode(user, skip_special_tokens=False),
                            **{k: tok.decode(v, skip_special_tokens=False) for k, v in got.items()}})
    summ = {mode: {k: tot[mode][k] / n for k in keys} for mode in ("mask", "nomask")}
    summ.update(prompts=n, temp=temp, ood=ood,
                same_when_valid=f"{tot['same_when_valid']} / {tot['valid_nomask']}",
                active_exact=f"{tot['active_exact']} / {tot['active']}")
    return {"summary": summ, "totals": tot, "samples": samples}


def pick(lg, temp, rng):
    if temp <= 0:
        return int(np.argmax(lg))
    x = (lg - lg.max()).astype(np.float64) / 65536.0 / temp
    p = np.exp(x)
    return int(rng.choice(len(p), p=p / p.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("data")
    a1.add_argument("--tokenizer", required=True)
    a1.add_argument("--step", required=True, help="the merged step (its tools.json: the JSON block)")
    a1.add_argument("--out", required=True)
    a1.add_argument("--sessions", type=int, default=12000)
    a1.add_argument("--valid", type=int, default=300)
    a2 = sub.add_parser("score")
    a2.add_argument("step")
    a2.add_argument("--n", type=int, default=200)
    a2.add_argument("--temp", type=float, default=0.0)
    a2.add_argument("--ood", action="store_true", help="more pairs, people and list items than in training")
    a2.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "data":
        print(json.dumps(build(a.tokenizer, a.step, a.out, a.sessions, a.valid)))
    else:
        r = evaluate(a.step, a.n, a.temp, a.ood)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
