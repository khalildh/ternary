"""Multi-turn repeat eval for an integer hybrid checkpoint (docs/weight_space_edit.md).

Each conversation of convs.jsonl is played turn by turn with greedy decoding: the model's own reply to turn i is part
of the prompt of turn i + 1 (ternary/tokens.py build_prompt, the chat template). A later reply (turn >= 2) counts as a
repeat when more than half of its word 4-grams occur in an earlier assistant reply of the conversation, or its first
8 words equal an earlier reply's. Also: loop = the fraction of a reply's 4-grams that occur earlier in the same reply,
hint = a cheap answer check (any hint substring in the last reply; reading the replies is the real judgment).

    uv run python scripts/research_wsp/multiturn.py CKPT --split dev --out OUT.json [--workers 3] [--device cpu]

Python, not tern: it spawns the compiled decoder (build/hybrid_int_gen) per turn, and tern has no process builtin.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ternary.paths import BUILD, MAIN  # noqa: E402
from ternary.tokens import Tokenizer, build_prompt  # noqa: E402

HERE = Path(__file__).resolve().parent
GEN = Path(os.environ.get("WSP_GEN", str(next((p for p in (BUILD / "hybrid_int_gen", MAIN / "build" / "hybrid_int_gen") if p.exists()), BUILD / "hybrid_int_gen"))))


def words(s):
    return re.findall(r"\w+|[^\w\s]", s.lower())


def grams(w, n=4):
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def overlap(reply, prev):
    """The fraction of reply's word 4-grams found in prev (a list of earlier replies)."""
    g = grams(words(reply))
    if not g:
        return 1.0 if any(words(reply) == words(p) for p in prev) and words(reply) else 0.0
    pg = set(x for p in prev for x in grams(words(p)))
    return sum(x in pg for x in g) / len(g)


def prefix_copy(reply, prev, k=8):
    w = words(reply)
    return len(w) >= k and any(words(p)[:k] == w[:k] for p in prev)


def is_repeat(reply, prev):
    return overlap(reply, prev) > 0.5 or prefix_copy(reply, prev)


def loop_frac(reply):
    g = grams(words(reply))
    seen, rep = set(), 0
    for x in g:
        rep += x in seen
        seen.add(x)
    return rep / len(g) if g else 0.0


class Gen:
    def __init__(self, ckpt, tok, n=96, device="cpu", threads=1):
        self.ckpt, self.tok, self.n, self.device, self.threads = str(ckpt), tok, n, device, threads
        stops = ["<|end|>", "<|user|>", "<|assistant|>", "<|system|>", "<|endoftext|>"]
        self.stop = {0} | {tok.encode(s)[0] for s in stops if len(tok.encode(s)) == 1}

    def reply(self, msgs):
        ids = build_prompt(self.tok, msgs)[0]
        env = dict(os.environ, TERN_THREADS=str(self.threads))
        if self.device:
            env["TERN_DEVICE"] = self.device
        r = subprocess.run(["nice", str(GEN), self.ckpt, f"ids={','.join(map(str, ids))}", f"n={self.n}", "temp=0",
                            "stop=-1", "out=ids", "tmax=2048"], capture_output=True, text=True, env=env)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("[0]")]
        if not line:
            raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
        g = [int(t) for t in line[0].split(" ", 1)[1].split(",") if t]
        cut = next((i for i, t in enumerate(g) if t in self.stop), len(g))
        return self.tok.decode(g[:cut]).strip()


def play(gen, conv):
    msgs, replies = [], []
    for u in conv["turns"]:
        msgs.append({"role": "user", "content": u})
        a = gen.reply(msgs)
        msgs.append({"role": "assistant", "content": a})
        replies.append(a)
    turns = []
    for i in range(1, len(replies)):
        turns.append({"turn": i + 1, "overlap": round(overlap(replies[i], replies[:i]), 3),
                      "prefix_copy": prefix_copy(replies[i], replies[:i]), "repeat": is_repeat(replies[i], replies[:i])})
    last = replies[-1].lower()
    hint = any(h.lower() in last for h in conv.get("hint", [])) if conv.get("hint") else None
    return {"id": conv["id"], "kind": conv["kind"], "turns": conv["turns"], "replies": replies, "scored": turns,
            "repeat": any(t["repeat"] for t in turns), "repeat_t2": turns[0]["repeat"],
            "loop": round(max(loop_frac(r) for r in replies), 3), "hint": hint}


def summarize(res):
    n = len(res)
    hs = [r["hint"] for r in res if r["hint"] is not None]
    return {"n": n, "repeat": sum(r["repeat"] for r in res) / n, "repeat_t2": sum(r["repeat_t2"] for r in res) / n,
            "mean_overlap_t2": sum(r["scored"][0]["overlap"] for r in res) / n,
            "loop>0.3": sum(r["loop"] > 0.3 for r in res) / n, "hint": sum(hs) / len(hs) if hs else None,
            "n_hint": len(hs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ids", default="", help="comma-separated conversation ids (default: the whole split)")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--tokenizer", default=str(ROOT / "runs" / "next6-l8" / "tokenizer.json"))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    convs = [json.loads(ln) for ln in open(HERE / "convs.jsonl")]
    convs = [c for c in convs if c["split"] == a.split or a.split == "all"]
    if a.ids:
        want = set(a.ids.split(","))
        convs = [c for c in convs if c["id"] in want]
    gen = Gen(a.ckpt, Tokenizer(a.tokenizer), a.n, a.device)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda c: play(gen, c), convs))
    s = summarize(res)
    s["seconds"] = round(time.time() - t0, 1)
    s["ckpt"] = a.ckpt
    if not a.quiet:
        for r in res:
            print(f"== {r['id']} {r['kind']} repeat={r['repeat']} ov={[t['overlap'] for t in r['scored']]} "
                  f"loop={r['loop']} hint={r['hint']}")
            for u, rep in zip(r["turns"], r["replies"]):
                print("  U:", u)
                print("  A:", rep[:300].replace("\n", " | "))
    print(json.dumps(s))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"summary": s, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
