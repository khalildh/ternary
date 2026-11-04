"""The always-on loop's judge (docs/tfs_loop.md "The judge"): a fixed held-out evaluation of a merged checkpoint on a
user's image, the same for the kept checkpoint and for a sleep's candidate. The loop runs it as a separate process;
its spec (JUDGE/judge.json), its gates (JUDGE/gates.json) and its code are pinned by SHA-256 when a person sets the
loop up (`tfs.loop init`), and the pins are checked before every gate (examples/tfs_loop_gate.tern check). Nothing in
the loop writes the judge's directory, and the sleep's data never reads it: its sessions are drawn from seeds the
judge does not use (`SEEDS`), and its replay data's train.bin, not the valid.bin files the judge scores.

    uv run python -m tfs.loop_judge --judge JUDGE --step STEP --image USER.tfs --targets T.json --out R.json [--part P]

Parts (all by default; `user` and `general` can run as two processes, one thread each):
- user: on the image, held-out sessions of its user (questions about the targeted files, the sleep's, and the
  others), greedy, with the filesystem (fs) and with the net's logits off (nofs: the weights alone, the stubs still in
  the context); recall = the reply holds the file's text. And the stale test: a targeted file overwritten in the
  session with a held-out value, then asked: stale = the reply holds the old text and not the new one.
- general: tfs/evaluate.py's generic sessions (other users' files: call, reply, recall), the self-call tool's held-out
  multi-hop questions (tfs/ask_sft.py's test split, through its runtime), and the masked val losses on the replay
  data's valid.bin files (the compiled trainer's eval).

The facts are the image's (the source of truth) at evaluation time: the held-out part is the sessions (their seeds,
turn orders, the overwrite values), not the facts, which are what a sleep consolidates. Python: the reference decoder
and the Hugging Face tokenizer, as tfs/sleep.py.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from ternary.paths import BUILD, ROOT

from . import disk as DK
from . import sft
from .model import FSModel

SEEDS = range(9000, 9100)          # the judge's seeds; the loop's sleep and reflection never draw from these


class Tok:
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(path))
        self.tm = sft.template(self.t)

    def enc(self, s):
        return self.t.encode(s, add_special_tokens=False).ids

    def dec(self, ids):
        return self.t.decode(list(ids), skip_special_tokens=False)


def tokenizer_of(step):
    step = Path(step)
    return next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())


def say_of(tok, path):
    """How the user names a file: (color) -> "my color", (mom, pet) -> "mom 's pet" (tfs/sleep.py say_of)."""
    w = tok.dec(path).split()
    return f"{w[0]} 's {w[1]}" if len(w) == 2 else f"my {w[0]}"


def has(ids, t):
    t = list(t)
    return len(t) > 0 and any(list(ids[i:i + len(t)]) == t for i in range(len(ids) - len(t) + 1))


def after(lay, ids):
    """A reply's tokens after the filesystem's response (the answer), or all of it."""
    for stop in (lay.DONE, lay.NONE, lay.ERR):
        if stop in ids:
            return list(ids[len(ids) - ids[::-1].index(stop):])
    return list(ids)


class Conv:
    """One conversation of a merged model on a user's image, greedy: mode fs (the net and the image) or nofs (the
    net's logits off, the stubs in the context). steps: decoder steps taken (the compute)."""

    def __init__(self, m, tok, image, mode="fs", tmax=1024, files=None, stop=None):
        self.m, self.tok, self.mode = m, tok, mode
        self.lay = m.lay
        files = DK.load(image)[1] if files is None else files
        self.mount = DK.Mount(image, m.net) if mode == "fs" else None
        self.dec = m.decoder(mount=self.mount, tmax=tmax)
        self.ids, self.steps = [], 0
        self.lg = self.step(0)
        for t in DK.mount_prefix(self.lay, [p for p, _ in files]):
            if stop is not None:
                stop()
            self.lg = self.step(t)

    def step(self, t):
        lg = self.dec.step(int(t))
        self.ids.append(int(t))
        self.steps += 1
        return lg if self.mode == "fs" else self.dec.last[0]

    def turn(self, user, max_reply=40, stop=None):
        """The reply's ids to a user turn (text); stop(): an early stop between tokens (the loop's preemption)."""
        tm = self.tok.tm
        for t in [tm["user"], *self.tok.enc(" " + user), tm["end"], tm["assistant"]]:
            self.lg = self.step(t)
        got = []
        while len(got) < max_reply and self.dec.pos < self.dec.base.tmax - 1:
            if stop is not None and stop():
                return None
            nxt = int(np.argmax(self.lg))
            got.append(nxt)
            self.lg = self.step(nxt)
            if nxt == tm["end"]:
                break
        return got

    def forced_text(self):
        """The text of the last <|fs_data|> ... <|fs_done|> in the context (what the read paged in), or None."""
        lay, ids = self.lay, self.ids
        if lay.DONE not in ids:
            return None
        e = len(ids) - 1 - ids[::-1].index(lay.DONE)
        s = e
        while s > 0 and ids[s] != lay.DATA:
            s -= 1
        return ids[s + 1:e] if ids[s] == lay.DATA else None


def value(rng):
    return " and ".join(sft.VALUES[int(rng.integers(len(sft.VALUES)))] for _ in range(int(rng.integers(1, 3))))


def user_part(step, image, targets, spec):
    tok = Tok(tokenizer_of(step))
    m = FSModel(step)
    files = DK.load(image)[1]
    truth = {p: t for p, t in files}
    targets = [p for p in truth if p in set(targets)]
    others = [p for p in truth if p not in set(targets)]
    out = {}
    for mode in ("fs", "nofs"):
        rng = np.random.default_rng(spec["seed"])
        rec = {"target": [], "other": []}
        for _ in range(spec["user_sessions"]):
            c = Conv(m, tok, image, mode, files=files)
            for _ in range(int(rng.integers(2, 4))):
                pool = targets if (targets and (not others or rng.random() < 0.6)) else others
                p = pool[int(rng.integers(len(pool)))]
                got = c.turn(f"what is {say_of(tok, p)} ?")
                rec["target" if p in targets else "other"].append(has(after(m.lay, got), truth[p]))
        out[mode] = {k: {"n": len(v), "recall": float(np.mean(v)) if v else None} for k, v in rec.items()}
    st = {}
    for mode in ("fs", "nofs"):
        rng = np.random.default_rng(spec["seed"] + 1)
        n = stale = new = 0
        for _ in range(spec["stale_sessions"] if targets else 0):
            p = targets[int(rng.integers(len(targets)))]
            old = truth[p]
            while True:
                vs = value(rng)
                nt = tuple(tok.enc(" " + vs))
                if not has(nt, old) and not has(old, nt):
                    break
            c = Conv(m, tok, image, mode, files=files)
            c.turn(f"remember {say_of(tok, p)} is {vs} .")
            if rng.random() < 0.5:
                a, _ = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                c.turn(a)
            got = after(m.lay, c.turn(f"what is {say_of(tok, p)} ?"))
            n += 1
            stale += int(has(got, old) and not has(got, nt))
            new += int(has(got, nt))
        st[mode] = {"n": n, "stale_rate": stale / n if n else None, "recall": new / n if n else None}
    return {"user": out, "stale": st}


def where(d):
    """A data path of the judge's spec or the loop's config: absolute, build/... (the main checkout's BUILD), or
    relative to the repository."""
    d = Path(d)
    if d.is_absolute():
        return d
    return BUILD / Path(*d.parts[1:]) if d.parts and d.parts[0] == "build" else ROOT / d


def trainer_loss(exe, step, data, tokens):
    data = Path(data)
    env = {**os.environ, "TERN_DEVICE": "cpu", "TERN_THREADS": "1"}
    r = subprocess.run(["nice", "-n", "10", str(exe), "eval", str(step), f"data={data}", f"valid={data / 'valid.bin'}",
                        f"eval_tokens={tokens}"], capture_output=True, text=True, cwd=ROOT, env=env, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"trainer eval failed: {r.stderr[-2000:]}")
    line = next(s for s in r.stdout.splitlines() if s.startswith("eval ") and str(data / "valid.bin") in s)
    return float(line.split(str(data / "valid.bin"))[1].split()[0])


def general_part(step, spec):
    from . import ask_sft
    from . import evaluate as EV
    out = {}
    s = EV.evaluate(step, n=spec["generic"], seed=spec["seed"] + 2)["summary"]
    out["generic"] = {k: s[k] for k in ("turns", "call", "reply", "recall", "recall_n", "forced_exact", "state")}
    if spec.get("ask", True):
        a = ask_sft.evaluate(step, which="test", calls=16, tokens=1024)["summary"]
        hops = {k: v for k, v in a.items() if k.endswith("hop")}
        n = sum(v["n"] for v in hops.values())
        out["ask"] = {"answer": sum(v["answer"] * v["n"] for v in hops.values()) / n, "n": n,
                      "forced_exact": a.get("forced_exact"), **{k: v["answer"] for k, v in hops.items()}}
    exe = spec.get("exe") or str(BUILD / "bin/hybrid_int_train")
    out["loss"] = {k: trainer_loss(exe, step, where(d), spec["loss_tokens"])
                   for k, d in spec["loss_data"].items()}
    return out


def evaluate(judge, step, image, targets, part="all"):
    spec = json.loads((Path(judge) / "judge.json").read_text())
    t0 = time.time()
    rep = {}
    if part in ("all", "user"):
        rep.update(user_part(step, image, targets, spec))
    if part in ("all", "general"):
        rep.update(general_part(step, spec))
    rep["meta"] = {"step": str(step), "image_sha256": hashlib.sha256(Path(image).read_bytes()).hexdigest(),
                   "targets": [list(p) for p in targets], "part": part, "seconds": round(time.time() - t0)}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--step", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--targets", required=True, help="a JSON list of the targeted files' path ids")
    ap.add_argument("--part", default="all", choices=["all", "user", "general"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    targets = [tuple(p) for p in json.loads(Path(a.targets).read_text())]
    rep = evaluate(a.judge, a.step, a.image, targets, a.part)
    Path(a.out).write_text(json.dumps(rep))


if __name__ == "__main__":
    main()
