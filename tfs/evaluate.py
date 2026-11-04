"""Scenario evaluation of a merged, tool-tuned checkpoint (docs/tfs.md "Evaluation"): sessions like tfs/sft.py's with
held-out draws, the assistant generated greedily by the model (tfs/model.py) with the net beside it and the session's
mounted files on a real disk image (tfs/disk.py: their text paged in only when read).

Per assistant turn, the reference reply is what sft.py would write for it. Scores:
- call: the reply's call tokens (or no call) are the reference's (kind, path, text);
- reply: the whole reply is the reference's;
- recall: on reads of an existing file, the answer has the file's text (mounted ones: never in the context);
- forget: on forget turns, the delete call is the reference's (kind, path), split by whether the file existed;
- forced: every token the net forced is the spec's (tfs/ref.py), and the transcript followed it;
- state: the files decoded from the net's state at the end (disk.files_of) are the spec's.
With --no-fs the same model runs alone (the net's logits off): the baseline that shows what the filesystem adds.

    uv run python -m tfs.evaluate RUN/step_NNNNN [--n 200] [--no-fs]
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from . import disk as DK
from . import ref
from . import sft
from .model import FSModel


class Base:
    """The model without the net: the base decoder's logits only."""

    def __init__(self, dec):
        self.d = dec

    def step(self, t):
        self.d.step(t)
        return self.d.last[0]


def run_session(m, rng, enc, tm, use_fs=True, max_reply=48, img_dir=None, forget=0.0):
    lay = m.lay
    U, A, E = tm["user"], tm["assistant"], tm["end"]
    files = []
    seen = set()
    for _ in range(int(rng.integers(1, 4))):
        say, p = sft.path_of(rng, enc)
        if tuple(p) in seen:
            continue
        seen.add(tuple(p))
        val = " and ".join(sft.VALUES[int(rng.integers(len(sft.VALUES)))] for _ in range(int(rng.integers(1, 3))))
        files.append((tuple(p), tuple(enc(" " + val)), say))
    img = Path(img_dir) / f"s{int(rng.integers(1 << 30))}.tfs"
    DK.save(img, lay.v0, [(p, t) for p, t, _ in files])
    mount = DK.Mount(img, m.net)
    dec = m.decoder(mount=mount, tmax=m.cfg.T if m.cfg.T >= 1024 else 2048)
    model = dec if use_fs else Base(dec)
    sp = ref.Spec(lay, {p: t for p, t, _ in files}, strict=use_fs)
    toks = []
    stats = dict(turns=0, call=0, reply=0, recall=0, recall_n=0, forced=0, forced_ok=0, forget_n=0, forget_call=0,
                 forget_reply=0, after_forget_n=0, after_forget=0)
    forgotten, forgotten_say = set(), {}
    known = {p: say for p, _, say in files}

    def feed(ts):
        lg = None
        for t in ts:
            toks.append(t)
            sp.feed(t)
            lg = model.step(t)
        return lg

    feed([0])
    for p, _, _ in files:
        feed([lay.WRITE, *p, lay.MOUNT, lay.END])
        while sp.queue:                       # the stub's ack (forced)
            feed([sp.queue[0]])
    for _ in range(int(rng.integers(2, 6))):
        r = rng.random()
        if r < 0.3:
            say, p = sft.path_of(rng, enc)
            val = " and ".join(sft.VALUES[int(rng.integers(len(sft.VALUES)))] for _ in range(int(rng.integers(1, 3))))
            user = f"remember {say} is {val} ."
            kind = ("write", tuple(p), tuple(enc(" " + val)), say)
        elif r < 0.85 - forget:
            if known and rng.random() < 0.8:
                p = list(known)[int(rng.integers(len(known)))]
                say = known[p]
            else:
                say, p = sft.path_of(rng, enc)
            if forgotten and rng.random() < 0.5:      # a read after a forget: must find nothing
                p = list(forgotten)[int(rng.integers(len(forgotten)))]
                say = forgotten_say[p]
            user = f"what is {say} ?"
            kind = ("read", tuple(p), None, say)
        elif r < 0.85:
            if known and rng.random() < 0.8:
                p = list(known)[int(rng.integers(len(known)))]
                say = known[p]
            else:
                say, p = sft.path_of(rng, enc)
            user = f"forget {say} ."
            kind = ("delete", tuple(p), None, say)
        else:
            user = "what do you know ?"
            kind = ("list", None, None, None)
        lg = feed([U, *enc(" " + user), E, A])
        # the reference reply, from the spec's state (as sft.session writes it), on a copy of the spec
        want = reference(lay, enc, sp, kind, E)
        got = []
        follow = True
        while len(got) < max_reply:
            nxt = int(np.argmax(lg))
            q = sp.queue[0] if sp.queue else None
            if q is not None:                 # a forced position: the net must give the spec's token
                stats["forced"] += 1
                stats["forced_ok"] += int(nxt == q)
                follow &= nxt == q
            got.append(nxt)
            lg = feed([nxt])
            if nxt == E:
                break
        stats["turns"] += 1
        stats["reply"] += int(got == want)
        stats["call"] += int(call_of(lay, got) == call_of(lay, want))
        if kind[0] == "delete":
            stats["forget_n"] += 1
            stats["forget_call"] += int(call_of(lay, got) == call_of(lay, want))
            stats["forget_reply"] += int(got == want)
            if call_of(lay, got) == call_of(lay, want):
                known.pop(kind[1], None)
                forgotten.add(kind[1])
                forgotten_say[kind[1]] = kind[3]
        if kind[0] == "read" and kind[1] in forgotten and kind[1] not in live_paths(sp):
            stats["after_forget_n"] += 1
            stats["after_forget"] += int(got == want)
        if kind[0] == "read" and kind[1] in live_paths(sp):
            stats["recall_n"] += 1
            text = dict((tuple(p), t) for p, t in sp_files_before(sp, kind[1]))
            stats["recall"] += int(contains(after_response(lay, got), text))
        if kind[0] == "write" and call_of(lay, got) == call_of(lay, want):
            known[kind[1]] = kind[3]
            forgotten.discard(kind[1])
    live = [(tuple(p), tuple(t)) for _, p, t in sp.live_files()]
    stats["state"] = int(not use_fs or [(tuple(p), tuple(t)) for p, t in dec.files()] == live)
    stats["paged"] = len(dec.paged)
    stats["disk_reads"] = mount.im.reads
    return stats, toks


def sp_files_before(sp, path):
    return [(p, t) for _, p, t in sp.live_files() if tuple(p) == path]


def live_paths(sp):
    return {tuple(p) for _, p, _ in sp.live_files()}


def reference(lay, enc, sp, kind, E):
    """The reply sft.session would write, given the files before the turn."""
    files = {tuple(p): tuple(t) for _, p, t in sp.live_files()}
    index = {tuple(p): k for k, (p, _) in enumerate(sp.files)}        # every index taken, deleted files' too
    k, p, text, say = kind
    if k == "delete":
        out = [lay.DELETE, *p, lay.END]
        if p in files:
            return out + [lay.dele(index[p])] + enc(f" ok , i forgot {say.replace('my ', 'your ')} .") + [E]
        return out + [lay.NONE] + enc(f" i do not know {say.replace('my ', 'your ')} .") + [E]
    if k == "write":
        out = [lay.WRITE, *p, lay.TEXT, *text, lay.END]
        if p in index:
            out.append(lay.ok(index[p]))
        elif len(index) >= ref.NF:
            return out + [lay.ERR] + enc(" i could not save that .") + [E]
        else:
            out.append(lay.new(len(index)))
        return out + enc(f" ok , i saved {say.replace('my ', 'your ')} .") + [E]
    if k == "read":
        yours = say.replace("my ", "your ")
        out = [lay.READ, *p, lay.END]
        if p in files:
            return out + [lay.DATA, *files[p], lay.DONE] + enc(f" {yours} is") + list(files[p]) + enc(" .") + [E]
        return out + [lay.NONE] + enc(f" i do not know {yours} .") + [E]
    out = [lay.LIST, lay.END]
    for q in files:
        out += [lay.item(index[q]), *q]
    out.append(lay.DONE)
    if not files:
        return out + enc(" i know nothing .") + [E]
    words = enc(" i know")
    for i, q in enumerate(files):
        words += (enc(" ,") if i else []) + list(q)
    return out + words + enc(" .") + [E]


def call_of(lay, ids):
    """The call a reply makes: its tokens up to and including <|fs_end|>, or () for none."""
    if not ids or lay.kind(ids[0]) not in ref.CALLS:
        return ()
    return tuple(ids[:ids.index(lay.END) + 1]) if lay.END in ids else tuple(ids)


def after_response(lay, ids):
    """The reply's words after the filesystem's response."""
    for stop in (lay.DONE, lay.NONE, lay.ERR):
        if stop in ids:
            return ids[ids.index(stop) + 1:]
    return ids


def contains(ids, text):
    t = list(next(iter(text.values()))) if text else []
    return any(ids[i:i + len(t)] == t for i in range(len(ids) - len(t) + 1)) if t else False


def evaluate(step, n=200, use_fs=True, seed=12345, forget=0.0):
    from tokenizers import Tokenizer
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok = Tokenizer.from_file(str(tj))

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    tm = sft.template(tok)
    m = FSModel(step)
    rng = np.random.default_rng(seed)
    tot = {}
    with tempfile.TemporaryDirectory() as td:
        for _ in range(n):
            st, _ = run_session(m, rng, enc, tm, use_fs, img_dir=td, forget=forget)
            for k, v in st.items():
                tot[k] = tot.get(k, 0) + v
    s = {"sessions": n, "turns": tot["turns"], "fs": use_fs,
         "call": tot["call"] / tot["turns"], "reply": tot["reply"] / tot["turns"],
         "recall": tot["recall"] / max(1, tot["recall_n"]), "recall_n": tot["recall_n"],
         "forced_exact": tot["forced_ok"] / max(1, tot["forced"]) if use_fs else None,
         "forced": tot["forced"] if use_fs else None,
         "state": tot["state"] / n, "paged": tot["paged"], "disk_reads": tot["disk_reads"]}
    if forget:
        s.update(forget_n=tot["forget_n"], forget_call=tot["forget_call"] / max(1, tot["forget_n"]),
                 forget_reply=tot["forget_reply"] / max(1, tot["forget_n"]), after_forget_n=tot["after_forget_n"],
                 after_forget=tot["after_forget"] / max(1, tot["after_forget_n"]))
    return {"summary": s, "totals": tot}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--no-fs", action="store_true")
    ap.add_argument("--forget", type=float, default=0.0, help="the share of forget (delete) turns (from the reads')")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.step, a.n, not a.no_fs, forget=a.forget)["summary"], indent=1))


if __name__ == "__main__":
    main()
