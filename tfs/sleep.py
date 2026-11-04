"""Sleep for the filesystem: the files a user reads most, consolidated from their disk image into the model's weights,
and what that costs (docs/tfs.md "Sleep: consolidating hot files into the weights").

The model cannot hold facts in its weights at chat time (docs/fact_editing.md); tfs keeps them in the net instead, and
a fact costs a read call every time it is asked for. Sleep fine-tunes a copy of the tool-tuned model offline on its
user's own sessions, where a question about a **hot** file (one of the most read, by the image's read counts,
tfs/chat.py) is answered straight from the weights, with no read call, and everything else is as before: cold files
are read, a hot file overwritten in the session is read again (the weights hold the old value), and writes, lists and
small talk are unchanged. Replay sessions (tfs/sft.py's, other users' random files) keep the general tool use.

    uv run python -m tfs.sleep --step TUNED/step_N --dir build/tfs_sleep [--tokens 1000000 --replay 0.5 --hot 6]
        [--cache --stale 0.5]           # the safer variant: the read stays, the weights learn the paged text

It writes the user's image (12 files) and simulated read counts (Zipf over the files) unless --image is given (an
image from `chat --fs-persist`, with its .reads.json), the sleep data, trains with the compiled trainer
(`from=` the tuned step), and measures before and after, on held-out sessions of the same user:
- recall (the reply has the value the user last gave) on hot files, on cold files, and on hot files overwritten in
  the session, with the filesystem (fs), with the net off but the image's stubs in the context (nofs), and with
  neither (bare);
- direct: the share of questions answered without a read call;
- the costs: masked loss on tfs/sft.py's validation sessions and on the tool-free dialogues, and tfs/evaluate.py's
  scores on generic sessions.

Python: it spawns the compiled trainer and encodes with the run's Hugging Face tokenizer (as tfs/toy.py).
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from ternary.paths import BUILD, ROOT

from . import chat as TC
from . import disk as DK
from . import io_ops as IO
from . import ref
from . import sft
from .model import FSModel


class Tok:
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(path))
        self.tm = sft.template(self.t)

    def enc(self, s):
        return self.t.encode(s, add_special_tokens=False).ids

    def dec(self, ids):
        return self.t.decode(list(ids), skip_special_tokens=False)


def say_of(tok, path):
    """How the user names a file: (color) -> "my color", (mom, pet) -> "mom 's pet" (tfs/sft.py path_of)."""
    w = tok.dec(path).split()
    return f"{w[0]} 's {w[1]}" if len(w) == 2 else f"my {w[0]}"


def value(rng):
    return " and ".join(sft.VALUES[int(rng.integers(len(sft.VALUES)))] for _ in range(int(rng.integers(1, 3))))


def user_image(tok, path, n=12, seed=7):
    """A user's image: n distinct files of tfs/sft.py's kind."""
    rng = np.random.default_rng(seed)
    files, seen = [], set()
    while len(files) < n:
        _, p = sft.path_of(rng, tok.enc)
        if tuple(p) in seen:
            continue
        seen.add(tuple(p))
        files.append((tuple(p), tuple(tok.enc(" " + value(rng)))))
    v0 = tok.t.token_to_id("<|fs_write|>")
    DK.save(path, v0, files)
    return files


def simulate_reads(image, n=300, a=1.2, seed=8):
    """Read counts as a chat history would leave them (tfs/chat.py's IMAGE.reads.json): n reads, Zipf(a) over the
    files in a random order."""
    paths = DK.Image(image).paths
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(paths))
    w = 1.0 / np.arange(1, len(paths) + 1) ** a
    picks = rng.choice(len(paths), size=n, p=w / w.sum())
    TC.stats_path(image).unlink(missing_ok=True)
    TC.add_reads(image, [paths[order[i]] for i in picks])


def hot_files(image, k):
    """The k most read files of the image (by its reads file), most read first."""
    r = TC.load_reads(image)
    paths = DK.Image(image).paths
    return sorted((p for p in paths if r.get(p, 0) > 0), key=lambda p: -r[p])[:k]


# ---------------------------------------------------------------- the sleep data

def user_session(rng, tok, lay, files, hot, max_turns=4, stale=0.0):
    """One of the user's sessions as SFT data (ids, mask): the image mounted, questions about hot files answered from
    the weights, the rest through the filesystem. stale: the share of sessions that overwrite a hot file and later ask
    for it (to be read: the weights hold the old value)."""
    U, A, E = tok.tm["user"], tok.tm["assistant"], tok.tm["end"]
    enc = tok.enc
    disk = {p: t for p, t in files}
    w = sft.Writer(enc, lay, tok.tm, disk)
    w.put([0], 0)
    for p in disk:
        w.put([lay.WRITE, *p, lay.MOUNT, lay.END], 0)
    written = set()                                   # paths written in this session (the weights are stale there)
    n = int(rng.integers(2, max_turns + 1))
    plan = {}
    if hot and stale > 0 and rng.random() < stale:
        i, j = sorted(rng.choice(n, 2, replace=False))
        p = sorted(hot)[int(rng.integers(len(hot)))]
        plan = {int(i): ("write", p), int(j): ("ask", p)}
    for ti in range(n):
        f = plan.get(ti)
        r = rng.random() if f is None else 0.0 if f[0] == "ask" else 0.8
        w.put([U], 0)
        if r < 0.7:                                   # a question: hot or cold, sometimes an unknown path
            if f is not None:
                p = f[1]
            elif written and rng.random() < 0.4:      # (often one just written: the weights are stale there)
                p = sorted(written)[int(rng.integers(len(written)))]
            elif rng.random() < 0.9:
                pool = list(hot) if rng.random() < 0.5 else [p for p in disk if p not in hot] or list(hot)
                p = pool[int(rng.integers(len(pool)))]
            else:
                _, p = sft.path_of(rng, enc)
                p = tuple(p)
            say = say_of(tok, p)
            yours = say.replace("my ", "your ")
            w.text(f"what is {say} ?", 0)
            w.put([E, A], 0)
            if p in hot and p not in written:         # consolidated: the answer from the weights
                w.put(enc(f" {yours} is") + list(disk[p]) + enc(" ."), 1)
            else:
                w.put([lay.READ, *p, lay.END], 1)
                res = w.response()
                if lay.kind(res[0]) == "data":
                    w.put(enc(f" {yours} is"), 1)
                    w.put(sft.dec_ids(res), 1)
                    w.text(".", 1)
                else:
                    w.text(f"i do not know {yours} .", 1)
        elif r < 0.9:                                 # remember: an overwrite of the user's files, or a new one
            if f is not None:
                p = f[1]
            elif rng.random() < 0.6:
                p = list(disk)[int(rng.integers(len(disk)))]
            else:
                _, p = sft.path_of(rng, enc)
                p = tuple(p)
            say, vs = say_of(tok, p), value(rng)
            w.text(f"remember {say} is {vs} .", 0)
            w.put([E, A], 0)
            w.put([lay.WRITE, *p, lay.TEXT, *enc(" " + vs), lay.END], 1)
            if lay.kind(w.response()[0]) == "err":
                w.text("i could not save that .", 1)
            else:
                w.text(f"ok , i saved {say.replace('my ', 'your ')} .", 1)
                written.add(p)
        else:
            a, b = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            w.text(a, 0)
            w.put([E, A], 0)
            w.text(b, 1)
        w.put([E], 1)
    return w.ids, w.mask


def cache_session(rng, tok, lay, files, hot, weights=None, max_turns=4, stale=0.5):
    """The safer sleep's session (docs/tfs.md "Sleep", "The cache variant"): as user_session, but every question is
    read, as before sleep, and for a consolidated (hot) file the paged text itself is trained: the forced
    `<|fs_data|> TEXT <|fs_done|>`, whose mask is otherwise 0, gets mask 1, so the weights learn to predict what the
    read returns (a cache the forced tokens check) and the reply still copies it from the context. A file overwritten
    earlier in the session pages its new text, trained the same way (the weights learn to defer to the write in the
    context); the net forces the true text whatever the weights predict, so with the filesystem an updated file
    always wins. weights: {path: w} over the hot files (the rehearsal of reflection's verified misses: more often
    asked); stale: the share of sessions that overwrite a hot file and later ask for it. Every target comes from the
    image and the filesystem's spec (tfs/ref.py), never from the model's text."""
    U, A, E = tok.tm["user"], tok.tm["assistant"], tok.tm["end"]
    enc = tok.enc
    disk = {p: t for p, t in files}
    w = sft.Writer(enc, lay, tok.tm, disk)
    w.put([0], 0)
    for p in disk:
        w.put([lay.WRITE, *p, lay.MOUNT, lay.END], 0)
    hot = [p for p in disk if p in set(hot)]
    pw = np.asarray([float((weights or {}).get(p, 1.0)) for p in hot]) if hot else None
    written = set()
    n = int(rng.integers(2, max_turns + 1))
    plan = {}
    if hot and stale > 0 and rng.random() < stale:
        i, j = sorted(rng.choice(n, 2, replace=False))
        p = hot[int(rng.choice(len(hot), p=pw / pw.sum()))]
        plan = {int(i): ("write", p), int(j): ("ask", p)}
    for ti in range(n):
        f = plan.get(ti)
        r = rng.random() if f is None else 0.0 if f[0] == "ask" else 0.8
        w.put([U], 0)
        if r < 0.7:
            if f is not None:
                p = f[1]
            elif written and rng.random() < 0.3:
                p = sorted(written)[int(rng.integers(len(written)))]
            elif hot and rng.random() < 0.75:
                p = hot[int(rng.choice(len(hot), p=pw / pw.sum()))]
            elif rng.random() < 0.85:
                p = list(disk)[int(rng.integers(len(disk)))]
            else:
                _, p = sft.path_of(rng, enc)
                p = tuple(p)
            say = say_of(tok, p)
            yours = say.replace("my ", "your ")
            w.text(f"what is {say} ?", 0)
            w.put([E, A], 0)
            w.put([lay.READ, *p, lay.END], 1)
            res = w.response()
            if lay.kind(res[0]) == "data":
                if p in hot:                          # the cache: the paged text is a target
                    for k in range(len(w.mask) - len(res), len(w.mask)):
                        w.mask[k] = 1
                w.put(enc(f" {yours} is"), 1)
                w.put(sft.dec_ids(res), 1)
                w.text(".", 1)
            else:
                w.text(f"i do not know {yours} .", 1)
        elif r < 0.9:
            if f is not None:
                p = f[1]
            elif rng.random() < 0.6:
                p = list(disk)[int(rng.integers(len(disk)))]
            else:
                _, p = sft.path_of(rng, enc)
                p = tuple(p)
            say, vs = say_of(tok, p), value(rng)
            w.text(f"remember {say} is {vs} .", 0)
            w.put([E, A], 0)
            w.put([lay.WRITE, *p, lay.TEXT, *enc(" " + vs), lay.END], 1)
            if lay.kind(w.response()[0]) == "err":
                w.text("i could not save that .", 1)
            else:
                w.text(f"ok , i saved {say.replace('my ', 'your ')} .", 1)
                written.add(p)
        else:
            a, b = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
            w.text(a, 0)
            w.put([E, A], 0)
            w.text(b, 1)
        w.put([E], 1)
    return w.ids, w.mask


@IO.guarded  # training data: no live in-forward I/O (docs/tfs_io_ops.md)
def build(tok_path, image, hot, out, sessions, replay=0.5, valid=200, seed=0, stale=0.0, mode="naive", weights=None):
    """The sleep data dir: user sessions and, a `replay` share of them, tfs/sft.py's generic sessions. mode: "naive"
    (user_session: hot files answered from the weights, no read call) or "cache" (cache_session: the read call
    stays, the paged text is trained); weights: the cache sessions' {path: w} over the hot files."""
    tok = Tok(tok_path)
    lay = ref.Layout(tok.t.token_to_id("<|fs_write|>"))
    files = DK.load(image)[1]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    stats = {}
    for split, n in (("train", sessions), ("valid", valid)):
        ids, mask, nu = [], [], 0
        for _ in range(n):
            if rng.random() < replay:
                a, m = sft.session(rng, tok.enc, lay, tok.tm, 6)
            elif mode == "cache":
                a, m = cache_session(rng, tok, lay, files, set(hot), weights, stale=stale)
                nu += 1
            else:
                a, m = user_session(rng, tok, lay, files, set(hot), stale=stale)
                nu += 1
            ids += a
            mask += m
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
        np.asarray(mask, np.uint8).tofile(out / f"{split}.mask.bin")
        stats[split] = {"sessions": n, "user": nu, "tokens": len(ids), "trained": int(np.sum(mask))}
    shutil.copyfile(tok_path, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps({"kind": "tfs-sleep", "mode": mode, "hot": [list(p) for p in hot],
                                               **stats}, indent=1))
    return stats


# ---------------------------------------------------------------- training and the costs

def trainer(exe, *args, log=None, threads=2):
    # the I/O-op training guard (docs/tfs_io_ops.md): no live in-forward I/O here or in the trainer's process
    env = {**IO.guard_env(), "TERN_DEVICE": os.environ.get("TERN_DEVICE", "cpu"), "TERN_THREADS": str(threads)}
    t0 = time.time()
    with IO.training():
        r = subprocess.run(["nice", "-n", "10", str(exe), *map(str, args)], capture_output=True, text=True, cwd=ROOT,
                           env=env)
    if log:
        Path(log).write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} {' '.join(map(str, args))}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout, time.time() - t0


def sleep(exe, step, data, run, tokens, lr="", log=None):
    """Fine-tune from `step` on the sleep data; the last step gets the net and the tokenizer."""
    run = Path(run)
    if not run.exists():
        trainer(exe, "train", run, f"data={data}", f"from={step}", f"tokens={tokens}", "eval_tokens=8192",
                *([f"lr={lr}"] if lr else []), log=log)
    last = sorted(p for p in run.glob("step_*") if p.is_dir())[-1]
    if not (last / "tfs").exists():
        shutil.copytree(Path(step) / "tfs", last / "tfs")
    tj = next(p for p in (Path(step) / "tokenizer.json", Path(step).parent / "tokenizer.json") if p.exists())
    shutil.copyfile(tj, run / "tokenizer.json")
    return last


def loss(exe, step, data, valid, tokens):
    """The masked val loss of a step on a token file (the trainer's eval)."""
    out, _ = trainer(exe, "eval", step, f"data={data}", f"valid={valid}", f"eval_tokens={tokens}")
    line = next(s for s in out.splitlines() if s.startswith("eval ") and str(valid) in s)
    return float(line.split(str(valid))[1].split()[0])


# ---------------------------------------------------------------- recall of the user's files

def run_user(m, tok, files, hot, rng, mode, max_reply=40, max_turns=4, img_dir=None):
    """One held-out session of the user, generated greedily; mode fs (the net and the image), nofs (the net's logits
    off, the stubs in the context), bare (no net, no stubs). Returns per-question records."""
    lay = m.lay
    U, A, E = tok.tm["user"], tok.tm["assistant"], tok.tm["end"]
    truth = {p: t for p, t in files}
    mount = DK.Mount(img_dir, m.net) if mode == "fs" else None
    dec = m.decoder(mount=mount, tmax=1024)
    out, written = [], set()

    def step(t):
        lg = dec.step(t)
        return lg if mode == "fs" else dec.last[0]

    lg = step(0)
    if mode != "bare":
        for t in DK.mount_prefix(lay, [p for p, _ in files]):
            lg = step(t)
    for _ in range(int(rng.integers(2, max_turns + 1))):
        r = rng.random()
        if r < 0.75:
            if written and rng.random() < 0.5:
                pool = sorted(written)
            else:
                pool = list(hot) if rng.random() < 0.5 else [p for p in truth if p not in hot] or list(hot)
            p = pool[int(rng.integers(len(pool)))]
            user, kind = f"what is {say_of(tok, p)} ?", "read"
        else:
            pool = list(hot) if rng.random() < 0.7 else list(truth)
            p = pool[int(rng.integers(len(pool)))]
            vs = value(rng)
            user, kind = f"remember {say_of(tok, p)} is {vs} .", "write"
        for t in [U, *tok.enc(" " + user), E, A]:
            lg = step(t)
        got = []
        while len(got) < max_reply:
            nxt = int(np.argmax(lg))
            got.append(nxt)
            lg = step(nxt)
            if nxt == E:
                break
        if kind == "write":
            truth[p] = tuple(tok.enc(" " + vs))       # what the user said last (whether or not the model stored it)
            written.add(p)
            continue
        cls = ("overwritten" if p in written else "hot") if p in hot else "cold"
        ans = after(lay, got)
        t = list(truth[p])
        out.append({"cls": cls, "recall": any(ans[i:i + len(t)] == t for i in range(len(ans) - len(t) + 1)),
                    "direct": not got or lay.kind(got[0]) not in ref.CALLS})
    return out


def after(lay, ids):
    for stop in (lay.DONE, lay.NONE, lay.ERR):
        if stop in ids:
            return ids[ids.index(stop) + 1:]
    return ids


def recall(step, image, hot, n=100, modes=("fs", "nofs", "bare"), seed=4321):
    step = Path(step)
    tok = Tok(next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists()))
    m = FSModel(step)
    files = DK.load(image)[1]
    res = {}
    for mode in modes:
        rng = np.random.default_rng(seed)
        rec = []
        for _ in range(n):
            rec += run_user(m, tok, files, set(hot), rng, mode, img_dir=image)
        row = {}
        for cls in ("hot", "cold", "overwritten"):
            r = [x for x in rec if x["cls"] == cls]
            row[cls] = {"n": len(r), "recall": float(np.mean([x["recall"] for x in r])) if r else None,
                        "direct": float(np.mean([x["direct"] for x in r])) if r else None}
        res[mode] = row
    return res


def measure(exe, step, image, hot, base_dir, n, generic):
    from . import evaluate as EV
    t0 = time.time()
    out = {"loss_sft": loss(exe, step, base_dir / "sft_data", base_dir / "sft_data" / "valid.bin", 32768),
           "loss_dialogue": loss(exe, step, base_dir / "base_data", base_dir / "base_data" / "valid.bin", 16384)}
    out["recall"] = recall(step, image, hot, n)
    if generic:
        s = EV.evaluate(step, n=generic)["summary"]
        out["generic"] = {k: s[k] for k in ("turns", "call", "reply", "recall", "recall_n", "forced_exact", "state")}
    out["seconds"] = round(time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, help="the merged, tool-tuned step (with tfs/)")
    ap.add_argument("--toy", default=None, help="the toy run's dir (sft_data/, base_data/ for the costs; default: "
                    "the step's run's parent)")
    ap.add_argument("--dir", default=str(ROOT / "build/tfs_sleep"))
    ap.add_argument("--exe", default=str(BUILD / "bin/hybrid_int_train"))
    ap.add_argument("--image", default=None, help="the user's image (with IMAGE.reads.json); default: a made-up one")
    ap.add_argument("--hot", type=int, default=6, help="files to consolidate (the most read)")
    ap.add_argument("--sessions", type=int, default=12000)
    ap.add_argument("--replay", type=float, default=0.5)
    ap.add_argument("--stale", type=float, default=0.0, help="the share of user sessions that overwrite a hot file "
                    "and ask for it later")
    ap.add_argument("--cache", action="store_true", help="the safer variant: the read call stays and only the paged "
                    "text of the hot files is trained (cache_session; a share --stale of sessions overwrite one)")
    ap.add_argument("--tokens", type=int, default=1_000_000)
    ap.add_argument("--lr", default="")
    ap.add_argument("--n", type=int, default=100, help="held-out user sessions per mode")
    ap.add_argument("--generic", type=int, default=100, help="tfs/evaluate.py sessions (0: skip)")
    ap.add_argument("--tag", default="sleep")
    a = ap.parse_args()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    step = Path(a.step)
    toy = Path(a.toy) if a.toy else step.parent.parent
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    image = Path(a.image) if a.image else d / "user.tfs"
    if not a.image and not image.exists():
        user_image(Tok(tj), image)
        simulate_reads(image)
    hot = hot_files(image, a.hot)
    tok = Tok(tj)
    reads = TC.load_reads(image)
    print("files (reads):", ", ".join(f"{say_of(tok, p)}={reads.get(p, 0)}{'*' if p in hot else ''}"
                                      for p in DK.Image(image).paths))
    res_path = d / "results.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    if "before" not in res:
        res["before"] = measure(a.exe, step, image, hot, toy, a.n, a.generic)
        res_path.write_text(json.dumps(res, indent=1))
    print("before:", json.dumps(res["before"]))
    data = d / f"data_{a.tag}"
    stats = build(tj, image, hot, data, a.sessions, a.replay, stale=a.stale, mode="cache" if a.cache else "naive")
    print("data:", json.dumps(stats))
    t0 = time.time()
    last = sleep(a.exe, step, data, d / a.tag, a.tokens, a.lr, log=d / f"{a.tag}.log")
    dt = time.time() - t0
    res[a.tag] = {"tokens": a.tokens, "replay": a.replay, "stale": a.stale, "cache": a.cache, "hot": len(hot), "train_seconds": round(dt),
                  "data": stats, **measure(a.exe, last, image, hot, toy, a.n, a.generic)}
    res_path.write_text(json.dumps(res, indent=1))
    print(f"{a.tag}:", json.dumps(res[a.tag]))


if __name__ == "__main__":
    main()
