"""The whole pipeline at toy scale, CPU only (docs/tfs.md "A toy run"): a word-level tokenizer over tfs/sft.py's words, a
small base hybrid trained from scratch on tool-free dialogues, the merge (tfs/merge.py), tool-use SFT from the merged
checkpoint, and the evaluation (tfs/evaluate.py). On a real run the same steps start from a trained checkpoint and its
tokenizer (docs/tfs.md).

    uv run python -m tfs.toy --dir build/tfs_toy [--base-tokens 600000 --sft-tokens 3000000]

Python: it spawns the compiled trainer (examples/hybrid_int_train.tern) and builds a Hugging Face tokenizer.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

from . import sft

SPECIAL = ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


def toy_tokenizer(path, pad_to=256):
    """A word-level tokenizer.json: the chat template's markers (ids 0..4), sft.words(), [UNK], padded to pad_to."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    vocab = {t: i for i, t in enumerate(SPECIAL)}
    for w in sft.words() + ["[UNK]"]:
        vocab[w] = len(vocab)
    while len(vocab) < pad_to:
        vocab[f"[unused{len(vocab)}]"] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    tk.add_special_tokens([AddedToken(t, special=True) for t in SPECIAL])
    tk.save(str(path))
    return len(vocab)


def base_corpus(tok_path, out, sessions, seed=0):
    """Tool-free dialogues for the base model (the same sentences, answers from the conversation): train.bin, valid.bin."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    U, A, E = (tok.token_to_id(f"<|{k}|>") for k in ("user", "assistant", "end"))
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", sessions), ("valid", max(200, sessions // 20))):
        ids = []
        for _ in range(n):
            ids.append(0)
            known = {}
            for _ in range(int(rng.integers(2, 9))):
                r = rng.random()
                ids.append(U)
                if r < 0.4:
                    say, _ = sft.path_of(rng, enc)
                    v = " and ".join(sft.VALUES[int(rng.integers(len(sft.VALUES)))] for _ in range(int(rng.integers(1, 3))))
                    known[say] = v
                    ids += enc(f" remember {say} is {v} .") + [E, A] + enc(f" ok , i saved {say.replace('my ', 'your ')} .")
                elif r < 0.75 and known:
                    say = list(known)[int(rng.integers(len(known)))]
                    ids += enc(f" what is {say} ?") + [E, A] + enc(f" {say.replace('my ', 'your ')} is {known[say]} .")
                else:
                    a, b = sft.CHAT[int(rng.integers(len(sft.CHAT)))]
                    ids += enc(" " + a) + [E, A] + enc(" " + b)
                ids.append(E)
        np.asarray(ids, np.uint16).tofile(out / f"{split}.bin")
    return len(np.fromfile(out / "train.bin", np.uint16))


def trainer(exe, run, *kv, log=None):
    cmd = [str(exe), "train", str(run), "eval_tokens=8192", *kv]
    t0 = time.time()
    env = {**os.environ, "TERN_DEVICE": os.environ.get("TERN_DEVICE", "cpu")}
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    if log:
        Path(log).write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout, time.time() - t0


def last_step(run):
    steps = sorted(p for p in Path(run).glob("step_*") if p.is_dir())
    return steps[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "build/tfs_toy"))
    ap.add_argument("--exe", default=str(ROOT / "build/bin/hybrid_int_train"))
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base-tokens", type=int, default=600_000)
    ap.add_argument("--sft-tokens", type=int, default=3_000_000)
    ap.add_argument("--sft-sessions", type=int, default=20000)
    ap.add_argument("--lr", default="")
    ap.add_argument("--eval", type=int, default=200, help="evaluation sessions")
    a = ap.parse_args()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    tj = d / "tokenizer.json"
    v0 = toy_tokenizer(tj)
    n = base_corpus(tj, d / "base_data", 6000)
    print(f"tokenizer: {v0} tokens; base corpus {n} tokens")
    base = d / "base"
    if not base.exists():
        kv = [f"data={d / 'base_data'}", f"vocab={v0}", f"dim={a.dim}", f"layers={a.layers}", f"heads={a.heads}",
              "ffn_dk=8", f"batch={a.batch}", f"seq={a.seq}", f"tokens={a.base_tokens}"]
        out, dt = trainer(a.exe, base, *kv, *([f"lr={a.lr}"] if a.lr else []), log=d / "base.log")
        print(f"base: trained {a.base_tokens} tokens in {dt:.0f} s; {out.strip().splitlines()[-1]}")
    src = last_step(base)
    import shutil
    shutil.copyfile(tj, base / "tokenizer.json")
    from . import merge as M
    merged = d / "merged" / src.name
    if not merged.exists():
        M.merge(src, merged)
        print(f"merge: check {M.check(src, merged, 4)}")
    stats = sft.build(merged.parent / "tokenizer.json", d / "sft_data", a.sft_sessions, 300)
    print("sft data:", json.dumps(stats))
    tuned = d / "tuned"
    if not tuned.exists():
        kv = [f"data={d / 'sft_data'}", f"from={merged}", f"tokens={a.sft_tokens}"]
        out, dt = trainer(a.exe, tuned, *kv, *([f"lr={a.lr}"] if a.lr else []), log=d / "sft.log")
        print(f"sft: {a.sft_tokens} tokens in {dt:.0f} s; {out.strip().splitlines()[-1]}")
    step = last_step(tuned)
    for f in ("tfs",):
        if not (step / f).exists():
            shutil.copytree(merged / f, step / f)
    shutil.copyfile(merged.parent / "tokenizer.json", tuned / "tokenizer.json")
    from . import evaluate as EV
    res = EV.evaluate(step, n=a.eval, forget=0.15)
    (d / "eval.json").write_text(json.dumps(res, indent=1))
    print("eval:", json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
