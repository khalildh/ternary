"""Generate text with the integer-only hybrid LM (numpy; bit-exact integer decoding).

    python generate.py --prompt "Once upon a time" --n 100 --temp 0.8 --topk 40 --seed 1
    python generate.py --prompt "Once upon a time" --temp 0          # greedy
    python generate.py --ids 0,412,9 --n 20 --print-ids               # token ids in and out
    python generate.py --logits-of 0,412,9,77 --out logits.npy        # the Q16 logits of a sequence

The prompt is encoded with tokenizer.json after the <|endoftext|> token (id 0), as in training. Sampling is
integer-only and seeded: the same arguments give the same tokens on every machine.
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inthybrid as IH  # noqa: E402


def ids_of(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=HERE, help="folder with config.json, model.safetensors, tokenizer.json")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--ids", default="", help="prompt as comma-separated token ids (instead of --prompt)")
    ap.add_argument("--n", type=int, default=100, help="new tokens (fewer when a row stops or the context fills)")
    ap.add_argument("--temp", default="0.8", help="temperature (parsed to Q16 with integers); 0 = greedy")
    ap.add_argument("--topk", type=int, default=40, help="0 = all tokens")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rows", type=int, default=1, help="samples decoded together (PRNG element r each)")
    ap.add_argument("--stop", default="0", help="ids that end a row (default 0, <|endoftext|>); -1: none")
    ap.add_argument("--print-ids", action="store_true", help="print the new token ids")
    ap.add_argument("--logits-of", default="", help="ids: save their Q16 logits (T, V) int32 to --out, no sampling")
    ap.add_argument("--out", default="logits.npy")
    a = ap.parse_args()

    t0 = time.time()
    model = IH.Model(a.model)
    load_s = time.time() - t0

    if a.logits_of:
        ids = ids_of(a.logits_of)
        t0 = time.time()
        lg = IH.window_logits(model, ids).astype(np.int32)
        np.save(a.out, lg)
        print(f"logits of {len(ids)} tokens -> {a.out} ({time.time() - t0:.1f} s)")
        return

    tok = None
    if a.ids:
        prompt = ids_of(a.ids)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
        prompt = [0] + tok.encode(a.prompt).ids
    temp = IH.q16(a.temp)
    stream = a.rows == 1 and tok is not None and not a.print_ids
    if stream:
        sys.stdout.write(a.prompt)
        sys.stdout.flush()
    shown = []

    def on_token(t):
        # stream row 0's text as it is generated (decode the whole row so multi-byte tokens print correctly)
        shown.append(t)
        new = tok.decode(shown)
        prev = tok.decode(shown[:-1]) if len(shown) > 1 else ""
        sys.stdout.write(new[len(prev):])
        sys.stdout.flush()

    t0 = time.time()
    outs = IH.generate(model, prompt, a.n, temp, a.topk, a.seed, a.rows, stop=ids_of(a.stop),
                       on_token=on_token if stream else None)
    dt = time.time() - t0
    if stream:
        print()
        sys.stdout.flush()
    for r, o in enumerate(outs):
        if a.print_ids:
            print(f"[{r}] " + ",".join(map(str, o)))
        elif not stream:
            print(f"[{r}] " + (tok.decode(o) if tok else ",".join(map(str, o))))
    made = sum(len(o) for o in outs)
    print(f"-- {len(prompt)} prompt + {made} new tokens in {dt:.1f} s ({(len(prompt) * a.rows + made) / max(dt, 1e-9):.1f} "
          f"tokens/s incl. prefill; load {load_s:.1f} s)", file=sys.stderr)


if __name__ == "__main__":
    main()
