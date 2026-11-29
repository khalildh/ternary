"""Small byte-level FFN comparisons with the exact integer reference.

Example:
  uv run python experiments/integer_outer_vs_diag.py --mode outer \
    --text-path /path/to/TinyStoriesV2-GPT4-valid.txt --steps 1000 \
    --batch 4 --length 64 --eval-tokens 32768 --seed 0
Other modes include diag, hybrid, tri5/tri6, their matched bilinear controls,
factorized rank2/rank3/rank4, and full4_5. Only initialization uses floating
point; forwards, backwards, updates, and losses are integer.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from tern import intref_hybrid as H
from triadic import hybrid_ref as HR


def initial(mode, seed, batch, length):
    d, layers, outer_f, diag_f, hybrid_f, vocab = 64, 2, 12, 56, 32, 256
    f = (int(mode.split('_')[1]) if mode.startswith('full4_') else
         {'outer': outer_f, 'diag': diag_f, 'hybrid': hybrid_f,
          'tri5': 5, 'tri6': 6, 'bi5match': 11, 'bi6match': 15, 'bi4fullmatch': 25,
          'biquad': 23,
          'rank2': 60, 'rank3': 45, 'rank4': 36}[mode])
    cfg = H.Cfg(vocab, d, layers, 4, f, 1, batch, length,
                FK=9 if mode.startswith('full4_') else
                {'outer': 0, 'diag': 2, 'hybrid': 3, 'tri5': 4, 'tri6': 4,
                 'bi5match': 5, 'bi6match': 5, 'bi4fullmatch': 5, 'biquad': 10,
                 'rank2': 6, 'rank3': 7, 'rank4': 8}[mode])
    base_cfg = dict(V=vocab, D=d, NL=layers, H=4, F=outer_f, KVQ=1, B=batch, T=length)
    base = H.from_float(H.Cfg(vocab, d, layers, 4, outer_f, 1, batch, length),
                        HR.flatten(base_cfg, HR.model(base_cfg, seed=seed).parameters()))
    if mode == 'outer':
        return cfg, base
    par = {k: v.copy() for k, v in base.items() if not k.endswith(('.xy', '.xy.e', '.C', '.C.e'))}
    rng = np.random.default_rng(seed + 7919)
    out_std = .02 / math.sqrt(2 * layers)
    width = (f ** 4 if mode.startswith('full4_') else
             {'diag': diag_f, 'hybrid': 9 * 9 + hybrid_f - 9,
              'tri5': 5 ** 3, 'tri6': 6 ** 3,
              'bi5match': 118, 'bi6match': 204, 'bi4fullmatch': 595, 'biquad': 506 + 81,
              'rank2': f, 'rank3': f, 'rank4': f}[mode])
    c_std = (out_std * math.sqrt(diag_f) if mode == 'diag' else
             out_std * f / math.sqrt(width) if mode in ('hybrid', 'bi5match', 'bi6match', 'bi4fullmatch') else
             out_std * f ** ((int(mode[-1]) - 1) / 2) if mode.startswith('rank') else out_std)
    if mode == 'rank4':
        c_std /= 8  # balance the extra 3 bits of feature scale in rank_product
    if mode == 'biquad':
        c_std /= math.sqrt(2)  # two contributions to one residual update
    for l in range(layers):
        code_rows = sum(H.code_widths(cfg))
        par[f'{l}.xy'], par[f'{l}.xy.e'] = H.quantize_rows(rng.normal(0, .02, (code_rows, d)))
        par[f'{l}.C'], par[f'{l}.C.e'] = H.quantize_rows(
            rng.normal(0, c_std, (d, width)))
    return cfg, par


def params(cfg):
    return sum(r * c for _, r, c in H.mat_names(cfg)) + len(H.gain_names(cfg)) * cfg.D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['outer', 'diag', 'hybrid', 'tri5', 'tri6', 'bi5match', 'bi6match',
                                      'rank2', 'rank3', 'rank4', 'bi4fullmatch', 'biquad', 'full4_5', 'full4_6', 'full4_7', 'full4_8',
                                      'full4_10', 'full4_12'],
                    required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=5)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--length', type=int, default=32)
    ap.add_argument('--eval-tokens', type=int, default=2048)
    ap.add_argument('--text-path', required=True, help='UTF-8 text file; first 90% trains, last 10% validates')
    ap.add_argument('--out')
    a = ap.parse_args()
    raw = np.memmap(a.text_path, dtype=np.uint8, mode='r')
    cut = int(len(raw) * .9)
    train, valid = raw[:cut], raw[cut:]
    cfg, par = initial(a.mode, a.seed, a.batch, a.length)
    model = H.Trainer(cfg, par, seed=a.seed, steps=a.steps, warmup=max(1, a.steps // 10))
    rng = np.random.default_rng(a.seed + 101)
    starts = rng.integers(0, len(train) - a.length - 1, size=(a.steps, a.batch))
    init_loss, n = model.evaluate(valid, a.eval_tokens)
    print('mode', a.mode, 'seed', a.seed, 'params', params(cfg), 'init_val', init_loss / n / 65536, flush=True)
    t0 = time.perf_counter()
    train_loss = None
    for s, ss in enumerate(starts, 1):
        w = np.stack([train[i:i + a.length + 1] for i in ss]).astype(np.int64)
        info = model.step(w[:, :-1].reshape(-1), w[:, 1:].reshape(-1))
        train_loss = info['loss'] / info['n'] / 65536
        if s % max(1, a.steps // 5) == 0 or s == a.steps:
            print('step', s, 'train', round(train_loss, 4), 'elapsed', round(time.perf_counter() - t0, 1), flush=True)
    val_sum, n = model.evaluate(valid, a.eval_tokens)
    result = dict(mode=a.mode, seed=a.seed, steps=a.steps, tokens=a.steps * a.batch * a.length,
                  params=params(cfg), init_val=init_loss / n / 65536, val=val_sum / n / 65536,
                  last_train=train_loss, elapsed=time.perf_counter() - t0)
    print('RESULT', json.dumps(result), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
