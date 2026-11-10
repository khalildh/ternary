"""Small, independent conversations for the isolated-region CPU experiment.

The factual world and top-level holdout are ask_sft's. Each row is one
conversation, not an 8k packed session. Child executions are separate training
rows; their public replies in parent rows have zero loss weight.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import ask_sft as A
from . import data as DATA

SPECIAL = ['BOS', 'ASK', 'GO', 'PUBLISH', 'RET', 'RESULT', 'DONE', 'ERROR',
           'QUOTE', 'QEND', 'PAD', 'unknown', 'depth0', 'depth1', 'depth2']
WORDS = sorted(set(A.PEOPLE + A.PETS + A.COLORS + A.FOODS + list(A.FACTS)))
VOCAB = SPECIAL + WORDS
IDS = {w: i for i, w in enumerate(VOCAB)}
BOS, ASK, GO, PUBLISH, RET, RESULT, DONE, ERROR, QUOTE, QEND, PAD = range(11)
V = len(VOCAB)


def prompt(chain, x, depth=0):
    return [BOS, IDS[f'depth{depth}'], *[IDS[r] for r in reversed(chain)], IDS[x], QEND]


def teacher(chain, x, depth=0):
    """Return (one conversation, mask, all child documents, public answer)."""
    tokens = prompt(chain, x, depth)
    mask = [0] * len(tokens)
    docs = []

    def put(xs, learned=True):
        tokens.extend(xs)
        mask.extend([int(learned)] * len(xs))

    answer = A.value(chain, x)
    if len(chain) > 1:
        for sub, arg in ((chain[:-1], x), (chain[-1:], A.value(chain[:-1], x))):
            # The depth field is ordinary model-generated question text. The
            # circuit enforces actual depth independently of that text.
            put([ASK, *prompt(sub, arg, min(depth + 1, 2)), GO])
            if depth == 2:
                put([ERROR, DONE], False)
                answer = 'unknown'
                break
            child, cmask, children, value = teacher(sub, arg, depth + 1)
            docs.extend([(child, cmask), *children])
            put([RESULT, IDS[value], DONE], False)
            if value == 'unknown':
                answer = value
                break
    put([PUBLISH, IDS[answer], RET])
    return tokens, mask, docs, answer


def cases():
    one = [((r,), x) for r in ('friend', 'pet') for x in A.PEOPLE]
    one += [((r,), x) for r in ('color', 'food') for x in A.PETS]
    train, test = A.split()
    return one, train, test


def build(out, seq=32):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    one, train, test = cases()
    stats = {}
    for split, qs in (('train', one + train), ('valid', one + test)):
        documents = []
        for chain, x in qs:
            t, m, children, _ = teacher(chain, x)
            documents.extend([(t, m), *children])
        # All facts at all depths; duplicates removed before sampling rows.
        for depth in (1, 2):
            for chain, x in one:
                t, m, _, _ = teacher(chain, x, depth)
                documents.append((t, m))
        unique = {tuple(t): m for t, m in documents}
        ids, masks, starts = [], [], []
        for t, m in unique.items():
            assert len(t) <= seq, (len(t), seq)
            starts.append(len(ids))
            ids.extend([*t, *([PAD] * (seq + 1 - len(t)))])
            masks.extend([*m, *([0] * (seq + 1 - len(t)))])
        DATA.write_tokens(out / f'{split}.bin', ids, V)
        np.asarray(masks, np.uint8).tofile(out / f'{split}.mask.bin')
        np.save(out / f'{split}.starts.npy', np.asarray(starts, np.int64))
        stats[split] = dict(documents=len(unique), stored_tokens=len(ids),
                            supervised_tokens=sum(masks), nonpadding_tokens=sum(map(len, unique)),
                            max_document_tokens=max(map(len, unique)))
    manifest = dict(vocabulary=VOCAB, seq=seq, facts=A.FACTS, stats=stats,
                    holdout='ask_sft.split(seed=3): top-level compositions; children may overlap',
                    train_top=[[list(c), x] for c, x in train],
                    test_top=[[list(c), x] for c, x in test])
    (out / 'region_data.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    print(json.dumps(build(args.out)['stats'], indent=2))
