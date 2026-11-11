"""Matched arithmetic/codebook tasks for token and mid-layer result delivery.

The skill adds; the transformer must encode the result using one of two learned
random codebooks specified in the question. Forced numeric results are never
scored as model answers. Both modes share one checkpoint and matched examples.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from .region import NumericCircuit

BOS, BOOK_A, BOOK_B, PLUS, EQ, END, PAD = range(7)
NUM, LABEL, V, WIDTH, SEQ, CUT = 7, 38, 69, 128, 8, 1


def question(a, b, book):
    return [BOS, BOOK_A + book, NUM + a, PLUS, NUM + b, EQ]


def export(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'tern', str(ROOT / 'examples/wire/mid_add_net.tern'),
                    str(path)], check=True, cwd=ROOT, capture_output=True, timeout=60)


def read_skill(net, visible):
    # Generic fixed-width feature gathering. Grammar, operand decoding, range
    # validation and arithmetic are evaluated by exported circuit weights.
    tail = ([PAD] * 6 + list(visible))[-6:]
    return {k: int(v) for k, v in net(**{f't{i}': t for i, t in enumerate(tail)}).items()}


def codebooks():
    rng = np.random.default_rng(901)
    return np.stack([rng.permutation(31), rng.permutation(31)])


def cases():
    rng = np.random.default_rng(20261109)
    train, test = [], []
    for a in range(16):
        for b in range(a, 16):
            # Keep diagonal/adjacent examples in training so every sum has a known
            # encoding; split unordered pairs to prevent reversed-pair leakage.
            dest = test if b > a+1 and rng.random() < .25 else train
            for x, y in [(a, b)] + ([(b, a)] if a != b else []):
                for book in (0, 1):
                    dest.append((x, y, book))
    # Odd sums must occur in training as well (enforced, no post-hoc split edit).
    assert {a+b for a,b,_ in train} == set(range(31))
    ood = [(a,b,book) for a in range(31) for b in range(31-a)
           if max(a,b) >= 16 for book in (0,1)]
    return train, test, ood


def build(directory):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    export(d / 'skill')
    (d/'permission').mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/region_mask.tern'),
                    str(d/'permission')],cwd=ROOT,check=True,capture_output=True,timeout=60)
    skill = NumericCircuit(d / 'skill', V)
    # Frozen exact result interface: random signed Q16 channels. Learned
    # transformer blocks 3 and 4 consume it; the skill/projection are untrained.
    projection = np.random.default_rng(137).choice([-1, 1], (31, WIDTH)).astype(np.int32) * 65536
    np.save(d / 'projection.npy', projection)
    books = codebooks()
    np.save(d / 'codebooks.npy', books)
    train, test, ood = cases()
    stats = {}
    for name, qs in [('train', train), ('valid', test)]:
        tokens, targets, shifts = [], [], []
        for a, b, book in qs:
            prompt = question(a,b,book)
            result = read_skill(skill, prompt)
            assert result['valid'] == 1 and result['sum'] == a+b
            y = np.array([result[f'y{j}'] for j in range(31)], np.int64)
            label = LABEL + int(books[book, a+b])
            for mode in ('inline', 'token'):
                text = prompt + ([] if mode == 'inline' else [result['token']]) + [label, END]
                text += [PAD] * (SEQ+1-len(text))
                target = [-1] * SEQ
                label_at = 6 if mode == 'inline' else 7
                target[label_at-1:label_at+1] = [label, END]
                shift = np.zeros((SEQ, WIDTH), np.int32)
                if mode == 'inline':
                    shift[5] = y @ projection.astype(np.int64)
                tokens.append(text[:-1]); targets.append(target); shifts.append(shift)
        np.save(d / f'{name}.tokens.npy', np.array(tokens, np.int64))
        np.save(d / f'{name}.targets.npy', np.array(targets, np.int64))
        np.save(d / f'{name}.shifts.npy', np.array(shifts, np.int32))
        stats[name] = dict(tasks=len(qs), rows=len(tokens), supervised_targets=2*len(tokens),
                           input_positions=SEQ*len(tokens), unpadded_tokens_per_row=[8,9])
    manifest = dict(seed=20261109, width=WIDTH, seq=SEQ, cut_after_block=CUT+1, vocabulary=V,
                    stats=stats, train=train, test=test, ood=ood,
                    skill='bounded exact addition; operands and sum in 0..30',
                    task='predict the learned codebook label of the sum; then END',
                    bridge='frozen signed Q16 projection; backbone trained jointly in both delivery modes')
    (d/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
