"""The out-of-range repair's tasks, split and data (docs/reglu_selfimprove.md): the recurrent ReGLU actor agent
(tfs/actor_mid*.py, the paper's d128 / L4 model) trained on nested-call tasks whose operands lie above its training
range, so that it copies them into its child questions.

Python, not tern: it builds on the agent's Python data pipeline (tfs/actor_mid_data.py: the teacher, the skill circuit
and the result projection) and its Python reference decoder (tfs/actor_mid.py), which tern cannot load.

    split()        the unordered operand pairs {a, b} with max(a, b) >= 16, a + b <= 30 (120 of them) into SEALED, DEV
                   and TRAIN by SHA-256 rank; the paper's 60 failing nested tasks are SEALED by construction
    tasks(part)    the tasks of a part, as tfs/actor_mid_data.py cases
    build_rows()   one data dir of training rows (tokens, targets, skill shifts) in actor_mid_data.build's format
    score()        greedy runs of the reference decoder (both delivery modes), exact public answer and halting
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import actor_mid_data as D

SPLIT_VERSION = 'reglu-selfimprove-split-v1'
FRESH_SEALED = 12          # fresh sealed pairs beside the paper's 48
DEV_PAIRS = 12


def ood_tasks():
    """the paper's out-of-range universe (tfs/mid_skill_data.py cases()'s ood): (a, b, book)."""
    return [(a, b, book) for a in range(31) for b in range(31 - a) if max(a, b) >= 16 for book in (0, 1)]


def paper_sealed():
    """the paper's 60 nested tasks (tfs/actor_mid_data.py cases()'s ood_nested), as (a, b, book)."""
    ood = ood_tasks()
    return [ood[8 * j + j % 2] for j in range(len(ood) // 8)]


def rank(pair):
    a, b = sorted(pair)
    return hashlib.sha256(f'{SPLIT_VERSION}:{a}:{b}'.encode()).hexdigest()


def split():
    """{'sealed': [...], 'dev': [...], 'train': [...]} of unordered pairs (a <= b)."""
    pairs = sorted({tuple(sorted((a, b))) for a, b, _ in ood_tasks()})
    paper = {tuple(sorted((a, b))) for a, b, _ in paper_sealed()}
    rest = sorted((p for p in pairs if p not in paper), key=rank)
    # in rank order, a pair goes to fresh SEALED, then DEV, unless it is the last one left for TRAIN with one of its
    # operands >= 16: every out-of-range operand keeps a TRAIN pair
    left = {x: sum(x in p for p in rest) for x in range(16, 31)}
    fresh, dev = [], []
    for p in rest:
        if len(fresh) + len(dev) == FRESH_SEALED + DEV_PAIRS:
            break
        if any(left.get(x, 2) <= 1 for x in set(p)):
            continue
        (fresh if len(fresh) < FRESH_SEALED else dev).append(p)
        for x in set(p):
            if x in left:
                left[x] -= 1
    sealed = sorted(paper | set(fresh))
    dev = sorted(dev)
    train = sorted(p for p in rest if p not in fresh and p not in dev)
    assert len(pairs) == 120 and len(sealed) + len(dev) + len(train) == 120
    return dict(sealed=sealed, dev=dev, train=train)


def split_sha():
    return hashlib.sha256(json.dumps(split(), sort_keys=True).encode()).hexdigest()


def ordered(pairs):
    return [(a, b) for p in pairs for a, b in ({p, p[::-1]} if p[0] != p[1] else {p})]


def tasks(part, kinds=('nested',)):
    """the tasks of a split part: every order of each pair, both codebooks, the given families."""
    sp = split()[part]
    return [(k, a, b, book) for k in kinds for a, b in sorted(ordered(sp)) for book in (0, 1)]


def sealed_primary():
    return [('nested', a, b, book) for a, b, book in paper_sealed()]


def sealed_fresh():
    """the nested tasks of the 12 fresh sealed pairs (never evaluated by the paper)."""
    paper = {tuple(sorted((a, b))) for a, b, _ in paper_sealed()}
    fresh = [p for p in split()['sealed'] if p not in paper]
    return [('nested', a, b, book) for a, b in sorted(ordered(fresh)) for book in (0, 1)]


TRAIN_KINDS = ('leaf', 'delegate', 'nested', 'deep')


def build_rows(directory, cases, source):
    """training rows for `cases` (and every actor-local conversation under them) in actor_mid_data.build's format:
    train.tokens / targets / shifts, paired inline / token rows. `source`: the agent's data dir (skill, projection)."""
    from . import region
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    skill = region.NumericCircuit(Path(source) / 'skill', D.V)
    projection = np.load(Path(source) / 'projection.npy').astype(np.int64)
    paired = {}

    def collect(case, depth=0):
        left, right = D.teacher(case, 'inline', depth), D.teacher(case, 'token', depth)
        paired[tuple(left[0])] = (left, right)
        kind, a, b, book, *rest = case
        if depth == 2 or kind == 'leaf':
            return
        collect(({'delegate': 'leaf', 'nested': 'delegate', 'deep': 'nested'}[kind], a, b, book), depth + 1)
    for c in cases:
        collect(c)
    tok, targets, shifts = [], [], []
    for pair in paired.values():
        for tokens, mask, _, _, sites in pair:
            assert len(tokens) <= D.SEQ + 1
            text = tokens + [D.PAD] * (D.SEQ + 1 - len(tokens))
            m = mask + [0] * (D.SEQ + 1 - len(mask))
            tok.append(text[:-1])
            targets.append([text[i + 1] if m[i + 1] else -1 for i in range(D.SEQ)])
            delta = np.zeros((D.SEQ, D.WIDTH), np.int64)
            for at, value in sites.items():
                tail = ([D.PAD] * 7 + tokens[:at + 1])[-7:]
                r = skill(live=1, token_mode=0, **{f't{i}': t for i, t in enumerate(tail)})
                assert int(r['valid']) == 1 and int(r['sum']) == value
                delta[at] = np.array([int(r[f'y{i}']) for i in range(31)], np.int64) @ projection
            shifts.append(delta.astype(np.int32))
    np.save(d / 'train.tokens.npy', np.array(tok, np.int64))
    np.save(d / 'train.targets.npy', np.array(targets, np.int64))
    np.save(d / 'train.shifts.npy', np.array(shifts, np.int32))
    info = dict(cases=len(cases), pairs=len(paired), rows=len(tok),
                supervised=int(np.count_nonzero(np.array(targets) >= 0)))
    (d / 'rows.json').write_text(json.dumps(info) + '\n')
    return info


def score(step, source, cases, modes=('inline', 'token')):
    """greedy reference-decoder runs of the checkpoint `step` on `cases`: per mode the list of exact-answer-and-halt
    booleans (tfs/actor_mid_eval.py score's `correct`)."""
    from tern import intref_hybrid_decode as HD
    from .actor_mid import Clock, Skill
    from .region import Nets
    cfg, params = HD.load_params(step)
    skill, nets = Skill(source), Nets(Path(source) / 'actors', D.V)
    out = {}
    for mode in modes:
        res = []
        for case in cases:
            c = Clock(cfg, params, nets, skill, mode, capacity=192)
            c.run(D.prompt(case), limit=160)
            res.append(bool(c.public_answer() == D.teacher(case, mode)[3] and c.state['halt']))
        out[mode] = res
    return out


INRANGE_DEV = 96


def inrange_dev():
    """the judge's in-range regression set: INRANGE_DEV of the agent's own training cases (every family) by SHA-256
    rank; the 424 in-range held-out tests stay outside the judge."""
    train, _ = D.cases()
    uniq = sorted({tuple(c) for c in train})
    key = lambda c: hashlib.sha256(f'{SPLIT_VERSION}:inrange:{c}'.encode()).hexdigest()  # noqa: E731
    return sorted(uniq, key=key)[:INRANGE_DEV]
