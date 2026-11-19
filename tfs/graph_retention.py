"""Select complete, masked original-training documents for graph-RL retention.

No tokenization, truncation, padding, or target-mask reconstruction occurs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .graph_rl import dump


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def select_documents(ids, mask, bos, end, maximum):
    if len(ids) != len(mask):
        raise ValueError('retention tokens and masks differ in length')
    starts = np.flatnonzero(ids == bos)
    spans = []
    for i, lo in enumerate(starts):
        hi = int(starts[i + 1]) if i + 1 < len(starts) else len(ids)
        lo = int(lo)
        if not 2 <= hi - lo <= maximum or ids[hi - 1] != end:
            continue
        m = mask[lo:hi]
        if m[0] or not np.any(m) or np.any(m > 1):
            raise ValueError('invalid original target mask')
        spans.append((lo, hi))
    return spans


def prepare(step, sources, out, count=512, maximum=384, seed=2026111603):
    step, out = Path(step), Path(out)
    if out.exists():
        raise ValueError('retention output already exists')
    tok = Tokenizer.from_file(str(step / 'tokenizer.json'))
    bos, end = tok.token_to_id('<|endoftext|>'), tok.token_to_id('<|end|>')
    if bos is None or end is None or count < 1 or not 2 <= maximum <= 2048:
        raise ValueError('invalid retention template or limits')
    rng = np.random.default_rng(seed)
    docs, provenance, seen = [], [], set()
    for source in map(Path, sources):
        ids = np.memmap(source, dtype=np.uint32, mode='r')
        mask_path = source.with_suffix('.mask.bin')
        mask = np.memmap(mask_path, dtype=np.uint8, mode='r')
        codec = source.parent / 'tokenizer.bind.json'
        if not codec.exists():
            codec = source.parent / 'tokenizer.json'
        original = Tokenizer.from_file(str(codec))
        used = np.unique(ids)
        if any(original.id_to_token(int(i)) != tok.id_to_token(int(i)) or tok.id_to_token(int(i)) is None for i in used):
            raise ValueError(f'{source}: used token IDs differ from checkpoint')
        spans = select_documents(ids, mask, bos, end, maximum)
        kept = 0
        for i in rng.permutation(len(spans)):
            lo, hi = spans[int(i)]
            key = hashlib.sha256(ids[lo:hi].tobytes()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            docs.append(dict(id=f'{source.parent.name}:{lo}:{hi}', ids=ids[lo:hi].astype(int).tolist(),
                             mask=mask[lo:hi].astype(int).tolist(), source=str(source.resolve()), offset=lo))
            kept += 1
            if kept == count:
                break
        if kept != count:
            raise ValueError(f'{source}: only {kept} distinct eligible documents')
        provenance.append(dict(path=str(source.resolve()), sha256=digest(source), mask_sha256=digest(mask_path),
                               tokenizer=str(codec.resolve()), tokenizer_sha256=digest(codec),
                               eligible=len(spans), selected=kept))
    dump(out, dict(version=1, seed=seed, maximum=maximum, tokenizer_sha256=digest(step/'tokenizer.json'),
                   tools_sha256=digest(step/'tools.json'), sources=provenance, documents=docs))
    return dict(documents=len(docs), tokens=sum(len(d['ids']) for d in docs),
                targets=sum(sum(d['mask']) for d in docs), sources=provenance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step', required=True)
    p.add_argument('--source', action='append', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--count', type=int, default=512, help='distinct documents per source')
    p.add_argument('--maximum', type=int, default=384)
    p.add_argument('--seed', type=int, default=2026111603)
    a = p.parse_args()
    print(json.dumps(prepare(a.step, a.source, a.out, a.count, a.maximum, a.seed), indent=2))


if __name__ == '__main__':
    main()
