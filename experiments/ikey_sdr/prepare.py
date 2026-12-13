"""Pinned real-model activations for the iKey/SDR experiment (MLX + HF/Arrow)."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np

MODELS = {
    'a': ('Qwen/Qwen2.5-1.5B-Instruct', '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'),
    'b': ('lmstudio-community/Qwen3-14B-MLX-4bit', None),
}
LAYERS = {'a': 9, 'b': 13}
DATA_REV = '7b6d24c440a36b6815f21b70d25016731768db1f'


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def prepare_data(out):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(*[MODELS['a'][0]], revision=MODELS['a'][1])
    rng = np.random.default_rng(731)
    groups = {}
    for split in ('train', 'validation'):
        path = hf_hub_download('rajpurkar/squad', f'plain_text/{split}-00000-of-00001.parquet', repo_type='dataset', revision=DATA_REV)
        records = pq.read_table(path, columns=['title','context']).to_pylist()
        unique = {r['context']: r['title'] for r in records}
        titles = sorted(set(unique.values()))
        rng.shuffle(titles)
        title_sets = (set(titles[::2]), set(titles[1::2]))
        for g, title_set in zip(('a','b') if split == 'train' else ('cal','test'), title_sets):
            rows = []
            for text, title in unique.items():
                if title not in title_set:
                    continue
                ids = [tok.eos_token_id] + tok.encode(text, add_special_tokens=False)[:47]
                if len(ids) != 48:
                    continue
                rows.append(dict(ids=ids, title=title, sha256=hashlib.sha256(text.encode()).hexdigest()))
            rng.shuffle(rows)
            n = 7500 if split == 'train' else 256
            if len(rows) < n:
                raise ValueError(f'{g}: only {len(rows)} passages, need {n}')
            rows = rows[:n]
            positions = [sorted(rng.choice(np.arange(1,48), 16 if split == 'train' else 8, replace=False).tolist()) for _ in rows]
            groups[g] = dict(rows=rows, positions=positions)
    all_sets = [set(r['sha256'] for r in g['rows']) for g in groups.values()]
    assert all(not a & b for i,a in enumerate(all_sets) for b in all_sets[i+1:])
    write_json(out/'data.json', dict(dataset='rajpurkar/squad', revision=DATA_REV, seed=731, groups=groups))
    print('Data prepared:', {k:len(v['rows']) for k,v in groups.items()}, flush=True)


def load_model(which, out, prefix_only=False, suffix_only=False):
    import mlx.core as mx
    from mlx_lm import load
    from huggingface_hub import snapshot_download
    mx.set_memory_limit(10 * 1024**3)
    mx.set_cache_limit(256 * 1024**2)
    repo, rev = MODELS[which]
    path = (json.loads((out/'local_model_b.json').read_text())['path'] if which=='b' else
            snapshot_download(repo, revision=rev, allow_patterns=['*.json','*.safetensors','*.txt']))
    model, tok = load(path, lazy=True)
    if prefix_only:
        model.model.layers = model.model.layers[:LAYERS[which]]
        if hasattr(model, "lm_head"):
            del model["lm_head"]
    if suffix_only:
        assert not model.args.tie_word_embeddings
        model.model.layers=model.model.layers[LAYERS[which]:]
        del model.model["embed_tokens"]
    mx.eval(model.parameters())
    model.eval()
    return model, tok


_last_guard = 0.0

def guard():
    # macOS's pressure utility includes reclaimable/compressed pages; psutil's
    # available count is a different quantity on this platform.
    import subprocess
    import re
    global _last_guard
    if time.monotonic() - _last_guard < 20: return
    _last_guard = time.monotonic()
    text = subprocess.check_output(['memory_pressure'], text=True)
    match = re.search(r'System-wide memory free percentage: (\d+)%', text)
    if not match or int(match[1]) < 25:
        raise MemoryError('macOS memory free percentage below 25% (or unavailable)')


def prefix(model, ids, layer=9):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    h = model.model.embed_tokens(mx.array(ids))
    mask = create_attention_mask(h, None)
    for block in model.model.layers[:layer]:
        h = block(h, mask=mask, cache=None)
    return h


def extract(out, which, batch=16):
    import mlx.core as mx
    data = json.loads((out/'data.json').read_text())
    model, tok = load_model(which, out, prefix_only=True)
    if which == 'b':
        from transformers import AutoTokenizer
        ta=AutoTokenizer.from_pretrained(MODELS['a'][0],revision=MODELS['a'][1],local_files_only=True)
        ids=sorted({t for g in data['groups'].values() for r in g['rows'] for t in r['ids']})
        assert ta.convert_ids_to_tokens(ids)==tok.convert_ids_to_tokens(ids), 'Token vocabularies differ'
    manifest = dict(repo=MODELS[which][0], revision=MODELS[which][1], layer=LAYERS[which], batch=batch,
                    quantization='4bit group64' if which=='b' else 'bfloat16', arrays={})
    for name in (which,'cal','test'):
        path = out/f'{which}_{name}.npy'
        if path.exists() and path.with_suffix('.done').exists():
            saved=np.load(path,mmap_mode='r')
            manifest['arrays'][name]=dict(shape=list(saved.shape),seconds=None,reused=True)
            del saved
            continue
        group = data['groups'][name]
        rows, positions = group['rows'], group['positions']
        width = model.args.hidden_size
        arr = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=(sum(map(len,positions)), width))
        offset, start = 0, time.time()
        for c in range(0,len(rows),batch):
            guard()
            h = prefix(model, [r['ids'] for r in rows[c:c+batch]], LAYERS[which])
            mx.eval(h)
            h = np.asarray(h.astype(mx.float32))
            chosen = np.concatenate([v[p] for v,p in zip(h, positions[c:c+batch])])
            arr[offset:offset+len(chosen)] = chosen
            offset += len(chosen)
            if c % (batch*20) == 0:
                print(f'{which}/{name}: {offset}/{len(arr)} states, {time.time()-start:.1f}s', flush=True)
            del h, chosen
            mx.clear_cache()
        # Independent row order is essential: unpaired alignment must not see paired indices.
        if name == which:
            order = np.random.default_rng(100 if which=='a' else 200).permutation(len(arr))
            shuffled = np.asarray(arr)[order]
            arr[:] = shuffled
            del shuffled
        arr.flush()
        manifest['arrays'][name] = dict(shape=list(arr.shape), seconds=time.time()-start)
        path.with_suffix('.done').write_text('complete\n')
        del arr
    del model
    gc.collect()
    mx.clear_cache()
    from .facts import extract_facts
    if not (out/f'{which}_facts.json').exists():
        if which=='b':
            from .paged import prepare_b
            prepare_b(out)
        else:
            model, tok = load_model(which, out)
            extract_facts(out,which,model,tok)
            del model
    write_json(out/f'{which}_manifest.json', manifest)
    gc.collect()
    mx.clear_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=['data','a','b'], required=True)
    p.add_argument('--model-b', type=Path, help='Existing local MLX Qwen3-14B checkpoint')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.model_b:
        write_json(args.out/'local_model_b.json', dict(path=str(args.model_b.resolve())))
    if args.stage == 'data': prepare_data(args.out)
    else: extract(args.out,args.stage)

if __name__ == '__main__': main()
