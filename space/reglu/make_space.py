"""Assemble the ternary-reglu static Space: the packed recurrent ReGLU toy run in the visitor's browser.

    uv run python space/reglu/make_space.py OUT [--push USER/NAME [--public]]

OUT gets space/reglu/static (the page, the Web Worker, toy.js, reglu_wasm.js / .wasm: sh space/reglu/build_wasm.sh
after a host.c or tfs/packed_reglu_fast.c change), README.md (the Space card), toy_data.json (the codebooks and the
train / held-out splits, from tfs/actor_mid_data.py) and weights/: the inline and token archives of
examples/weights/recurrent_reglu, unchanged, with their manifest (the page checks each archive's SHA-256 against it).

--push creates the Space (space_sdk="static", private unless --public) and replaces its files.
Python, not tern: the splits come from numpy's generators, and the upload is huggingface_hub's.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ternary.paths import ROOT  # noqa: E402

WEIGHTS = ROOT / 'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights; _ensure_weights(WEIGHTS)   # fetched from Hugging Face when missing
MODES = ('inline', 'token')


def toy_data():
    from tfs import actor_mid_data as D
    from tfs.mid_skill_data import cases as arithmetic_cases
    train, test, ood = arithmetic_cases()
    trained, tests = D.cases()
    return dict(
        books=D.BOOKS.tolist(),
        # (a, b, book) operand pairs of the leaf / delegate / nested / deep curricula
        train_pairs=sorted({(a, b) for a, b, _ in train}), test_pairs=sorted({(a, b) for a, b, _ in test}),
        ood_pairs=sorted({(a, b) for a, b, _ in ood}),
        train_chains=sorted({tuple(c[1:]) for c in trained if c[0] == 'chain'}),
        test_tasks={k: [list(c) for c in v] for k, v in tests.items()},
        capacity=160, seq=D.SEQ)


def assemble(out):
    out = Path(out)
    for f in ('reglu_wasm.js', 'reglu_wasm.wasm'):
        if not (HERE / 'static' / f).exists():
            sys.exit(f'space/reglu/static/{f} missing: run sh space/reglu/build_wasm.sh')
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(HERE / 'static', out)
    shutil.copy(HERE / 'README.md', out / 'README.md')
    (out / 'toy_data.json').write_text(json.dumps(toy_data()) + '\n')
    (out / 'weights').mkdir()
    manifest = json.loads((WEIGHTS / 'manifest.json').read_text())
    for mode in MODES:
        src = WEIGHTS / f'{mode}.npz'
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        if digest != manifest['artifacts'][mode]['sha256']:
            sys.exit(f'{src}: SHA-256 differs from the manifest')
        shutil.copy(src, out / 'weights' / src.name)
    (out / 'weights' / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    total = sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
    print(f'{out}: {total:,} bytes')
    for f in sorted(out.rglob('*')):
        if f.is_file():
            print(f'  {f.relative_to(out)}  {f.stat().st_size:,}')


def push(out, repo, public):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type='space', space_sdk='static', private=not public, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type='space', folder_path=str(out), delete_patterns=['*'],
                      commit_message='ternary-reglu: the packed recurrent ReGLU toy in the browser')
    print(f'https://huggingface.co/spaces/{repo}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('--push', metavar='USER/NAME')
    p.add_argument('--public', action='store_true', help='--push: create the Space public')
    a = p.parse_args()
    assemble(a.out)
    if a.push:
        push(a.out, a.push, a.public)
