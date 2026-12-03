"""The packed recurrent ReGLU archives (examples/weights/recurrent_reglu/*.npz) live on Hugging Face, not in git.

`ensure()` fetches any missing archive from the public model repo loveofdoing/ternary-recurrent-reglu into the
directory and checks it against manifest.json's SHA-256 (a mismatched file is refused, never used). Callers that load
the archives call it first; it is a no-op when the files are already there and correct.

    uv run python -m tfs.reglu_weights            # fetch inline.npz, token.npz and zero.npz
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "examples" / "weights" / "recurrent_reglu"
REPO = "loveofdoing/ternary-recurrent-reglu"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(directory, name, art, remote):
    path = Path(directory) / name
    if path.exists() and path.stat().st_size == art['bytes'] and _sha256(path) == art['sha256']:
        return path
    repo = remote.get('repo_id', REPO)
    filename = art.get('remote_file', name)
    try:
        from huggingface_hub import hf_hub_download
        got = hf_hub_download(repo, filename, repo_type='model', revision=remote.get('revision'))
    except Exception as e:
        raise RuntimeError(f'cannot fetch {filename} from {repo}: {e}') from e
    if Path(got).stat().st_size != art['bytes'] or _sha256(got) != art['sha256']:
        raise RuntimeError(f'{filename} from {repo} does not match manifest.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(got, path)
    return path


def ensure(directory=WEIGHTS, modes=None, *, manifest_path=None):
    """Make sure the archives of `modes` (default: every one in the manifest) are in `directory`, fetched and checked.
    Returns the directory. Raises RuntimeError when an archive cannot be fetched or does not match its SHA-256."""
    directory = Path(directory)
    manifest = json.loads(Path(manifest_path or directory / 'manifest.json').read_text())
    for mode, art in manifest["artifacts"].items():
        if modes is not None and mode not in modes:
            continue
        _fetch(directory, art['file'], art, manifest.get('huggingface', {}))
    return directory


def ensure_provenance(directory=ROOT/'build/reglu_lens', modes=None):
    """Fetch the sidecars pinned to the current shipped programs."""
    manifest = json.loads((WEIGHTS/'manifest.json').read_text())
    for mode, art in manifest['artifacts'].items():
        if modes is not None and mode not in modes:
            continue
        for name, info in art['provenance'].items():
            _fetch(Path(directory)/mode, name, info, manifest['huggingface'])
    return Path(directory)


def _arguments(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modes', nargs='*', metavar='{inline,token,zero}')
    parser.add_argument('--legacy40', action='store_true')
    parser.add_argument('--provenance', action='store_true')
    args = parser.parse_args(argv)
    if any(m not in ('inline','token','zero') for m in args.modes):
        parser.error('modes must be inline, token or zero')
    if args.legacy40 and args.provenance:
        parser.error('--provenance selects the current release; historical provenance must be rebuilt explicitly')
    return args


if __name__ == "__main__":
    args = _arguments()
    if args.legacy40:
        print(ensure(ROOT/'build/reglu_round40', modes=args.modes or None,
                     manifest_path=WEIGHTS/'manifest-round40.json'))
    else:
        print(ensure(modes=args.modes or None))
        if args.provenance:
            print(ensure_provenance(modes=args.modes or None))
