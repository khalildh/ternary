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


def ensure(directory=WEIGHTS, modes=None):
    """Make sure the archives of `modes` (default: every one in the manifest) are in `directory`, fetched and checked.
    Returns the directory. Raises RuntimeError when an archive cannot be fetched or does not match its SHA-256."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    for mode, art in manifest["artifacts"].items():
        if modes is not None and mode not in modes:
            continue
        path = directory / art["file"]
        if path.exists() and path.stat().st_size == art["bytes"] and _sha256(path) == art["sha256"]:
            continue
        try:
            from huggingface_hub import hf_hub_download
            got = hf_hub_download(REPO, art["file"], repo_type="model")
        except Exception as e:   # no network, no huggingface_hub, ...
            raise RuntimeError(f"cannot fetch {art['file']} from {REPO}: {e}") from e
        if _sha256(got) != art["sha256"]:
            raise RuntimeError(f"{art['file']} from {REPO} does not match manifest.json's SHA-256")
        shutil.copyfile(got, path)
    return directory


if __name__ == "__main__":
    print(ensure(modes=sys.argv[1:] or None))
