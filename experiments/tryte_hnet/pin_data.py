"""Hash experiment inputs without loading model tensors (offline tooling)."""
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


if __name__ == '__main__':
    result = {}
    for arg in sys.argv[1:]:
        path = Path(arg)
        files = sorted(path.glob('*.npy')) + sorted(path.glob('*.txt')) if path.is_dir() else [path]
        result[str(path.resolve())] = {f.name: {'bytes': f.stat().st_size, 'sha256': digest(f)} for f in files}
    print(json.dumps(result, indent=2))
