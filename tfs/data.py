"""Offline token-file writers for skill/actor datasets, preserving wide token IDs.

The corpus reader/trainer already support uint32. These wrappers keep every token
split in one directory at the same width, including when a later split first uses
an ID above65535. They also preserve dtype metadata when a builder adds its stats.
"""

import json
from pathlib import Path

import numpy as np

from ternary import corpus


def _meta(directory):
    p = Path(directory) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def write_meta(directory, metadata):
    """Merge builder stats without dropping the token-file format contract."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prior = _meta(directory)
    result = {**prior, **metadata}
    for key in ("dtype", "token_files"):
        if key in prior:
            result[key] = prior[key]
    (directory / "meta.json").write_text(json.dumps(result, indent=1) + "\n")


def write_tokens(path, ids, vocabulary=None):
    """Write tokens with checked IDs; choose uint32 when required by IDs/vocabulary.

    Existing uint16 splits are widened together before changing directory metadata.
    Masks and image sidecars are never reinterpreted as token files.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(ids)
    if a.size and (not np.issubdtype(a.dtype, np.integer) or int(a.min()) < 0 or int(a.max()) > 0xFFFFFFFF):
        raise ValueError("token IDs must be integers in0..4294967295")
    meta = _meta(path.parent)
    old = meta.get("dtype", "uint16")
    if old not in ("uint16", "uint32"):
        raise ValueError(f"skill dataset writer cannot change {old} token storage")
    wide = old == "uint32" or (a.size and int(a.max()) > 65535) or (vocabulary is not None and vocabulary > 65536)
    dtype = "uint32" if wide else "uint16"
    known = set(meta.get("token_files", []))
    known.update(p.name for p in path.parent.glob("*.bin") if p.name in ("train.bin", "valid.bin", "eval.bin"))
    if dtype != old:
        for name in sorted(known - {path.name}):
            p = path.parent / name
            if p.exists():
                values = np.fromfile(p, dtype=old)
                temporary = p.with_suffix(p.suffix + ".widen")
                values.astype(np.uint32).tofile(temporary)
                temporary.replace(p)
    a.astype(dtype).tofile(path)
    known.add(path.name)
    # Width migration is the one operation allowed to replace the format,
    # after every affected file has been rewritten.
    meta.update(dtype=dtype, token_files=sorted(known))
    (path.parent / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def read_tokens(path):
    return corpus.read_tokens(path)
