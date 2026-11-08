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


def validate_dataset(directory, vocabulary, *, padding=(), provenance=None,
                     require_disjoint=True, splits=("train", "valid")):
    """Validate token/mask contract and write a content-addressed dataset manifest.

    Documents are delimited by token0 (the repo's BOS/document separator).
    Exact duplicate documents across splits are rejected when require_disjoint;
    repeated documents within a split are recorded. Hashes cover stored bytes,
    tokenizer and metadata. This reads token arrays via memmap, not a Python list.
    """
    import hashlib
    directory = Path(directory)
    meta = _meta(directory)
    dtype = meta.get("dtype", "uint16")
    if dtype not in ("uint16", "uint32"):
        raise ValueError("unsupported token storage")
    if vocabulary > 65536 and dtype != "uint32":
        raise ValueError("full vocabulary datasets must explicitly use uint32")
    pads = np.asarray(padding, np.int64)
    seen, info = {}, {}

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    for split in splits:
        path, mp = directory / f"{split}.bin", directory / f"{split}.mask.bin"
        if not path.exists() or not mp.exists():
            raise ValueError(f"{split}: missing token or mask file")
        if not path.stat().st_size or path.stat().st_size % np.dtype(dtype).itemsize:
            raise ValueError(f"{split}: empty or misaligned token file")
        ids = np.memmap(path, dtype=dtype, mode="r")
        if mp.stat().st_size != len(ids):
            raise ValueError(f"{split}: mask length differs from token count")
        masks = np.memmap(mp, dtype=np.uint8, mode="r")
        trained = 0
        for i in range(0, len(ids), 1024 * 1024):
            chunk, mask = ids[i:i + 1024 * 1024], masks[i:i + 1024 * 1024]
            if int(chunk.max()) >= vocabulary:
                raise ValueError(f"{split}: token outside vocabulary")
            if pads.size and np.isin(chunk, pads).any():
                raise ValueError(f"{split}: padding token in dataset")
            if (mask > 1).any():
                raise ValueError(f"{split}: nonbinary supervision mask")
            trained += int(mask.sum())
        if trained == 0:
            raise ValueError(f"{split}: no supervised target")
        starts = np.flatnonzero(ids == 0)
        starts = np.unique(np.r_[0, starts, len(ids)])
        documents, repeated, overlap = set(), 0, set()
        for lo, hi in zip(starts[:-1], starts[1:]):
            if hi - lo <= 1:
                continue
            h = hashlib.sha256(ids[lo:hi].tobytes()).hexdigest()
            repeated += int(h in documents)
            documents.add(h)
            if h in seen:
                overlap.add(seen[h])
        if overlap and require_disjoint:
            raise ValueError(f"{split}: exact document leakage from {sorted(overlap)}")
        for h in documents:
            seen.setdefault(h, split)
        info[split] = dict(tokens=len(ids), supervised_tokens=trained,
                           unique_documents=len(documents), repeated_documents=repeated,
                           overlaps_with=sorted(overlap), tokens_sha256=digest(path), mask_sha256=digest(mp))
    tj = directory / "tokenizer.json"
    manifest = dict(version=1, vocabulary=int(vocabulary), dtype=dtype,
                    tokenizer_sha256=digest(tj) if tj.exists() else None,
                    meta_sha256=digest(directory / "meta.json"), splits=info,
                    provenance=provenance or {})
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
