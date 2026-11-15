#!/usr/bin/env python3
"""Install the pinned official NumPy e-means reference into this virtualenv.

Faiss 1.16.0 supplies the compiled nearest-centroid search, but the e-means
Python module is not included in that release. The three official MIT-licensed
source files are fetched from a fixed Faiss commit and verified by SHA-256.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import faiss

REVISION = "ebab8f784c1d177129602269d5ad966c525fbdcb"
FILES = {
    "__init__.py": "ad196786de8eb8ab7a229908b86ad8548a72459ade95e9e9c3275943dd50bb78",
    "base.py": "bcffd7829ebfc25e1354308770b49e6f99d8566ba5e474a41a22e9ec414b17cd",
    "e_means.py": "b1710504fdbef21efdd33d8489a56f8e7fc6056182afbed3f355985302c2e77c",
}


def main():
    target = Path(faiss.__file__).parent / "contrib" / "e_means"
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        url = f"https://raw.githubusercontent.com/facebookresearch/faiss/{REVISION}/contrib/e_means/{name}"
        raw = urllib.request.urlopen(url, timeout=30).read()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != digest:
            raise RuntimeError(f"SHA-256 mismatch for {name}: {actual}")
        (target / name).write_bytes(raw)
    from faiss.contrib.e_means import NumpyEmeans
    print(f"Installed pinned official e-means reference: {NumpyEmeans.__name__}")


if __name__ == "__main__":
    main()
