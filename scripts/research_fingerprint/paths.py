"""Where the experiment's inputs and outputs live (git-ignored places; override with the environment).

FP_MODEL  the HF repo loveofdoing/tern-int-hybrid-95m-tinystories (config.json, model.safetensors, tokenizer.json,
          inthybrid.py): fetch.py puts it in build/hf/tern-int-hybrid-95m-tinystories
FP_VALID  TinyStories-valid.txt (data/TinyStories-valid.txt)
FP_WORK   the pooled activations and MiniLM embeddings (*.npz, ~600 MB): build/fingerprint
RESULTS   the result tables (committed): scripts/research_fingerprint/results
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from ternary.paths import BUILD, DATA  # noqa: E402

MODEL = Path(os.environ.get("FP_MODEL", BUILD / "hf" / "tern-int-hybrid-95m-tinystories"))
VALID = Path(os.environ.get("FP_VALID", DATA / "TinyStories-valid.txt"))
WORK = Path(os.environ.get("FP_WORK", BUILD / "fingerprint"))
RESULTS = HERE / "results"


def load(name):
    """A cached .npz from WORK as a dict of arrays."""
    import numpy as np
    return dict(np.load(WORK / f"{name}.npz"))
