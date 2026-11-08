"""Offline compilation of native-v2 actor artifacts, not a host actor scheduler."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from grow import core as G
from ternary.paths import ROOT
from .actor_artifact import normalize
from .actor_v2 import descriptor_table, layout_of, provenance
from .tools import Toolset


def build(step, out, bos=0, max_reply=128):
    step, out = Path(step), Path(out)
    layout = layout_of(step)
    if not 0 <= bos < layout.v0:
        raise ValueError("BOS must be an original model/skill token")
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_file = G.run_file(str(step), "tokenizer.json")
    if tokenizer_file is None:
        raise ValueError("native actor descriptors require a tokenizer")
    table = descriptor_table(Toolset.load(step), Tokenizer.from_file(str(tokenizer_file)), out,
                             page_tokens=max_reply - 3)
    exporters = {
        "system": [layout.actors, layout.inbox, layout.v0, 8, 2, table["page_count"]],
        "reply": [layout.actors, layout.inbox, layout.v0, out / "descriptor_pages.npy", max_reply],
        "bootstrap": [layout.actors, layout.inbox, bos],
    }
    hashes = {}
    for kind, args in exporters.items():
        directory = out / (kind + "_wire")
        directory.mkdir(exist_ok=True)
        result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / f"examples/wire/actor_{kind}_export.tern"),
                                 str(directory), *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        normalize(directory, out / (kind + ".npy"))
        hashes[kind] = hashlib.sha256((out / (kind + ".npy")).read_bytes()).hexdigest()
    state_cells = 8 + layout.actors * (15 + 3 * layout.inbox + 7)
    np.save(out / "native_config.npy", np.array([2, layout.actors, layout.inbox, 1024, bos, state_cells, max_reply], np.int64))
    identity = provenance(layout, graph_hash=hashes["system"], descriptor_hash=table["tokens_sha256"],
                          tokenizer_hash=hashlib.sha256(Path(tokenizer_file).read_bytes()).hexdigest(),
                          backend="native-tern-metal")
    manifest = {**identity, "graphs": hashes, "context": 1024, "max_reply": max_reply,
                "descriptor_pages": table["page_count"], "decoder_binding": "host descriptor index; GPU model and state",
                "trained": json.loads((step / "actor_v2.json").read_text()).get("trained", False)}
    (out / "native_actor.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step")
    parser.add_argument("out")
    parser.add_argument("--bos", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(build(args.step, args.out, args.bos), indent=2))


if __name__ == "__main__":
    main()
