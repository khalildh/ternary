"""Offline append-only skill preparation for an already trained native checkpoint.

This grows learned tensors without mixing another model's weights, keeps every
old token ID, and recompiles all fixed skill circuits at the final vocabulary.
Python supplies the existing checkpoint/tokenizer preparation and export glue;
skill execution remains in Tern. Normalized token probabilities can change.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from grow import core as G
from . import actor_v2 as A2
from . import tools as TL
from .checkpoint import grow_vocabulary, vocabulary_shape


def extend(source, output, *, kinds, configs=None, seed=0, log=print):
    source, output = Path(source).resolve(), Path(output).resolve()
    cfg = G.load_cfg(str(source))
    metadata = json.loads((source / "tools.json").read_text())
    if metadata["V"] != cfg.V:
        raise ValueError("source skill manifest and checkpoint vocabulary differ")
    # Check the complete source-reference chain before copying or exporting.
    weight_source = TL.weight_source(source, metadata)
    kinds = list(kinds)
    have = {entry["kind"] for entry in metadata["tools"]}
    if not kinds or len(kinds) != len(set(kinds)) or have.intersection(kinds):
        raise ValueError("append distinct new skill kinds; existing skills cannot be silently replaced")
    old_padding = G.run_file(str(source), "padding.npy")
    padding = np.load(old_padding).tolist() if old_padding else metadata.get("padding", [])
    if padding != metadata.get("padding", []):
        raise ValueError("source checkpoint and skill padding differ")
    planned = TL.Toolset.plan(metadata["v0"], kinds, configs=configs,
                              have=metadata["tools"], start=cfg.V, padding=padding)
    actual, _ = vocabulary_shape(cfg, planned.requested_v)
    final_padding = [*padding, *range(planned.requested_v, actual)]
    final = TL.Toolset.plan(metadata["v0"], [], have=planned.meta()["tools"],
                           start=actual, padding=final_padding)
    names = {tool.lo + i: name for tool in planned.blocks()
             for i, name in enumerate(tool.tokens()) if tool.lo + i >= cfg.V}
    tokens = [names[i] for i in range(cfg.V, planned.requested_v)]
    actor_path = source / "actor_v2.json"
    actor = None
    if actor_path.exists():
        actor = json.loads(actor_path.read_text())
        A2.layout_of(source)  # Reject a different actor ABI rather than rewriting it.
        if actor["checkpoint_v"] != cfg.V:
            raise ValueError("source actor manifest and checkpoint vocabulary differ")
    growth = grow_vocabulary(source, output, planned.requested_v, seed=seed, tokens=tokens)
    assert growth.actual_v == final.V
    # A borrowed bundle has the old schema. The new directory receives complete
    # exports, so keeping this reference would incorrectly redirect its loader.
    borrowed = output / "native_bundle.json"
    if borrowed.exists():
        borrowed.unlink()
    final.export(output, log=log)
    if actor is not None:
        # Preserve the source ABI's advertised/unsupported actions and evidence.
        # Vocabulary growth is not proof of newly implemented or learned actions.
        actor.update(checkpoint_v=actual, padding_ids=final_padding)
        (output / "actor_v2.json").write_text(json.dumps(actor, indent=2) + "\n")
        legacy = json.loads((source / "act.json").read_text())
        legacy["checkpoint_v"] = actual
        (output / "act.json").write_text(json.dumps(legacy, indent=2) + "\n")
        A2.descriptor_table(final, Tokenizer.from_file(str(output / "tokenizer.json")),
                            output / "actor_descriptors")
    provenance = dict(version=1, operation="append-native-skills", source=str(source),
                      source_weights=str(weight_source), seed=seed, old_v=cfg.V,
                      requested_v=planned.requested_v, actual_v=actual,
                      added_kinds=kinds, old_token_ids_preserved=True,
                      donor_model_weights_used=False, new_skills_policy_trained=False,
                      source_tools_sha256=hashlib.sha256((source / "tools.json").read_bytes()).hexdigest(),
                      tools_sha256=hashlib.sha256((output / "tools.json").read_bytes()).hexdigest())
    (output / "native_extension.json").write_text(json.dumps(provenance, indent=2) + "\n")
    original = source / "native_preparation.json"
    parent = json.loads(original.read_text()) if original.exists() else None
    preparation = dict(version=1, source=str(source), seed=seed, vocabulary=actual,
                       requested_v=planned.requested_v, padding_ids=final_padding,
                       components=[tool.kind for tool in final.tools], tools=final.meta(),
                       actor_protocol_version=actor["version"] if actor else None,
                       actor_layout=actor, trained=False, extension=provenance,
                       parent_preparation=parent)
    (output / "native_preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tools", required=True)
    parser.add_argument("--configs", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    extend(args.source, args.output, kinds=args.tools.split(","),
           configs=json.loads(args.configs.read_text()), seed=args.seed)


if __name__ == "__main__":
    main()
