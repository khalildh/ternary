"""Seal assistant-only validation and account for native Tern integer losses."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tokenizers import Tokenizer
from phase0.sft_data import chat_mask
from scripts.stage1_assistant_replay import sha
from tern.compiler import build
from ternary.paths import ROOT


def prepare(corpus, tokenizer, replay, output):
    corpus, tokenizer, replay, output = map(lambda p: Path(p).resolve(), (corpus, tokenizer, replay, output))
    if output.exists():
        raise FileExistsError(output)
    replay_pin = sha(replay)
    assert (replay.parent / "SEALED.sha256").read_text().strip() == replay_pin
    rm = json.loads(replay.read_text())
    assert sha(tokenizer) == rm["tokenizer_sha256"]
    base, expanded = Tokenizer.from_file(str(corpus / "tokenizer.json")), Tokenizer.from_file(str(tokenizer))
    assert all(base.id_to_token(i) == expanded.id_to_token(i) for i in range(177147))
    output.mkdir(parents=True)
    source = ROOT / "examples/seal_assistant_validation.tern"
    binary = output / "selector"
    build(source.read_text(), binary, source)
    p = subprocess.run([str(binary), str(corpus / "valid.bin"), str(output), "128"], cwd=ROOT,
                       env={**os.environ, "TERN_NO_GPU": "1", "TERN_DEVICE": "cpu", "TERN_GC_MAX_MB": "256"},
                       capture_output=True, text=True, timeout=120)
    (output / "selection.log").write_text(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError((p.stdout + p.stderr)[-3000:])
    m = json.loads((output / "manifest.json").read_text())
    assert m["training_forbidden"] and m["source_sha256"] == sha(corpus / "valid.bin")
    windows, masks = np.load(output / "windows.npy"), np.load(output / "target_mask.npy")
    assert windows.dtype == masks.dtype == np.int64 and windows.shape == masks.shape == (m["selected_documents"], 513)
    original = np.memmap(corpus / "valid.bin", dtype="<u4", mode="r")
    for i, d in enumerate(m["documents"]):
        lo, hi = d["document_token_span"]
        raw = original[lo:hi]
        assert d["document_sha256"] == hashlib.sha256(raw.tobytes()).hexdigest()
        kept = min(len(raw), 512)
        assert windows[i, 0] == masks[i, 0] == 0
        np.testing.assert_array_equal(windows[i, 1:kept+1], raw[:kept])
        np.testing.assert_array_equal(masks[i, 1:kept+1], chat_mask(raw)[:kept])
        assert not windows[i, kept+1:].any() and not masks[i, kept+1:].any()
    assert int(masks[:, 1:].sum()) == m["supervised_targets"]
    lineage = replay.parent / "accepted_documents.jsonl"
    assert sha(lineage) == rm["accepted_documents_sha256"]
    train_hashes = {json.loads(line)["document_sha256"] for line in lineage.read_text().splitlines()}
    val_hashes = {d["document_sha256"] for d in m["documents"]}
    assert not train_hashes & val_hashes
    m.update(tokenizer_sha256=sha(tokenizer), base_tokenizer_sha256=sha(corpus / "tokenizer.json"),
             replay_manifest_sha256=replay_pin, whole_document_overlap_with_replay=0,
             windows_sha256=sha(output / "windows.npy"), target_mask_sha256=sha(output / "target_mask.npy"),
             selector_source_sha256=sha(source), selector_binary_sha256=sha(binary),
             role_mask_source_sha256=sha(ROOT / "examples/assistant_replay_mask.tern"),
             evaluation_document_hashes=sorted(val_hashes),
             limitations=["assistant-target likelihood, not a factual correctness or instruction-success score",
                          "only first512 source tokens visible after explicit BOS; longer answers truncated",
                          "tail padding fully masked; no score is assigned to padding",
                          "validation only: exclude complete selected documents from every training mixture"])
    (output / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    (output / "SEALED.sha256").write_text(sha(output / "manifest.json") + "\n")
    print(json.dumps(dict(manifest=str(output / "manifest.json"), sha256=sha(output / "manifest.json"),
                          documents=m["selected_documents"], supervised_targets=m["supervised_targets"])), flush=True)


def score(manifest, losses, output):
    manifest, losses, output = map(Path, (manifest, losses, output))
    if output.exists():
        raise FileExistsError(output)
    pin = sha(manifest)
    assert (manifest.parent / "SEALED.sha256").read_text().strip() == pin
    m = json.loads(manifest.read_text())
    assert m["training_forbidden"]
    assert sha(manifest.parent / "target_mask.npy") == m["target_mask_sha256"]
    assert sha(manifest.parent / "windows.npy") == m["windows_sha256"]
    mask = np.load(manifest.parent / "target_mask.npy")[:, 1:].astype(bool)
    values = np.load(losses)
    assert values.dtype == np.int64 and values.shape == mask.shape
    assert int(mask.sum()) == m["supervised_targets"] and not values[~mask].any()
    total = int(values[mask].sum())
    report = dict(suite_sha256=pin, losses_sha256=sha(losses), scored_targets=int(mask.sum()),
                  loss_sum_q16=total, assistant_ce=total / 65536 / int(mask.sum()),
                  per_document_loss_sum_q16=values.sum(axis=1).tolist(),
                  per_document_targets=mask.sum(axis=1).tolist())
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--score":
        result = score(*sys.argv[2:])
        print(json.dumps({k: result[k] for k in ("suite_sha256", "scored_targets", "assistant_ce")}))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("corpus", "tokenizer", "replay", "output"):
            parser.add_argument(name, type=Path)
        prepare(**vars(parser.parse_args()))
