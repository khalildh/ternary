"""Offline process/HF-tokenizer harness; window selection is implemented in Tern.

Build a pinned retention suite, never a training directory. Python supplies
checkpoint/tokenizer metadata, runs the native selector, and independently checks
the exported bytes and source-document hashes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# Support both `python -m scripts.stage1_language_retention` and direct invocation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tokenizers import Tokenizer

from tern.compiler import build
from ternary.paths import ROOT
from ternary.tokens import Tokenizer as ChatTokenizer, build_prompt

PROMPTS = [
    "Write two sentences about a fox finding a lost key.",
    "Explain why the Moon seems to change shape.",
    "What is the difference between a list and a map in programming?",
    "Explain recursion with a short example.",
    "Describe how rain forms.",
    "Rewrite this sentence more clearly: The box that was red was put by me on the shelf.",
    "Give two polite ways to decline an invitation.",
    "Translate 'The train arrives tomorrow morning.' into Spanish.",
]


def generation_prompts(tokenizer):
    chat = ChatTokenizer(tokenizer)
    return [dict(id=f"language_{i}", prompt=prompt,
                 prefix=build_prompt(chat, [dict(role="user", content=prompt)])[0],
                 framing="ternary.tokens.build_prompt/chat-v1",
                 max_new_tokens=96, temperature=0, seed=0)
            for i, prompt in enumerate(PROMPTS)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(corpus, previous_valid, tokenizer, output):
    corpus, previous_valid, tokenizer, output = [Path(p).resolve() for p in
                                                 (corpus, previous_valid, tokenizer, output)]
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    source = ROOT / "examples/seal_language_retention.tern"
    binary = output / "selector"
    build(source.read_text(), binary, source)
    (output / "empty_exclusions.txt").write_text("")
    env = {**os.environ, "TERN_NO_GPU": "1", "TERN_DEVICE": "cpu", "TERN_GC_MAX_MB": "256"}

    def run(arguments, log):
        result = subprocess.run([str(binary), *map(str, arguments)], capture_output=True,
                                text=True, timeout=120, cwd=ROOT, env=env)
        log.write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(log.read_text()[-3000:])

    run([previous_valid, output / "empty_exclusions.txt", output / "previous_validation", "previous", 512,
         "hashes_only"], output / "previous_validation.log")
    excluded_file = output / "previous_validation/document_hashes.txt"
    excluded = set(excluded_file.read_text().splitlines())
    metadata = json.loads((corpus / "meta.json").read_text())
    assert metadata["dtype"] == "uint32" and metadata["vocab_size"] == 177147
    base = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    expanded = Tokenizer.from_file(str(tokenizer))
    assert all(base.id_to_token(i) == expanded.id_to_token(i) for i in range(177147))
    selections, windows, documents = [], [], set()
    for name, filename in sorted(metadata["valid_files"].items()):
        stream = corpus / filename
        directory = output / name
        run([stream, excluded_file, directory, name, 512], output / (name + ".log"))
        selection = json.loads((directory / "selection.json").read_text())
        assert selection["source_sha256"] == sha(stream)
        data = np.load(directory / "windows.npy")
        assert data.dtype == np.int64 and data.ndim == 2 and data.shape[1] == 513
        assert data.shape[0] == min(8, selection["eligible_windows"])
        original = np.memmap(stream, dtype="<u4", mode="r")
        verified = {}
        for i, item in enumerate(selection["windows"]):
            lo, hi = item["document_token_span"]
            if (lo, hi) not in verified:
                verified[lo, hi] = hashlib.sha256(original[lo:hi].tobytes()).hexdigest()
            digest = verified[lo, hi]
            assert digest == item["document_sha256"] and digest not in excluded
            assert original[hi - 1] == 0
            start, stop = item["window_token_span"]
            np.testing.assert_array_equal(data[i], original[start:stop])
            documents.add(digest)
        weight = round(metadata["sources"][name]["target_share"] * 1000)
        first = sum(len(w) for w in windows)
        selections.append({**selection, "weight_per_mille": weight,
                           "flat_window_span": [first, first + len(data)],
                           "selection_sha256": sha(directory / "selection.json"),
                           "windows_sha256": sha(directory / "windows.npy")})
        windows.append(data)
        print(f"sealed {name}: {len(data)*512} targets, weight {weight}/1000", flush=True)
    assert sum(x["weight_per_mille"] for x in selections) == 1000
    np.save(output / "windows.npy", np.concatenate(windows))
    generations = generation_prompts(tokenizer)
    (output / "generation_prompts.json").write_text(json.dumps(generations, indent=2) + "\n")
    manifest = dict(version=1, purpose="sealed-language-retention-not-training",
                    framing="uint32-le-eot0-v1", document_hash_algorithm="SHA256 of original uint32 LE bytes including EOT",
                    selector_source_sha256=sha(source), selector_binary_sha256=sha(binary),
                    corpus_metadata_sha256=sha(corpus / "meta.json"),
                    base_tokenizer_sha256=sha(corpus / "tokenizer.json"), tokenizer_sha256=sha(tokenizer),
                    base_token_ids_verified=177147, previous_validation_sha256=sha(previous_valid),
                    excluded_hashes_sha256=sha(excluded_file), retention_document_hashes=sorted(documents),
                    windows_sha256=sha(output / "windows.npy"),
                    generation_prompt_sha256=sha(output / "generation_prompts.json"),
                    sequence=512, maximum_windows_per_source=8,
                    scored_targets=sum(len(w) * 512 for w in windows),
                    sources=selections, promotion_guard=dict(max_delta_from_start=0.03, max_delta_from_original=0.08),
                    metric="original grouped-head token CE, source target-share weighted; fixed per-source breakdown",
                    limitations=["retention of held-out corpus streams, not new pretraining knowledge",
                                 "only complete documents with at least 513 tokens are eligible; short documents are not scored",
                                 "sources with fewer than eight eligible windows use all available windows; source weights remain fixed",
                                 "generation prompts are fixed qualitative checks, not a frontier benchmark"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "SEALED.sha256").write_text(sha(output / "manifest.json") + "\n")
    print(json.dumps({"manifest": str(output / "manifest.json"), "sha256": sha(output / "manifest.json"),
                      "sources": len(selections), "targets": manifest["scored_targets"]}), flush=True)


def score(manifest, losses, output):
    """Offline metric accounting only; integer token losses are computed in Tern."""
    manifest, losses, output = map(Path, (manifest, losses, output))
    if output.exists():
        raise FileExistsError(output)
    pin = sha(manifest)
    assert (manifest.parent / "SEALED.sha256").read_text().strip() == pin
    m = json.loads(manifest.read_text())
    assert sha(manifest.parent / "windows.npy") == m["windows_sha256"]
    values = np.load(losses, allow_pickle=False)
    assert values.dtype == np.int64 and values.shape == (m["scored_targets"] // m["sequence"], m["sequence"])
    rows, weighted, covered = [], 0., 0
    for source in m["sources"]:
        lo, hi = source["flat_window_span"]
        assert lo == covered and hi > lo
        covered = hi
        part = values[lo:hi]
        total = int(part.sum())
        ce = total / 65536 / part.size
        rows.append(dict(source_id=source["source_id"], scored_targets=part.size,
                         weight_per_mille=source["weight_per_mille"], loss_sum_q16=total, ce=ce))
        weighted += ce * source["weight_per_mille"] / 1000
    assert covered == len(values) and sum(s["weight_per_mille"] for s in rows) == 1000
    report = dict(suite_sha256=pin, losses_sha256=sha(losses), scored_targets=values.size,
                  weighted_ce=weighted, unweighted_ce=float(values.mean()) / 65536,
                  minimum_token_loss_q16=int(values.min()), negative_token_losses=int((values < 0).sum()),
                  sources=rows)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--score":
        print(json.dumps(score(*sys.argv[2:])))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "previous_valid", "tokenizer", "output"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
