"""Serialize language replay selected by the existing native Tern jobdata tool.

The original corpus masks are retained. Used token IDs must have exactly the
same spellings in the corpus and M5c tokenizers. Evaluation windows are assigned
to disjoint halves of the original validation stream; they are never training.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from crowd import agent_package as P


def generate(package, corpus, tool, output, train=512, evaluation=32, seq=128):
    package, corpus, output = Path(package), Path(corpus), Path(output)
    manifest = P.check_package(package)
    output.mkdir(parents=True, exist_ok=False)
    source_tok = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    target_tok = Tokenizer.from_file(str(package / "tokenizer.json"))
    metadata = json.loads((corpus / "meta.json").read_text())
    P._require(metadata["dtype"] == "uint32", "language import requires the pinned uint32 corpus")
    proof = dict(corpus_meta_sha256=P.J.file_sha(corpus / "meta.json"),
                 corpus_tokenizer_sha256=P.J.file_sha(corpus / "tokenizer.json"),
                 target_tokenizer_sha256=manifest["files"]["tokenizer.json"]["sha256"],
                 tool_sha256=P.J.file_sha(tool), implementation_sha256=P.J.file_sha(__file__),
                 policy="native random windows; original masks; disjoint validation half-ranges")
    rows, observed = [], set()
    split_counts = dict(train=0, valid=0, heldout=0)
    used_ranges = {"valid": [], "heldout": []}
    for source_split, count, seed in (("train", train * 2, 271127), ("valid", evaluation * 8, 371127)):
        path = corpus / (source_split + ".bin")
        selected = output / ("selected-" + source_split)
        P.J.run([tool, "jobdata", path, selected, count, seq, seed, corpus / "valid.bin", seq], threads=1)
        tokens = np.fromfile(selected / "train.bin", np.uint32).reshape(count, seq + 1)
        masks = np.fromfile(selected / "train.mask.bin", np.uint8).reshape(count, seq + 1)
        offsets = [int(x) for x in (selected / "windows.txt").read_text().split()[3:]]
        P._require(len(offsets) == count, "native window provenance differs")
        midpoint = path.stat().st_size // 8
        for ids, mask, offset in zip(tokens, masks, offsets, strict=True):
            if not np.any(mask[1:]) or source_split == "train" and split_counts["train"] >= train:
                continue
            split = source_split
            if source_split == "valid":
                if offset < midpoint < offset + seq + 1:
                    continue
                split = "valid" if offset < midpoint else "heldout"
                if split_counts[split] >= evaluation:
                    continue
                if any(offset < end and start < offset + seq + 1 for start, end in used_ranges[split]):
                    continue
                used_ranges[split].append((offset, offset + seq + 1))
            values = ids.astype(np.int64).tolist()
            loss = mask.astype(np.int64).tolist()
            P._require(all(x in (0, 1) for x in loss), "invalid language mask")
            loss[0] = 0
            content = P.digest(values)
            P._require(content not in observed, "duplicate language window across imported splits")
            observed.add(content)
            for token in set(values):
                P._require(token < manifest["vocab_size"] and source_tok.id_to_token(token) is not None and
                           source_tok.id_to_token(token) == target_tok.id_to_token(token),
                           "language token meaning differs: " + str(token))
            provenance = dict(**proof, source_file=source_split + ".bin", offset=offset,
                              length=seq + 1, token_sha256=content, source_mask_sha256=P.digest(mask.astype(np.int64).tolist()))
            identity = P.digest(provenance)
            record = dict(trace_id=identity, run_id=identity, split=split, family="language.replay", language="en",
                          package_id=manifest["package_id"], tokenizer_sha256=proof["target_tokenizer_sha256"],
                          abi_sha256=P.digest(manifest["capabilities"]), split_provenance_sha256=identity,
                          token_ids=values, loss_mask=loss, origins=["policy" if x else "prompt" for x in loss])
            rows.append(dict(record=record, provenance=provenance))
            split_counts[split] += 1
    P._require(split_counts == dict(train=train, valid=evaluation, heldout=evaluation), "incomplete language splits")
    (output / "records.json").write_bytes(P.canonical(rows) + b"\n")
    report = dict(package_id=manifest["package_id"], splits=split_counts, context=seq + 1,
                  proof=proof, evidence_class="fixture", token_identity_checked=True,
                  scope="serialized language windows, not a language-quality result")
    (output / "report.json").write_bytes(P.canonical(report) + b"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "corpus", "tool", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    generate(a.package, a.corpus, a.tool, a.output)
