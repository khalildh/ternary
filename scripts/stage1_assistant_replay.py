"""Offline HF tokenization/provenance and independent checks for Tern chat replay.

Only the Tern builder selects eligible documents and generates assistant masks.
No model training is launched. Source text must be an existing EOT-framed train file.
"""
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
from tern.compiler import build
from ternary.paths import ROOT

EOT = b"<|endoftext|>"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def whole_documents(path, offset, byte_budget):
    with path.open("rb") as f:
        f.seek(offset)
        pending, start, discarded = b"", offset, offset == 0
        while start < offset + byte_budget:
            chunk = f.read(65536)
            if not chunk:
                return
            pending += chunk
            while EOT in pending:
                i = pending.index(EOT) + len(EOT)
                document, pending = pending[:i], pending[i:]
                lo, start = start, start + i
                if discarded:
                    yield lo, start, document
                discarded = True
                if start >= offset + byte_budget:
                    return
            if len(pending) > 1024 * 1024:
                raise ValueError("source document exceeds one MiB bound")


def prepare(source, corpus, tokenizer, retention, output, offset=200 * 1024 * 1024,
            source_bytes=12 * 1024 * 1024, max_tokens=2_000_000):
    source, corpus, tokenizer, retention, output = map(lambda x: Path(x).resolve(),
                                                     (source, corpus, tokenizer, retention, output))
    if output.exists():
        raise FileExistsError(output)
    assert 0 <= offset < source.stat().st_size and 0 < source_bytes <= 32 * 1024 * 1024
    assert 0 < max_tokens <= 4_194_304
    retention_sha = sha(retention)
    assert (retention.parent / "SEALED.sha256").read_text().strip() == retention_sha
    rm = json.loads(retention.read_text())
    assert sha(tokenizer) == rm["tokenizer_sha256"]
    base = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    expanded = Tokenizer.from_file(str(tokenizer))
    assert base.get_vocab_size() == 177147
    assert all(base.id_to_token(i) == expanded.id_to_token(i) for i in range(177147))
    output.mkdir(parents=True)
    env = {**os.environ, "TERN_NO_GPU": "1", "TERN_DEVICE": "cpu", "TERN_GC_MAX_MB": "256"}

    def compile_program(name):
        path = ROOT / f"examples/{name}.tern"
        binary = output / name
        build(path.read_text(), binary, path)
        return binary

    def run(binary, arguments, log):
        p = subprocess.run([str(binary), *map(str, arguments)], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=120)
        (output / log).write_text(p.stdout + p.stderr)
        if p.returncode:
            raise RuntimeError((p.stdout + p.stderr)[-3000:])

    (output / "empty.txt").write_text("")
    selector = compile_program("seal_language_retention")
    run(selector, [corpus / "valid.bin", output / "empty.txt", output / "all_validation",
                   "all_original_validation", 512, "hashes_only"], "validation.log")
    excluded = set((output / "all_validation/document_hashes.txt").read_text().splitlines())
    excluded.update(rm["retention_document_hashes"])
    (output / "excluded_hashes.txt").write_text("\n".join(sorted(excluded)) + "\n")
    prompts = json.loads((retention.parent / "generation_prompts.json").read_text())
    assert sha(retention.parent / "generation_prompts.json") == rm["generation_prompt_sha256"]
    phrases = [base.encode(space + p["prompt"], add_special_tokens=False).ids
               for p in prompts for space in ("", " ")]
    lengths = np.array(list(map(len, phrases)), dtype=np.int64)
    padded = np.zeros((len(phrases), int(lengths.max())), dtype=np.int64)
    for i, p in enumerate(phrases):
        padded[i, :len(p)] = p
    np.save(output / "phrases.npy", padded)
    np.save(output / "lengths.npy", lengths)
    documents, token_count = {}, 0
    with (output / "input.bin").open("wb") as f, (output / "input_documents.jsonl").open("w") as lineage:
        for lo, hi, raw in whole_documents(source, offset, source_bytes):
            ids = base.encode(raw.decode("utf-8"), add_special_tokens=False).ids
            assert ids and ids[-1] == 0 and ids.count(0) == 1
            if len(documents) >= 10000 or token_count + len(ids) > 4_194_304:
                break
            row = dict(raw_byte_span=[lo, hi], raw_sha256=hashlib.sha256(raw).hexdigest(),
                       input_token_span=[token_count, token_count + len(ids)])
            documents[token_count] = row
            lineage.write(json.dumps(row) + "\n")
            np.array(ids, dtype="<u4").tofile(f)
            token_count += len(ids)
    builder = compile_program("build_assistant_replay")
    run(builder, [output / "input.bin", output / "excluded_hashes.txt", output / "phrases.npy",
                  output / "lengths.npy", output / "corpus", max_tokens], "builder.log")
    inputs = np.memmap(output / "input.bin", dtype="<u4", mode="r")
    tokens = np.memmap(output / "corpus/train.bin", dtype="<u4", mode="r")
    masks = np.memmap(output / "corpus/train.mask.bin", dtype="u1", mode="r")
    rows, supervised, cursor = [], 0, 0
    for row in map(json.loads, (output / "corpus/documents.jsonl").read_text().splitlines()):
        lo, hi = row["input_token_span"]
        start, stop = row["output_token_span"]
        assert start == cursor
        cursor = stop
        doc = inputs[lo:hi]
        digest = hashlib.sha256(doc.tobytes()).hexdigest()
        assert digest == row["document_sha256"] and digest not in excluded
        np.testing.assert_array_equal(tokens[start:stop], doc)
        np.testing.assert_array_equal(masks[start:stop], chat_mask(doc))
        supervised += int(masks[start:stop].sum())
        rows.append({**row, **documents[lo]})
    meta = json.loads((output / "corpus/meta.json").read_text())
    assert cursor == len(tokens) == len(masks) == meta["train_tokens"]
    assert supervised == meta["supervised_tokens"]
    (output / "accepted_documents.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = dict(version=1, purpose="assistant-role-chat-replay-not-a-quality-guarantee",
                    source_path=str(source), source_sha256=sha(source), source_byte_offset=offset,
                    source_byte_budget=source_bytes, candidate_documents=len(documents), candidate_tokens=token_count,
                    corpus_metadata_sha256=sha(corpus / "meta.json"), base_tokenizer_sha256=sha(corpus / "tokenizer.json"),
                    tokenizer_sha256=sha(tokenizer), base_token_ids_verified=177147,
                    retention_manifest_sha256=retention_sha, generation_prompt_sha256=rm["generation_prompt_sha256"],
                    excluded_documents=len(excluded), excluded_hashes_sha256=sha(output / "excluded_hashes.txt"),
                    train_tokens=len(tokens), supervised_tokens=supervised, documents=len(rows),
                    train_sha256=sha(output / "corpus/train.bin"), mask_sha256=sha(output / "corpus/train.mask.bin"),
                    accepted_documents_sha256=sha(output / "accepted_documents.jsonl"),
                    builder_sha256=sha(builder), builder_source_sha256=sha(ROOT / "examples/build_assistant_replay.tern"),
                    role_mask_source_sha256=sha(ROOT / "examples/assistant_replay_mask.tern"),
                    mask="assistant content and closing END only; roles/user/system/EOT excluded",
                    framing="original role-marked chat bytes, no inserted prefix spaces or altered text",
                    limitations=["replay examples, not independently verified factual answers",
                                 "fixed heldout token phrases excluded; semantic paraphrase exclusion is not certified",
                                 "not a training run or evidence of model improvement"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "SEALED.sha256").write_text(sha(output / "manifest.json") + "\n")
    print(json.dumps(dict(manifest=str(output / "manifest.json"), sha256=sha(output / "manifest.json"),
                          documents=len(rows), train_tokens=len(tokens), supervised_tokens=supervised)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "corpus", "tokenizer", "retention", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--offset", type=int, default=200 * 1024 * 1024)
    parser.add_argument("--source-bytes", type=int, default=12 * 1024 * 1024)
    parser.add_argument("--max-tokens", type=int, default=2_000_000)
    prepare(**vars(parser.parse_args()))
