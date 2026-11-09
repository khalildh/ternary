"""Label the sealed PR289 validation/test DAGs with the training teacher rubric.

Run with the sealed training producer's checkout on PYTHONPATH. The producer
and source hashes are checked before any data is rendered. These are offline,
zero-history first-decision labels for evaluation.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tfs import reason_curriculum as reason
from tfs import task_fuzz as fuzz
from tfs.native import file_sha256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def jsonl(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def identity(row, n):
    return dict(
        task=row["id"],
        family=fuzz.family(row["task"]),
        prompt=row["prompt"],
        prefix=fuzz.fingerprint(row["document"]["ids"][:n]),
        document=row["document_id"],
        call_sequence=fuzz.fingerprint([call["input_tokens"] for call in row["calls"]]),
    )


def check_inventory(root, members):
    for name, expected in members.items():
        require(file_sha256(root / name) == expected, f"source member differs: {name}")


def sources(base, train, heldout):
    path = train / "manifest.json"
    seal = file_sha256(path)
    require(seal == (train / "SEALED.sha256").read_text().strip(), "training manifest seal differs")
    manifest = json.loads(path.read_bytes())
    check_inventory(base, manifest["source"])
    check_inventory(train, {"train.jsonl": manifest["files"]["train.jsonl"]})
    for module in (reason, fuzz):
        source = Path(module.__file__)
        require(file_sha256(source) == manifest["producer"][source.name], f"training producer differs: {source}")
    for split, path in heldout.items():
        require(path.name == split + ".jsonl", f"heldout split path differs: {path}")
        require(file_sha256(path) == manifest["heldout"][str(path.resolve())], f"heldout source differs: {path}")
    return manifest, seal


def pack_split(out, split, rows, counts, think):
    root = out / split
    root.mkdir()
    by_bucket = defaultdict(list)
    with (root / "episodes.jsonl").open("w") as stream:
        for row in rows:
            stream.write(fuzz.canonical(row) + "\n")
            phase = row["teacher"]
            n = phase["prefix_length"]
            for alt in phase["alternatives"]:
                by_bucket[n, alt["k"]].append((row["id"], row["prefix"], phase["prescribed_k"], alt))
    buckets = []
    for (n, k), items in sorted(by_bucket.items()):
        directory = root / f"N{n:02d}_K{k}"
        directory.mkdir()
        tokens = np.asarray([prefix for _, prefix, _, _ in items], dtype="<i8")
        targets = np.full((len(items), k + 1, n), -1, dtype="<i8")
        with (directory / "rows.jsonl").open("w") as stream:
            for i, (task, prefix, prescribed, alt) in enumerate(items):
                require(len(prefix) == n and think not in prefix, "invalid committed prefix")
                targets[i, :, -1] = alt["target_token_ids"]
                stream.write(fuzz.canonical(dict(index=i, id=task, prescribed_k=prescribed,
                    role="prescribed" if prescribed == k else "counterfactual",
                    final_token_id=alt["target_token_ids"][-1])) + "\n")
        np.save(directory / "tokens.npy", tokens)
        np.save(directory / "targets.npy", targets)
        buckets.append(dict(path=str(directory.relative_to(out)), N=n, K=k, S=len(items), state="implicit_zero"))
    return dict(scenarios=len(rows), prescribed_by_k=dict(counts), variant_rows_by_k={
        k: sum(bucket["S"] for bucket in buckets if bucket["K"] == k) for k in range(3)
    }, buckets=buckets)


def build(base, train, heldout, out):
    require(not out.exists(), "choose a fresh output directory")
    manifest, train_seal = sources(base, train, heldout)
    tokenizer = reason.Tokenizer(base / "tokenizer.json")
    tools = reason.layouts(json.loads((base / "tools.json").read_bytes()))
    think = tokenizer.tok.token_to_id(reason.THINK)
    require(think == manifest["think_token_id"] and tools.V == manifest["vocabulary"] == tokenizer.vocab,
            "training model vocabulary differs")
    encoder = reason.OrdinaryEncoder(tokenizer)
    def encode(text):
        return encoder.encode(text, add_special_tokens=False).ids
    active = SimpleNamespace(tools=[tools.get("calc"), tools.get("sort")], get=tools.get)
    verifier = reason.TapeAudit(tools, think)
    chat = {"end": tokenizer.tok.token_to_id("<|end|>")}
    seen = defaultdict(set)
    for row in jsonl(train / "train.jsonl"):
        n = row["teacher_schedule"][0]["prefix_length"]
        for kind, value in identity(row, n).items():
            seen[kind].add(value)

    datasets = {}
    for split, path in heldout.items():
        rows, counts = [], Counter()
        split_families, split_calls = set(), set()
        for row in jsonl(path):
            task, key = row["task"], row["id"]
            require(row["split"] == split == fuzz.split_of(task, row["split_seed"]) and
                    key == fuzz.fingerprint(task), f"heldout task identity differs: {key}")
            prompt = reason.compact_question(task)
            prefix, _, _ = reason.build_prompt(tokenizer, [dict(role="user", content=prompt)])
            require(5 <= len(prefix) <= reason.MAX_PREFIX, f"heldout prompt exceeds exact N bound: {key}")
            replay = fuzz.execute(row, active, encode, verifier, chat, prefix=prefix)
            require(replay["answer"] == row["answer"] and
                    [{k: v for k, v in c.items() if k != "span"} for c in replay["calls"]] ==
                    [{k: v for k, v in c.items() if k != "span"} for c in row["calls"]],
                    f"heldout reference witness differs: {key}")
            doc = replay["document"]
            teacher = reason.schedule(doc, replay["calls"], think, task["pattern"])[0]
            n = teacher["prefix_length"]
            require(n == len(prefix) and prefix == doc["ids"][:n] and
                    not any(doc["mask"][:n]) and doc["mask"][n] == 1 and
                    teacher["final_token_id"] == replay["calls"][0]["input_tokens"][0],
                    f"teacher must supervise the first unforced native opener: {key}")
            replay.update(prompt=prompt, document_id=reason.document_sha256(doc["ids"], "chat-v1-bos"))
            fingerprints = identity(replay, n)
            for kind, value in fingerprints.items():
                require(value not in seen[kind], f"{split} overlaps previous split on {kind}: {key}")
                if kind == "family":
                    split_families.add(value)
                elif kind == "call_sequence":
                    split_calls.add(value)
                else:
                    seen[kind].add(value)
            counts[teacher["prescribed_k"]] += 1
            rows.append(dict(
                id=key, split=split, family=fingerprints["family"], pattern=task["pattern"],
                source_prompt=row["question"], prompt=prompt, prefix=prefix, prefix_sha256=fingerprints["prefix"],
                document_sha256=fingerprints["document"], call_sequence_sha256=fingerprints["call_sequence"],
                expected_answer=row["answer"], task=task, calls=replay["calls"],
                teacher=teacher, verification=replay["verification"],
            ))
        require(rows, f"empty heldout split: {split}")
        seen["family"].update(split_families)
        seen["call_sequence"].update(split_calls)
        datasets[split] = (rows, counts)

    out.mkdir(parents=True)
    splits = {split: pack_split(out, split, *data, think) for split, data in datasets.items()}
    files = {str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    result = dict(
        version=1, kind="offline-reason-more-first-decision-phase-holdout",
        training_sha256=train_seal, heldout={k: dict(path=str(v), sha256=file_sha256(v)) for k, v in heldout.items()},
        vocabulary=tools.V, think_token_id=think, max_prefix=reason.MAX_PREFIX, teacher_rule=manifest["teacher_rule"],
        scope="reference-verified zero-history first decisions; counterfactual K is an alternative label, not a success claim",
        exclusions="split-disjoint DAG identities/families, rendered prompt/prefix and complete document/call-sequence hashes",
        splits=splits, files=files, producer=manifest["producer"], source=manifest["source"],
    )
    path = out / "manifest.json"
    path.write_text(fuzz.canonical(result) + "\n")
    (out / "SEALED.sha256").write_text(file_sha256(path) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "valid", "test", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = build(args.base, args.train, {"valid": args.valid, "test": args.test}, args.out)
    for split, info in result["splits"].items():
        print(split, fuzz.canonical({k: v for k, v in info.items() if k != "buckets"}))


if __name__ == "__main__":
    main()
