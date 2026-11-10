"""Offline reason_more teacher labels over the existing calc/sort task fuzzer."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ternary import tokens as rendering
from ternary.tokens import Tokenizer, build_prompt
from . import task_fuzz as fuzz
from .native import file_sha256
from .native_cases import OrdinaryEncoder
from .session2 import layouts
from .skill_data_contract import document_sha256

THINK = "<|act_think|>"
MAX_PREFIX = 64


def exclusions(paths):
    result = dict(ids=set(), families=set(), prompts=set(), documents=set(), calls=set())
    for path in paths:
        with path.open() as stream:
            rows = json.load(stream) if path.suffix == ".json" else map(json.loads, stream)
            for row in rows:
                if row["split"] not in ("valid", "test"):
                    raise ValueError(f"heldout exclusion {path} contains non-heldout data")
                if "id" in row:
                    result["ids"].add(row["id"])
                if "task" in row:
                    result["families"].add(fuzz.family(row["task"]))
                result["prompts"].add(row["question"])
                if "document_id" in row:
                    result["documents"].add(row["document_id"])
                elif "document" in row:
                    result["documents"].add(document_sha256(row["document"]["ids"], "chat-v1-bos"))
                if row.get("expected_calls"):
                    result["calls"].add(fuzz.fingerprint([c["supplied_native_input"] for c in row["expected_calls"]]))
                elif row.get("calls"):
                    result["calls"].add(fuzz.fingerprint([c["input_tokens"] for c in row["calls"]]))
    return result


def compact_question(task):
    def fmt(value):
        if isinstance(value, dict):
            return value["ref"]
        if isinstance(value, list):
            return "[" + ",".join(map(fmt, value)) + "]"
        return str(value)

    def expr(node):
        args = list(map(fmt, node["args"]))
        symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}.get(node["op"])
        return symbol.join(args) if symbol else node["op"] + "(" + ",".join(args) + ")"

    assignments = "; ".join(f"{node['id']}={expr(node)}" for node in task["nodes"])
    return f"Compute {task['result']} exactly. {assignments}."


class TapeAudit:
    """Check reserved IDs and reference force ownership over the complete tape."""
    def __init__(self, ts, think):
        self.ts, self.think = ts, think

    def verify(self, writer):
        if any(
            not 0 <= token < self.ts.V or token == self.think
            or (trained and (self.ts.M[token] or forced is not None))
            or (forced is not None and token != forced)
            for token, trained, forced in zip(writer.ids, writer.mask, [None, *writer.expected])
        ) or writer.nxt is not None:
            raise ValueError("invalid reference role/force/token tape")
        return dict(scope="composite calc/sort Python reference and independent task DAG oracle",
                    forced_by=dict(writer.forced_by))


def decision_cost(task, calls):
    """Static cost of this declared native route; all model alternatives stay unknown."""
    depths = {}

    def parent_depth(value):
        if isinstance(value, dict):
            return depths[value["ref"]]
        if isinstance(value, list):
            return max(map(parent_depth, value), default=0)
        return 0

    for node in task["nodes"]:
        depths[node["id"]] = 1 + parent_depth(node["args"])
    return dict(native_calls=len(calls), graph_dependency_depth=depths[task["result"]],
                emitted_tool_tokens=sum(len(call["forced_tokens"]) for call in calls),
                empirically_minimum_successful_k=None)


def schedule(document, calls, think, pattern):
    """Indices refer to the next committed token, never a newly appended THINK."""
    ids, mask = document["ids"], document["mask"]
    decisions = [call["span"][0] for call in calls]
    if calls:
        decisions.append(calls[-1]["span"][1])
    else:
        decisions.append(mask.index(1))
    positive = pattern not in ("single", "division_error")
    result = []
    for index, n in enumerate(decisions):
        if n > MAX_PREFIX:
            continue
        action = ids[n]
        if not mask[n] or not n:
            raise ValueError("teacher action must be at an unforced model position")
        budget = (2 if pattern == "fork_join" and index == 0 else 1) if positive else 0
        result.append(dict(
            prefix_length=n, committed_position=n - 1, final_token_id=action,
            prescribed_k=budget, minimum_successful_k=None,
            alternatives=[
                dict(k=k, model_work=k + 1, committed_tokens=1,
                     target_token_ids=[think] * k + [action])
                for k in (range(3) if budget else range(1))
            ],
        ))
    if not result:
        raise ValueError("missing bounded first decision")
    return result


def phase_arrays(out, counts):
    """Exact-N/K phase labels in native tensor shape, awaiting numeric capture."""
    arrays = {}
    for (n, k), count in sorted(counts.items()):
        bucket = out / "teacher_phases" / f"N{n}_K{k}"
        bucket.mkdir(parents=True)
        arrays[n, k] = (
            np.lib.format.open_memmap(bucket / "tokens.npy", mode="w+", dtype="<i8", shape=(count, n)),
            np.lib.format.open_memmap(bucket / "targets.npy", mode="w+", dtype="<i8", shape=(count, k + 1, n)),
            bucket / "rows.jsonl",
        )
    return arrays


def materialize_phases(out, counts):
    arrays = phase_arrays(out, counts)
    cursor = Counter()
    with ExitStack() as stack:
        records = stack.enter_context((out / "train.jsonl").open())
        indexes = {key: stack.enter_context(path.open("w")) for key, (_, _, path) in arrays.items()}
        for line in records:
            record = json.loads(line)
            for step in record["teacher_schedule"]:
                n = step["prefix_length"]
                prefix = record["document"]["ids"][:n]
                for alt in step["alternatives"]:
                    key = n, alt["k"]
                    tokens, targets, _ = arrays[key]
                    row = cursor[key]
                    tokens[row] = prefix
                    targets[row] = -1
                    targets[row, :, -1] = alt["target_token_ids"]
                    indexes[key].write(fuzz.canonical(dict(id=record["id"], prefix_length=n, row=row)) + "\n")
                    cursor[key] += 1
    if cursor != counts:
        raise ValueError("teacher phase bucket counts differ from recorded schedules")
    for tokens, targets, _ in arrays.values():
        tokens.flush()
        targets.flush()


def audit(out, counts, think):
    """Replay persisted masks, schedules and exact-N/K arrays against source rows."""
    ids = np.memmap(out / "train.bin", dtype="<u4", mode="r")
    masks = np.memmap(out / "train.mask.bin", dtype="u1", mode="r")
    arrays = {}
    for n, k in counts:
        bucket = out / "teacher_phases" / f"N{n}_K{k}"
        arrays[n, k] = tuple(np.load(bucket / name, mmap_mode="r") for name in ("tokens.npy", "targets.npy"))
    cursor = Counter()
    tasks, families = set(), set()
    offset = 0
    with (out / "train.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            doc = row["document"]
            task = row["task"]
            start, end = row["token_span"]
            outputs = fuzz.evaluate(task)
            if (start != offset or end - start != len(doc["ids"]) or think in doc["ids"]
                    or row["id"] in tasks or row["id"] != fuzz.fingerprint(task)
                    or fuzz.split_of(task) != "train" or row["family"] != fuzz.family(task)
                    or outputs[task["result"]] != row["expected_answer"]
                    or row["document_id"] != document_sha256(doc["ids"], "chat-v1-bos")
                    or not np.array_equal(ids[start:end], doc["ids"])
                    or not np.array_equal(masks[start:end], doc["mask"])):
                raise ValueError("persisted task identity, answer or transcript differs")
            first_model = doc["mask"].index(1)
            expected_mask = [0] * first_model + [1] * (len(doc["ids"]) - first_model)
            for call in row["calls"]:
                lo, hi = call["span"]
                model_end = lo + len(call["input_tokens"])
                if (outputs[call["node"]] != call["result"]
                        or doc["ids"][lo:model_end] != call["input_tokens"]
                        or doc["ids"][model_end:hi] != call["forced_tokens"]):
                    raise ValueError("persisted native call span or DAG result differs")
                expected_mask[model_end:hi] = [0] * (hi - model_end)
            if expected_mask != doc["mask"]:
                raise ValueError("persisted mask includes a prompt or forced target")
            for step in row["teacher_schedule"]:
                n = step["prefix_length"]
                if step["committed_position"] != n - 1 or not doc["mask"][n]:
                    raise ValueError("persisted phase source is not an unforced action")
                for alt in step["alternatives"]:
                    k = alt["k"]
                    expected = [think] * k + [doc["ids"][n]]
                    key = n, k
                    tokens, targets = arrays[key]
                    at = cursor[key]
                    if (alt["target_token_ids"] != expected or step["final_token_id"] != expected[-1]
                            or not np.array_equal(tokens[at], doc["ids"][:n])
                            or not np.all(targets[at, :, :-1] == -1)
                            or not np.array_equal(targets[at, :, -1], expected)):
                        raise ValueError("persisted phase tensors differ from same-position teacher labels")
                    cursor[key] += 1
            tasks.add(row["id"])
            families.add(row["family"])
            offset = end
    if offset != len(ids) or offset != len(masks) or cursor != counts:
        raise ValueError("persisted corpus or phase counts differ")
    return dict(documents=len(tasks), distinct_families=len(families),
                supervised_tokens=int(masks.sum()), exact_phase_rows=sum(cursor.values()))


def write_teacher_buckets(out, base, tok, think):
    """Pack only initial-prompt prescribed K>0 rows for zero-history training."""
    batches = {}
    source = out / "train.jsonl"
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            decision = row["teacher_schedule"][0]
            n, k = decision["prefix_length"], decision["prescribed_k"]
            if not k:
                continue
            prefix = row["document"]["ids"][:n]
            if any(row["document"]["mask"][:n]) or not row["calls"] or row["calls"][0]["span"][0] != n:
                raise ValueError("zero-history phase must be at the first prompt decision")
            batches.setdefault((n, k), []).append((row, decision, prefix))
    source_pin = file_sha256(source)
    renderer_pin = file_sha256(Path(rendering.__file__))
    tokenizer_pin = file_sha256(base / "tokenizer.json")
    d = int(np.load(base / "cfg.npy")[1])
    user, end, assistant = map(tok.tok.token_to_id, ("<|user|>", "<|end|>", "<|assistant|>"))
    identity = []
    for (n, k), rows in sorted(batches.items()):
        directory = out / "zero_history_teacher" / f"N{n}_K{k}"
        directory.mkdir(parents=True)
        targets = np.full((len(rows), k + 1, n), -1, dtype="<i8")
        inputs = np.empty((len(rows), n), dtype="<i8")
        with (directory / "teacher_metadata.jsonl").open("w") as meta:
            for i, (row, decision, prefix) in enumerate(rows):
                if prefix[:2] != [0, user] or prefix[-2:] != [end, assistant]:
                    raise ValueError("zero-history phase must use the shared single-user prompt")
                inputs[i] = prefix
                targets[i, :, -1] = [think] * k + [decision["final_token_id"]]
                meta.write(fuzz.canonical(dict(index=i, id=row["id"], document_id=row["document_id"],
                                               final_token_id=decision["final_token_id"])) + "\n")
        np.save(directory / "tokens.npy", inputs)
        np.save(directory / "targets.npy", targets)
        metadata = dict(version=1, kind="offline-first-decision-teacher-phase", split="train",
                        N=n, K=k, S=len(rows), D=d, V=tok.vocab, source_sha256=source_pin,
                        renderer_sha256=renderer_pin, tokenizer_sha256=tokenizer_pin,
                        latent_think_id=think, user_token_id=user, end_token_id=end,
                        assistant_token_id=assistant, initial_state="implicit_zero")
        (directory / "teacher_manifest.json").write_text(fuzz.canonical(metadata) + "\n")
        identity.append(dict(path=str(directory.relative_to(out)), N=n, K=k, S=len(rows)))
    return identity


def build(base, out, heldout, *, scenarios=3_000, controls=1_000, seed=20261109):
    if scenarios < 1 or controls < 0:
        raise ValueError("invalid curriculum scenario counts")
    out.mkdir(parents=True)
    tokenizer = Tokenizer(base / "tokenizer.json")
    ts = layouts(json.loads((base / "tools.json").read_text()))
    think = tokenizer.tok.token_to_id(THINK)
    actor = json.loads((base / "actor_v2.json").read_text())
    if think is None or think != actor["v0"] + 7 or ts.V != tokenizer.vocab:
        raise ValueError("teacher tokenizer and actor THINK ID differ")
    active = SimpleNamespace(tools=[ts.get("calc"), ts.get("sort")], get=ts.get)
    end = tokenizer.tok.token_to_id("<|end|>")
    ordinary = OrdinaryEncoder(tokenizer)
    encode = lambda text: ordinary.encode(text, add_special_tokens=False).ids
    verifier = TapeAudit(ts, think)
    exclude = exclusions(heldout)
    groups, prescribed, counts, accepted, rejected = (Counter() for _ in range(5))
    seen_docs, seen_prompts = set(), set()
    quotas = Counter(control=controls, chain=scenarios // 2, fork=scenarios - scenarios // 2)
    offset = 0
    with (out / "train.jsonl").open("w") as records, (out / "train.bin").open("wb") as tokens, (out / "train.mask.bin").open("wb") as masks:
        for case in fuzz.generate(8 * (scenarios + controls), "train", seed=seed, candidates=2):
            if accepted == quotas:
                break
            pattern = case["task"]["pattern"]
            if pattern in ("single", "division_error"):
                group = "control"
            else:
                group = "fork" if pattern == "fork_join" else "chain"
            if accepted[group] >= quotas[group]:
                continue
            if case["id"] in exclude["ids"] or case["family"] in exclude["families"]:
                rejected["heldout_task_family"] += 1
                continue
            prompt = compact_question(case["task"])
            if prompt in exclude["prompts"] or prompt in seen_prompts:
                rejected["prompt"] += 1
                continue
            prefix, _, _ = build_prompt(tokenizer, [dict(role="user", content=prompt)])
            if len(prefix) > MAX_PREFIX:
                rejected["prefix_length"] += 1
                continue
            if case["mode"] == "delegated":
                case = {**case, "mode": "direct"}
            record = fuzz.execute(case, active, encode, verifier, {"end": end}, prefix=prefix)
            doc = record["document"]
            doc_hash = document_sha256(doc["ids"], "chat-v1-bos")
            call_hash = fuzz.fingerprint([c["input_tokens"] for c in record["calls"]])
            if doc_hash in seen_docs or doc_hash in exclude["documents"] or call_hash in exclude["calls"]:
                rejected["document_or_heldout_call_sequence"] += 1
                continue
            teacher = schedule(doc, record["calls"], think, pattern)
            for step in teacher:
                prescribed[step["prescribed_k"]] += 1
                for alt in step["alternatives"]:
                    counts[step["prefix_length"], alt["k"]] += 1
            span = [offset, offset + len(doc["ids"])]
            row = dict(
                id=record["id"], split="train", family=record["family"], prompt=prompt,
                expected_answer=record["answer"], task=record["task"], mode=record["mode"],
                coverage=fuzz.coverage(record["task"], record["mode"]),
                calls=record["calls"], document=doc, document_id=doc_hash, token_span=span,
                teacher_schedule=teacher, cost=decision_cost(record["task"], record["calls"]),
                verification=record["verification"],
            )
            records.write(fuzz.canonical(row) + "\n")
            np.asarray(doc["ids"], dtype="<u4").tofile(tokens)
            np.asarray(doc["mask"], dtype="u1").tofile(masks)
            seen_docs.add(doc_hash)
            seen_prompts.add(prompt)
            groups[pattern] += 1
            accepted[group] += 1
            offset = span[-1]
    if accepted != quotas:
        raise ValueError(f"fuzzer did not fill reason curriculum quotas: {dict(accepted)}")
    materialize_phases(out, counts)
    checks = audit(out, counts, think)
    teacher_buckets = write_teacher_buckets(out, base, tokenizer, think)
    (out / "meta.json").write_text(fuzz.canonical(dict(dtype="uint32", token_files=["train.bin"],
                                                     framing="chat-v1-bos")) + "\n")
    files = {str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    manifest = dict(
        version=1, kind="offline-fuzzer-reason-more-teacher-curriculum",
        seed=seed, split_seed=0, vocabulary=ts.V, think_token_id=think, max_prefix=MAX_PREFIX,
        scope="reference-verified labels; runtime authorization, numeric capture and learned K selection unmeasured",
        teacher_rule="K0 single/error controls; K1 dependent steps; K2 first fork/join decision",
        cost_model="one model-work unit per latent step plus one final commit; successful rollout unknown",
        scenarios=dict(accepted), patterns=dict(groups), audit=checks, tokens=offset,
        prescribed_decisions=dict(prescribed), rejected=dict(rejected),
        zero_history_teacher_buckets=teacher_buckets,
        phase_rows_by_k={str(k): sum(v for (_, j), v in counts.items() if j == k) for k in range(3)},
        heldout={str(p): file_sha256(p) for p in heldout},
        source={p: file_sha256(base / p) for p in ("tokenizer.json", "tools.json", "actor_v2.json")},
        producer={p.name: file_sha256(p) for p in (Path(__file__), Path(fuzz.__file__))},
        files=files,
    )
    path = out / "manifest.json"
    path.write_text(fuzz.canonical(manifest) + "\n")
    (out / "SEALED.sha256").write_text(file_sha256(path) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--heldout", action="append", required=True, type=Path)
    parser.add_argument("--scenarios", type=int, default=3_000)
    parser.add_argument("--controls", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261109)
    args = parser.parse_args()
    manifest = build(args.base, args.out, args.heldout, scenarios=args.scenarios,
                     controls=args.controls, seed=args.seed)
    print(fuzz.canonical({key: manifest[key] for key in ("scenarios", "patterns", "tokens", "phase_rows_by_k")}))


if __name__ == "__main__":
    main()
