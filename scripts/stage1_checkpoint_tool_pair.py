"""Replay the frozen 100-case Session2 validation suite against two local checkpoints."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from stage1_fs_native_check import free_percent, stop_group
from ternary.tokens import Tokenizer


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as output:
        json.dump(data, output, indent=2)
        output.write("\n")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(root, output):
    stage = root / "build/stage1"
    harness = stage / "raw_local_skill_eval_v1"
    history = read(stage / "raw_local_skill_full_valid_v3_896/plan.json")
    suite = stage / "native_corpus_250k_eval_v1"
    package = stage / "local_native_prepared_v2/step_00224"
    checkpoints = {
        "start": stage / "full_curriculum_native_job_v2/input",
        "step_5936": root / "runs/stage1-full-curriculum-20261108-v5/step_5936",
    }
    assets = dict(
        binary=harness / "generate",
        source=harness / "generate.tern",
        gold=suite / "valid.gold.json",
        prefixes=suite / "valid.prefixes.npy",
        lengths=suite / "valid.lengths.npy",
        runtime=package / "native_session/manifest.json",
        calls=package / "native_calls/manifest.json",
        operator=package / "operator_profile.json",
        package_seal=package / "BOUND.sha256",
        tokenizer=package / "tokenizer.json",
    )
    pins = {name: {"path": str(path), "sha256": sha(path)} for name, path in assets.items()}
    reference = read(harness / "binary.json")
    assert pins["binary"]["sha256"] == reference["binary_sha256"]
    assert pins["source"]["sha256"] == reference["source_sha256"]
    assert pins["gold"]["sha256"] == history["gold_sha256"]
    operator = read(assets["operator"])
    assert operator["vocabulary"] == 179334
    assert operator["tokenizer_sha256"] == pins["tokenizer"]["sha256"]
    metadata = ("cfg.npy", "qlevels.npy", "rope.npy", "window.npy", "tokenizer.json",
                "padding.npy", "groups.npy", "tools.json", "native_preparation.json")
    checkpoint_pins = {
        name: {file: sha(step / file) for file in metadata}
        for name, step in checkpoints.items()
    }
    assert checkpoint_pins["start"] == checkpoint_pins["step_5936"]
    assert checkpoint_pins["start"]["tokenizer.json"] == pins["tokenizer"]["sha256"]
    assert read(checkpoints["start"] / "native_bundle.json")["tool_weights"] == str(package)
    assert read(checkpoints["step_5936"] / "native_bundle.json")["tool_weights"] == str(checkpoints["start"])
    assert checkpoint_pins["start"]["tools.json"] == sha(package / "tools.json")
    # The decoder visits parent then step. Keep all present configuration sources pinned.
    for name, step in checkpoints.items():
        checkpoint_pins[name]["native_bundle.json"] = sha(step / "native_bundle.json")
        for directory, prefix in ((step.parent, "../"), (step, "")):
            for file in ("ropeint.npy", "rope_glob.npy", "rope.npy", "qlevels.npy"):
                if (directory / file).is_file():
                    checkpoint_pins[name][prefix + file] = sha(directory / file)
    for file in ("ropeint.npy", "rope_glob.npy"):
        values = [checkpoint_pins[name].get(file, checkpoint_pins[name].get("../" + file))
                  for name in checkpoints]
        assert values[0] == values[1], (file, values)
    selected = history["selected"]
    assert [row["case"] for row in selected] == list(range(100))
    for row in selected:
        assert 0 < row["budget"] <= 1024
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", dict(
        schema="stage1-session2-gpu-checkpoint-pair-v1", root=str(root),
        suite="frozen VALID, reused from prior checkpoint selection; TEST untouched",
        checkpoints={name: str(step) for name, step in checkpoints.items()},
        checkpoint_metadata_sha256=checkpoint_pins, assets=pins,
        selected=selected, family_counts=Counter(row["family"] for row in selected),
        unsupported=operator["unsupported"],
        decoder="identical deterministic greedy Session2 native GPU, opaque prompt, no supplied continuation",
    ))


def verify(plan):
    for pin in plan["assets"].values():
        assert sha(Path(pin["path"])) == pin["sha256"], pin["path"]
    for name, step in plan["checkpoints"].items():
        for file, digest in plan["checkpoint_metadata_sha256"][name].items():
            assert sha(Path(step) / file) == digest, (name, file)



def historical_start(plan, out):
    """Attach archived start traces only after proving forward-file equivalence."""
    root = Path(plan["root"])
    historical = root / "build/stage1/raw_local_skill_full_valid_v3_896"
    prior = read(historical / "plan.json")
    step = Path(plan["checkpoints"]["start"])
    archived_step = root / prior["model"]
    assert prior["selected"] == plan["selected"]
    assert prior["gold_sha256"] == plan["assets"]["gold"]["sha256"]
    for file in ("cfg.npy", "window.npy", "groups.npy", "padding.npy",
                 "qlevels.npy", "rope.npy", "ropeint.npy", "rope_glob.npy"):
        def effective(directory):
            for path in (directory / file, directory.parent / file):
                if path.is_file():
                    return sha(path)
            return None

        assert effective(step) == effective(archived_step), file

    runtime_files = {"cfg.npy", "window.npy", "groups.npy", "padding.npy",
                     "qlevels.npy", "rope.npy", "ropeint.npy", "rope_glob.npy"}
    forward_arrays = []
    for archived in sorted(archived_step.glob("*.npy")):
        if archived.name in runtime_files:
            continue
        assert archived.samefile(step / archived.name), archived
        forward_arrays.append(archived.name)
    assert forward_arrays
    archived_report = historical / "report.json"
    archive_cases = {row["case"]: row for row in read(archived_report)["cases"]}
    linked = out / "start"
    for row in plan["selected"]:
        index = row["case"]
        origin = historical / f"candidate_case{index}"
        execution = read(origin / "execution.json")
        command = execution["command"]
        assets = plan["assets"]
        assert execution["returncode"] == 0 and execution["stop_reason"] is None
        assert command[:6] == [
            assets["binary"]["path"], str(archived_step),
            str(Path(assets["runtime"]["path"]).parent),
            str(Path(assets["calls"]["path"]).parent),
            assets["prefixes"]["path"], assets["lengths"]["path"],
        ]
        assert command[6] == str(index) and command[8] == str(row["budget"])
        assert sha(origin / "actual.npy") == archive_cases[index]["output_sha256"]
    linked.mkdir()
    for row in plan["selected"]:
        index = row["case"]
        (linked / f"case{index:03d}").symlink_to(historical / f"candidate_case{index}",
                                                target_is_directory=True)
    write(out / "historical_start.json", dict(
        checkpoint=str(step), archived_checkpoint=str(archived_step),
        identical_inode_arrays=forward_arrays,
        selected_cases=len(plan["selected"]),
        archive_report_sha256=sha(archived_report),
        scope="Identical frozen forward arrays and effective metadata; latent module is outside this Session2 runner.",
    ))


def run_case(plan, out, name, row, floor):
    index = row["case"]
    assets = {key: Path(value["path"]) for key, value in plan["assets"].items()}
    folder = out / name / f"case{index:03d}"
    receipt = folder / "execution.json"
    if receipt.exists() and read(receipt)["returncode"] == 0 and read(receipt)["stop_reason"] is None:
        return
    headroom = max(40, floor + 1)
    recovery = time.monotonic() + 10
    available = free_percent()
    while available < headroom and time.monotonic() < recovery:
        time.sleep(0.25)
        available = free_percent()
    if available < headroom:
        raise RuntimeError(f"GPU launch refused at {available}% free memory (required {headroom}%)")
    if folder.exists():
        # Preserve the attempted trace and logs when resuming a stopped comparison.
        archive = 1
        while folder.with_name(f"{folder.name}.attempt{archive}").exists():
            archive += 1
        folder.rename(folder.with_name(f"{folder.name}.attempt{archive}"))
    folder.mkdir(parents=True)
    command = list(map(str, (assets["binary"], plan["checkpoints"][name],
                            assets["runtime"].parent, assets["calls"].parent,
                            assets["prefixes"], assets["lengths"], index,
                            folder / "actual.npy", row["budget"])))
    env = {**os.environ, "TERN_DEVICE": "gpu", "TERN_NO_GPU": "0",
           "TERN_GPU_LOG": "1" if name == "step_5936" and index == 0 else "0",
           "TERN_GC_MAX_MB": "256",
           "TERN_GC_GROWTH": "2", "TERN_THREADS": "4"}
    deadline = 180 if row["budget"] >= 512 else 90
    started = time.monotonic()
    minimum = available
    peak = 0
    reason = None
    with (folder / "stdout.log").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(command, cwd=plan["root"], env=env, stdout=stdout,
                                   stderr=stderr, start_new_session=True)
        try:
            while process.poll() is None:
                minimum = min(minimum, free_percent())
                ps = subprocess.run(["ps", "-axo", "pgid=,rss="], capture_output=True,
                                    text=True, check=True, timeout=3)
                cells = [line.split() for line in ps.stdout.splitlines()]
                rss = sum(int(value) * 1024 for pgid, value in cells if int(pgid) == process.pid)
                peak = max(peak, rss)
                if minimum <= floor:
                    reason = "memory floor"
                elif rss > 6 * 1024**3:
                    reason = "group RSS ceiling"
                elif time.monotonic() - started > deadline:
                    reason = "case deadline"
                if reason:
                    stop_group(process)
                    break
                time.sleep(0.2)
        except BaseException:
            stop_group(process)
            raise
        code = process.wait()
    execution = dict(command=command, returncode=code, stop_reason=reason, deadline_seconds=deadline,
                     seconds=time.monotonic() - started, min_free_percent=minimum,
                     peak_group_rss_bytes=peak,
                     device_env={key: env[key] for key in ("TERN_DEVICE", "TERN_NO_GPU", "TERN_GPU_LOG")})
    write(receipt, execution)
    print(name, index, row["family"], code, reason, round(execution["seconds"], 2), flush=True)
    if code or reason:
        raise RuntimeError(f"{name} case {index} failed. See {receipt}.")
    if env["TERN_GPU_LOG"] == "1":
        device_log = (folder / "stderr.log").read_text()
        assert "gpu: Apple" in device_log and "gpu: kernel " in device_log, "Named Metal evidence missing"
    time.sleep(1)


def score_trace(folder, index, count, item, tokenizer, operator):
    execution = read(folder / "execution.json")
    assert execution["returncode"] == 0 and execution["stop_reason"] is None
    trace = folder / "actual.npy"
    progress = int((folder / "actual.npy.progress").read_text())
    raw = np.load(trace, allow_pickle=False)
    assert raw.dtype == np.int64 and raw.ndim == 2 and raw.shape[1] == 32
    assert count < progress <= len(raw)
    current = None
    calls = []
    answer = []
    errors = []
    for row in raw[count:progress]:
        token, role = map(int, row[:2])
        if row[25]:
            errors.append(dict(position=int(row[30]), code=int(row[25])))
        if row[6] >= 0:
            assert current is None, "overlapping accepted call in trace"
            current = dict(capability_id=int(row[6]), operation=int(row[7]),
                           ticket=int(row[8]), input=[])
        in_call = current is not None
        if current is not None:
            if role == 0:
                current["input"].append(token)
            if row[29] >= 0:
                current["operation"] = int(row[29])
            if row[9] == current["capability_id"] and row[10]:
                current.update(status=int(row[10]), error=int(row[11]))
                calls.append(current)
                current = None
        if role == 0 and not in_call and token > 4:
            answer.append(token)
    capabilities = operator["capability_ids"]
    operations = operator["native_operations"]
    expected = [dict(capability_id=capabilities[call["capability"]],
                     operation=operations[call["capability"]].index(call["operation"]),
                     ticket=call["ticket"], input=call["supplied_native_input"],
                     status=call["status"]) for call in item["expected_calls"]]
    fields = ("capability_id", "operation", "ticket", "input", "status")
    actual = [{field: call[field] for field in fields} for call in calls]
    decoded = tokenizer.decode(answer)
    return dict(case=index, question=item["question"], expected_answer=item["answer"],
                answer=decoded, answer_correct=decoded.strip() == item["answer"].strip(),
                expected_calls=expected, calls=calls, unfinished_call=current,
                admission_errors=errors,
                call_sequence_exact=current is None and actual == expected and not errors,
                stopped=bool(int((folder / "actual.npy.stopped").read_text())),
                complete_output=tokenizer.decode(raw[count:progress, 0].tolist()),
                trace_sha256=sha(trace), execution=execution)


def summarize(cases):
    return dict(cases=len(cases), answers=sum(c["answer_correct"] for c in cases),
                exact_call_sequences=sum(c["call_sequence_exact"] for c in cases),
                both=sum(c["answer_correct"] and c["call_sequence_exact"] for c in cases),
                stopped=sum(c["stopped"] for c in cases),
                seconds=sum(c["execution"]["seconds"] for c in cases),
                min_free_percent=min(c["execution"]["min_free_percent"] for c in cases),
                peak_group_rss_bytes=max(c["execution"]["peak_group_rss_bytes"] for c in cases))


def score(plan, out):
    assets = {key: Path(value["path"]) for key, value in plan["assets"].items()}
    gold = read(assets["gold"])
    if isinstance(gold, dict):
        gold = gold["records"]
    lengths = np.load(assets["lengths"], allow_pickle=False)
    tokenizer = Tokenizer(assets["tokenizer"])
    operator = read(assets["operator"])
    result = {name: [] for name in plan["checkpoints"]}
    for row in plan["selected"]:
        index = row["case"]
        folders = {name: out / name / f"case{index:03d}" for name in result}
        receipts = [folder / "execution.json" for folder in folders.values()]
        if not all(path.is_file() and read(path)["returncode"] == 0 and
                   read(path)["stop_reason"] is None for path in receipts):
            continue
        for name, folder in folders.items():
            record = score_trace(folder, index, int(lengths[index]), gold[index], tokenizer, operator)
            record["family"] = row["family"]
            result[name].append(record)
    if not any(result.values()):
        raise RuntimeError("no complete matched case pairs")
    baseline = out / "historical_start.json"
    if baseline.is_file():
        proof = read(baseline)
        historical_report = Path(plan["root"]) / "build/stage1/raw_local_skill_full_valid_v3_896/report.json"
        assert sha(historical_report) == proof["archive_report_sha256"]
        pinned = {row["case"]: row["output_sha256"] for row in read(historical_report)["cases"]}
        for record in result["start"]:
            assert record["trace_sha256"] == pinned[record["case"]]
    report = dict(pairs=len(next(iter(result.values()))), planned_pairs=len(plan["selected"]),
                  start_archive_sha256=sha(baseline) if baseline.is_file() else None,
                  scoring="Exact trimmed final text and complete ordered native call IDs, operation, ticket, input IDs and status. Equivalent wording or alternate correct workflows can miss.",
                  suite=plan["suite"], checkpoints={}, unavailable=plan["unsupported"])
    for name, records in result.items():
        families = defaultdict(list)
        for record in records:
            families[record["family"]].append(record)
        report["checkpoints"][name] = dict(metrics=summarize(records), cases=records,
                                            families={k: summarize(v) for k, v in sorted(families.items())})
    output = out / f"paired_{report['pairs']:03d}.json"
    write(output, report)
    print(output)
    for name, metrics in report["checkpoints"].items():
        print(name, json.dumps(metrics["metrics"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("root", type=Path)
    prepare_parser.add_argument("output", type=Path)
    for action in ("run", "score", "attach-historical-start"):
        command = sub.add_parser(action)
        command.add_argument("output", type=Path)
        if action == "run":
            command.add_argument("--start", type=int, default=0)
            command.add_argument("--stop", type=int, default=100)
            command.add_argument("--floor", type=int, choices=range(25, 101), default=25)
            command.add_argument("--cases", type=int, nargs="+", help="Explicit case IDs for a scoped first pass")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        prepare(args.root.resolve(), output)
        return
    plan = read(output / "plan.json")
    verify(plan)
    if args.action == "score":
        score(plan, output)
        return
    if args.action == "attach-historical-start":
        historical_start(plan, output)
        return
    assert 0 <= args.start < args.stop <= len(plan["selected"])
    selected = plan["selected"][args.start:args.stop]
    if args.cases is not None:
        ids = [row["case"] for row in selected]
        assert len(set(args.cases)) == len(args.cases)
        assert all(case in ids for case in args.cases)
        selected = [plan["selected"][case] for case in args.cases]
    for row in selected:
        for name in plan["checkpoints"]:
            run_case(plan, output, name, row, args.floor)


if __name__ == "__main__":
    main()
