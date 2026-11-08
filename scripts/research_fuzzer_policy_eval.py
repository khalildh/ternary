"""Evaluate free-running skill use through the native full-model Metal decoder.

Python selects fixed evaluation prompts and scores saved outputs. All model,
skill, source-routing and token selection execution happens in the Tern binary.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import numpy as np
from tokenizers import Tokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_calls(generated, starts, ends):
    """Read emitted call frames and their actual GPU-forced continuations."""
    found = []
    i = 0
    while i < len(generated):
        token, force = int(generated[i,0]), int(generated[i,1])
        if force or token not in starts:
            i += 1
            continue
        kind = starts[token]
        j = i + 1
        while (j < len(generated) and generated[j,1] == 0
               and int(generated[j,0]) != ends[kind] and int(generated[j,0]) not in starts):
            j += 1
        if j < len(generated) and generated[j,1] == 0 and int(generated[j,0]) == ends[kind]:
            j += 1
        k = j
        while k < len(generated) and generated[k,1] > 0:
            k += 1
        found.append(dict(skill=kind, input_tokens=generated[i:j,0].tolist(),
                          forced_tokens=generated[j:k,0].tolist()))
        i = max(k, i + 1)
    return found


def prepare(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    selected = []
    for split, count in (("train", 4), ("valid", 4), ("test", 8)):
        records = [json.loads(line) for line in (dataset / f"{split}.jsonl").read_text().splitlines()]
        records = [r for r in records if r["document_in_sft"]]
        groups = {}
        for r in records:
            groups.setdefault((r["family"], r["mode"]), []).append(r)
        chosen = []
        while len(chosen) < count and any(groups.values()):
            for key in sorted(groups):
                if groups[key] and len(chosen) < count:
                    chosen.append(groups[key].pop(0))
        for r in chosen:
            ids = r["skill_document"]["ids"]
            prefix = ids[:ids.index(3) + 1]
            selected.append({k:r[k] for k in ("id", "family", "mode", "question", "task", "answer", "calls")} |
                            {"split": split, "prefix": prefix})
    width = max(len(r["prefix"]) for r in selected)
    prefixes = np.zeros((len(selected), width), np.int64)
    lengths = np.array([len(r["prefix"]) for r in selected], np.int64)
    for i,r in enumerate(selected):
        prefixes[i,:lengths[i]] = r["prefix"]
    np.save(output / "prefixes.npy", prefixes)
    np.save(output / "lengths.npy", lengths)
    (output / "cases.json").write_text(json.dumps(selected, indent=2) + "\n")
    manifest = {"source": str(dataset.resolve()), "source_manifest_sha256": sha(dataset / "manifest.json"),
                "files": {name:sha(output / name) for name in ("prefixes.npy", "lengths.npy", "cases.json")},
                "counts": {s:sum(r["split"] == s for r in selected) for s in ("train", "valid", "test")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads((args.cases / "cases.json").read_text())
    manifest = json.loads((args.cases / "manifest.json").read_text())
    for name,value in manifest["files"].items():
        assert sha(args.cases / name) == value, f"evaluation input changed: {name}"
    components = (args.artifacts / "components.txt").read_text().splitlines()
    command = ["/usr/bin/time", "-l", str(args.binary.resolve()), str(args.step.resolve()),
               str(args.artifacts.resolve()), ",".join(components),
               str((args.cases / "prefixes.npy").resolve()), str((args.cases / "lengths.npy").resolve()),
               str(args.output.resolve()), str(args.budget)]
    (args.output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    env = {**os.environ, "TERN_DEVICE": "gpu"}
    env.pop("TERN_GPU_LOG", None)
    started = time.monotonic()
    min_free = 100
    interruption = None
    with (args.output / "stdout.log").open("w") as stdout, (args.output / "stderr.log").open("w") as stderr:
        proc = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
        while proc.poll() is None:
            pressure = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=5)
            found = re.search(r"free percentage:\s*(\d+)%", pressure.stdout)
            if found:
                free = int(found.group(1))
                min_free = min(min_free, free)
                if free < 25:
                    interruption = "memory_floor"
            if time.monotonic()-started > 900:
                interruption = "time_cap"
            if interruption:
                os.killpg(proc.pid, signal.SIGINT)
                break
            time.sleep(5)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    execution = {"returncode": proc.returncode, "wall_seconds": time.monotonic()-started,
                 "minimum_free_memory_percent": min_free, "interruption": interruption}
    (args.output / "execution.json").write_text(json.dumps(execution, indent=2))
    if proc.returncode:
        raise RuntimeError((args.output / "stderr.log").read_text()[-3000:])
    tokenizer_path = args.step / "tokenizer.json"
    if not tokenizer_path.exists():
        tokenizer_path = args.step.parent / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    calls = {tokenizer.token_to_id("<|calc|>"): "calc"}
    for name in ("sort", "sort_desc", "sort_uniq", "sort_rev", "sort_min", "sort_max", "sort_kth", "sort_count"):
        calls[tokenizer.token_to_id(f"<|{name}|>")] = "sort"
    calls.pop(None, None)
    ends = {"calc":tokenizer.token_to_id("<|calc_eq|>"), "sort":tokenizer.token_to_id("<|sort_go|>")}
    completions = {tokenizer.token_to_id(f"<|{kind}_{end}|>")
                   for kind in ("calc", "sort") for end in ("done", "err")}
    results = []
    for i,case in enumerate(cases):
        rows = np.load(args.output / f"{i}.npy")
        rows = rows[rows[:,0] >= 0]
        generated = rows[len(case["prefix"])-1:]
        stops = np.flatnonzero(np.isin(generated[:,0], [0,1,2,3,4]))
        if len(stops):
            generated = generated[:int(stops[0])+1]
        ids = generated[:,0].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=False)
        answer = None
        parsed = False
        if "Answer:" in text:
            try:
                answer,_ = json.JSONDecoder().raw_decode(text.rsplit("Answer:",1)[1].lstrip())
                parsed = True
            except json.JSONDecodeError:
                pass
        invoked = [calls[int(row[0])] for row in generated if row[1] == 0 and int(row[0]) in calls]
        completed = sum(row[1] > 0 and int(row[0]) in completions for row in generated)
        actual_calls = extract_calls(generated, calls, ends)
        expected_calls = [{k:c[k] for k in ("skill", "input_tokens", "forced_tokens")} for c in case["calls"]]
        exact = parsed and type(answer) is type(case["answer"]) and answer == case["answer"]
        result = dict(index=i, id=case["id"], family=case["family"], split=case["split"],
                      mode=case["mode"], question=case["question"], expected_answer=case["answer"],
                      parsed_answer=answer, final_answer_exact=exact, selected_calls=invoked,
                      completed_calls=int(completed), actual_calls=actual_calls,
                      reference_calls_exact=(actual_calls == expected_calls),
                      reference_workflow_exact=(exact and actual_calls == expected_calls),
                      circuit_forced_tokens=int((generated[:,1] > 0).sum()),
                      model_written_tokens=int((generated[:,1] == 0).sum()),
                      generated_tokens=len(ids), stopped=bool(ids and ids[-1] in (0,1,2,3,4)), reply=text)
        results.append(result)
        print(json.dumps({k:result[k] for k in ("index","split","final_answer_exact","selected_calls","circuit_forced_tokens")}), flush=True)
    metrics = {}
    for split in ("train", "valid", "test"):
        subset = [r for r in results if r["split"] == split]
        metrics[split] = {"cases":len(subset), "final_answer_exact":sum(r["final_answer_exact"] for r in subset),
                          "skill_invoked":sum(bool(r["selected_calls"]) for r in subset),
                          "skill_executed":sum(r["completed_calls"] > 0 for r in subset),
                          "correct_with_skill":sum(r["final_answer_exact"] and r["completed_calls"] > 0 for r in subset),
                          "reference_workflow_exact":sum(r["reference_workflow_exact"] for r in subset)}
    report = dict(checkpoint=str(args.step.resolve()), binary_sha256=sha(args.binary),
                  evaluation_manifest_sha256=sha(args.cases / "manifest.json"), device="native Metal",
                  components=components, new_token_budget=args.budget, execution=execution,
                  metric_contract="strict JSON value after final Answer: marker; free-running model calls, no supplied tool calls",
                  workflow_metric_contract="exact expert call arguments/order and GPU-forced responses plus final answer; alternative valid plans not certified",
                  actor_controller_executed=False, metrics=metrics, cases=results)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("dataset",type=Path); p.add_argument("output",type=Path)
    p = sub.add_parser("evaluate")
    for name in ("step", "artifacts", "binary", "cases", "output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--budget",type=int,default=128)
    args=parser.parse_args()
    if args.mode == "prepare": prepare(args.dataset,args.output)
    else: evaluate(args)


if __name__ == "__main__": main()
