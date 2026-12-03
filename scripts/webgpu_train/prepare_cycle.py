"""Prepare the small real-M5c donor transport experiment, not a launch curriculum.

Host packaging, file serialization and existing reference/compiled test harnesses.
Training, replay, merging and numerical evaluation remain in Tern executables.
"""
import argparse
from dataclasses import replace
import inspect
import json
from pathlib import Path
import shutil

import numpy as np

from crowd import agent_package as P
from crowd.agent_donor import evaluation_file_pin
from scripts.webgpu_train.cycle_judge import evaluate
from scripts.webgpu_train.dependencies import manifest as dependency_manifest
from tfs.data import write_tokens
from tfs.native_trace_verify import Verifier
from tfs.workflow_curriculum import context


def prepare(args):
    out = args.output.resolve()
    source = P.check_package(args.package)
    for name in ("session", "calls"):
        assert P.J.file_sha(args.runtime / name / "manifest.json") == source["files"][f"native_{name}/manifest.json"]["sha256"]
    assert P.J.file_sha(args.checkpoint / "tokenizer.json") == source["files"]["tokenizer.json"]["sha256"]
    out.mkdir(parents=True, exist_ok=False)
    factory, _ = context(args.checkpoint, args.runtime)
    verifier = Verifier(args.package / "native_session", source["files"]["native_session/manifest.json"]["sha256"],
        calls=args.package / "native_calls", calls_identity=source["files"]["native_calls/manifest.json"]["sha256"],
        max_work_bytes=128 * 1024**2, cpu_stream_work=out / "cpu-stream")
    records = []
    for split, a, b in (("train", 2, 3), ("valid", 4, 2), ("heldout", 3, 6)):
        case = replace(factory.calc("add", a, b), question=f"{a}+{b}? Use the calculator.", answer=f"{a+b}.")
        trace = case.trace(factory.d, factory.tokenizer, max_tokens=64)
        evidence = verifier.verify(trace)
        records.append(dict(split=split, token_ids=trace.ids, loss_mask=trace.mask, case=dict(a=a, b=b),
            origins=["policy" if loss else ("prompt" if row["channel"] == "prompt" else "runtime")
                     for loss, row in zip(trace.mask, trace.rows)], evidence=evidence))
        for graph in verifier.loaded.values():
            graph._values_work = graph._left_work = graph._gate_work = graph._causal = None
        print(split, "compiled artifact verification passed", flush=True)
    materialize(args, source, records, verifier_pin=P.J.file_sha(inspect.getsourcefile(Verifier)),
                evidence_class="native-replay", scope="supplied teacher verified against compiled artifacts; not sampled model behavior")


def materialize(args, source, records, *, verifier_pin, evidence_class, scope):
    """Serialize already verified records into the existing guarded cycle format."""
    out = args.output.resolve()
    (out / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    (out / "native").mkdir()
    for name, path in (("hybrid_int_train", args.trainer), ("crowd_llm_tool", args.tool)):
        shutil.copy2(path, out / "native" / name)
    seq = max(len(r["token_ids"]) for r in records) - 1
    held = records[-1]
    (out / "heldout").mkdir()
    pad = seq + 1 - len(held["token_ids"])
    write_tokens(out / "heldout/valid.bin", held["token_ids"] + [0] * pad, vocabulary=source["vocab_size"])
    np.asarray(held["loss_mask"] + [0] * pad, np.uint8).tofile(out / "heldout/valid.mask.bin")
    (out / "heldout/evidence.json").write_text(json.dumps(held, indent=2) + "\n")
    config = dict(trainer="native/hybrid_int_train", heldout="heldout", dependencies="judge-dependencies.json",
                  seq=seq, device="gpu")
    config["opts"] = getattr(args, "opts", "etrit=1 mixed=0 lr=67109")
    (out / "judge-config.json").write_text(json.dumps(config, indent=2) + "\n")
    deps = dependency_manifest(out, Path(__file__).resolve().parents[2])
    (out / "judge-dependencies.json").write_text(json.dumps(deps, indent=2) + "\n")
    shutil.copytree(args.package, out / "package")
    if args.web:
        for name, pin in (("hybrid_int_train.js", "browser_js_sha256"),
                          ("hybrid_int_train.wasm", "browser_wasm_sha256"),
                          ("kernels.wgsl", "browser_kernels_sha256")):
            path = args.web / name
            if path.is_file():
                source["replay_pins"][pin] = P.J.file_sha(path)
            else:
                P._require(name == "kernels.wgsl", "browser build is incomplete")
                source["replay_pins"].pop(pin, None)
    source["replay_pins"].update(trainer_sha256=P.J.file_sha(args.trainer), tool_sha256=P.J.file_sha(args.tool))
    source["evaluation_pins"] = dict(judge_sha256=P.J.file_sha(inspect.getsourcefile(evaluate)),
        judge_entrypoint_sha256=P.digest(dict(module=evaluate.__module__, qualname=evaluate.__qualname__)),
        **{key: evaluation_file_pin(out / name) for key, name in (
            ("judge_dependencies_sha256", "judge-dependencies.json"),
            ("judge_config_sha256", "judge-config.json"), ("heldout_sha256", "heldout"))})
    manifest = P._write_manifest(out / "package", source)
    P.check_package(out / "package", manifest["package_id"])
    pin = verifier_pin
    rows, receipts = [], {}
    for r in records[:-1]:
        identity = P.digest(r)
        row = dict(trace_id=identity, run_id=identity, split=r["split"], language="en",
            package_id=manifest["package_id"], tokenizer_sha256=manifest["files"]["tokenizer.json"]["sha256"],
            abi_sha256=P.digest(manifest["capabilities"]), split_provenance_sha256=P.digest(dict(split=r["split"], case=r["case"])),
            **{key: r[key] for key in ("token_ids", "origins", "loss_mask")})
        rows.append(row)
        receipts[P.digest(row)] = dict(record_sha256=P.digest(row), package_id=manifest["package_id"],
            verifier_sha256=pin, evidence_class=evidence_class, evidence_sha256=P.digest(r["evidence"]),
            scope=scope)
    curriculum = P.select_curriculum(rows, receipts, manifest, verifier_pins={"compiled_artifact_verifier": pin},
        receipt_verifier=lambda r, receipt, _: receipt == receipts[P.digest(r)], required_languages=["en"])
    P.prepare_job_data(out / "native/crowd_llm_tool", curriculum, out / "data", steps=1, seq=seq, seed=1,
                       whole_contexts=True)
    print(json.dumps(dict(package_id=manifest["package_id"], seq=seq, directory=str(out)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "checkpoint", "runtime", "trainer", "tool", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--web", type=Path, help="pin a rebuilt browser trainer")
    prepare(parser.parse_args())
