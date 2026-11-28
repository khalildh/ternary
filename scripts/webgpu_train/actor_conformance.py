"""Stage/check supplied actor actions against full M5c and its current circuits.

Host test orchestration using the existing reference fixture and Tern native
runner. This establishes mechanics, not that the policy learned coordination.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from crowd import agent_package as P, agent_session2 as S
from tfs.actor_ref import Config
from tfs.actor_stage1_fixture import fixture
from tfs.actor_artifact import WireGraph
from tfs.calc import Layout


def stage(package, out):
    manifest = P.check_package(package)
    P._require(manifest["format"] == S.FORMAT, "current bound package required")
    out.mkdir(exist_ok=False, parents=True)
    profile = json.loads((package / "actor_runtime/actor_stage1.json").read_text())
    cfg = Config(**profile["config"])
    tok = Tokenizer.from_file(str(package / "tokenizer.json"))
    enc = lambda text: tok.encode(text, add_special_tokens=False).ids
    aid = lambda name: tok.token_to_id("<|act_" + name + "|>")
    metadata = json.loads((package / "tools.json").read_text())
    entry = next(x for x in metadata["tools"] if x["kind"] == "calc")
    calc = Layout(entry["lo"], entry.get("digits"), entry.get("minus"))
    prompt = np.array(enc("Delegate 2+3 to a child and return its answer."), np.int64)
    programs = [[] for _ in range(cfg.actors)]
    programs[0] = [aid("spawn"), *enc("2+3? Use the calculator."), aid("end"),
                   aid("wait"), aid("answer"), *enc("5"), aid("end")]
    programs[1] = [*calc.call(2, "add", 3), aid("answer"), *enc("5"), aid("end")]
    case = fixture(package / "actor_runtime", cfg, profile["actor_lo"], prompt, programs,
                   calc, package / "native_fs_profile", max_calls=cfg.calls)
    np.save(out / "prompt.npy", prompt)
    for name in ("tape", "expected", "state", "arena", "authority", "call_records", "positions"):
        np.save(out / (name + ".npy"), case[name])
    from tern.compiler import build
    source = Path(__file__).resolve().parents[2] / "examples/actor_stage1_run.tern"
    build(source.read_text(), str(out / "actor_stage1_run"), source)
    command = [str(out / "actor_stage1_run"), str(package), str(package), str(package / "actor_runtime"),
               str(package / "native_session"), str(package / "native_calls"), str(out / "prompt.npy"),
               str(out / "tape.npy"), str(out / "actual")]
    record = dict(package_id=manifest["package_id"], command=command,
                  files=P._files(out), expected_actions=len(case["tape"]), learned_decisions=False,
                  latent_module=False, providers=False,
                  scope="supplied spawn/wait/answer and calculator call; compiled selection and forced outputs")
    (out / "staging.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def verify(package, out):
    record = json.loads((out / "staging.json").read_text())
    P.check_package(package, record["package_id"])
    for name, e in record["files"].items():
        P._require(P.J.file_sha(out / name) == e["sha256"], "conformance input changed: " + name)
    load = lambda name: np.load(out / ("actual." + name + ".npy"), allow_pickle=False)
    trace = load("trace")
    np.testing.assert_array_equal(trace[:, :14], np.load(out / "expected.npy"))
    np.testing.assert_array_equal(trace[:, 14:], 0)
    for name in ("state", "arena", "authority"):
        expected = np.load(out / (name + ".npy"))
        np.testing.assert_array_equal(load(name)[:len(expected)], expected)
    calls = np.load(out / "call_records.npy")
    ledger = load("calls")
    assert ledger[1] == len(calls) == 1
    np.testing.assert_array_equal(ledger[3:3 + 6 * len(calls)].reshape(-1, 6), calls)
    for actor, position in enumerate(np.load(out / "positions.npy")):
        assert load(f"actor{actor}.position")[0] == position
    audited = {}
    for name in ("control", "gate", "auth", "mask"):
        graph = WireGraph(package / "actor_runtime" / (("system" if name == "control" else name) + "_src"))
        inputs, outputs = load(name + "_input"), load(name + "_output")
        assert len(inputs) == len(outputs)
        for i, (x, y) in enumerate(zip(inputs, outputs)):
            np.testing.assert_array_equal(graph.step(x), y, err_msg=f"{name} transition {i}")
        audited[name] = len(inputs)
    result = dict(package_id=record["package_id"], passed=True, actions=len(trace), calls=calls.tolist(),
                  audited=audited, learned_decisions=False, latent_module=False, providers=False,
                  scope=record["scope"], output_files={p.name: P.J.file_sha(p) for p in out.glob("actual*.npy")})
    (out / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "verify"))
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (stage if args.mode == "stage" else verify)(args.package.resolve(), args.output.resolve())
