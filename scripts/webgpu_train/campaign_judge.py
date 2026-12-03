"""Frozen per-family native masked-loss gate for the volunteer campaign.

Python serializes existing heldout records and orchestrates the Tern evaluator.
This measures teacher-forced policy likelihood, not generated tool success.
"""
import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from crowd import agent_package as P
from crowd.agent_donor import evaluation_file_pin
from scripts.webgpu_train.dependencies import verify as verify_dependencies


def prepare(package, records, expected_sha256, output):
    manifest = P.check_package(package)
    P._require(P.J.file_sha(records) == expected_sha256, "heldout source pin differs")
    items = json.loads(Path(records).read_text())
    families, seen = {}, set()
    for item in items:
        r = item["record"]
        ids, mask, origins = r["token_ids"], r["loss_mask"], r["origins"]
        P._require(r["split"] == "heldout" and r["package_id"] == manifest["package_id"] and
                   r["tokenizer_sha256"] == manifest["files"]["tokenizer.json"]["sha256"] and
                   r["abi_sha256"] == P.digest(manifest["capabilities"]), "heldout binding differs")
        P._require(r["trace_id"] not in seen, "duplicate heldout trace")
        seen.add(r["trace_id"])
        P._require(len(ids) >= 2 and len(ids) == len(mask) == len(origins) and mask[0] == 0 and any(mask),
                   "invalid heldout context")
        P._require(all(type(t) is int and 0 <= t < manifest["vocab_size"] for t in ids) and
                   all(type(m) is int and m == int(o == "policy") and
                       o in ("prompt", "policy", "runtime") for m, o in zip(mask, origins)), "invalid heldout mask/token")
        family = r["family"]
        P._require(re.fullmatch(r"[a-zA-Z0-9_.-]+", family) and family not in (".", ".."), "invalid family")
        families.setdefault(family, []).append(r)
    P._require({"language.replay", "actor.delegate.depth1", "actor.delegate.depth2"} <= families.keys(),
               "language/actor retention coverage missing")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    groups = []
    for family, rows in sorted(families.items()):
        # Each input window has its own whole document. Its final target is the
        # next document's masked first token (or the final zero sentinel).
        seq = max(len(r["token_ids"]) for r in rows)
        tokens, masks = [], []
        for r in rows:
            pad = seq - len(r["token_ids"])
            tokens.extend(r["token_ids"] + [0] * pad)
            masks.extend(r["loss_mask"] + [0] * pad)
        tokens.append(0); masks.append(0)
        directory = output / family
        directory.mkdir()
        np.asarray(tokens, "<u4").tofile(directory / "valid.bin")
        np.asarray(masks, np.uint8).tofile(directory / "valid.mask.bin")
        (directory / "meta.json").write_bytes(P.canonical(dict(dtype="uint32", token_files=["valid.bin"])) + b"\n")
        groups.append(dict(family=family, directory=family, seq=seq, rows=len(rows),
                           eval_tokens=seq * len(rows), supervised_tokens=sum(masks),
                           record_sha256=[P.digest(r) for r in rows]))
    result = dict(source_package_id=manifest["package_id"], source_sha256=expected_sha256,
                  groups=groups, max_family_regression_ppm=0, minimum_macro_gain_ppm=100,
                  scope="teacher-forced masked loss across every heldout family; no generated behavior claim")
    (output / "groups.json").write_bytes(P.canonical(result) + b"\n")
    return result


def score(trainer, state, heldout, log_directory, *, device="gpu"):
    heldout, logs = Path(heldout), Path(log_directory)
    logs.mkdir(parents=True, exist_ok=False)
    groups = json.loads((heldout / "groups.json").read_text())["groups"]
    scores = {}
    for g in groups:
        P._relative(g["directory"])
        text = P.J.run([trainer, "eval", state, f"data={heldout / g['directory']}", "batch=1",
                        f"seq={g['seq']}", f"eval_tokens={g['eval_tokens']}", "mixed=0",
                        "attn=recompute", "attn_chunk=32", "layer_recompute=1"],
                       threads=1, device=device, timeout=300)
        (logs / (g["family"] + ".log")).write_text(text)
        lines = [line for line in text.splitlines() if line.startswith("eval ")]
        P._require(len(lines) == 1, "missing native family evaluation")
        parsed = re.search(r" ([0-9.eE+-]+) masked (\d+) of (\d+)$", lines[0])
        P._require(parsed is not None, "native masked count missing")
        loss, count, total = float(parsed[1]), int(parsed[2]), int(parsed[3])
        P._require(math.isfinite(loss) and loss >= 0 and count == g["supervised_tokens"] > 0
                   and total == g["eval_tokens"], "native heldout coverage differs")
        scores[g["family"]] = dict(loss_sum_q16=round(loss * 65536 * count), tokens=count)
    return scores


def decide(base, candidate, config):
    expected = {g["family"] for g in config["groups"]}
    P._require(set(base) == set(candidate) == expected and expected, "incomplete family scores")
    regression, gain = config["max_family_regression_ppm"], config["minimum_macro_gain_ppm"]
    P._require(type(regression) is int and 0 <= regression <= 1000000 and
               type(gain) is int and 0 < gain <= 1000000, "invalid pinned gate thresholds")
    before, after = {}, {}
    for family in expected:
        for values in (base, candidate):
            row = values[family]
            P._require(type(row["tokens"]) is int and row["tokens"] > 0 and
                       type(row["loss_sum_q16"]) is int and row["loss_sum_q16"] >= 0, "invalid native score")
        P._require(base[family]["tokens"] == candidate[family]["tokens"], "evaluation token counts differ")
        before[family] = Fraction(base[family]["loss_sum_q16"], base[family]["tokens"])
        after[family] = Fraction(candidate[family]["loss_sum_q16"], candidate[family]["tokens"])
    failures = sorted(k for k in expected if after[k] * 1000000 > before[k] * (1000000 + regression))
    improved = sum(after.values()) * 1000000 <= sum(before.values()) * (1000000 - gain) and sum(before.values()) > 0
    return dict(approved=not failures and improved, regressed_families=failures, macro_gain_passed=improved)


def evaluate(base, candidate, pins):
    config_path = Path(os.environ["TERN_AGENT_CAMPAIGN_JUDGE_CONFIG"])
    P._require(evaluation_file_pin(config_path) == pins["judge_config_sha256"], "judge config changed")
    config = json.loads(config_path.read_text())
    heldout = config_path.parent / config["heldout"]
    deps = config_path.parent / config["dependencies"]
    P._require(evaluation_file_pin(heldout) == pins["heldout_sha256"] and
               evaluation_file_pin(deps) == pins["judge_dependencies_sha256"], "judge inputs changed")
    verify_dependencies(json.loads(deps.read_text()), config_path.parent, Path(__file__).resolve().parents[2])
    trainer = config_path.parent / config["trainer"]
    scores = {name: score(trainer, state, heldout, Path(candidate).parent / ("campaign-judge-" + name))
              for name, state in (("base", base), ("candidate", candidate))}
    decision = decide(scores["base"], scores["candidate"], json.loads((heldout / "groups.json").read_text()))
    return dict(**decision, source_package_id=P.check_package(base)["package_id"],
                candidate_package_id=P.check_package(candidate)["package_id"], evaluation_pins=pins,
                scores=scores, evidence_class="native-replay",
                scope="frozen heldout policy loss; not a generated tool-use benchmark")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    make = sub.add_parser("prepare")
    for name in ("package", "records", "expected_sha256", "output"):
        make.add_argument(name)
    check = sub.add_parser("compare")
    for name in ("trainer", "base", "candidate", "heldout", "output"):
        check.add_argument(name)
    args = p.parse_args()
    if args.command == "prepare":
        result = prepare(args.package, args.records, args.expected_sha256, args.output)
    else:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        scores = {name: score(args.trainer, state, args.heldout, output / name)
                  for name, state in (("base", args.base), ("candidate", args.candidate))}
        result = dict(**decide(scores["base"], scores["candidate"],
                              json.loads((Path(args.heldout) / "groups.json").read_text())), scores=scores,
                      scope="diagnostic comparison; campaign gate is not installed or authorizing promotion")
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
