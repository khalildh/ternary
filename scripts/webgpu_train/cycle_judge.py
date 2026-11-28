"""Pinned native loss evaluation for transport qualification, never a release gate.

Host subprocess orchestration; the integer model and loss execute in Tern.
The heldout example is not distributed to the donor. A successful transport
cycle still rolls back: these few examples cannot qualify actor/skill behavior.
"""
import json
import math
import os
from pathlib import Path

from crowd import agent_package as P
from crowd.agent_donor import evaluation_file_pin
from scripts.webgpu_train.dependencies import verify as verify_dependencies


def evaluate(base, candidate, pins):
    config_path = Path(os.environ["TERN_AGENT_JUDGE_CONFIG"])
    P._require(P.J.file_sha(config_path) == pins["judge_config_sha256"], "judge config changed")
    cfg = json.loads(config_path.read_text())
    heldout = config_path.parent / cfg["heldout"]
    dependencies = config_path.parent / cfg["dependencies"]
    P._require(evaluation_file_pin(heldout) == pins["heldout_sha256"], "heldout changed")
    P._require(P.J.file_sha(dependencies) == pins["judge_dependencies_sha256"], "dependencies changed")
    verify_dependencies(json.loads(dependencies.read_text()), config_path.parent,
                        Path(__file__).resolve().parents[2])
    trainer = config_path.parent / cfg["trainer"]
    scores = {}
    for name, state in (("base", base), ("candidate", candidate)):
        output = P.J.run([trainer, "eval", state, f"data={heldout}", "batch=1",
                          f"seq={cfg['seq']}", f"eval_tokens={cfg['seq']}", "mixed=0"],
                         threads=1, device=cfg["device"], timeout=300)
        (Path(candidate).parent / ("judge-" + name + ".log")).write_text(output)
        losses = [float(line.split()[3]) for line in output.splitlines() if line.startswith("eval ")]
        P._require(len(losses) == 1 and math.isfinite(losses[0]), "missing/invalid native heldout loss")
        scores[name] = losses[0]
    return dict(approved=False, source_package_id=P.check_package(base)["package_id"],
                candidate_package_id=P.check_package(candidate)["package_id"], evaluation_pins=pins,
                heldout_loss=scores, evidence_class="native-replay",
                reason="transport qualification only; broader actor, skill and language gates remain required",
                scope="full M5c heldout masked loss; not a behavioral or learning benchmark")
