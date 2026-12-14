"""Execute frozen 32-node transition models against compiled actor tasks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tfs import latent_actor_chains as actor
from tfs.actor_graph_curriculum import V
from tfs.actor_mid import Skill
from tfs.region import Nets
from tfs.shared_actor import tied_parameters
from triadic.fern_probe import normalized
from triadic.looped_ffn import integer_init
from triadic.step_loops import GraphTrainer, H, integer_matmuls

MODES = {"plain": 0, "norm": 0, "reset2": 2, "reset8": 8}


def evaluate(data, checkpoint, seed, count):
    cfg = H.Cfg(*np.load(data/"cfg.npy").tolist())
    params = tied_parameters(integer_init(cfg, 0))
    nets = Nets(data/"actors", V)
    nets.control.fast = nets.permission.fast = True
    skill = Skill(data)
    tasks = json.loads((data/"manifest.json").read_text())["test_tasks"]
    if not 0 < count <= min(len(tasks[str(length)]) for length in (4, 8, 16)):
        raise ValueError("invalid number of cases per length")
    with np.load(checkpoint) as weights:
        model = GraphTrainer(seed, names=32, batch=1, trace=False, params=dict(weights))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for length in (4, 8, 16):
        for mode, interval in MODES.items():
            transition = (lambda h, initial: normalized(h)[0]) if mode == "norm" else None
            rows = []
            for index in range(count):
                case = tasks[str(length)][index]
                layout = 85700 + length*100 + index
                with integer_matmuls():
                    row = actor.run(model, cfg, params, nets, skill, case, layout, interval,
                                    exact_child=True, transition=transition)
                rows.append(row)
            keys = ("transition_correct", "complete_chain", "correct_ordered_requests",
                    "answer_correct", "filesystem_correct", "explicit_state_checks",
                    "forbidden_attention", "query_resets", "children")
            yield dict(seed=seed, checkpoint_sha256=digest, mode=mode, length=length,
                       count=count, **{k: sum(int(row[k]) for row in rows) for k in keys})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=4)
    for result in evaluate(**vars(parser.parse_args())):
        print(json.dumps(result), flush=True)
