"""Summarize validation-only JF17K transfer of the learned pair mode."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from summarize_nary_adaptive_paths import crossfit, fields


OLD_MODES = [
    "f0", "f1", "f1tn", "q0", "q1", "q1tn", "p1", "p2", "p4",
    "up1", "up2", "up4", "w1", "w2", "qw1",
]


def read(path: Path):
    rows = []
    epochs = []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("DETAIL split=valid "):
                rows.append(fields(line))
            elif line.startswith("TRAIN epoch="):
                epochs.append(fields(line))
    assert len(rows) == 38973
    assert sum(row["kind"] == "0" for row in rows) == 15275
    return rows, epochs


def main() -> None:
    here = Path(__file__).parent
    output = {
        "dataset": "JF17K pinned RAM split, validation only",
        "training": "Tern integer pair-factor perceptron, 16 negatives per association",
        "crossfit": "five folds grouped by statement, role gate minimum 10 training-fold queries",
        "test_evaluated": False,
        "runs": {},
    }
    for n in (10, 30):
        rows, epochs = read(here / f"jf17k_pair_learned_valid_{n}.log.gz")
        assert len(epochs) == n
        original = crossfit([dict(r) for r in rows], 15275, OLD_MODES)
        learned = crossfit([dict(r) for r in rows], 15275,
                           OLD_MODES + ["learned_pair"])
        output["runs"][str(n)] = {
            "training_updates_last_epoch": int(epochs[-1]["updates"]),
            "learned_pair_entries_last_epoch": int(epochs[-1]["learned_pairs"]),
            "p4_validation_mrr": sum(2 / int(r["p4"]) for r in rows) / len(rows),
            "learned_pair_validation_mrr": (
                sum(2 / int(r["learned_pair"]) for r in rows) / len(rows)
            ),
            "original_15_mode_crossfit": original,
            "with_learned_pair_crossfit": learned,
            "crossfit_gain": learned["role_gate_mrr"] - original["role_gate_mrr"],
        }
    (here / "jf17k_pair_learned_transfer_summary.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
