"""Score confirmed wording on different tables and reject altered conditions."""
import argparse
import csv
import json
from pathlib import Path

from .schema_memory import store
from .table_dialogue import KEY, session
from .table_eval import DATA, reference
from .table_transfer import CODECS, load

FORMS = {
    "min": "How low did {} get",
    "max": "How high did {} get",
    "sum": "What does {} amount to altogether",
    "mean": "What is the typical reading of {}",
}
TARGETS = {
    "five_way/sweep_summary": ("bit_recall", "collision", "false_to_signal"),
    "n12_minimal_results/memory": ("occupied_cells", "counter_payload_bytes", "attempted_writes"),
    "sparse_write_load_results/summary": ("stored_associations", "cell_loss", "writes_per_association"),
}


def evaluate(models, snapshot):
    data = (DATA / "nway_results/summary.csv").read_bytes()
    teacher, _ = session(models, CODECS["gzip"](data), snapshot)
    for op, form in FORMS.items():
        result = teacher.ask_or_clarify(form.format("margin")+"?")
        if "abstained" not in result:
            raise ValueError("expected unfamiliar wording")
        teacher.specify("margin", op, remember=True)
    updated = store(snapshot, KEY, teacher.phrases.export())
    scores = dict(cases=0, before=0, after=0, modified_abstentions=0, confirmations=len(FORMS),
                  snapshot_bytes=len(updated))
    for name, fields in TARGETS.items():
        path = DATA / (name+".csv")
        blob = CODECS["xz"](path.read_bytes())
        before, _ = session(models, blob, snapshot)
        after, _ = session(models, blob, updated)
        with path.open(newline="") as src:
            table = list(csv.reader(src))
        for field in fields:
            for op, form in FORMS.items():
                expected, count = reference(table, op, field, None, None)
                text = form.format(field.replace("_", " "))
                scores["cases"] += 1
                for which, agent in (("before", before), ("after", after)):
                    row = agent.ask_or_clarify(text+"?")
                    scores[which] += int(row.get("field") == field and row["operation"] == op
                                         and row["rows"] == count and abs(float(row["result"])-expected) < 1e-7)
                modified = after.ask_or_clarify(text+" after Tuesday?")
                scores["modified_abstentions"] += int("abstained" in modified)
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("snapshot", type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(load(args.models), args.snapshot.read_bytes()), indent=2))
