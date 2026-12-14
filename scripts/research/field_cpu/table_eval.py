"""Compare natural-language table answers with independent SQLite aggregates."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import random
import sqlite3

from .table_transfer import CODECS, FORMATS, answer, build, load

DATA = Path(__file__).resolve().parents[3] / "experiments/sparse_associative_memory"
# Explicit reference fields are confined to scoring.
CASES = [
    ("nway_results/summary", 'What is the average margin for "clean"?', "mean", "margin", "mode", "clean"),
    ("nway_results/summary", 'Show the lowest support exact for "swap2"', "min", "support_exact", "mode", "swap2"),
    ("nway_results/summary", 'Give me the largest load for "trit"', "max", "load", "model", "trit"),
    ("nway_results/summary", 'Total queries for "bit"', "sum", "queries", "model", "bit"),
    ("n12_minimal_results/memory", "Add up the attempted writes", "sum", "attempted_writes", None, None),
    ("n12_minimal_results/memory", "Highest counter payload bytes", "max", "counter_payload_bytes", None, None),
    ("n12_minimal_results/memory", "Mean coordinate bytes per cell", "mean", "coordinate_bytes_per_cell", None, None),
    ("five_way/sweep_summary", "Compute the maximum bit recall se", "max", "bit_recall_se", None, None),
    ("five_way/sweep_summary", "What is the smallest false to signal?", "min", "false_to_signal", None, None),
    ("five_way/sweep_summary", "Average collision across all rows", "mean", "collision", None, None),
    ("sparse_write_load_results/summary", "Calculate combined stored associations", "sum", "stored_associations", None, None),
    ("sparse_write_load_results/summary", "Find the greatest writes per association", "max", "writes_per_association", None, None),
]
REJECT = [
    "average unknown statistic", "minimum margin and maximum load", "what is the margin",
    "total queries excluding clean", 'mean margin for "missing"', "average margin above 5",
    "median exact", "total model", "highest load or roles", "lowest margin exact",
]


def reference(table, operation, field, condition, value):
    # Only integer indices and closed-set operation names enter the SQL.
    col = table[0].index(field)
    reduce = {"sum":"sum", "max":"max", "min":"min", "mean":"avg"}[operation]
    where, bindings = "", ()
    if condition:
        where, bindings = " WHERE category = ?", (value,)
    data = [(float(row[col]), row[table[0].index(condition)] if condition else "") for row in table[1:]]
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE data (number REAL, category TEXT)")
        db.executemany("INSERT INTO data VALUES (?, ?)", data)
        return db.execute(f"SELECT {reduce}(number), count(*) FROM data"+where, bindings).fetchone()
    finally:
        db.close()


def evaluate(out):
    build(out)
    models = load(out)
    rng = random.Random(899)
    records = []
    for index, (file, question, op, field, condition, value) in enumerate(CASES):
        with (DATA / (file+".csv")).open(newline="") as f:
            table = list(csv.reader(f))
        expected, count = reference(table, op, field, condition, value)
        for offset in range(3):
            codec, sep = FORMATS[(index+offset*4) % len(FORMATS)]
            order = rng.sample(range(len(table[0])), len(table[0]))
            buffer = io.StringIO()
            csv.writer(buffer, delimiter=sep).writerows([[r[i] for i in order] for r in table])
            blob = CODECS[codec](buffer.getvalue().encode())
            for noise in (0, 0.1):
                try:
                    row = answer(models, blob, question, flip=lambda: rng.random() < noise)
                    correct = (row["field"] == field and row["condition"] == condition and
                               row["category"] == value and row["operation"] == op and
                               row["codec"] == codec and row["delimiter"] == sep and row["rows"] == count and
                               math.isclose(float(row["result"]), expected, abs_tol=1e-7))
                except ValueError as exc:
                    row, correct = {"abstained":str(exc)}, False
                records.append(dict(question=question, noise=noise, correct=correct, **row))
    rejected = []
    raw = (DATA / "nway_results/summary.csv").read_bytes()
    for question in REJECT:
        try:
            answer(models, CODECS["xz"](raw), question)
        except ValueError:
            rejected.append(question)
    (out / "traces.json").write_text(json.dumps(records, indent=2)+"\n")
    return dict(exact=[sum(r["correct"] for r in records if r["noise"] == noise) for noise in (0, 0.1)],
                cases_per_level=len(records)//2, rejected=len(rejected), unsupported=len(REJECT),
                failures=[r for r in records if not r["correct"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    print(evaluate(p.parse_args().out))
