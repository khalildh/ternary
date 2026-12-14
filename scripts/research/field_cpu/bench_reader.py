"""Time full indexed answers and check generated text against previously audited controls."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from .pilot import tokenizer


def compare(model, run, reader, index):
    tok = tokenizer(model)
    metrics = []
    for variant in ("4194304", "4194304.short.weighted"):
        results = json.loads((run / f"{variant}.json").read_text())
        for mode in ("fast", "auto"):
            reference = results["modes"]["archive" if mode == "fast" else mode]["rows"]
            state = "-" if mode == "fast" else run / "4194304.state"
            flag = "indexed-weighted" if variant.endswith("weighted") else "indexed"
            command = [reader.resolve(), run / "model.bin", state, index, mode, run / f"{variant}.queries", "6", flag]
            start = time.perf_counter()
            lines = subprocess.check_output(command, text=True).splitlines()
            seconds = time.perf_counter() - start
            for line, expected in zip(lines, reference, strict=True):
                seen, match, ids = line.split()
                answer = tok.decode(list(map(int, ids.split(","))), skip_special_tokens=False).strip()
                if (int(seen), int(match), answer) != (4194304, expected["match"], expected["predicted"]):
                    raise ValueError(f"{variant} {mode}: changed result at {match}")
            metrics.append(dict(variant=variant, mode=mode, seconds=round(seconds, 3),
                                questions=len(lines), correct=sum(row["correct"] for row in reference)))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "run", "reader", "index"):
        p.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))
