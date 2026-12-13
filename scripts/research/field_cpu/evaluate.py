"""Evaluate independent greedy questions against a committed prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .pilot import MODEL, MILESTONES, checked, encode, tokenizer


def evaluate(src, out, reader, seen, modes=("auto", "none", "wrong", "archive"), short=False, weighted=False):
    tok = tokenizer(src)
    model = out / "model.bin"
    weights = checked(b"".join((src / f"model.{i:03}.gz").read_bytes() for i in range(6)), MODEL)
    if not model.exists():
        model.write_bytes(weights)
    elif model.read_bytes() != weights:
        raise ValueError("unexpected weights")
    del weights
    cases = [case for case in json.loads((out / "cases.json").read_text())
             if case["position"] + case["length"] <= seen]
    tag = f"{seen}.short" if short else str(seen)
    if weighted:
        tag += ".weighted"
    if short:
        for case in cases:
            place = case["prompt"].split(" for ", 1)[1].split("?", 1)[0]
            case["prompt"] = f"\nQuestion: What is the passkey for {place}?\nAnswer: The passkey is"
    if any(any(ch.isdigit() for ch in case["prompt"]) for case in cases):
        raise ValueError("question contains digits")
    queries = out / f"{tag}.queries"
    queries.write_text("".join(",".join(map(str, encode(tok, c["prompt"]))) + "\n" for c in cases))
    state = out / f"{seen}.state"
    results = dict(seen=seen, state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                   state_bytes=state.stat().st_size, archive_bytes=4*seen, cases=len(cases), modes={})
    for mode in modes:
        # The executable receives tokenized questions. Expected digits and
        # positions stay in the scorer. Always generate six tokens from scratch.
        t0 = time.monotonic()
        proc = subprocess.run([reader.resolve(), model, state, out / "archive.i32", mode, queries, "6",
                               *(["weighted"] if weighted else [])],
                              text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr + proc.stdout)
        rows = []
        for line, case in zip(proc.stdout.splitlines(), cases, strict=True):
            count, match, ids = line.split()
            assert int(count) == seen
            generated = list(map(int, ids.split(",")))
            assert len(generated) == 6
            guess = tok.decode(generated, skip_special_tokens=False).strip()
            pos = case["position"]
            rows.append(dict(position=pos, match=int(match), retrieved=pos <= int(match) < pos + case["length"],
                             expected=case["answer"], predicted=guess, correct=guess == case["answer"]))
        hits = sum(r["retrieved"] for r in rows)
        exact = sum(r["correct"] for r in rows)
        print(seen, mode, f"matched {hits}/{len(rows)}, exact {exact}/{len(rows)}",
              f"in {time.monotonic()-t0:.2f}s", flush=True)
        results["modes"][mode] = dict(matched=hits, exact=exact, rows=rows)
    (out / f"{tag}.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("reader", type=Path)
    p.add_argument("seen", type=int, choices=MILESTONES)
    p.add_argument("--short", action="store_true", help="use the alternative question without repeating the name")
    p.add_argument("--weighted", action="store_true", help="score matching tokens by inverse frequency")
    args = p.parse_args()
    evaluate(args.src, args.out, args.reader, args.seen, short=args.short, weighted=args.weighted)
