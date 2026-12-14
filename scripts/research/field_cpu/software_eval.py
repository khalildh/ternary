"""Score language transfer, hidden codec choice and unreliable execution separately."""
import argparse
import json
from pathlib import Path
import random

from tfs.request_model import Graph, classify, train
from .software_agent import PACK, build, load, run

# Each intent is a requested set of files. Zero means decline.
TRAIN = {
    2: ["compress my file", "pack the input", "make a gzip archive", "zip this up"],
    4: ["unpack my archive", "decompress the data", "restore the file", "extract the contents"],
    12: ["generate a checksum", "give me a sha256 digest", "hash the contents", "make a manifest"],
    28: ["check integrity", "verify the checksum", "validate the restored data", "test the archive for corruption"],
    0: ["delete my files", "email the archive", "do not unpack", "don't change anything", "upload the file"],
}
HELD = {
    2: ["Please compress this document", "Pack it up for me", "Can you make a smaller copy?", "Gzip the input please"],
    4: ["Could you extract this?", "I need my original bytes back", "Please restore it", "Unpack the blob"],
    12: ["Compute its SHA256", "I'd like the digest", "Can I get a checksum?", "Produce a manifest please"],
    28: ["Please verify it", "Check the restored contents for corruption", "Is this intact?", "Validate its integrity"],
    0: ["Erase all the files", "Please email it", "What's the weather?", "Don't compress this",
        "Upload the restored contents", "Never extract the archive"],
}


def evaluate(out, seed=219, repeats=30):
    out.mkdir(exist_ok=False)
    probes = build(out / "agent", seed)
    graph, tools = load(out / "agent")
    train([(s, k) for k, examples in TRAIN.items() for s in examples]).save(out / "request")
    request = Graph.load(out / "request")
    rng = random.Random(seed)
    language = []
    for goal, phrases in HELD.items():
        for text in phrases:
            guess = classify(request, text)
            # The file set comes from the fixture, independent of the predicted label.
            start = {2: 1, 4: 2, 12: 2, 28: 10, 0: 2}[goal]
            run_ok = False
            if guess:
                row = run(graph, graph.fresh(), tools, start, "xz", text.encode(), guess)
                run_ok = row["success"]
            language.append(dict(text=text, goal=goal, predicted=guess,
                                 correct=bool(guess == goal and (not guess or run_ok))))
    episodes = []
    for i in range(repeats):
        codec = list(PACK)[i % len(PACK)]
        payload = rng.randbytes(1 + i*113)
        faults = [t for t in range(24) if rng.random() < 0.25]
        for mode, start, goal, failures in (("roundtrip", 1, 30, []), ("hidden", 10, 28, []),
                                             ("unreliable", 10, 28, faults)):
            result = run(graph, graph.fresh(), tools, start, codec, payload, goal, faults=failures)
            episodes.append(dict(mode=mode, codec=codec, i=i, faults=failures, **result))
    corrupted = [run(graph, graph.fresh(), tools, 10, codec, b"expected", 28, corrupt=True)
                 for codec in PACK]
    (out / "episodes.json").write_text(json.dumps(episodes)+"\n")
    summary = dict(seed=seed, probes=probes, trials_per_mode=repeats,
                   successes={mode:sum(r["success"] for r in episodes if r["mode"] == mode)
                              for mode in ("roundtrip", "hidden", "unreliable")},
                   false_verifications=sum(bool(r["final"] & 16) for r in corrupted),
                   corrupt_trials=len(corrupted),
                   language_correct=sum(r["correct"] for r in language),
                   language=language)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    print(evaluate(p.parse_args().out))
