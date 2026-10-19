"""Images and words in triadic memories (examples/vlm_memory.tern, triadic/vlm_memory_data.py, triadic/README.md
section 59): on synthetic data the three mappings behave as designed, and the real-data reader parses docs/vlm.md's
layout (a tiny fake data/vlm)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tern import target

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "vlm_memory.tern"


def prep(*args):
    r = subprocess.run([sys.executable, "-m", "triadic.vlm_memory_data", *map(str, args)], capture_output=True,
                       text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr
    return r.stdout


def scores(out):
    """{mapping: {stored, new, retrieval}} from the program's lines."""
    res = {}
    for line in out.splitlines():
        w = line.split()
        if not w or w[0] not in ("A", "B", "C"):
            continue
        name = w[0] + (" " + w[1] if w[0] == "C" else "")
        vals = {w[i - 1].rstrip(":"): float(w[i]) for i in range(1, len(w)) if w[i - 1] in ("stored", "new", "retrieval")}
        res[name] = vals
    return res


def test_synthetic_mappings(tmp_path):
    d = tmp_path / "syn"
    prep("synthetic", "--out", d, "--stored", 300, "--new", 100)
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(d)], capture_output=True, text=True, cwd=ROOT,
                       timeout=900 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    s = scores(r.stdout)
    assert s["A"]["stored"] > 0.95 and s["A"]["new"] < 0.1           # a random pointer: exact, blind to new images
    assert s["A"]["retrieval"] > 0.8
    assert s["B"]["new"] > 0.2                                        # overlapping codes carry words to new images
    assert s["C frame"]["stored"] > 0.95 and s["C frame"]["new"] > s["A"]["new"] + 0.15


def test_real_reader(tmp_path):
    vlm = tmp_path / "vlm"
    (vlm / "raw").mkdir(parents=True)
    (vlm / "feats").mkdir()
    names = [f"{i:012d}.jpg" for i in range(6)]
    rng = np.random.default_rng(0)
    np.save(vlm / "feats" / "f16_00000.npy", rng.normal(0, 1, (6, 64, 768)).astype(np.float16))
    (vlm / "feats" / "names_00000.txt").write_text("\n".join(names) + "\n")
    caps = {"images": [{"id": i, "file_name": nm} for i, nm in enumerate(names)],
            "annotations": [{"image_id": i, "caption": c}
                            for i in range(6) for c in [f"A red bus on a street number{i}.", "The red bus is parked.",
                                                       "A bus near a building.", "Red bus and people.", "A street scene."]]}
    (vlm / "raw" / "captions_train2017.json").write_text(json.dumps(caps))
    out = tmp_path / "out"
    prep("real", "--vlm", vlm, "--out", out, "--stored", 4, "--new", 2, "--k", 3)
    X, W, split = np.load(out / "feats.npy"), np.load(out / "words.npy"), np.load(out / "split.npy")
    vocab = (out / "vocab.txt").read_text().split()
    assert X.shape == (6, 768) and X.dtype == np.int8 and np.abs(X).max() == 127
    assert W.shape == (6, 3) and list(split) == [0, 0, 0, 0, 1, 1]
    assert [vocab[j] for j in W[0]] == ["bus", "red", "street"]       # most captions first, ties alphabetical


import pytest  # noqa: E402


@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)")
def test_compiled_matches_interpreter(tmp_path):
    from tern.compiler import build

    d = tmp_path / "syn"
    prep("synthetic", "--out", d, "--stored", 150, "--new", 50)
    exe = str(tmp_path / "vlm_memory")
    build(PROG.read_text(), exe, str(PROG))
    run = lambda cmd: subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900 * target.TIME_SCALE).stdout
    assert run([exe, str(d)]) == run([sys.executable, "-m", "tern", str(PROG), str(d)])
