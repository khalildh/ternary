"""examples/next_synth/recall_tasks.tern, the long-context phase's fixed-length recall evaluations
(docs/long_context_phase.md §1 item 2): on the held-out filler and books with the 3^11 tokenizer, every item fits its
token budget (88-100 % of L, the count modelbench scores), the depths are balanced, the answers are where the kinds
say, the same seed gives the same bytes, and the files are NEVER_TRAIN (bench/tasks.py)."""

import collections
import json
import subprocess

import pytest

from tern import target
from tern.compiler import build
from ternary.paths import DATA, ROOT

PROG = ROOT / "examples" / "next_synth" / "recall_tasks.tern"
FILLER = DATA / "next-pile" / "tmp" / "filler.valid.txt"
BOOKS = DATA / "mix" / "text" / "gutenberg.valid.txt"
TOK = DATA / "next" / "tokenizer.json"


@pytest.mark.skipif(not (FILLER.exists() and BOOKS.exists() and TOK.exists()), reason="needs data/next-pile, data/mix")
@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a native target")
def test_recall_tasks(tmp_path):
    exe = tmp_path / "recall_tasks"
    build(PROG.read_text(), exe, PROG)
    outs = []
    for tag in ("a", "b"):
        d = tmp_path / tag
        d.mkdir()
        r = subprocess.run([str(exe), str(d), "7", str(FILLER), str(BOOKS), str(TOK), "lens=256,512", "n=6"],
                           capture_output=True, text=True, timeout=900, cwd=ROOT)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        outs.append(d)
    for kind in ("passkey", "locks", "mqar", "bookqa"):
        for L in (256, 512):
            name = f"next_recall_{kind}_{L}.jsonl"
            a, b = (o / name for o in outs)
            assert a.read_bytes() == b.read_bytes(), name
            items = [json.loads(x) for x in a.read_text().splitlines()]
            assert len(items) == 6
            assert collections.Counter(i["depth"] for i in items) == {10: 2, 50: 2, 90: 2}
            for i in items:
                assert i["kind"] == kind and i["len"] == L and i["context"] and i["target"]
                assert 0.88 * L <= i["tokens"] <= L, (name, i["tokens"])
                if kind in ("passkey", "locks"):
                    key = i["target"].strip().rstrip(".")
                    assert i["context"].count(key) >= 1 and i["context"].rstrip().endswith("is")
                elif kind == "mqar":
                    k = i["context"].rstrip().splitlines()[-1].rstrip(" :")
                    assert f"{k} : {i['target'].strip()}" in i["context"]
                else:
                    assert i["context"].endswith('Answer: "...') and i["target"].endswith('"')
    import sys
    sys.path.insert(0, str(ROOT))
    from bench.tasks import NEVER_TRAIN
    assert "next_recall_passkey_8192" in NEVER_TRAIN and "next_recall_bookqa_1024" in NEVER_TRAIN
