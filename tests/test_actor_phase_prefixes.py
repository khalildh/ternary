"""Corpus selection is staging only; native authorization cannot be fabricated."""
import json
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT,BUILD
from tfs.actor_phase_prefixes import select


def test_preserved_actor_prefixes_are_exact_bounded_split_and_uncaptured(tmp_path):
    corpus=BUILD/'skills_native_next6/actor_curriculum_v2'
    if not corpus.exists():pytest.skip('local preserved versioned actor corpus unavailable')
    meta=json.loads((corpus/'meta.json').read_text());parser=tmp_path/'parser';parser.mkdir()
    proc=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_parser_export.tern'),
        str(parser),str(meta['layout']['v0']),'64'],cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0,proc.stdout+proc.stderr
    out=tmp_path/'prefixes';identity=select(corpus,parser,out)
    assert identity['records']==8 and identity['authorization_captured'] is False
    rows=[json.loads(line) for line in (out/'prefix_records.jsonl').read_text().splitlines()]
    assert {r['split'] for r in rows}=={'train','valid'}
    assert {r['family'] for r in rows}=={'nested','delegate','cancel','discovery'}
    assert {r['actor_id'] for r in rows}=={0,1}
    assert {r['k'] for r in rows}=={1,2}
    hashes=set()
    for r in rows:
        tokens=np.load(out/r['prefix_file'])
        assert tokens.shape==(r['n'],) and 0<r['n']<=64
        assert meta['layout']['v0']+7 not in tokens and r['authorization_captured'] is False
        assert r['prefix_sha256'] not in hashes
        hashes.add(r['prefix_sha256'])
        assert not (out/Path(r['prefix_file']).parent/'targets.npy').exists()

from pathlib import Path
