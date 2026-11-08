"""Standalone Tern writer + reference CPU proof, not compiled-model admission."""
import os
from pathlib import Path
import subprocess
import sys

from tests.fresh_init_fixture import prepare
from tests.fresh_init_validate import validate
from tests.fresh_init_rejections import check

ROOT=Path(__file__).resolve().parents[1]


def test_fresh_delta_identity_source_clocks_and_refusals(tmp_path):
    case=tmp_path/'fresh';f=prepare(case)
    p=subprocess.run([sys.executable,'-m','tern','tests/latent_fresh_init_probe.tern','fresh-init-probe',
        f['source'],f['request'],f['logical'],f['mapping'],f['profile'],f['inventory_table'],f['output'],f['source_inventory_sha256']],
        cwd=ROOT,text=True,capture_output=True,timeout=45,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':'cpu','TERN_THREADS':'1',
             'OMP_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'})
    assert p.returncode==0,p.stdout+p.stderr
    validate(case)
    check(case)
