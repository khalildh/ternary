"""Exact fresh-delta receipt/member gates with tiny synthetic files only."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def materializer():
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('mixed_materializer_fixture',root/'scripts/stage1_mixed_input_view.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


@pytest.fixture
def delta(tmp_path,materializer):
    path=tmp_path/'delta';path.mkdir();entries=[]
    for i in range(23):
        name=f'part{i:02d}.bin';p=path/name;p.write_bytes(bytes([i]))
        entries.append(dict(path=name,size=1,sha256=materializer.sha(p)))
    text='fresh-latent-delta-v1\n'+''.join(f"{e['path']}:{e['size']}:{e['sha256']}\n" for e in entries)
    receipt=dict(output_inventory=entries,output_inventory_sha256=hashlib.sha256(text.encode()).hexdigest())
    (path/'native_init.json').write_text(json.dumps(receipt));return path,receipt


def test_exact_declared_files_pass(materializer,delta):
    path,r=delta;assert len(materializer.validate_delta(path,r))==23


@pytest.mark.parametrize('fault',['extra','missing','duplicate','absolute','parent','dot','backslash','symlink','hardlink','digest','emptydir'])
def test_undeclared_duplicate_alias_and_digest_are_rejected(materializer,delta,fault):
    path,r=delta
    if fault=='extra':(path/'extra').write_text('undeclared')
    elif fault=='missing':(path/'part00.bin').unlink()
    elif fault=='duplicate':r['output_inventory'][1]=r['output_inventory'][0].copy()
    elif fault in ['absolute','parent','dot','backslash']:
        r['output_inventory'][0]['path']={'absolute':'/tmp/fixture','parent':'../fixture','dot':'a/../part00.bin','backslash':'a\\part00.bin'}[fault]
    elif fault=='symlink':
        (path/'part01.bin').unlink();(path/'part01.bin').symlink_to('part00.bin')
    elif fault=='hardlink':
        (path/'part01.bin').unlink();os.link(path/'part00.bin',path/'part01.bin')
    elif fault=='digest':r['output_inventory_sha256']='0'*64
    elif fault=='emptydir':(path/'undeclared').mkdir()
    with pytest.raises(AssertionError):materializer.validate_delta(path,r)
