import json

import pytest

from tfs import tools as T


def test_canonical_metadata_is_explicit_and_legacy_spec_rejects():
    tool=T.FsTool(512,1024,path_slots=64,field_codec=T.FS_CANONICAL_BYTES)
    assert tool.config()=={'path_slots':64,'field_codec':'utf8-bytes-v2'}
    assert tool.tokens()==T.FsTool(512,1024).tokens()
    with pytest.raises(ValueError,match='ABI2 byte replay'):
        tool.spec()
    for codec,slots in (('unknown',64),(T.FS_CANONICAL_BYTES,8)):
        with pytest.raises(ValueError):
            T.FsTool(512,1024,path_slots=slots,field_codec=codec)


def test_legacy_loader_rejects_before_any_model_or_graph_weights(tmp_path,monkeypatch):
    row=dict(kind='fs',lo=512,S=139,dir='tfs',path_slots=64,field_codec=T.FS_CANONICAL_BYTES)
    (tmp_path/'tools.json').write_text(json.dumps(dict(v0=512,V=1024,tools=[row])))
    def raw_only(*args):raise RuntimeError('graph-only loader reached')
    monkeypatch.setattr(T,'weight_source',raw_only)
    with pytest.raises(ValueError,match='legacy token loading is disabled'):
        T.Toolset.load(tmp_path)
    with pytest.raises(RuntimeError,match='graph-only loader reached'):
        T.Toolset.load(tmp_path,allow_canonical=True)
