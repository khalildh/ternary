"""Immutable token bytes enter strict common parser without per-token decoding."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph,normalize
from test_actor_json_call import parser

@pytest.fixture(scope='module')
def piece(tmp_path_factory):
    p=tmp_path_factory.mktemp('common_piece')
    src=p/'export.tern'
    src.write_text('import actor_common_piece as P\nP.export(P.build(4,32,16,512),args()[0])\n')
    subprocess.run([sys.executable,'-m','tern',str(src),str(p)],cwd=ROOT,
                   env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire')},capture_output=True,check=True)
    return WireGraph(p),p

def test_admission_bounds_opaque_noop_and_invalid_byte_injection(piece):
    graph,_=piece;rng=np.random.default_rng(789)
    for _ in range(500):
        count,token,off,length,found,outer=(int(rng.integers(-1,b)) for b in (530,6,35,19,3,2))
        valid=0<=token<4 and found==1 and 1<=length<=16 and off>=0 and off+length<=32 and count>=0 and count+length<=512
        enabled=outer==1
        expected=[count+length if enabled and valid else count,length if enabled and valid else int(enabled),
                  off if enabled and valid else -1,int(enabled and not valid)]
        assert graph.step([count,token,off,length,found,outer]).tolist()==expected

def test_split_utf8_and_opaque_piece_native_binding_cpu_simulator(piece,parser,tmp_path):
    graph,meta=parser;selector,source=piece
    normalize(graph.directory,tmp_path/'parser.npy');normalize(source,tmp_path/'piece.npy')
    raw=json.dumps(dict(tool='fs.write',arguments=dict(path='é',text='😀')),ensure_ascii=False,separators=(',',':')).encode()
    cut=raw.index('😀'.encode())+1
    state=np.zeros(meta['state_size'],np.int64);arena=np.zeros(4096,np.int64)
    for b in raw[:cut]:
        out=graph.step(np.r_[state,b,0]);state=out[:meta['state_size']]
        n,off=map(int,out[meta['state_size']:meta['state_size']+2]);arena[off:off+n]=out[meta['state_size']+2:meta['state_size']+2+n]
    np.save(tmp_path/'state.npy',state);np.save(tmp_path/'arena.npy',arena);np.save(tmp_path/'count.npy',np.array([cut],np.int64))
    pieces=[b'ignored',raw[cut:cut+1],raw[cut+1:cut+3],raw[cut+3:]]
    offsets=[];payload=b''
    for p in pieces:offsets.append([len(payload),len(p)]);payload+=p
    codec=tmp_path/'codec';codec.mkdir()
    np.save(codec/'token_piece_offsets.npy',np.array(offsets,np.int64))
    np.save(codec/'token_piece_bytes.npy',np.frombuffer(payload,np.uint8))
    tape=np.array([[0,0],[1,1],[0,0],[2,1],[3,1]],np.int64)
    np.save(tmp_path/'tokens.npy',tape)
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/actor_common_tokens_probe.tern'),
                           str(tmp_path/'parser.npy'),str(codec),str(tmp_path/'piece.npy'),str(tmp_path)],cwd=ROOT,
                          env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'},
                          capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    for b,eof in [*((b,0) for b in raw[cut:]),(0,1)]:
        out=graph.step(np.r_[state,b,eof]);state=out[:meta['state_size']]
        n,off=map(int,out[meta['state_size']:meta['state_size']+2]);arena[off:off+n]=out[meta['state_size']+2:meta['state_size']+2+n]
    np.testing.assert_array_equal(np.load(tmp_path/'actual.npy'),out)
    np.testing.assert_array_equal(np.load(tmp_path/'actual_arena.npy'),arena)
    d=np.load(tmp_path/'descriptors.npy')
    assert d[:,1].tolist()==[0,1,0,2,len(pieces[3])]
    assert d[0,0]==d[1,0]-1 and d[2,0]==d[1,0]
