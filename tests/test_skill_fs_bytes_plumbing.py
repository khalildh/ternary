"""Unit-only canonical replay plumbing; the sink is not a filesystem proof.

Actual FS64 semantics/reset have separate exported-graph tests. This bounded
one-head sink records byte history to expose selector/UTF8/copy wiring mistakes
without a GPU lease or large real-vocabulary allocations.
"""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from ternary.paths import ROOT
from tfs import tools
from tfs.field_codec import byte_alphabet
from tfs.skill_control import compile_fs_profile


def profile(tmp_path, *, extra_tokens=(), code_bits=18):
    ids={character:byte for character,byte in byte_alphabet().items()}
    ids.update({'key':256,'<|fs_end|><|fs_write|>':257})
    ids.update({'dummy'+str(index):index for index in range(258,512)})
    tool=tools.FsTool(512,651+len(extra_tokens),path_slots=64)
    tokenizer=tmp_path/'tokenizer.json'
    tokenizer.write_text(json.dumps(dict(model=dict(type='BPE',vocab=ids),decoder=dict(type='ByteLevel'),
        added_tokens=[dict(id=512+i,content=piece,special=True) for i,piece in enumerate([*tool.tokens(),*extra_tokens])])))
    nb=code_bits
    features=np.array([[*[(2*((token>>bit)&1)-1) for bit in range(nb)],int(token>=512)] for token in range(tool.V)],np.int64)
    empty=np.zeros(0,np.int64)
    head=SimpleNamespace(depth=1,hd=1,q=(empty,empty,empty),k=(empty,empty,empty),
                         v=list(range(nb)),o=list(range(22,22+nb)),name='record')
    tool.net=SimpleNamespace(NS=64,TREAL=256,n=4+2*nb,nb=nb,kind='fs',fw=list(range(nb+1)),
        fnames=[*[f'code{b}' for b in range(nb)],'MARK'],ftable=features,pw=[],pnames=[],
        cw=[nb+1,nb+2,nb+3],cv=[1,0,nb],op_w=[],op_d=[],op_l=(empty,empty,empty),op_g=(empty,empty,empty),
        heads=[SimpleNamespace(**{**vars(head),'o':list(range(nb+4,2*nb+4))})],out_w=list(range(nb)),fire_w=nb+2,notfire_w=nb+3,names={'d_copy':nb+2},
        pos_features=lambda positions:np.zeros((len(positions),0),np.int64))
    directory=tmp_path/'profile'
    compile_fs_profile(tool,directory,tokenizer,base_vocabulary=512,capability_id=0,component_id=0,
                       capacity=256,payload_limit=128)
    return tool,directory


def test_cpu_simulator_records_canonical_bytes_opaque_utf8_and_abort(tmp_path,monkeypatch):
    tool,directory=profile(tmp_path)
    lay=tool.lay
    rows=[]
    expected=[]
    def raw(tokens,role=0,ticket=41):
        rows.extend([token,role,1,ticket] for token in tokens)
    raw([0,lay.WRITE,256,lay.TEXT,257,lay.END])
    expected += [0,lay.WRITE,*b'key',lay.TEXT,*b'<|fs_end|><|fs_write|>',lay.END]
    # Common/direct aliases produce the same canonical key, with no second
    # native accepted_start for the role5 adapter's previously accepted ticket.
    raw([lay.WRITE,*b'key',lay.TEXT,*b'ok',lay.END],role=5,ticket=51)
    expected += [lay.WRITE,*b'key',lay.TEXT,*b'ok',lay.END]
    raw([lay.WRITE,0xc3])
    raw([lay.WRITE],role=3)
    raw([0xa9,lay.TEXT,ord('x'),lay.END])
    expected += [lay.WRITE,0xc3,0xa9,lay.TEXT,ord('x'),lay.END]
    # Invalid continuation must not clock the bad byte; internal reset follows.
    raw([lay.WRITE,0xc3,ord('a')])
    expected += [lay.WRITE,0xc3,lay.WRITE,lay.END,lay.ERR]
    raw([lay.WRITE,256,lay.TEXT,*b'new',lay.END])
    expected += [lay.WRITE,*b'key',lay.TEXT,*b'new',lay.END]
    np.save(tmp_path/'tape.npy',np.array(rows,np.int64))
    monkeypatch.setenv('TERN_PATH',str(ROOT/'examples'))
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/skill_fs_bytes_probe.tern'),
        str(directory),str(tmp_path/'tape.npy'),str(tmp_path/'result.npy'),str(tmp_path/'cache.npy')],
        cwd=ROOT,capture_output=True,text=True,timeout=30,env={**os.environ,'TERN_DEVICE':'cpu'})
    assert result.returncode==0,result.stdout+result.stderr
    artifact=np.load(directory/'fs.npy');cache=np.load(tmp_path/'cache.npy');capture=np.load(tmp_path/'result.npy')
    head=artifact[9]
    offset=int(artifact[head+10])
    codes=cache[offset:offset+len(expected)*18].reshape(-1,18)
    actual=[sum((1<<bit) for bit,value in enumerate(row) if value>0) for row in codes]
    assert actual==expected
    assert capture[-1,14]==len(expected)
    assert capture[-1,16]==0
    assert np.count_nonzero(capture[:,0]>=0)==4  # common adapter did not charge a native opener
    invalid_row=next(index for index,row in enumerate(rows) if row[0]==ord('a'))
    assert capture[invalid_row,3:6].tolist()==[0,2,100]


def test_atomic_common_span_private_arena_mirror_empty_and_stale_ticket(tmp_path,monkeypatch):
    from tfs.actor_artifact import normalize
    tool,directory=profile(tmp_path)
    wire=tmp_path/'common-wire';wire.mkdir()
    build=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_common_span_export.tern'),
                          str(wire),str(tool.lo),'64'],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert build.returncode==0,build.stdout+build.stderr
    normalize(wire,tmp_path/'common.npy')
    body='é<|fs_end|>'.encode()
    arena=np.frombuffer(b'key'+body,dtype=np.uint8).astype(np.int64)
    np.save(tmp_path/'arena.npy',arena)
    monkeypatch.setenv('TERN_PATH',str(ROOT/'examples'))
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/skill_fs_common_span.tern'),str(directory),
                           str(tmp_path/'common.npy'),str(tmp_path/'arena.npy'),str(tmp_path/'rows.npy'),str(tmp_path/'cache.npy')],
                          cwd=ROOT,capture_output=True,text=True,timeout=30,env={**os.environ,'TERN_DEVICE':'cpu'})
    assert result.returncode==0,result.stdout+result.stderr
    rows=np.load(tmp_path/'rows.npy')
    assert rows[:,0].tolist()==[2,5,6,6,6+len(body),7+len(body)]
    assert rows[:,1].tolist()==[0,3,0,0,len(body),0]
    assert rows[:,2].tolist()==[1,1,2,2,2,0]
    assert (rows[:,3]==-1).all()  # existing COMMON ticket never charges a native start
    assert rows[3,4:6].tolist()==[0,0]  # valid empty STRING is not TOKEN_INVALID
    # The sink deliberately produces no result at END; this fixture proves byte
    # plumbing only. Actual FS semantics have separate CPU/native Metal proofs.
    assert rows[-1,4:6].tolist()==[2,2]
    artifact=np.load(directory/'fs.npy');cache=np.load(tmp_path/'cache.npy');h=artifact[9]
    offset=int(artifact[h+10]);expected=[0,512,*b'key',515,*body,516]
    codes=cache[offset:offset+len(expected)*18].reshape(-1,18)
    actual=[sum(1<<bit for bit,value in enumerate(row) if value>0) for row in codes]
    assert actual==expected
