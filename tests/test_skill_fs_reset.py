import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from tfs import net as N
from tfs import ref
from tfs.actor_artifact import WireGraph


def test_internal_abort_resets_real_fs_graph_without_touching_files(tmp_path):
    reset_dir=tmp_path/'reset';reset_dir.mkdir()
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_fs_reset_export.tern'),str(reset_dir),'512'],
                           cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    reset=WireGraph(reset_dir)
    N.export(tmp_path/'fs',512,path_slots=16)
    net=N.Net(tmp_path/'fs');lay=net.lay
    spec=ref.Spec(lay,strict=False)
    decoder=net.decoder()
    def feed(token):
        expected=spec.feed(token)
        code,fire,_=decoder.step(token)
        assert int(fire)==int(expected is not None)
        if expected is None:
            assert not code.any()
        else:
            assert net.decode_code(code)==expected
        return expected
    def put(tokens):
        for token in tokens:
            force=feed(token)
            while force is not None:
                force=feed(force)
    def abort():
        phase=0
        for _ in range(3):
            row=reset.step([phase,100])
            assert row[1]==1
            feed(int(row[2]))
            phase=int(row[0])
        assert phase==0 and row[3]==1
    feed(0)
    key=list(b'keep/this')
    put([lay.WRITE,*key,lay.TEXT,*b'original',lay.END])
    saved=[(p,tuple(t)) for p,t in spec.files]
    # Abort an incomplete path, then an incomplete body. A cleared frontend
    # alone would leave these parser histories capable of accepting stray END.
    for partial in ([lay.WRITE,*b'bad'],[lay.WRITE,*b'new',lay.TEXT,*b'partial']):
        for token in partial:
            assert feed(token) is None
        abort()
        assert [(p,tuple(t)) for p,t in spec.files]==saved
    put([lay.READ,*key,lay.END])
    assert list(spec.files[0][1])==list(b'original')
    # Interrupt a copied response; reset must also leave its DATA phase.
    for token in [lay.READ,*key,lay.END,lay.DATA,ord('o')]:
        feed(token)
    abort()
    assert [(p,tuple(t)) for p,t in spec.files]==saved
    # Subsequent write/read matches a clean reference with the committed file.
    put([lay.WRITE,*b'new',lay.TEXT,*b'ok',lay.END])
    put([lay.READ,*b'new',lay.END])
    assert spec.live_files()==[(0,tuple(key),tuple(b'original')),(1,tuple(b'new'),tuple(b'ok'))]
    assert decoder.wire('n_files')==2
