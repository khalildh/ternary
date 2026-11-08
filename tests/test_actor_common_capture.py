"""The saved CALL suffix stays bound to the original subject across feedback."""
import os
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT


def test_capture_precedes_subject_and_controller_rebinding(tmp_path):
    source=tmp_path/'capture.tern'
    source.write_text('''import actor_common_capture as C
let p=args()[0]
let subject=tensor([4,9,17,0,2,0,0,17,1],"int64")
let control=zeros("int64",[53])
let data=zeros("int64",[19])
let suffix=tensor([4,2,0,0,1,4096,51,0,0,1],"int64")
for i in 0..10 { control[43+i]=suffix[i] }
gpu_batch_begin()
launch(C.capture,1,subject,control,data,32)
gpu_batch_end()
subject[0]=2;subject[7]=18
for i in 0..10 { control[43+i]=0 }
save_tensor(p+"/captured.npy",data)
gpu_batch_begin()
launch(C.clear,1,data)
gpu_batch_end()
save_tensor(p+"/cleared.npy",data)
''')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(tmp_path)],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},
                        capture_output=True,text=True,timeout=10)
    assert proc.returncode==0,proc.stdout+proc.stderr
    assert np.load(tmp_path/'captured.npy').tolist()==[4,9,17,0,2,0,0,17,1,4,2,0,0,1,4096,51,0,0,1]
    expected=np.zeros(19,np.int64);expected[[0,9]]=-1
    np.testing.assert_array_equal(np.load(tmp_path/'cleared.npy'),expected)
