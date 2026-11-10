from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stage1_individual_replay import frame


def test_general_preserves_first_token_and_terminal_eot_targets():
    x,y=frame([53,71,0],[1,1,1])
    assert x.tolist()==[0,53,71]
    assert y.tolist()==[53,71,0]


def test_assistant_original_mask_and_long_document_are_exact():
    d=np.arange(1,5735,dtype='<u4');d[-1]=0
    m=np.ones(len(d),dtype='u1');m[0]=m[-1]=0;m[10:30]=0
    x,y=frame(d,m)
    assert len(x)==len(y)==5734 and x[0]==0
    assert np.array_equal(x[1:],d[:-1])
    assert np.array_equal(y,np.where(m,d.astype('<i8'),-1))
