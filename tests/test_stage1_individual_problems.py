import importlib.util
from pathlib import Path

import numpy as np
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/stage1_individual_problems.py'
spec=importlib.util.spec_from_file_location('individual_problems',path)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_long_problem_keeps_opener_tail_and_reserved_targets():
    # The prior 1024-boundary clipping must not recur for a 1100-token problem.
    tokens=np.arange(1100,dtype='<u4')+100
    tokens[0]=0;tokens[20]=177286;tokens[-1]=4
    mask=np.zeros(1100,dtype='u1');mask[20:30]=1;mask[-1]=1
    mask[25]=0  # A reserved/external target must remain masked.
    inputs,targets=m.whole_row(tokens,mask,m.canonical_digest(tokens))
    assert len(inputs)==1099 and inputs[0]==0 and inputs[20]==177286
    assert targets[19]==177286 and targets[24]==-1 and targets[-1]==4
    assert targets.dtype==np.dtype('<i8')


def test_clipped_or_changed_source_rejected():
    source=np.array([0,2,100,4,3,177286,177291,4],dtype='<u4')
    mask=np.array([0,0,0,0,0,1,1,1],dtype='u1')
    digest=m.canonical_digest(source)
    with pytest.raises(AssertionError,match='BOS-first'):
        m.whole_row(source[2:],mask[2:],digest)
    changed=source.copy();changed[6]=177292
    with pytest.raises(AssertionError,match='digest differs'):
        m.whole_row(changed,mask,digest)


def test_repeat_filler_deduplicated_but_conflicts_rejected(tmp_path):
    p=tmp_path/'pack.tsv'
    p.write_text('0\t0\t8\tabc\n1\t0\t8\tabc\n1\t8\t9\tdef\n')
    spans,repeats=m.unique_spans(p)
    assert spans=={0:(8,'abc'),8:(9,'def')} and repeats==1
    p.write_text('0\t0\t8\tabc\n1\t0\t9\tabc\n')
    with pytest.raises(AssertionError,match='conflicting'):
        m.unique_spans(p)
