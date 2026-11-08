"""Verify saved genuine native evidence, and reject independently changed wires."""
from pathlib import Path
import shutil

import numpy as np
import pytest

from ternary.paths import BUILD
from scripts.research_actors.verify_common_fs import verify

PROOF=BUILD/'stage1/actor_common_fs_v1'
pytestmark=pytest.mark.skipif(not (PROOF/'verified.json').exists(),reason='requires separately leased native CommonFS evidence')

def test_actual_native_common_fs_certification():
    result=verify(PROOF)
    assert result['native_steps']==98
    assert [c['calls'] for c in result['cases']]==[1,2,3,4,5,6,6]

@pytest.mark.parametrize('name,column', [('case_0.parsed.npy',-5),('case_0.trace.npy',45),
                                          ('case_0.trace.npy',122),('case_0.trace.npy',194),
                                          ('case_1.trace.npy',254+18)])
def test_changed_parser_controller_ledger_or_native_force_is_not_certified(tmp_path,name,column):
    # Immutable source artifacts stay symlinked; only the selected output is
    # copied. Never alter the preserved GPU evidence or source inputs.
    for source in PROOF.rglob('*'):
        relative=source.relative_to(PROOF);target=tmp_path/relative
        if source.is_dir():target.mkdir(exist_ok=True)
        elif source.name not in ('native.log','final_fs_cache.npy'):
            if str(relative)==name:shutil.copyfile(source,target)
            else:target.symlink_to(source)
    target=tmp_path/name;values=np.load(target)
    if values.ndim==1:values[column]+=1
    else:values[0,column]+=1
    np.save(target,values)
    with pytest.raises(AssertionError):verify(tmp_path)
