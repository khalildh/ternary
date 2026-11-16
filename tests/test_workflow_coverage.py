import copy
import pytest
from tfs.workflow_coverage import validate_inventory,sha_history_requirement


def inventory():
    metadata={'tools':[{'kind':'calc','lo':10,'S':2},{'kind':'ask_copy','lo':20,'S':0}]}
    session={'components':['calc','ask_copy'],'component_caps':[0,1],'available':[1,0]}
    report={'components':[
        {'component':'calc','token_range':[10,12],'native_enabled':True,'role':'callable skill','independent_operations':['add']},
        {'component':'ask_copy','token_range':[20,20],'native_enabled':False,'role':'copy companion','independent_operations':[]}],
        'capabilities':[{'measured_five_call_accuracy':None}]}
    return report,metadata,session


def test_component_inventory_cannot_drop_reorder_or_claim_loaded_disabled_support():
    r,m,s=inventory();validate_inventory(r,m,s)
    for mutation in ('drop','reorder','enable','range'):
        bad=copy.deepcopy(r)
        if mutation=='drop':bad['components'].pop()
        if mutation=='reorder':bad['components'].reverse()
        if mutation=='enable':bad['components'][1]['native_enabled']=True
        if mutation=='range':bad['components'][0]['token_range'][1]+=1
        with pytest.raises(ValueError):validate_inventory(bad,m,s)


def test_companions_are_not_extra_callable_skills_and_inventory_has_no_success_scores():
    r,m,s=inventory();r['components'][1]['independent_operations']=['invoke']
    with pytest.raises(ValueError,match='companion'):validate_inventory(r,m,s)
    r,m,s=inventory();r['capabilities'][0]['measured_five_call_accuracy']=0.99
    with pytest.raises(ValueError,match='invent'):validate_inventory(r,m,s)


def test_sha_five_call_capacity_accounts_for_padding_boundary_and_actual_lengths():
    assert sha_history_requirement([0]*5)==4261
    assert sha_history_requirement([55]*5)==4536
    assert sha_history_requirement([56])==1+56+2+2*816+34
    assert sha_history_requirement([0]*5)>1024
    assert sha_history_requirement([55]*5)<8192
    for lengths in ([],[-1],[1001],[True]):
        with pytest.raises(ValueError):sha_history_requirement(lengths)
