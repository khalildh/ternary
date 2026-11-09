"""CPU/reference recipes only; these are not circuit verification receipts."""
from collections import Counter
from itertools import islice

from tfs import vm
from tfs.native_quality_recipes import sha_payloads, vm_program, VM_VARIANTS, VM_FIB_TRAIN, VM_SUM_TRAIN


def test_sha_seed_covers_all_positive_byte_values():
    head=list(islice(sha_payloads(108),32))
    assert set(b"".join(head))==set(range(256))
    assert len(set(head))==32
    assert len({len(p) for p in head})>=24
    assert min(map(len,head))==8 and max(map(len,head))<=55


def test_quality_vm_bounds_and_independent_reference_result():
    lay=vm.Layout(177436)
    counts=Counter()
    for variant in (*VM_VARIANTS,"factorial"):
        values=(range(1,7) if variant=="factorial" else VM_SUM_TRAIN if variant=="countdown"
                else VM_FIB_TRAIN if variant=="fibonacci" else range(1,100))
        for a in values:
            for b in (range(1,100) if variant in ("min","max","mod","product") else (1,)):
                prog,value=vm_program(variant,(a,b))
                assert len(prog)<=vm.NI
                actual,trace=vm.run(lay,prog,max_steps=200)
                assert actual==value and len(trace)<=900
                counts.update(o for o,_,_ in prog)
    assert counts["jlt"] and counts["jgt"] and counts["mul"]
    assert max(VM_FIB_TRAIN)==30 and not set(range(14,20))&set(VM_FIB_TRAIN)
