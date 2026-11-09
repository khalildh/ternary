"""CPU/reference recipes only; these are not circuit verification receipts."""
from collections import Counter
from itertools import islice

from tfs import vm
from tfs.native_quality_recipes import sha_payloads, vm_program, VM_VARIANTS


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
        values=range(1,7) if variant=="factorial" else [1,3,9,12,20,32] if variant=="countdown" else [1,3,9,12,20,29] if variant=="fibonacci" else [1,10,42,99]
        for a in values:
            for b in (1,10,55,99):
                prog,value=vm_program(variant,(a,b))
                assert len(prog)<=vm.NI
                actual,trace=vm.run(lay,prog,max_steps=200)
                assert actual==value and len(trace)<=900
                counts.update(o for o,_,_ in prog)
    assert counts["jlt"] and counts["jgt"] and counts["mul"]
