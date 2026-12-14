import sys

import pytest

from scripts.research.field_cpu.pipeline_discovery import infer, prepare, replay, tasks


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="GNU coreutils")
def test_program_order_and_abstention():
    prepared = prepare(3)
    targets = tasks(3)
    data = b"cat\ndog\nkitten\npuppy\n"
    for name in ("line numbers before tail", "line numbers after tail", "final bytes"):
        oracle = targets[name]
        program, probes, remaining = infer(prepared, oracle)
        assert program and probes and len(set(probes)) == len(probes)
        assert replay(program, data) == oracle(data)
    program, _, remaining = infer(prepared, targets["line numbers before head"])
    assert program is None and remaining >= 2
    program, _, remaining = infer(prepared, lambda _: b"unobtainable")
    assert program is None and remaining == 0
