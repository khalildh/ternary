"""The ReGLU builder in tern (tfs/tbuild/*.tern) against the Python lowering, hash for hash: each case builds the same
program with both, interpreted and compiled, and the program SHA-256s (tfs/packed_reglu.program_digest) must be equal,
and so must every output's interval."""
import pytest

from tfs.tbuild import cases, harness


def _bounds(out):
    lines = out.strip().split('\n')
    return [tuple(int(x.split('/')[0]) for x in ln.split()) for ln in lines[:-1]]


@pytest.mark.parametrize('compiled', [False, True], ids=['interp', 'compiled'])
@pytest.mark.parametrize('name', sorted(cases.CASES))
def test_ops_hash(name, compiled, tmp_path):
    prog, bounds = cases.build(name)
    out = harness.run_tern('tfs/tbuild/cases.tern', [name, tmp_path], compiled=compiled)
    assert harness.digest(harness.load_dir(tmp_path)) == harness.digest(prog)
    assert _bounds(out) == bounds
