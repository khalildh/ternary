"""The ReGLU builder in tern (tfs/tbuild/*.tern) against the Python lowering, hash for hash: each case builds the same
program with both, interpreted and compiled, and the program SHA-256s (tfs/packed_reglu.program_digest) must be equal,
and so must every output's interval."""
import pytest

from tfs.tbuild import cases, harness, pcases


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


INTERP_PARTS = {'softmax', 'sched', 'codes'}     # (the interpreter is slow on the rest; compiled covers all)


@pytest.mark.parametrize('compiled', [False, True], ids=['interp', 'compiled'])
@pytest.mark.parametrize('name', sorted(pcases.CASES))
def test_parts_hash(name, compiled, tmp_path):
    if not compiled and name not in INTERP_PARTS:
        pytest.skip('interpreted: a subset')
    prog, bounds = pcases.build(name)
    out = harness.run_tern('tfs/tbuild/pcases.tern', [name, tmp_path], compiled=compiled)
    assert harness.digest(harness.load_dir(tmp_path)) == harness.digest(prog)
    assert _bounds(out) == bounds


def test_consts():
    """tfs/tbuild/consts.tern's numbers are the references'."""
    from tern import intref as R, intref_hybrid as HY, intref_params as PR, intref_update as IU
    from tern import intref_trainstep as TS
    from tfs import reglu_block_parts as P
    from tfs.reglu_hybrid import E_MAX, G_MAX
    want = dict(I32M=(1 << 31) - 1, F_G=R.F_G, NORM_BITS=R.NORM_BITS, EPS2=R.EPS2, RSQ_FRAC=R.RSQ_FRAC, F_A=R.F_A,
                EXP0=P.EXP0, SCHED_SPAN=TS.SCHED_SPAN, SCHED_MIN=TS.SCHED_MIN, BETA_SHIFT=IU.BETA_SHIFT, PR_ONE=PR.ONE,
                EPS_CODE=HY.EPS_CODE, W_BITS=HY.W_BITS, F_GW=HY.F_GW, F_GG=HY.F_GG, CLIP_F=HY.CLIP_F,
                QMAX16=HY.QMAX16, QKV_MAX=HY.QKV_MAX, P_MAX=HY.P_MAX, CTR_STRIDE=HY.CTR_STRIDE, WD_DIV=HY.WD_DIV,
                E_MAX=E_MAX, G_MAX=G_MAX, LIMB=P.LIMB, COS_TABLE=[int(v) for v in TS.COS_TABLE])
    src = harness.ROOT / 'tfs' / 'tbuild' / 'consts.tern'
    got = {}
    for line in src.read_text().replace('\n    ', ' ').splitlines():
        if line.startswith('let '):
            k, v = line[4:].split(' = ', 1)
            got[k] = eval(v)
    assert {k: got[k] for k in want} == want      # (isq / sqd / r_min: through the parts' hashes)
