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


TICKS = [((5, 8, 2, 2, 2, 4, 2, 3), 3, 2, 1), ((5, 8, 2, 2, 8, 4, 2, 3), 3, 2, 1), ((6, 8, 3, 4, 2, 1, 2, 4), 3, 2, 1),
         ((5, 8, 2, 2, 2, 4, 2, 3), 2, 1, None)]


@pytest.mark.parametrize('case', TICKS, ids=lambda c: '-'.join(map(str, c[0])) + f'-kw{c[1]}-kc{c[2]}-lat{c[3]}')
def test_tick_hash(case, tmp_path):
    """the whole training tick (tfs/reglu_tick.tick_circuit) at tiny shapes, compiled: the program and its port
    layouts equal the Python lowering's."""
    from tern import intref_hybrid as HY
    from tfs import reglu_tick as TK, reglu_tick_ref as TR
    from tfs.tbuild import spec
    shape, kw, kc, lat = case
    sh = TR.Shape(HY.Cfg(*shape), latent=lat, kw=kw, kc=kc)
    circ = TK.tick_circuit(sh)
    spec.write(sh, tmp_path / 'spec.txt')
    harness.run_tern('tfs/tbuild/tick.tern', [tmp_path / 'spec.txt', tmp_path], compiled=True)
    assert harness.digest(harness.load_dir(tmp_path)) == harness.digest(circ.net.program)
    ins, outs, spans, size = harness.load_layout(tmp_path)
    assert (ins, outs, spans, size) == (circ.in_layout, circ.out_layout, circ.spans, circ.size)


@pytest.mark.skipif(not __import__('os').environ.get('TBUILD_HEAVY'), reason='heavy (6.8-8 M gates, ~3 GB in Python): '
                    'set TBUILD_HEAVY=1')
@pytest.mark.parametrize('cfg', [(85, 128, 2, 4, 2, 4, 1, 40), None, 'z'], ids=['answer-small', 'unified-d128',
                                                                              'unified-z-d128'])
def test_answer_hash(cfg, tmp_path):
    """answer mode (tfs/reglu_agent.py in the tick): the agent's control with its compiled nets imported gate for
    gate. It needs D = 128 (the skill's projection) and T >= 40 (the owner blocks), so the smallest build is 6.8 M gates;
    None: the whole unified program, tfs/reglu_unified.shape(); 'z': with the Z units (shape(z=True)), whose two
    sub-programs tfs/tbuild/z.tern builds and tick.tern splices as tfs/reglu_zunit.splice does."""
    from tern import intref_hybrid as HY
    from tfs import reglu_tick as TK, reglu_tick_ref as TR, reglu_unified as U
    if cfg is None or cfg == 'z':
        sh = U.shape(z=cfg == 'z')
    else:
        sh = TR.Shape(HY.Cfg(*cfg), latent=1, kw=2, kc=1)
        sh.answer = True
    c = harness.build_tick(sh, out_dir=tmp_path)
    p = TK.tick_circuit(sh)
    assert harness.digest(c.net.program) == harness.digest(p.net.program)
    assert (c.in_layout, c.out_layout, c.spans, c.size) == (p.in_layout, p.out_layout, p.spans, p.size)
    assert (c.retained == p.retained).all()
