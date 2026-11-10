"""space/reglu (the ternary-reglu Space): the page's WebAssembly executor and JavaScript Run shell give the native
executors' records and final state, and its task builder renders the training teacher's prompts and streams.
Needs node; the wasm executor is built by space/reglu/build_wasm.sh (emcc or Docker) and committed."""
import importlib.util
import json
import shutil
import subprocess
import pytest
from ternary.paths import ROOT
from tfs import actor_mid_data as D
from tfs.actor_mid_eval import flat_teacher
from tfs.lower_arithmetic import compare_runs
from tfs.packed_reglu_fast import IncrementalPackedNetwork
from tfs.recurrent_actor import Run
from tfs.reglu_weights import WEIGHTS as _W, ensure as _ensure_weights   # the archives live on Hugging Face
try:
    _ensure_weights(_W)
except RuntimeError as _e:
    pytest.skip(f"the ReGLU weights are not available: {_e}", allow_module_level=True)

SPACE = ROOT / 'space/reglu'
pytestmark = [pytest.mark.skipif(shutil.which('node') is None, reason='node not installed'),
              pytest.mark.skipif(not (SPACE / 'static/reglu_wasm.wasm').exists(), reason='wasm not built')]


def check_module():
    spec = importlib.util.spec_from_file_location('reglu_check_exact', SPACE / 'check_exact.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize('mode', ['inline', 'token'])
def test_wasm_matches_native(mode):
    m = check_module()
    archive = ROOT / 'examples/weights/recurrent_reglu' / f'{mode}.npz'
    net = IncrementalPackedNetwork.load(archive)
    jobs = [(('leaf', 15, 13, 1), 0), (('leaf', 4, 9, 0), 2)]
    try:
        for (case, delta), w in zip(jobs, m.wasm_runs(SPACE / 'static', archive, jobs, net.meta['capacity'])):
            r = Run(net)
            r.state['intervention_delta'][:] = delta
            r.run(D.prompt(case), net.meta['capacity'])
            compare_runs(r, w)
            assert r.tokens == w.tokens and r.public_answer() == w.answer
    finally:
        net.close()


def test_task_builder_matches_teacher():
    _, tests = D.cases()
    cases = [list(c) for cs in tests.values() for c in cs[:6]] + [['chain', 2, 3, 0, 4], ['deep', 1, 2, 2]]
    script = f"""
const T = await import({json.dumps((SPACE / 'static/toy.js').as_uri())});
const books = {json.dumps(D.BOOKS.tolist())}, out = [];
for (const c of {json.dumps(cases)}) for (const mode of ['inline', 'token'])
  out.push([T.prompt(c), T.teacher(c, mode, books).answer, T.flatTeacher(c, mode, books), T.parseTokens(T.prompt(c).map(T.tokenName).join(' '))]);
console.log(JSON.stringify(out));
"""
    got = json.loads(subprocess.run(['node', '--input-type=module', '-e', script], check=True, capture_output=True,
                                    text=True).stdout)
    k = 0
    for c in cases:
        for mode in ('inline', 'token'):
            c = tuple(c)
            assert got[k] == [D.prompt(c), D.teacher(c, mode)[3], flat_teacher(c, mode), D.prompt(c)], (c, mode)
            k += 1
