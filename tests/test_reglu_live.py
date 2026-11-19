"""space/reglu_live (the live viewer of the recurrent ReGLU toy, docs/reglu_live_viewer.md): the page's own code on the
instrumented WebAssembly executor gives the packed CPU reference's state and observer SHA-256 at every microtick, with
its counters on and off, and its counters and probe wires are consistent every microtick (check_live.py / .mjs).
Needs node, the committed reglu_live.wasm, the ReGLU weights and the provenance build products (tfs/reglu_lens.py)."""
import importlib.util
import shutil
import pytest
from ternary.paths import ROOT
from tfs import reglu_lens as RL
from tfs.reglu_weights import WEIGHTS as _W, ensure as _ensure_weights
try:
    _ensure_weights(_W)
except RuntimeError as _e:
    pytest.skip(f"the ReGLU weights are not available: {_e}", allow_module_level=True)

HERE = ROOT / 'space/reglu_live'
pytestmark = [pytest.mark.skipif(shutil.which('node') is None, reason='node not installed'),
              pytest.mark.skipif(not (HERE / 'static/reglu_live.wasm').exists(), reason='wasm not built'),
              pytest.mark.skipif(not all(RL.source(k).exists() for k in RL.SOURCES),
                                 reason='the provenance build products (PRs #377-#381) are not here')]


def load(name):
    spec = importlib.util.spec_from_file_location('reglu_live_' + name, HERE / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope='module')
def site(tmp_path_factory):
    return load('prepare').assemble(tmp_path_factory.mktemp('reglu_live') / 'site')


@pytest.mark.parametrize('mode', ['inline', 'token'])
def test_live_matches_packed_every_microtick(site, mode):
    check = load('check_live')
    rows = check.check(site, mode, jobs=check.CASES[:1])
    assert rows and all(r['exact'] and r['correct'] and r['counted_checks'] == r['microticks'] for r in rows)
