"""space/reglu_live (the live viewer of the recurrent ReGLU toy, docs/reglu_live_viewer.md): the page's own code on the
instrumented WebAssembly executor gives the packed CPU reference's state and observer SHA-256 at every microtick, with
its counters on and off, its counters, kept counts and probe wires are consistent every microtick (check_live.py / .mjs),
and the kept analysis is sound on a sample of perturbed gates (check_kept.py).
Needs node, the committed reglu_live.wasm, the ReGLU weights and the provenance build products (tfs/reglu_lens.py)."""
import importlib.util
import shutil
import subprocess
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


def test_discarded_gates_cannot_change_the_next_state():
    """The kept analysis is sound on a sample: a gate marked discarded, perturbed mid-tick (+1, +2^20), leaves the next
    state bit-identical (and the observers too when it is kept for neither); overflow faults are counted apart."""
    rows = load('check_kept').check('inline', cases=[(('delegate', 4, 9, 0), (9, 20))], per_tick=6)
    assert sum(r['discarded_tested'] for r in rows) == 72
    assert all(r['discarded_violations'] == 0 and r['unseen_violations'] == 0 for r in rows)
    assert sum(r['kept_changed_state'] for r in rows) > 0   # kept is not vacuous


def _puppeteer():
    import os
    r = subprocess.run(['node', '-e', "require.resolve('puppeteer-core')"], capture_output=True, env=os.environ)
    chrome = os.environ.get('CHROME', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    return r.returncode == 0 and os.path.exists(chrome)


def test_pages_keep_updating(site):
    """Both pages in headless Chrome, with the kept analysis on and off: stepping microticks changes every watched 3D
    segment (stream, residuals, heads, FFN, cache bank, logits, gate groups) and the 2D clock, with no page errors
    (check_page.mjs). Needs puppeteer-core on NODE_PATH (as space/web/chrome_check.mjs) and Chrome; skips otherwise."""
    if not _puppeteer():
        pytest.skip('puppeteer-core (NODE_PATH) or Chrome not available')
    import functools
    import http.server
    import threading
    prepare = load('prepare')
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(prepare.Handler, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        out = subprocess.run(['node', str(HERE / 'check_page.mjs'), f'http://127.0.0.1:{server.server_port}/'],
                             capture_output=True, text=True, timeout=600)
    finally:
        server.shutdown()
    assert out.returncode == 0, out.stdout + out.stderr
