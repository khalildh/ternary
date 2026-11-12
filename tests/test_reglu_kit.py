"""tfs/reglu_kit (docs/reglu_kit.md): the tern decisions (rank, confirm, pairs, joint, claim) interpreted and compiled,
and, on the shipped circuit (skipped without the archive and the provenance sidecar), units, exact effects that
reproduce known numbers, attribution, the mid-tick proof refusal, a small screen, and the viewer's routes."""
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np
import pytest
from ternary.paths import ROOT

KIT = ROOT / 'tfs' / 'reglu_kit' / 'kit.tern'

EFFECTS = '\n'.join([
    'h0\tt1\tscreen\t1\t1\t-50\t3', 'h0\tt2\tscreen\t0\t0\t-10\t3', 'h1\tt1\tscreen\t0\t0\t0\t0',
    'h1\tt2\tscreen\t0\t0\t5\t1', 'h2\tt1\tscreen\t1\t0\t-90\t2', 'h2\tt2\tscreen\t0\t0\t-5\t1',
    'h0\tt3\tconfirm\t1\t1\t-40\t2', 'h2\tt3\tconfirm\t0\t0\t-1\t1',
    'h1+h2\tt1\tscreen\t1\t1\t-200\t9', 'h1+h2\tt2\tscreen\t1\t0\t-300\t9']) + '\n'


def write_states(path, rows):
    import struct
    rows = np.asarray(rows, np.int64)
    with open(path, 'wb') as f:
        f.write(b'RGLUSTS1' + struct.pack('<QQ', rows.shape[1], rows.shape[0]))
        f.write(rows.astype('<i8').tobytes())


def run_kit(cmd, args):
    r = subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.fixture(scope='module')
def kit_cmds(tmp_path_factory):
    cmds = [[sys.executable, '-m', 'tern', str(KIT)]]
    from tern import target
    if target.RUNS_COMPILED:
        from tern.compiler import build
        exe = tmp_path_factory.mktemp('kit') / 'kit'
        build(KIT.read_text(), str(exe), str(KIT))
        cmds.append([str(exe)])
    return cmds


def test_tern_decisions(tmp_path, kit_cmds):
    eff = tmp_path / 'eff.tsv'
    eff.write_text(EFFECTS)
    ranked = tmp_path / 'ranked.tsv'
    ranked.write_text('h0\t2\nh2\t1\nh1\t0\n')
    # two states of 6 values: ports a (2), c (4 = 2 x 2, a "cache" with two indices); big and negative values
    write_states(tmp_path / 'x.states', [[1, 2, 3, 4, 5, 6], [1, -2 ** 61, 3, 4, 5, 7]])
    write_states(tmp_path / 'y.states', [[1, 2, 3, 4, 5, 6]])
    (tmp_path / 'ports.tsv').write_text('a\t0\t2\t2\nc\t2\t6\t2,2\n')
    outs = []
    for cmd in kit_cmds:
        out = dict(rank=run_kit(cmd, ['rank', eff, 'changed', 0]),
                   confirm=run_kit(cmd, ['confirm', eff, 'margin', 50]),
                   pairs=run_kit(cmd, ['pairs', ranked, 7, 2]),
                   joint=run_kit(cmd, ['joint', eff, 'changed']),
                   claim=run_kit(cmd, ['claim', tmp_path / 'ports.tsv', f'{tmp_path}/x.states:1', f'{tmp_path}/y.states:0']))
        outs.append(out)
    o = outs[0]
    rank = [l.split('\t') for l in o['rank'].splitlines()]
    assert [r[2] for r in rank] == ['h1+h2', 'h2', 'h0', 'h1']       # 2 flips; then 1 flip, ties by sum |dmargin|
    conf = {l.split('\t')[1]: l.split('\t')[-1] for l in o['confirm'].splitlines()}
    assert conf == {'h0': '1', 'h2': '0'}                           # h2's confirm margin is 1 % of its screen's
    assert o['pairs'].splitlines() == ['h0\th2', 'h0\th1', 'h2\th1']   # 3 pairs x 2 tasks <= 7
    j = o['joint'].strip().split('\t')
    assert j[1] == 'h1+h2' and j[2:9] == ['2', '2', '0', '1', '1', '1', '-410']
    assert o['claim'].splitlines() == ['port\ta\t1\t', 'port\tc\t1\t1.1', 'claim\t2']
    for other in outs[1:]:
        assert other == o                                           # compiled equals interpreted


# ------------------------------------------------------------------------------------------- the shipped circuit
def _circuit():
    from tfs import reglu_lens as RL
    from tfs.reglu_weights import WEIGHTS
    if not (RL.OUT / 'inline' / 'nodes.json').exists():
        pytest.skip('no provenance sidecar (python -m tfs.reglu_lens provenance)')
    if not (WEIGHTS / 'inline.npz').exists():
        pytest.skip('no inline archive (python -m tfs.reglu_weights)')


@pytest.fixture(scope='module')
def kit():
    _circuit()
    from tfs.reglu_kit import Kit
    return Kit(ops=True)


CORRUPT, CLEAN = 'nested:0,16,0@13', 'nested:0,12,0@13'


def test_units(kit):
    from tfs.reglu_kit import KitError
    n = lambda s: sum(len(u) for u in kit.unit(s))
    assert n('head:2') == 32 and n('ffn:3') == 1 and n('pair:63') == 1
    assert n('cache:2.5') == 2 * (4 * 32 + 4) and n('cache:2.5.V') == 132 and n('cache:4.1.0.K') == 33
    assert n('mem:13') == 1 and n('reg:halt') == 1 and n('state:logits') == 85 and n('state:t[13]') == 1
    assert n('cache:4.1+cache:4.3') == 2 * 264
    assert n('op:kv.quant.V/out') < n('op:kv.quant.V')
    assert n('kind:learned') == kit.prov.summary['by_kind']['learned']
    assert [u.where for u in kit.unit('head:0+mem:3')] == ['wire', 'state']
    with pytest.raises(KitError):
        kit.unit('cache:5.1')
    with pytest.raises(KitError):
        kit.unit('bogus:1')


def test_known_effects(kit):
    """Two known results through the kit: block 2's V entry at the operand slot from the clean run
    (docs/reglu_lens.md section 4: +1,421,854) and the 14-gate repair (docs/reglu_gates.md: 924,697 / 509,833)."""
    e = kit.effect(CORRUPT, 73, 'cache:2.5.V', 'resample', CLEAN)
    assert (e['base_token'], e['token'], e['donor_margin'], e['state_edits']) == ('4', '12', 1421854, 132)
    gates = json.loads((ROOT / 'docs/results/reglu_gates/gates.json').read_text())['cuts']['repair_quant_outputs']['gates']
    e = kit.effect(CORRUPT, 33, 'gate:' + ','.join(str(g['wire']) for g in gates), 'resample', CLEAN, footprint=True)
    lg = dict(e['top_logits'])
    assert e['token'] == '12' and lg['12'] == 924697 and lg['12'] - e['donor_margin'] == 509833
    assert e['footprint'][0]['tick'] == 33 and e['footprint'][-1]['tick'] == 79
    # no-op interventions change nothing, exactly
    e = kit.effect(CORRUPT, 73, 'cache:2.5', 'add', value=0)
    assert not e['changed'] and e['dmargin'] == 0 and e['state_diff'] == 0


def test_read_and_attribute(kit):
    """The child's copy t[21] at its begin tick attributes to one leaf, state.t[13] with coefficient 1
    (docs/reglu_lens.md section 4, 'What the compiled side reads')."""
    task = 'nested:0,16,0@21'
    tick = 6 * 21 + 1
    assert kit.read(task, tick, 'mem:13') == {'mem:13': [27]}
    (r,) = kit.attribute(task, tick, 'mem:21', by='element')
    assert r['exact'] and r['value'] == 27 and r['parts'] == {'state.t[13]': 27}
    assert kit.read(task, tick + 1, 'mem:21') == {'mem:21': [27]}


def test_prove_refuses_mid_tick(kit, tmp_path):
    from tfs.reglu_kit import MidTickPatch
    from tfs.reglu_kit.prove import prove_patch
    with pytest.raises(MidTickPatch, match='different program'):
        prove_patch(kit, CORRUPT, 33, 'gate:1882830+cache:2.5.V', 'resample', CLEAN, out=tmp_path, prove=False)


def test_prove_dry_commitments(kit, tmp_path):
    """States, commitments and the widths check of the proved transplant (docs/reglu_lens.md section 9): the kit's
    patched start state commits to the same root as the proved one. Needs its widths (build/reglu_stark_lens)."""
    s = ROOT / 'build' / 'reglu_stark_lens'
    if not (s / 'lens.widths').exists() or not (s / 'inline.rprog').exists():
        pytest.skip('no widths of the proved transplant in build/reglu_stark_lens')
    from tfs.reglu_kit.prove import prove_patch
    r = prove_patch(kit, CORRUPT, 73, 'cache:2.5.V', 'resample', CLEAN, ticks=2, out=tmp_path, rprog=s / 'inline.rprog',
                    widths=s / 'lens.widths', setup=s / 'lens.setup', prove=False)
    assert r['start_states_differ']['differ'] == 108
    assert sorted(r['start_states_differ']['ports']) == ['VS', 'VT']
    assert r['start_states_differ']['ports']['VT']['entries'] == ['2.5']
    assert r['commitments']['patched']['start'].startswith('cdbe259312abfc7f')
    assert r['commitments']['control']['start'].startswith('6a407fef260b32fa')
    assert r['covered']


def test_small_screen_and_joint(kit, tmp_path):
    """A screen of the 4 heads at block 4 of the PUBLISH forward on 4 leaves (2 screen, 2 confirm), and a joint search
    over the block-4 cache entries of BOOK and '+': the pair writes the other book's label on every leaf."""
    from tfs.reglu_kit.search import Plan, screen, joint
    from tfs.reglu_kit import task_set
    tasks = task_set('leaf-test')[:4]
    plan = Plan(phase='block4', pos=6, donor='other-book')
    rep = screen(kit, 'heads', tasks, plan, 'donor', top=2, out=tmp_path / 's', log=None)
    assert len(rep['ranking']) == 4 and len(rep['confirmed']) == 2 and rep['runs'] == 4 * 2 + 2 * 2
    plan = Plan(phase='begin', pos=6, donor='other-book')
    rep = joint(kit, ['cache:4.1', 'cache:4.3'], tasks[:2], plan, 'donor', candidates=2, budget=10, out=tmp_path / 'j', log=None)
    (p,) = rep['pairs']
    assert p['pair'] in ('cache:4.1+cache:4.3', 'cache:4.3+cache:4.1') and p['joint'] == 2
    # residual: leaf(10 + 2, A) is one of the 7 leaves block 4's BOOK entry alone does not flip (12 + 0 is flipped);
    # there the pair with '+' flips it, and neither entry alone does
    rep = joint(kit, ['cache:4.1', 'cache:4.3'], ['leaf:10,2,0', 'leaf:12,0,0'], plan, 'donor', candidates=2, budget=10,
                out=tmp_path / 'r', log=None, residual='cache:4.1')
    (p,) = rep['pairs']
    assert rep['tasks'] == ['leaf:10,2,0@7'] and (p['joint'], p['single_a'], p['single_b'], p['only_together']) == (1, 0, 0, 1)


def test_viewer_routes(kit):
    from tfs.reglu_kit.server import make_server
    httpd = make_server(kit, 0)
    assert httpd.server_address[0] == '127.0.0.1'
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    base = f'http://127.0.0.1:{httpd.server_address[1]}'
    get = lambda p: json.loads(urllib.request.urlopen(base + p, timeout=120).read())
    try:
        assert b'ReGLU kit' in urllib.request.urlopen(base + '/', timeout=10).read()
        run = get('/api/run?task=leaf:2,3,0')
        assert run['ticks'] > 40 and len(run['strip']) == run['ticks']
        d = get('/api/diff?a=leaf:2,3,0&b=leaf:2,3,1&tick=40')
        assert d['gates'] > 0 and sum(d['by_kind'].values()) == d['gates']
        comp = next(iter(d['by_component']))
        g = get(f'/api/diffgates?a=leaf:2,3,0&b=leaf:2,3,1&tick=40&component={comp}')
        w = g['gates'][0]['wire']
        info = get(f'/api/gate?wire={w}&task=leaf:2,3,0&b=leaf:2,3,1&tick=40')
        assert info['component'] == comp and info['value'] == g['gates'][0]['a'] and info['value_b'] == g['gates'][0]['b']
        c = get('/api/carriers?task=leaf:2,3,0')
        assert any(e['via'] == 'argmax' for e in c['edges']) and any(e['via'].startswith('block') for e in c['edges'])
        try:
            urllib.request.urlopen(base + '/api/diff?a=leaf:2,3,0&b=leaf:2,3,1', timeout=10)
            raise AssertionError('a request without its tick must fail')
        except urllib.error.HTTPError as e:
            assert e.code == 400 and 'tick' in json.loads(e.read())['error']
    finally:
        httpd.shutdown()


def test_reglu_commit_on_toy_program(tmp_path):
    """wire_stark reglu-commit (the kit's commitment and widths check): one root per state, the widths cover a run they
    were calibrated on, and a recorded next state that is not the program's evaluation is reported (exit 1)."""
    import shutil
    if not shutil.which('cargo'):
        pytest.skip('cargo not installed')
    crate = ROOT / 'wire_stark'
    r = subprocess.run(['cargo', 'build', '--release', '--quiet', '--offline'], cwd=crate, capture_output=True,
                       text=True, timeout=600)
    exe = crate / 'target' / 'release' / 'wire_stark'
    if r.returncode != 0 or not exe.exists():
        pytest.skip('wire_stark does not build here')
    fast = ['--seg-log', '10', '--blowup', '4', '--queries', '16']
    r = subprocess.run([sys.executable, '-m', 'tfs.reglu_stark_export', 'toy', '--ticks', '3', '--out', str(tmp_path / 'toy')],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    prog, states, widths = tmp_path / 'toy.rprog', tmp_path / 'toy.states', tmp_path / 'toy.widths'
    run_ = lambda *a: subprocess.run([str(exe), *map(str, a)], capture_output=True, text=True, timeout=300)
    assert run_('reglu-calibrate', prog, states, '--out', widths, *fast).returncode == 0
    r = run_('reglu-commit', prog, widths, states, '--check', '--quiet', *fast)
    c = json.loads(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0 and len(c['roots']) == 4 and len(set(c['roots'])) == 4
    assert c['misfits'] == 0 and c['next_states_equal'] and c['ticks_checked'] == 3
    import struct
    b = bytearray(states.read_bytes())
    n = struct.unpack('<Q', b[8:16])[0]
    off = 24 + 8 * n * 2                      # S_2's first value + 1: no longer the evaluation of S_1
    b[off:off + 8] = struct.pack('<q', struct.unpack('<q', b[off:off + 8])[0] + 1)
    bad = tmp_path / 'bad.states'
    bad.write_bytes(bytes(b))
    r = run_('reglu-commit', prog, widths, bad, '--check', '--quiet', *fast)
    c2 = json.loads(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 1 and not c2['next_states_equal'] and c2['roots'][0] == c['roots'][0] != c2['roots'][2]
