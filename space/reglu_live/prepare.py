"""The live viewer of the recurrent ReGLU toy (docs/reglu_live_viewer.md): its provenance pack, the site, the server.

    uv run python space/reglu_live/prepare.py [--out build/reglu_live/site] [--serve] [--port 7862]

Per delivery mode (inline, token) it writes `live_<mode>.json`, what the page needs to name what it watches:
  runs        the provenance node of every gate, as [first gate, node] runs (gates are allocated node by node, so the
              node ids are monotone: 454 runs for 5.9M gates); the page expands them into the executor's group-id
              array, and host_live.c counts gates evaluated / changed / nonzero per node per microtick
  nodes       per node: its component (tfs/reglu_lens.py COMPONENTS: 77 groups), kind (learned / model / compiled),
              the compile_graph variable, op, sub-circuit and the line of tfs/recurrent_actor.py it was lowered from
  probes      the wire ids of chosen tensor outputs (attention per head, the FFN codes / pairs, the residual after the
              attention and the FFN, the skill's projection, the logits, ...), taken from the lowering itself
              (lower_reglu.lower(provenance=...)); the page reads them from the executor's wire bank, never computes them
  lines       the source text of every line the nodes name
The rebuilt program must hash to manifest.json's program_sha256, or nothing is written (the labels would not apply).

The site: space/reglu_live/static (page, worker, reglu_live.js / .wasm: sh space/reglu_live/build_wasm.sh), the
Space's toy.js (the archive loader and the Run shell, unchanged), toy_data.json (codebooks, splits) and weights/ (the
archives, copied, so the site stands alone). --serve serves it on 127.0.0.1 only.

Python, not tern: it rebuilds the lowering with tfs/reglu_lens.py's recorders (numpy, the Python builders) and serves
files; tern can do neither.
"""
import argparse
import functools
import hashlib
import http.server
import json
import linecache
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ternary.paths import ROOT, BUILD  # noqa: E402

WEIGHTS = ROOT / 'examples/weights/recurrent_reglu'
SPACE = ROOT / 'space/reglu'
MODES = ('inline', 'token')
SOURCE = ROOT / 'tfs/recurrent_actor.py'

# probe name -> (component, base op, tuple part): the value of the last compile_graph op of that component and op
# (compile_graph builds each block once: blocks are ticks, not gate sets)
PROBES = {
    'embedded': ('embed', 'matmul', 0),
    'h': ('attn.norm', 'norm', 0),
    'q': ('attn.rope_q', 'reshape', 0),
    'k': ('attn.rope_k', 'reshape', 0),
    'v': ('attn.v', 'slice', 0),
    'scores': ('attn.scores', 'where', 0),
    'probs': ('attn.softmax', 'probabilities', 0),
    'attended': ('attn.mix', 'clip', 0),
    'projected': ('attn.o', 'linear', 0),
    'xm': ('attn.residual', 'clip', 0),
    'pp': ('ffn.xy', 'linear', 0),
    'codes': ('ffn.codes', 'codes', 0),
    'pair': ('ffn.pair', 'pair', 0),
    'ffn_out': ('ffn.cube', 'cube', 0),
    'injected': ('skill.inject', 'clip', 0),
    'skill_delta': ('skill.projection', 'matmul', 0),
    'logits_new': ('unembed', 'reshape', 0),
}


def lowering(mode):
    """The rebuilt lowering with provenance: (program, prov dict, arithmetic labels). Checked against the manifest."""
    from tfs import reglu_lens as RL
    from tfs.lower_reglu import lower
    from tfs.arithmetic_circuits import load
    _, arith, labels = RL.rebuild(mode)
    prov = {}
    net = lower(arith, load(RL.source('arithmetic'))['div63'].program, provenance=prov)
    digest = RL.program_digest(net.program)
    expected = json.loads((WEIGHTS / 'manifest.json').read_text())['artifacts'][mode]['program_sha256']
    if digest != expected:
        raise AssertionError(f'rebuilt {mode} program {digest} != manifest {expected}: the labels would not apply')
    return net, prov, arith, labels, digest


def pack(mode):
    net, prov, arith, labels, digest = lowering(mode)
    p = net.program
    retained = prov['retained']
    nw = len(retained)
    old_to_new = np.full(int(retained[-1]) + 1, -1, np.int64)
    old_to_new[retained] = np.arange(nw)
    spans = prov['spans']
    gates = p['ow']
    node = np.searchsorted(spans[:, 1], retained[gates], side='right')   # build_provenance's owner rule
    if not (np.all(node < len(spans)) and np.all(spans[node, 0] <= retained[gates])):
        raise AssertionError('a gate outside every source node span')
    if np.any(np.diff(node) < 0) or node.max() >= 1 << 16:
        raise AssertionError('gate node ids are not monotone uint16')
    starts = np.flatnonzero(np.concatenate([[True], np.diff(node) != 0]))
    runs = [[int(s), int(node[s])] for s in starts]
    components = sorted({l['component'] for l in labels})
    cid = {c: i for i, c in enumerate(components)}
    counts = np.bincount(node, minlength=len(labels))
    nodes = [dict(c=cid[l['component']], kind=l['kind'], var=l['var'], line=l['line'], op=l['op'], sub=l['sub'],
                  base=l['base'], gates=int(counts[i]), name=arith.nodes[i]['name']) for i, l in enumerate(labels)]
    comp = [dict(name=c, kind=next(l['kind'] for l in labels if l['component'] == c),
                 gates=int(sum(n['gates'] for n in nodes if n['c'] == i))) for i, c in enumerate(components)]
    probes, pruned = {}, []
    # The value of a source op is the one arithmetic node of its lowering that later ops (or the graph's outputs and
    # observers) read; lower_arithmetic keeps that mapping local, so it is recovered from the consumers here.
    base_of = {n['name']: l['base'] for n, l in zip(arith.nodes, labels)}
    read = set(arith.outputs.values()) | set(arith.observers.values())
    for n, l in zip(arith.nodes, labels):
        read.update(x for x in n['inputs'] if base_of.get(x, l['base']) != l['base'])
    for name, (component, op, part) in PROBES.items():
        bases = [l['base'] for l in labels if l['component'] == component and l['base_op'] == op]
        if not bases:
            if component == 'skill.inject' and mode == 'token':
                continue                                          # token delivery has no inline injection
            raise AssertionError(f'probe {name}: no {component} {op} op')
        values = [i for i, (n, l) in enumerate(zip(arith.nodes, labels)) if l['base'] == bases[-1] and n['name'] in read]
        if not values:
            pruned.append(name)                                   # read by nothing in this program (dead code)
            continue
        if len(values) != 1:
            raise AssertionError(f'probe {name}: {len(values)} candidate value nodes')
        i = values[0]
        y = prov['outputs'][i]
        y = np.asarray(y[part] if isinstance(y, tuple) else y)
        old = y.ravel().astype(np.int64)
        wires = np.where(old < len(old_to_new), old_to_new[np.minimum(old, len(old_to_new) - 1)], -1)
        if np.all(wires < 0):
            pruned.append(name)                                   # computed by no gate of this program (dead code)
            continue
        if np.any(wires < 0):
            raise AssertionError(f'probe {name}: {int(np.sum(wires < 0))} wires are not in the program')
        probes[name] = dict(node=i, component=component, line=labels[i]['line'], shape=list(y.shape),
                            wires=wires.tolist())
    lines = {}
    for n in nodes:
        if n['line'] and n['line'] not in lines:
            lines[n['line']] = linecache.getline(str(SOURCE), n['line']).rstrip()
    packed = np.load(WEIGHTS / f'{mode}.npz')
    if not (np.array_equal(packed['ow'], gates) and len(packed['fw']) == len(p['fw'])):
        raise AssertionError('the archive is not the rebuilt program')
    commit = subprocess.run(['git', 'log', '-1', '--format=%H', '--', str(SOURCE)], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    dirty = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', str(SOURCE)], cwd=ROOT).returncode != 0
    return dict(mode=mode, program_sha256=digest, source_commit=None if dirty else commit or None, gates=int(len(gates)), wires=int(nw), runs=runs, nodes=nodes,
                components=comp, probes=probes, pruned=pruned, lines=lines, source='tfs/recurrent_actor.py',
                layout=net.layout, observers=net.observer_layout)


def cached_pack(mode, directory):
    """pack(mode), cached by the program hash and this file's text."""
    manifest = json.loads((WEIGHTS / 'manifest.json').read_text())['artifacts'][mode]['program_sha256']
    tag = hashlib.sha256((manifest + Path(__file__).read_text()).encode()).hexdigest()[:16]
    f = directory / f'pack_{mode}_{tag}.json'
    if not f.exists():
        directory.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(pack(mode)))
    return f


def assemble(out, modes=MODES):
    out = Path(out)
    for f in ('reglu_live.js', 'reglu_live.wasm'):
        if not (HERE / 'static' / f).exists():
            sys.exit(f'space/reglu_live/static/{f} missing: run sh space/reglu_live/build_wasm.sh')
    from tfs.reglu_weights import ensure
    ensure(WEIGHTS, modes)
    sys.path.insert(0, str(SPACE))
    from make_space import toy_data   # the Space's codebooks and splits
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(HERE / 'static', out)
    shutil.copy(SPACE / 'static/toy.js', out / 'toy.js')
    (out / 'toy_data.json').write_text(json.dumps(toy_data()) + '\n')
    (out / 'weights').mkdir()
    shutil.copy(WEIGHTS / 'manifest.json', out / 'weights/manifest.json')
    for mode in modes:
        shutil.copy(WEIGHTS / f'{mode}.npz', out / 'weights' / f'{mode}.npz')
        shutil.copy(cached_pack(mode, BUILD / 'reglu_live'), out / f'live_{mode}.json')
    print(f'{out}: ' + ', '.join(sorted(p.name for p in out.iterdir())))
    return out


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.wasm': 'application/wasm',
                      '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json'}

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, *a):
        pass


def serve(directory, port):
    handler = functools.partial(Handler, directory=str(directory))
    with http.server.ThreadingHTTPServer(('127.0.0.1', port), handler) as httpd:
        print(f'http://127.0.0.1:{port}/', flush=True)
        httpd.serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=BUILD / 'reglu_live' / 'site')
    p.add_argument('--modes', nargs='+', default=list(MODES), choices=MODES)
    p.add_argument('--serve', action='store_true', help='then serve the site on 127.0.0.1')
    p.add_argument('--port', type=int, default=7862)
    a = p.parse_args()
    site = assemble(a.out, a.modes)
    if a.serve:
        serve(site, a.port)
