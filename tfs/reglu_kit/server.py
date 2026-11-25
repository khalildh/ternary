"""The kit's browser viewer (docs/reglu_kit.md): python -m tfs.reglu_kit serve [--port 8765].

Binds 127.0.0.1 only (CLAUDE.md: anything reachable from outside is the user's decision). One executor serves all
requests, so they run one at a time under a lock. The page is tfs/reglu_kit/static/kit.html, in the style of
lens/static/inspect.html; the JSON routes are below.

    GET /                                   the viewer
    GET /api/presets                        task pairs to start from
    GET /api/run?task=T                     tokens, owners, ticks, per-tick changed wires by kind
    GET /api/diff?a=T&b=T&tick=N            gates that differ at tick N by kind and source op; differing state ports
    GET /api/diffgates?a&b&tick&component=C the differing gates of one source op (first 200), with their values
    GET /api/diffstrip?a&b&lo&hi            per tick lo..hi (at most 120), the differing gates by kind
    GET /api/gate?wire=W&task=T&tick=N[&b=T2][&attribute=1]   provenance, value(s), and exact attribution
    GET /api/carriers?task=T                the cross-tick carrier graph (Kit.carriers)
"""
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np
from .core import Task, KitError, KINDS, role_of

STATIC = Path(__file__).with_name('static')
PRESETS = [
    dict(label='0/60 failure: nested(0+16) vs nested(0+12)', a='nested:0,16,0', b='nested:0,12,0', tick=33),
    dict(label='book path: leaf(2+3, A) vs leaf(2+3, B)', a='leaf:2,3,0', b='leaf:2,3,1', tick=40),
    dict(label='a three-actor conversation: nested(1+9, A)', a='nested:1,9,0', b='nested:1,9,1', tick=37),
]


def full(spec):
    """The task of a viewer request, run to its end (no readout cut)."""
    t = Task.parse(spec)
    return Task(t.case, None, t.limit)


def make_handler(kit):
    lock = threading.Lock()
    cache = {}

    def run_info(spec):
        tr = kit.trace(full(spec))
        phases = [dict(tick=p['tick'], at=p['at']) for p in tr.run.phases]
        return dict(task=Task.parse(spec).key, tokens=[_name(t) for t in tr.tokens], owners=tr.owners, ticks=tr.ticks,
                    strip=kit.strip(tr.task), phases=phases)

    def diff(q):
        a, b, tick = full(q['a']), full(q['b']), int(q['tick'])
        d = kit.diff(a, b, tick)
        wires = d.pop('wires')
        cache[(q['a'], q['b'], tick)] = wires
        pos, ph = role_of(tick)
        d.update(position=pos, phase_name=ph)
        return d

    def diffgates(q):
        a, b, tick = full(q['a']), full(q['b']), int(q['tick'])
        wires = cache.get((q['a'], q['b'], tick))
        if wires is None:
            wires = kit.diff(a, b, tick)['wires']
        prov = kit.prov
        comp = np.array(prov.components)[prov.node_component[prov.wire_node[wires]]]
        sel = wires[comp == q['component']][:200]
        ba, bb = kit.trace(a).bank(tick), kit.trace(b).bank(tick)
        return dict(component=q['component'], total=int((comp == q['component']).sum()),
                    gates=[dict(wire=int(w), label=prov.label(int(w)), a=int(ba[w]), b=int(bb[w])) for w in sel])

    def diffstrip(q):
        a, b = full(q['a']), full(q['b'])
        lo, hi = int(q['lo']), int(q['hi'])
        hi = min(hi, lo + 119, kit.trace(a).ticks, kit.trace(b).ticks)
        kind = kit.gate_kinds()[1]
        ow = kit.graph.ow
        rows = []
        for t in range(lo, hi + 1):
            key = ('strip', q['a'], q['b'], t)
            if key not in cache:
                ta, tb = kit.trace(a), kit.trace(b)
                va = kit.net.evaluate(ta.flat(t))[ow].copy()
                vb = kit.net.evaluate(tb.flat(t))[ow]
                k = np.bincount(kind[va != vb], minlength=3)
                cache[key] = {KINDS[i]: int(k[i]) for i in range(3)}
            rows.append(dict(tick=t, **cache[key]))
        return dict(lo=lo, hi=hi, rows=rows)

    def gate(q):
        w, task, tick = int(q['wire']), full(q['task']), int(q['tick'])
        d = kit.describe(w, task, tick)
        if q.get('b'):
            d['value_b'] = int(kit.trace(full(q['b'])).bank(tick)[w])
        if q.get('attribute') == '1':
            if d.get('gate') is None:
                raise KitError('not a gate: nothing to attribute')
            r = kit.attribute(task, tick, f'gate:{w}', by='component', top=12)[0]
            d['attribution'] = r
        src = d.get('source') or {}
        if src.get('file') and src.get('line'):
            try:
                from tfs.reglu_gates import line_text
                src.setdefault('text', line_text(src['file'], src['line']))
            except Exception:
                pass
        return d

    routes = dict(run=lambda q: run_info(q['task']), diff=diff, diffgates=diffgates, diffstrip=diffstrip, gate=gate,
                  carriers=lambda q: kit.carriers(q['task']), presets=lambda q: PRESETS)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, status=200):
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ('/', '/index.html'):
                return self._send((STATIC / 'kit.html').read_bytes(), 'text/html; charset=utf-8')
            if u.path.startswith('/api/'):
                fn = routes.get(u.path[5:])
                if fn is None:
                    return self._send(b'{"error": "no such route"}', 'application/json', 404)
                q = {k: v[-1] for k, v in parse_qs(u.query).items()}
                try:
                    with lock:
                        out = fn(q)
                    return self._send(json.dumps(out, default=_default).encode(), 'application/json')
                except (KitError, KeyError, ValueError) as e:
                    return self._send(json.dumps(dict(error=f'{type(e).__name__}: {e}')).encode(), 'application/json', 400)
                except Exception as e:   # report, keep serving
                    traceback.print_exc()
                    return self._send(json.dumps(dict(error=f'{type(e).__name__}: {e}')).encode(), 'application/json', 500)
            return self._send(b'not found', 'text/plain', 404)
    return Handler


def _name(t):
    from .core import name
    return name(t)


def _default(o):
    if hasattr(o, 'tolist'):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    return str(o)


def make_server(kit, port=8765):
    """The viewer's HTTP server on 127.0.0.1 (port 0: any free port)."""
    return ThreadingHTTPServer(('127.0.0.1', port), make_handler(kit))


def serve(kit, port=8765):
    httpd = make_server(kit, port)
    print(f'reglu kit viewer: http://127.0.0.1:{httpd.server_address[1]}/  (127.0.0.1 only; Ctrl-C to stop)')
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
