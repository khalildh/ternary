"""Program digests of every tick tlower's tests compile (tests/test_tlower.py's programs), one line each: to check
that a compiler change leaves the gates of what compiled before unchanged. Usage: digests.py OUT.json

Python: it spawns the tern builds and hashes the program arrays (tfs/tbuild/harness.py)."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import test_tlower as TT                                    # noqa: E402
from tfs.tbuild import harness, tlower_exec as X                       # noqa: E402
from tfs import reglu_tick_ref as TR                                   # noqa: E402
from tern import intref_hybrid as HY                                   # noqa: E402

out = {}
env = dict(os.environ, TERN_PATH='examples')
progs = [('walk', TT.WALK, 'walk', TT.WALK_P, False), ('sum_until', TT.SUM, 'sum_until', TT.SUM_P, False),
         ('rows', 'tfs/tbuild/prog_rows.tern', 'rows', TT.ROWS_P, False),
         ('normalizer_b', 'tfs/tbuild/prog_norm.tern', 'normalizer_b', TT.NORM_P, True)]
for name, params in TT.TCASES.items():
    progs.append(('ops.' + name, TT.OPS, name, params, True))
for case in TT.SHAPES:
    shape, lat, kw, kc = case
    sh = TR.Shape(HY.Cfg(*shape), latent=lat, kw=kw, kc=kc)
    K = [(k, ('K', v)) for k, v in dict(T=sh.T, NL=sh.NL, B=sh.B, FB=sh.FB, DW=sh.DW, Us=sh.Us).items()]
    for e in ('decode', 'decode_v1'):
        progs.append((f'{e}.{shape}', 'tfs/tbuild/prog_decode.tern', e, [('tau', (0, sh.ticks - 1))] + K, True))
n = 8
progs.append(('srm_row', 'tfs/tbuild/prog_srm.tern', 'srm_row',
              [('P', TT.T_('int64', [n], -32512, 32512)), ('g', TT.T_('int64', [n], -(2**31 - 1), 2**31 - 1)),
               ('k', (0, 2**31 - 1)), ('s', (0, 62)), ('L', (0, 2**31 - 1)), ('lrwd', (0, 2**16)),
               ('h', TT.T_('int64', [n], 0, 2**32 - 1)), ('m0', TT.T_('int64', [n], -32767, 32767)),
               ('e', (1, 2**40))], True))
for name, src, entry, params, fn in progs:
    with tempfile.TemporaryDirectory() as d:
        p = X.compile_tick(src, entry, params, d, fn=fn, env=env)
        out[name] = [harness.digest(p), p['gates']]
        print(name, out[name], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True))
