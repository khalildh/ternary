"""Sizing, part 2 (docs/reglu_selfimprove.md, "Sizing"): the hybrid step's components (tfs/reglu_hybrid_eval.py PARTS) built
at several sizes, gates only, and the per-stage fits extrapolated to the agent (V 85, D 128, NL 4, H 4, F 8, B 16, T 40).

    uv run python scripts/research_reglu_selfimprove/size_parts.py lin norm attn ffn head > parts.jsonl
    python scripts/research_reglu_selfimprove/size_parts.py --fit parts.jsonl

Python: it drives the Python lowering."""
import sys
if sys.argv[1:2] == ['--fit']:
    import runpy
    sys.argv = sys.argv[1:]
    runpy.run_path(__file__.replace('size_parts.py', 'fit_parts.py'), run_name='__main__')
    sys.exit()
import json, sys, time, gc, resource, traceback
from tfs import reglu_hybrid_eval as E
from tfs.reglu_block import Circuit
sizes = dict(
 lin=[(2,8,8),(4,8,8),(2,16,8),(2,8,16),(2,16,16),(4,16,16),(2,32,32),(1,128,128),(2,128,128)],
 norm=[(2,8),(4,8),(2,16),(4,16),(2,128)],
 attn=[(4,8,2),(8,8,2),(4,16,2),(4,8,4),(8,16,4),(12,16,4),(4,128,4)],
 ffn=[(2,8,2),(4,8,2),(2,16,2),(2,8,4),(2,16,4),(2,8,8),(2,128,8)],
 head=[(2,8,5),(4,8,5),(2,16,5),(2,8,16),(4,16,16),(2,128,85)],
)
for name in sys.argv[1:]:
    for args in sizes[name]:
        t0=time.time()
        try:
            ports, fn, case = E.PARTS[name](*args)
            c = Circuit(ports, fn)
            print(json.dumps(dict(part=name, args=args, gates=c.gates, s=round(time.time()-t0,1),
                  rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>>20)), flush=True)
            del c
        except Exception as e:
            print(json.dumps(dict(part=name, args=args, error=repr(e)[:300])), flush=True)
        gc.collect()
