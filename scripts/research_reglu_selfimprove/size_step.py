"""Sizing of the agent's training step in gates (docs/reglu_selfimprove.md, "Sizing"): the integer hybrid's whole step
(tfs/reglu_hybrid.py, one layer, B = 1) built at a few shapes, gates by stage, build memory, one C-executor tick.

    uv run python scripts/research_reglu_selfimprove/size_step.py V D H F T      # one JSON line

Python: it drives the Python lowering."""
import json, sys, time, resource
import numpy as np
from tfs import reglu_hybrid as RH
from tfs.reglu_learn import gate_kinds
V, D, H, F, T = map(int, sys.argv[1:6])
cfg = RH.HybridConfig(V=V, D=D, H=H, F=F, T=T)
t0 = time.time(); c = RH.Hybrid(cfg); b = time.time() - t0
p = c.net.program
res = dict(V=V, D=D, H=H, F=F, T=T, gates=c.gates, build_s=round(b, 1),
           peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20),
           stages=c.stage_counts(), kinds=gate_kinds(c.net),
           program_mib=round(sum(a.nbytes for a in p.values()) / 2**20, 2))
tr = RH.make_trainer(cfg, 0); cs = RH.trainer_state(cfg, tr)
(tok, tgt), = RH.batches(cfg, 0, 1)
tr.step(tok, tgt)
ns, _ = c.tick(dict(cs, tok=tok, tgt=tgt))
t1 = time.time(); c.tick(dict(cs, tok=tok, tgt=tgt)); res['tick_ms'] = round(1000 * (time.time() - t1), 1)
res['exact'] = not RH.compare(cfg, RH.trainer_state(cfg, tr), ns) and int(ns['dom']) == 0
res['peak_mb2'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20)
print(json.dumps(res), flush=True)
