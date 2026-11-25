"""Gates of the hybrid's CPU step by part (forward + loss, backward, the update) at a few shapes, compiled by
tlower from examples/hybrid_int_model.tern through tfs/tbuild/hyb_wrap.tern. Usage: hyb_sizes.py OUT [V,D,NL,H,F,KVQ,B,T ...]

Python: it spawns the tern builds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tfs.tbuild import hyb_lockstep as HL                              # noqa: E402

out = Path(sys.argv[1])
shapes = [[int(x) for x in a.split(',')] for a in sys.argv[2:]] or [HL.CFG]
for cfg in shapes:
    g = {e: HL.compile_step(out / '_'.join(map(str, cfg)), e, cfg)['gates'] for e in ('hfwd', 'hbwd', 'hstep')}
    print(cfg, 'forward+loss', g['hfwd'], 'backward', g['hbwd'] - g['hfwd'], 'update', g['hstep'] - g['hbwd'],
          'step', g['hstep'], flush=True)
