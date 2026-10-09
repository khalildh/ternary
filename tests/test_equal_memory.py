"""Phase 3 harness: the pre-registered verdict rule and the time-progress schedules."""

import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from phase2.analyze_equal_memory import compare, verdict
from phase2.equal_memory import build


def test_compare_rule():
    assert compare([3.0, 3.1, 3.2], [3.3, 3.4, 3.5]) == "WIN"  # worst lf seed beats best other seed
    assert compare([3.0, 3.1, 3.4], [3.3, 3.4, 3.5]) == "INCONCLUSIVE"  # overlap
    assert compare([3.6, 3.7, 3.8], [3.3, 3.4, 3.5]) == "LOSS"
    assert compare([3.0, 3.1, 3.2], [3.3, math.inf, 3.5]) == "WIN"  # a diverged baseline seed
    assert compare([3.0, math.inf, 3.2], [3.3, 3.4, 3.5]) == "INCONCLUSIVE"


def test_verdict():
    lf, f, b = [3.0, 3.1, 3.2], [3.3, 3.4, 3.5], [3.25, 3.3, 3.6]
    assert verdict({"lf-fused": lf, "float-adamw": f, "bitnet": b})[0] == "SUPPORTED"
    assert verdict({"lf-fused": lf, "float-adamw": f, "bitnet": [3.1, 3.3, 3.6]})[0] == "INCONCLUSIVE"
    assert verdict({"lf-fused": lf, "float-adamw": [2.0, 2.1, 2.2], "bitnet": b})[0] == "CONTRADICTED"
    assert verdict({"lf-fused": lf[:2], "float-adamw": f, "bitnet": b})[0] == "INCOMPLETE"


def test_schedule_follows_progress_inside_compiled_step():
    """The step is compiled, so progress must be a compile input, not a baked-in constant:
    bitnet's lr and wd are both 0 at the end of the time budget, so a step there is a no-op."""
    args = SimpleNamespace(seed=0, warmup_frac=0.05)
    prog = {"p": mx.array(0.3, mx.float32)}
    model, step, state, sched = build("bitnet", 64, 256, prog, args)
    mx.eval(state)
    rng = np.random.default_rng(0)
    x = mx.array(rng.integers(0, 256, (1, 32)))
    mx.eval(step(x, x), state)  # traced and compiled at progress 0.3
    assert sched()["lr"] > 0
    before = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    prog["p"] = mx.array(1.0, mx.float32)
    assert sched()["lr"] == 0 and sched()["wd"] == 0
    mx.eval(step(x, x), state)
    after = dict(tree_flatten(model.parameters()))
    assert all(np.array_equal(before[k], np.array(after[k])) for k in before)
