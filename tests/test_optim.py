import mlx.core as mx

from phase0.optim import LatentFree


def step(opt, g, p, state):
    opt.state["step"] = opt.step + 1
    return opt.apply_single(g, p, state)


def fresh(opt, p):
    state = {}
    opt.init_single(p, state)
    return state


def test_steps_against_pressure_and_clips():
    opt = LatentFree(gamma=1.0, tau=0.5)  # gamma=1: accumulator equals the normalized gradient
    p = mx.array([1.0, 0.0, -1.0, 1.0, -1.0, 0.0])
    g = mx.array([1.0, 1.0, 1.0, -1.0, -1.0, 0.1])  # positive gradient pushes the trit down
    new = step(opt, g, p, fresh(opt, p))
    assert new.tolist() == [0.0, -1.0, -1.0, 1.0, 0.0, 0.0]


def test_reset_only_where_trit_moved():
    opt = LatentFree(gamma=1.0, tau=0.5, reset="zero")
    p = mx.array([1.0, -1.0])
    state = fresh(opt, p)
    step(opt, mx.array([1.0, 1.0]), p, state)  # first moves down; second is already at -1
    a = state["a"].tolist()
    assert a[0] == 0.0 and a[1] > 0.5


def test_gradient_scale_does_not_matter():
    p = mx.array([0.0, 0.0, 0.0, 0.0])
    g = mx.array([1.0, -1.0, 0.2, -0.2])
    results = []
    for scale in (1e-6, 1.0, 1e6):
        opt = LatentFree(gamma=1.0, tau=0.5)
        results.append(step(opt, g * scale, p, fresh(opt, p)).tolist())
    assert results[0] == results[1] == results[2] == [-1.0, 1.0, 0.0, 0.0]


def test_soft_flips_never_below_tau_always_above_two_tau():
    opt = LatentFree(gamma=1.0, tau=0.4, flip="soft")
    p = mx.zeros((1000,))
    g = mx.concatenate([mx.full((500,), 0.3), mx.full((500,), 1.2)])
    # normalized: rms = sqrt((0.09 + 1.44) / 2) ~= 0.875 -> 0.34 (< tau) and 1.37 (> 2 tau)
    new = step(opt, g, p, fresh(opt, p))
    assert mx.all(new[:500] == 0).item() and mx.all(new[500:] == -1).item()


def test_quantized_accumulator_grid_clip_and_unbiased():
    """acc_frac F: a lands on multiples of q = tau / 2 / 2^F, clipped to -4 .. 4 levels, rounded without bias."""
    mx.random.seed(0)
    for F in (0, 5):
        opt = LatentFree(gamma=0.01, tau=0.5, acc_frac=F)
        n = 20000
        p = mx.zeros((n,))
        g = mx.concatenate([mx.full((n // 2,), 1.0), mx.full((n // 2,), -1.0)])
        state = fresh(opt, p)
        new = step(opt, g, p, state)
        q = 0.5 / 2 / (1 << F)
        a = state["a"]
        assert mx.all(new == 0).item()                   # 0.01 of a normalized unit is far below tau
        lv = a / q
        assert mx.all(mx.abs(lv - mx.round(lv)) < 1e-4).item()
        assert abs(mx.mean(a[: n // 2]).item() - 0.01) < 0.002   # E[a] = gamma g_n = 0.01 (rms 1)
    opt = LatentFree(gamma=1.0, tau=0.5, acc_frac=5)
    p = mx.array([1.0])
    state = fresh(opt, p)
    step(opt, mx.array([-1.0]), p, state)                # pushes up a trit at +1: no move, a = -1 -> clip
    assert abs(state["a"].item() + 1.0) < 1e-6           # -1 = -4 levels of 0.25: inside the clip
