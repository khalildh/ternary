"""The score product n_q . n_k (levels -4..4, DH 96) as a dynamic matmul (both operands inputs) on the ANE:
placement, exactness (worst case |d| <= 16 * 96 = 1536, every partial too) and predict-level timing."""
import sys
from anelib import *

DH = 96


def prog_scores(Hh, Tq, Tk):
    @mb.program(input_specs=[mb.TensorSpec(shape=(Hh, Tq, DH), dtype=F16),
                             mb.TensorSpec(shape=(Hh, DH, Tk), dtype=F16)], opset_version=ct.target.macOS15)
    def prog(q, k):
        return mb.matmul(x=q, y=k)
    return prog


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for (Hh, Tq, Tk) in [(1, 512, 512), (8, 512, 2048), (8, 1024, 4096), (4, 2048, 8192)]:
        pkg, mc = save_compile(convert(prog_scores(Hh, Tq, Tk)), f"scores_{Hh}_{Tq}_{Tk}")
        pl = [o[1] for o in plan(mc) if o[0].endswith("matmul")]
        Q = rng.integers(-4, 5, (Hh, Tq, DH))
        Kt = rng.integers(-4, 5, (Hh, DH, Tk))
        Q[:, 0, :] = 4                      # worst cases: +-1536
        Kt[:, :, 0] = 4
        Kt[:, :, 1] = -4
        m = ct.models.MLModel(pkg, compute_units=CU["ne"])
        feeds = {"q": Q.astype(np.float16), "k": Kt.astype(np.float16)}
        f = lambda: m.predict(feeds)
        r = list(f().values())[0]
        exact = np.array_equal(r.astype(np.int64), Q @ Kt)
        t = timeit(f, 5)
        print(f"H={Hh} Tq={Tq} Tk={Tk} plan {pl} exact={exact} max|d|={np.abs(Q @ Kt).max()} "
              f"{t*1e3:.2f} ms {Hh*Tq*Tk*DH/t/1e12:.2f} TMAC/s, {Hh*Tq*Tk*2/t/1e9:.1f} GB/s of fp16 scores",
              flush=True)
