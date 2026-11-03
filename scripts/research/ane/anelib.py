"""Helpers for the ANE feasibility study (docs/ane.md): Core ML programs built with coremltools' MIL
builder, compiled, placed (MLComputePlan) and run. Python because coremltools (the only public way to
build a Core ML model) is a Python package; the models it writes are then loaded by the C shim."""
import numpy as np, coremltools as ct, os, shutil, time, logging
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

logging.getLogger("coremltools").setLevel(logging.ERROR)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.environ.get("ANE_BUILD", os.path.join(ROOT, "build", "ane"))
CU = {"ne": ct.ComputeUnit.CPU_AND_NE, "cpu": ct.ComputeUnit.CPU_ONLY,
      "gpu": ct.ComputeUnit.CPU_AND_GPU, "all": ct.ComputeUnit.ALL}
F16 = types.fp16


def convert(prog, cu="ne"):
    return ct.convert(prog, compute_units=CU[cu], compute_precision=ct.precision.FLOAT16,
                      minimum_deployment_target=ct.target.macOS15)


def wconst(Wt, wq):
    if wq == "int8":
        return mb.constexpr_blockwise_shift_scale(
            data=Wt.astype(np.int8), scale=np.ones((1,) * Wt.ndim, np.float16))
    return mb.const(val=Wt.astype(np.float16))


def matmul_const(M, K, N, W, wq=None):
    @mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=F16)], opset_version=ct.target.macOS15)
    def prog(x):
        return mb.matmul(x=x, y=wconst(W, wq))
    return prog


def matmul_dyn(B, M, K, N):
    """(B,M,K) @ (B,K,N), both inputs."""
    @mb.program(input_specs=[mb.TensorSpec(shape=(B, M, K), dtype=F16),
                             mb.TensorSpec(shape=(B, K, N), dtype=F16)], opset_version=ct.target.macOS15)
    def prog(x, y):
        return mb.matmul(x=x, y=y)
    return prog


def conv_const(M, K, N, W, wq=None, Wh=1):
    """x (1,K,Wh,M/Wh) fp16, a 1x1 conv with W (K,N) -> (1,N,Wh,M/Wh): the ANE's native layout."""
    S = M // Wh
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, Wh, S), dtype=F16)], opset_version=ct.target.macOS15)
    def prog(x):
        return mb.conv(x=x, weight=wconst(W.T.reshape(N, K, 1, 1), wq))
    return prog


def to_chw(X, Wh=1):
    M, K = X.shape
    return np.ascontiguousarray(X.T.reshape(1, K, Wh, M // Wh))


def from_chw(Y):
    return Y.reshape(Y.shape[1], -1).T


def save_compile(model, name):
    os.makedirs(OUT, exist_ok=True)
    pkg = os.path.join(OUT, name + ".mlpackage")
    dst = os.path.join(OUT, name + ".mlmodelc")
    for p in (pkg, dst):
        if os.path.exists(p):
            shutil.rmtree(p)
    model.save(pkg)
    shutil.move(ct.utils.compile_model(pkg), dst)
    return pkg, dst


def plan(mlmodelc, cu="ne"):
    """[(op, preferred device, supported devices)] for every non-const op (MLComputePlan)."""
    from coremltools.models.compute_plan import MLComputePlan
    cp = MLComputePlan.load_from_path(path=mlmodelc, compute_units=CU[cu])
    out = []
    for f in cp.model_structure.program.functions.values():
        for op in f.block.operations:
            u = cp.get_compute_device_usage_for_mlprogram_operation(op)
            if u is None:
                continue
            short = lambda d: type(d).__name__.replace("ML", "").replace("ComputeDevice", "")
            out.append((op.operator_name, short(u.preferred_compute_device),
                        [short(d) for d in u.supported_compute_devices]))
    return out


def predict(m, feeds):
    out = m.predict({k: v.astype(np.float16) for k, v in feeds.items()})
    return list(out.values())[0]


def timeit(fn, n=10):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n
