"""Fused BitLinear builtins for the interpreter: what follows a BitLinear product in the integer trainer,
as one call (docs/gpu_training.md "Fused epilogues"). Each is defined as the composition of the unfused
builtins, in this order (so the results, the saturation counts and the first range error are theirs);
the compiled versions (tern/rt_int_train.c, tern/rt_int_bwd.c) run it in the product's GPU kernels.

    ibitlinear_res(L, h, x)                  iadd(x, ibitlinear_seq(L, h))            (residual add)
    ibitlinear_glu(Lg, Lu, h, table, s)      {a: gate, b: up, c: imul(isilu(gate, table), up, s)}
                                             gate = ibitlinear_seq(Lg, h), up = ibitlinear_seq(Lu, h)
    ibitlinear_bwd(L, dy, h, seed, ctr, dw, prev)
        Q  = iqerr8(dy, T, seed, ctr + 1)    T = len(h.a) tokens
        a  = ierr_rescale(matvec_t(L.w, Q.a), Q.b, L.scale), then iaddc(prev, a) if prev is not empty
        b  = outer_acc8(iqerr8w(dy, h.a, seed, ctr), h.q, len(dy) / T) if dw != 0, else empty
        -> {a: dx, b: dW, c: empty}
"""

from . import intops, intops_bwd, intops_step, intops_train, trainops
from .intops import arr, need_int
from .runtime import TernError
from .tensors import IntVector, Record


def _empty():
    return intops.ints([])


def ibitlinear_res(L, h, x):
    return intops.iadd(x, intops_train.ibitlinear_seq(L, h))


def ibitlinear_glu(Lg, Lu, h, table, shift):
    gate = intops_train.ibitlinear_seq(Lg, h)
    up = intops_train.ibitlinear_seq(Lu, h)
    return Record(a=gate, b=up, c=intops.imul(intops.isilu(gate, table), up, shift))


def ibitlinear_bwd(L, dy, h, seed, ctr, dw, prev):
    for v in (seed, ctr, dw):
        need_int("ibitlinear_bwd", v)
    T = len(arr("ibitlinear_bwd", h.fields["a"]))
    Q = intops_bwd.iqerr8(dy, T, seed, ctr + 1)
    dx = intops_bwd.ierr_rescale(trainops.matvec_t(L.fields["w"], Q.fields["a"]), Q.fields["b"], L.fields["scale"])
    if not isinstance(prev, IntVector):
        raise TernError("ibitlinear_bwd: prev must be ints")
    if len(arr("ibitlinear_bwd", prev)):
        dx = intops_bwd.iaddc(prev, dx)
    dW = _empty()
    if dw:
        n_out = len(arr("ibitlinear_bwd", dy)) // T
        dW = trainops.outer_acc8(intops_step.iqerr8w(dy, h.fields["a"], seed, ctr), h.fields["q"], n_out)
    return Record(a=dx, b=dW, c=_empty())


BUILTINS = {f.__name__: f for f in (ibitlinear_res, ibitlinear_glu, ibitlinear_bwd)}
