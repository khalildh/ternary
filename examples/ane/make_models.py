"""Writes the Core ML model of the ANE prototype (docs/ane.md): the attention score product n_q . n_k of one
layer's chunk, 8 heads x 512 queries x 2048 keys over DH 96, both operands inputs (fp16; levels -4..4 are exact,
|n_q . n_k| <= 16 * 96 = 1536 < 2048). Python because coremltools is the only public way to write a Core ML model;
the .mlpackage it writes is checked in (it holds no weights) and compiled on device by the shim, so running the
prototype needs no coremltools.

  uv run --with coremltools python examples/ane/make_models.py
"""
import os
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

H, TQ, TK, DH = 8, 512, 2048, 96
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"scores_h{H}_q{TQ}_k{TK}.mlpackage")


@mb.program(input_specs=[mb.TensorSpec(shape=(H, TQ, DH), dtype=types.fp16),
                         mb.TensorSpec(shape=(H, DH, TK), dtype=types.fp16)], opset_version=ct.target.macOS15)
def scores(a_q, b_k):
    return mb.matmul(x=a_q, y=b_k, name="d")


if __name__ == "__main__":
    m = ct.convert(scores, compute_units=ct.ComputeUnit.CPU_AND_NE, compute_precision=ct.precision.FLOAT16,
                   minimum_deployment_target=ct.target.macOS15)
    m.save(OUT)
    print(OUT)
