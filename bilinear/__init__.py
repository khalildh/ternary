"""Weight-based interpretability of the integer hybrid's triadic (bilinear) FFN (docs/bilinear.md).

The FFN of layer l writes y = sqrt(D0) C (a^ (x) b^) into the residual (tern/intref_hybrid.py codes / pair / cube):
a^, b^ are the l2-normalized code halves (F each), C (D, F^2) the cube. Its projection on any residual direction u is
a bilinear form u . y = sqrt(D0) a^T M_u b^ with M_u = reshape(u^T C, F, F), so the SVD of M_u says, from the weights
alone, which pairs of code directions write u.

core.py      checkpoints, M_u, its SVD and labels, the global spectra of C, the exact integer pair attribution, and a
             hooked exact integer forward (ablations)
validate.py  the causal check: ablate M_u's top singular pairs vs random rank-1 components (runs/bilinear/)
__main__.py  the CLI: python -m bilinear {weights, attrib, global, validate}
"""
