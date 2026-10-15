"""Sparse autoencoders with TopK and ternary codes on the integer hybrid LM's activations (docs/sae.md).

acts.py (dumps: reading, the spec), model.py (the SAEs, MLX), train.py (the trainer CLI), metrics.py, splice.py
(the LM loss with the reconstruction spliced into the integer model), features.py (top contexts per latent),
triadic.py (the codes in the triadic memory sims' format), synth.py (synthetic sparse data).
"""
