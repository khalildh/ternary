"""Exact, function-preserving growth of an integer hybrid checkpoint (docs/grow.md): more layers, a wider FFN.

The grown checkpoint computes the same logits as its source bit for bit (tern/intref_hybrid.py's integer forward, so
every path that equals it: the tern tensor code, the gpu kernels, the decoder) and trains on with the integer trainer
(examples/hybrid_int_train.tern from= / branch=)."""
