import os
from pathlib import Path

import numpy as np
import pytest

from scripts.research.field_cpu.sentence_transfer import Encoder, checked


def test_reject_other_weights(tmp_path):
    f = tmp_path/"other"
    f.write_bytes(b"other")
    with pytest.raises(ValueError):
        checked(f, "bad")


def test_native_baseline():
    model = os.getenv("TERN_MINILM_MODEL")
    tokenizer = os.getenv("TERN_MINILM_TOKENIZER")
    if not model or not tokenizer:
        pytest.skip("requires pinned external baseline")
    encoder = Encoder(Path(model), Path(tokenizer))
    a = encoder.encode("What is the lowest cost?")
    b = encoder.encode("How much is the minimum price?")
    c = encoder.encode("Transfer the package to Paris.")
    assert a.shape == (384,) and a.dtype == np.int8
    assert np.array_equal(a, encoder.encode("What is the lowest cost?"))
    assert a.astype(float) @ b > a.astype(float) @ c
    for text in ("", "price "*300):
        with pytest.raises(ValueError):
            encoder.encode(text)
