"""wire_patch: a compiled 3-digit adder patched into the integer ternary model (docs/wire_patch.md). The net is
right on every answer step of a sample of problems (the full 4,000,000-case check is `python -m wire_patch.patch`),
and in the model the patched logits equal the base logits bit for bit wherever the context is not a problem."""

import numpy as np

from tern import intref as R
from tern import intref_init as I
from wire_patch import patch as WP


def test_patch(tmp_path):
    out = WP.export_net(tmp_path)
    assert "5 layers" in out and "987+654= [1, 6, 4, 1, -1, -1, -1]" in out
    net = WP.Net(tmp_path)
    n, _ = WP.check_exhaustive(net, a_values=[0, 1, 9, 10, 99, 100, 499, 500, 998, 999])
    assert n == 40000
    M = R.IntModel(I.init_model(256, 32, 2, 4, 88, 0))
    tok = WP.Tokens(256, 0)
    same, fired, max_base = WP.check_model(M, tok, net, 3, 64, 1)
    assert same > 100 and fired > 0 and max_base < WP.B // 1000
    prompt = [0, 7, 8] + [tok.digits[int(c)] if c.isdigit() else tok.plus for c in "987+654"] + [tok.eq]
    assert WP.generate(M, tok, net, prompt, 4) == [tok.digits[d] for d in (1, 6, 4, 1)]


def test_answer_digit_meaning():
    tok = WP.Tokens(64, 0)
    other = min(set(range(1, 64)) - set(tok.digits) - {tok.plus, tok.eq})
    enc = lambda s: [0] + [tok.digits[int(c)] if c.isdigit() else {"+": tok.plus, "=": tok.eq}.get(c, other)  # noqa: E731
                           for c in s]
    assert WP.answer_digit(enc("x123+456="), tok) == 0
    assert WP.answer_digit(enc("x123+456=05"), tok) == 7
    assert WP.answer_digit(enc("x123+456=0579"), tok) is None
    assert WP.answer_digit(enc("1123+456="), tok) is None      # a has 4 digits
    assert WP.answer_digit(enc("x12+456="), tok) is None
    assert np.all(tok.feats[:, [0, 4, 5]] <= 1) and np.all(tok.feats[:, [0, 4, 5]] >= 0)
