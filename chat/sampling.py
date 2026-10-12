"""The sampler of examples/chat_int.tern in Python, for the reference backend (chat/engine.py RefBackend).

It works on the Q16 integer logits and draws with tern's own generator (xoshiro256**, tern/stdlib.py), doing every
float operation in the tern program's order, so for the same logits and seed both pick the same tokens
(tests/test_chat.py)."""

import math
from dataclasses import dataclass

from tern.stdlib import Rng


@dataclass
class Params:
    max_new: int = 128
    temp: float = 0.8
    top_k: int = 40
    top_p: float = 1.0
    penalty: float = 0.0          # nats off the logit of every token among the last penalty_window of the context
    penalty_window: int = 64
    seed: int | None = None
    stop: tuple[int, ...] = (0,)  # token ids that end the reply (0: <|endoftext|>)

    def argv(self):
        """The same settings as examples/chat_int.tern options."""
        a = ["--max-new", self.max_new, "--temp", repr(float(self.temp)), "--top-k", self.top_k,
             "--top-p", repr(float(self.top_p)), "--penalty", repr(float(self.penalty)),
             "--penalty-window", self.penalty_window, "--stop", ",".join(map(str, self.stop)) or "-1"]
        if self.seed is not None:
            a += ["--seed", self.seed]
        return [str(x) for x in a]


class Sampler:
    def __init__(self, params: Params, vocab: int):
        self.p, self.V = params, vocab
        self.rng = Rng()
        if params.seed is not None:
            self.rng.seed(params.seed)
        self.pen_q = round(float(params.penalty) * 65536.0)   # tern int(): to nearest, ties to even

    def __call__(self, logits, ctx):
        p, V = self.p, self.V
        lg = [int(x) for x in logits]
        if self.pen_q != 0:
            for t in set(ctx[max(0, len(ctx) - p.penalty_window):]):
                lg[t] -= self.pen_q
        best = 0
        for i in range(1, V):
            if lg[i] > lg[best]:
                best = i
        if p.temp <= 0.0:
            return best
        thr = None
        if 0 < p.top_k < V:
            thr = sorted(lg)[V - p.top_k]
        s = 1.0 / (65536.0 * p.temp)
        w = [0.0] * V
        total = 0.0
        for i in range(V):
            if thr is None or lg[i] >= thr:
                w[i] = math.exp(float(lg[i] - lg[best]) * s)
                total = total + w[i]
        if p.top_p < 1.0:
            ws = sorted(x for x in w if x > 0.0)
            cum, cut = 0.0, 0.0
            for x in reversed(ws):
                cum = cum + x
                if cum >= p.top_p * total:
                    cut = x
                    break
            total = 0.0
            for i in range(V):
                if w[i] < cut:
                    w[i] = 0.0
                total = total + w[i]
        r = self.rng.float() * total
        acc, last = 0.0, best
        for i in range(V):
            if w[i] > 0.0:
                acc = acc + w[i]
                last = i
                if r < acc:
                    return i
        return last

