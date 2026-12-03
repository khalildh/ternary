"""Compare the failed hard-bit STE with actual counterfactual future losses."""
import argparse
import json
from pathlib import Path
import numpy as np
from triadic.behavior_reset import load_teacher
from triadic.learned_reset import LearnedResetTrainer, dataset
from triadic.step_loops import H, integer_matmuls, state_hash


class ForcedFirst(LearnedResetTrainer):
    forced = 1
    def _ffn_forward(self, L, l, x):
        state = super()._ffn_forward(L, l, x)
        if l+1 == self.interval:
            chosen = self.heads[-1]['logits'].argmax(-1)
            base = H.embed(self.W8('E'), self.e('E'), chosen)
            q, a = H.quant(np.full((32, 1), self.forced << 16, np.int64))
            w, e = self.decoder()
            return H.satc(base+H.lin(q, a, w, e, 16, H.I32MAX))
        return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    tr = load_teacher(a.seed, a.checkpoint)
    tr.mode, tr.trace = 'learned', True
    node, obs, target, _, _ = dataset(a.seed)
    with integer_matmuls():
        before = state_hash(tr)
        f = tr.forward_trace(node, target, obs)
        codes = tr.codes[0]['values'].copy()
        captured = {}
        old = H.lin_dx
        def capture(dy, e, w, seed, ctr, **kwargs):
            result = old(dy, e, w, seed, ctr, **kwargs)
            if ctr >= (1 << 28) and w.shape == (16, 1):
                captured[ctr] = result.copy()
            return result
        H.lin_dx = capture
        try:
            tr.backward(f, node, 2001)
        finally:
            H.lin_dx = old
        gradient = captured[(1 << 28)+256*2001+8+1][:, 0]
        pred = np.stack([h['logits'].argmax(-1) for h in f['heads']])
        tr.__class__ = ForcedFirst
        losses = {}
        for forced in (-1, 1):
            tr.forced = forced
            f = tr.forward_trace(node, target, obs)
            losses[forced] = sum(h['loss'] for h in f['heads'][2:])
        delta = losses[1]-losses[-1]
        valid = (gradient != 0) & (delta != 0) & (node < 4)
        disagreement = valid & (np.sign(gradient) != np.sign(delta))
        correct_prefix = (pred[:2] == target[:2]).all(axis=0)
        assert before == state_hash(tr)
    result = dict(seed=a.seed, first_reset_codes=codes.tolist(),
                  per_step_correct=(pred == target).sum(axis=1).tolist(),
                  ste_gradient=gradient.tolist(), future_loss_difference_q16=delta.tolist(),
                  valid_delayed_cases=int(valid.sum()), sign_disagreements=int(disagreement.sum()),
                  valid_correct_prefix_cases=int((valid & correct_prefix).sum()),
                  sign_disagreements_correct_prefix=int((disagreement & correct_prefix).sum()),
                  arithmetic='integer CPU',
                  interpretation='local STE sign compared with actual loss(+bit)-loss(-bit); subsequent hard resets execute normally')
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
