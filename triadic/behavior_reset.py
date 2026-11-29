"""Learn a one-bit reset codec from a frozen model's future node behavior.

Discovery receives states and model predictions, never color/shape labels. A
representative state is retained per (predicted node, distinct future trace).
An integer perceptron learns to choose that code from the current hidden state.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from triadic.learned_reset import LearnedResetTrainer, dataset
from triadic.step_loops import H, integer_matmuls, state_hash


def load_teacher(seed, checkpoint):
    tr = LearnedResetTrainer(seed, mode='internal')
    with np.load(checkpoint) as data:
        for name, st in tr.st.items():
            st.P[:] = data[name].reshape(st.P.shape)
            if name+'.e' in data:
                st.e[:] = data[name+'.e']
    tr.trace = False
    return tr


def rollout(tr, node, state):
    base = H.embed(tr.W8('E'), tr.e('E'), node)
    f = tr.forward_trace(node, np.zeros((8, 32), np.int64), state-base)
    return np.stack([h['logits'].argmax(-1) for h in f['heads']]), f


def features(tr, states, quadratic=False):
    q, _, _ = H.RT.inorm(states, tr.g('gf'), tr.cfg.D0)
    if quadratic:
        i, j = np.triu_indices(16)
        q = np.concatenate([q, H.B.rdivs(q[:, i]*q[:, j], 127)], axis=1)
    return np.concatenate([q, np.full((len(q), 1), 127, np.int64)], axis=1)


def fit_perceptron(x, y, seed):
    w = np.zeros(x.shape[1], np.int64)
    rng = np.random.default_rng(17000+seed)
    history = []
    for epoch in range(10000):
        for i in rng.permutation(len(x)):
            if y[i]*int(x[i]@w) <= 0:
                w += y[i]*x[i]
        wrong = int(((x@w >= 0) != (y > 0)).sum())
        if epoch < 5 or (epoch+1) % 100 == 0 or wrong == 0:
            history.append(dict(epoch=epoch+1, wrong=wrong))
        if wrong == 0:
            return w, history
    return w, history


def discover(tr, node, initial_state, seed):
    initial_predictions, first = rollout(tr, node, initial_state)
    groups = {}
    for i, n in enumerate(node):
        signature = tuple(initial_predictions[:, i].tolist())
        groups.setdefault(int(n), {}).setdefault(signature, initial_state[i].copy())
    assert all(1 <= len(g) <= 2 for g in groups.values()), 'one bit cannot represent all futures'
    signatures = {n: sorted(g) for n, g in groups.items()}
    prototypes = np.zeros((8, 2, 16), np.int64)
    for n, choices in signatures.items():
        for bit in range(2):
            prototypes[n, bit] = groups[n][choices[min(bit, len(choices)-1)]]
    states, labels, used_nodes = [], [], []
    snapshots = [(node, initial_state)]
    snapshots += [(h['logits'].argmax(-1), h['x']) for h in first['heads']]
    for nodes, hidden in snapshots:
        predictions, _ = rollout(tr, nodes, hidden)
        for i, n in enumerate(nodes):
            signature = tuple(predictions[:, i].tolist())
            assert signature in signatures[int(n)], 'new future outside canonical state classes'
            if len(signatures[int(n)]) == 2:
                states.append(hidden[i].copy())
                labels.append(2*signatures[int(n)].index(signature)-1)
                used_nodes.append(int(n))
    states, labels = np.stack(states), np.array(labels, np.int64)
    attempts = []
    for quadratic in (False, True):
        x = features(tr, states, quadratic)
        w, history = fit_perceptron(x, labels, seed)
        wrong = int(((x@w >= 0) != (labels > 0)).sum())
        attempts.append(dict(quadratic=quadratic, history=history, wrong=wrong))
        if wrong == 0:
            break
    assert wrong == 0, 'encoder did not separate behavior classes'
    return dict(prototypes=prototypes, weights=w, quadratic=quadratic,
                signatures=signatures, attempts=attempts, training_states=len(states),
                fitting_states=states, fitting_labels=labels)


class CodecTrainer(LearnedResetTrainer):
    def train_trace(self, *args, **kwargs):
        raise ValueError('behavior codec uses offline fitting; recurrent execution is inference-only')

    def _ffn_forward(self, L, l, x):
        state = super()._ffn_forward(L, l, x)  # mode=internal: no original reset
        if (l+1) % self.codec_interval or l+1 == self.iterations:
            return state
        node = self.heads[-1]['logits'].argmax(-1)
        code = (features(self, state, self.codec['quadratic'])@self.codec['weights'] >= 0).astype(np.int64)
        if self.codec_intervention == 'swap_first' and l+1 == self.codec_interval:
            code = code[np.arange(32)^2]
        if self.codec_intervention == 'constant':
            code[:] = 0
        self.codes.append(dict(step=l+1, values=code.copy()))
        return self.codec['prototypes'][node, code]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    tr = load_teacher(a.seed, a.checkpoint)
    node, obs, targets, color, shape = dataset(a.seed)
    initial = H.satc(H.embed(tr.W8('E'), tr.e('E'), node)+obs)
    with integer_matmuls():
        teacher, _ = rollout(tr, node, initial)
        np.testing.assert_array_equal(teacher, targets)
        before = state_hash(tr)
        codec = discover(tr, node, initial, a.seed)
        tr.__class__ = CodecTrainer
        tr.codec = codec
        tr.codec_interval = 2
        results = {}
        for label, interval, intervention in [('learned', 2, None), ('every_step', 1, None),
                                               ('every_four', 4, None), ('constant', 2, 'constant'),
                                               ('swap_first', 2, 'swap_first')]:
            tr.codec_interval, tr.codec_intervention = interval, intervention
            pred, f = rollout(tr, node, initial)
            codes = [dict(step=c['step'], values=c['values'].tolist()) for c in tr.codes]
            active, delayed = node < 6, node < 3
            results[label] = dict(correct=int((pred[:, active] == targets[:, active]).all(axis=0).sum()),
                                 examples=int(active.sum()), delayed_correct=int((pred[:, delayed] == targets[:, delayed]).all(axis=0).sum()),
                                 swapped_target_correct=int((pred[:, delayed] == targets[:, np.arange(32)^2][:, delayed]).all(axis=0).sum()),
                                 predictions=pred.T.tolist(), codes=codes)
            logits = np.stack([h['logits'] for h in f['heads']])
            f2 = tr.forward_trace(node, np.full_like(targets, 7), obs)
            np.testing.assert_array_equal(logits, np.stack([h['logits'] for h in f2['heads']]))
        assert state_hash(tr) == before
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out.with_suffix('.npz'), prototypes=codec['prototypes'], weights=codec['weights'])
    record = dict(seed=a.seed, arithmetic='integer CPU', results=results,
                  supervision='future predicted node traces from frozen task-trained model; no cue labels',
                  teacher_checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                  discovered_classes={str(n):[list(v) for v in choices] for n,choices in codec['signatures'].items()},
                  prototypes=codec['prototypes'].tolist(), encoder_weights=codec['weights'].tolist(),
                  quadratic=codec['quadratic'], encoder_training_states=codec['training_states'],
                  encoder_attempts=codec['attempts'], node=node.tolist(), color=color.tolist(), shape=shape.tolist(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.out.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(dict(quadratic=codec['quadratic'], results={m:(r['correct'],r['delayed_correct'],r['swapped_target_correct']) for m,r in results.items()})), flush=True)


if __name__ == '__main__':
    main()
