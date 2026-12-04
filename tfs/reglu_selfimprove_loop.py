"""The self-improvement loop of the recurrent ReGLU agent (docs/reglu_selfimprove.md, amendment 1): the fuzzer draws
repair tasks, the agent's compiled skill circuit labels them, the rows go into a buffer, the native exact trainer
(examples/reglu_selfimprove_train.tern) steps a candidate copy of the weights, and the frozen judge
(tfs/reglu_selfimprove_judge.py) adopts confirmed wins by a state write into the inference circuit, logged in a
hash-chained ledger.

    run --seed S --out DIR      one pre-registered seed (resumable: every round's decision is in DIR/ledger.jsonl)
    final --seed S --out DIR    the pre-registered final evaluations of a finished seed
    replay --out DIR --to STEP  rerun the candidate from the ledger's start and check every state hash

Python, not tern: it spawns the native trainer and the circuit evaluations (tern has no process builtin) and drives
the Python skill-circuit evaluator, the spec trainer and the lowering's executors.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from tern import intref_bwd as IB
from ternary.paths import ROOT as REPO
from . import actor_mid_data as D
from . import reglu_selfimprove_spec as S

B = REPO / 'build' / 'reglu_selfimprove'
AGENT_DATA = B / 'agent_data'
OOD_DATA = B / 'ood_train'          # build_rows of TRAIN: only its row count and order (the Python teacher's) are used
START = B / 'agent_step06000'
TRAIN = B / 'train'                 # examples/reglu_selfimprove_train.tern, compiled
STEPS, LR, ROUND, ROUNDS = 200, 4294967, 50, 4
LEAF, REPAIR = 2, 4                 # slots 0-1 leaf pairs, 2-5 repair pairs, 6-7 the agent's corpus
T0 = 6000


# ---------------------------------------------------------------- the fuzzer (v1)

def fuzz_seed(seed, inst=0):
    """the fuzzer's stream: the driver's default (seed + 131) for the candidate, + inst 2^20 for replicates."""
    return seed + 131 + (inst << 20)


def fuzz_draws(fz, step):
    """step's 8 draws: rand32([8], fz, step + 1) (tern's rand32: lowbias32((j + prng_key(fz, step + 1)) mod 2^32))."""
    return IB.rnd32(np.arange(8), IB.prng_key(fz, step + 1)).astype(np.int64)


def repair_table():
    """the repair slots' table: every actor-local conversation (case, depth) under the TRAIN tasks, in build_rows's
    order (a slot's draw mod its length picks one)."""
    out, seen = [], set()

    def collect(case, depth=0):
        key = tuple(D.teacher(case, 'inline', depth)[0])
        if key not in seen:
            seen.add(key)
            out.append((case, depth))
        kind, a, b, book, *rest = case
        if depth == 2 or kind == 'leaf':
            return
        collect(({'delegate': 'leaf', 'nested': 'delegate', 'deep': 'nested'}[kind], a, b, book), depth + 1)
    for c in S.tasks('train', S.TRAIN_KINDS):
        collect(c)
    return out


# ---------------------------------------------------------------- the labeler: the compiled skill circuit

class Labeler:
    """rows of a conversation from the teacher's templates, every answer from the agent's compiled skill circuit
    (examples/wire/actor_mid_add_net.tern, its exported ReGLU net run by tfs/region.py NumericCircuit) and the fixed
    codebook table: the leaf's sum, its published label, the forced numeric token (token mode) and the latent shift
    (the skill's one-hot through the frozen projection)."""

    def __init__(self, data=AGENT_DATA):
        from .actor_mid import Skill
        self.skill = Skill(data)
        self.calls = 0

    def leaf(self, a, b, book, mode):
        prompt = D.leaf(a, b, book)
        visible = prompt + [D.PUBLISH] if mode == 'inline' else prompt
        r = self.skill(visible, 1, mode)
        self.calls += 1
        if not r['valid']:
            raise ValueError(f'the skill rejected {a} + {b}')
        return r

    def teacher(self, case, mode, depth=0):
        """actor_mid_data.teacher with the skill's answers: (tokens, mask, children, answer, sites)."""
        kind, a, b, book, *rest = case
        tokens = D.prompt(case)
        mask = [0] * len(tokens)
        children, sites = [], {}

        def put(xs, learned=True):
            tokens.extend(xs)
            mask.extend([int(learned)] * len(xs))

        def call(sub):
            put([D.ASK, *D.prompt(sub), D.GO])
            if depth == 2:
                put([D.ERROR, D.DONE], False)
                return [D.UNKNOWN]
            child = self.teacher(sub, mode, depth + 1)
            children.append(child)
            put([D.RESULT, *child[3], D.DONE], False)
            return child[3]
        if kind == 'leaf':
            r = self.leaf(a, b, book, mode)
            s = int(r['sum'])
            if mode == 'inline':
                sites[6] = self.skill.encode(r)       # the shift at PUBLISH (inline_stage publish)
            else:
                put([int(r['token'])], False)         # the forced numeric result token
            answer = [D.NUM + s if book == 2 else D.LABEL + int(D.BOOKS[book, s])]
        elif kind in ('delegate', 'nested', 'deep'):
            answer = call(({'delegate': 'leaf', 'nested': 'delegate', 'deep': 'nested'}[kind], a, b, book))
        else:
            raise ValueError(f'the repair families are leaf / delegate / nested / deep, not {kind}')
        put([D.PUBLISH, *answer, D.RET])
        return tokens, mask, children, answer, sites

    def rows(self, case, depth):
        """the conversation's (inline, token) rows: tokens (40), targets (40, IGNORE -1), shifts (40, 128)."""
        out = []
        for mode in ('inline', 'token'):
            tokens, mask, _, _, sites = self.teacher(case, mode, depth)
            assert len(tokens) <= D.SEQ + 1
            text = tokens + [D.PAD] * (D.SEQ + 1 - len(tokens))
            m = mask + [0] * (D.SEQ + 1 - len(mask))
            shift = np.zeros((D.SEQ, D.WIDTH), np.int64)
            for at, v in sites.items():
                shift[at] = v
            out.append((np.array(text[:-1], np.int64), np.array([text[i + 1] if m[i + 1] else -1 for i in range(D.SEQ)],
                                                                np.int64), shift.astype(np.int32)))
        return out


def example_sha(tok, tgt, sh):
    return hashlib.sha256(tok.astype('<i8').tobytes() + tgt.astype('<i8').tobytes() + sh.astype('<i4').tobytes()
                          ).hexdigest()


def write_buffer(path, fz, start, stop, labeler, table, check=None):
    """the repair rows of steps start..stop-1 on stream fz into path (tokens, targets, shifts, draws) and their
    examples' hashes (examples.jsonl). check: the Python teacher's rows (OOD_DATA arrays), compared row by row."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    n = stop - start
    tok = np.zeros((n, 2 * REPAIR, D.SEQ), np.int64)
    tgt = np.zeros_like(tok)
    sh = np.zeros((n, 2 * REPAIR, D.SEQ, D.WIDTH), np.int32)
    draws = np.zeros((n, 8), np.int64)
    with (path / 'examples.jsonl').open('w') as log:
        for i, step in enumerate(range(start, stop)):
            dr = fuzz_draws(fz, step)
            draws[i] = dr
            for j in range(REPAIR):
                q = int(dr[LEAF + j]) % len(table)
                case, depth = table[q]
                for m, (a, b, c) in enumerate(labeler.rows(case, depth)):
                    tok[i, 2 * j + m], tgt[i, 2 * j + m], sh[i, 2 * j + m] = a, b, c
                    if check is not None:
                        ct, cg, cs = check
                        assert np.array_equal(a, ct[2 * q + m]) and np.array_equal(b, cg[2 * q + m]) and \
                            np.array_equal(c, cs[2 * q + m]), (case, depth, m)
                    log.write(json.dumps(dict(step=step, slot=LEAF + j, row=m, case=list(case), depth=depth,
                                              sha256=example_sha(a, b, c))) + '\n')
    for k, v in (('tokens', tok), ('targets', tgt), ('shifts', sh), ('draws', draws)):
        np.save(path / f'{k}.npy', v)
    return file_sha(path / 'examples.jsonl')


# ---------------------------------------------------------------- hashes, ledger

def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_sha(step_dir):
    """a trainer checkpoint's hash: every .npy file's name and bytes, sorted (actor_mid_eval's checkpoint hash)."""
    h = hashlib.sha256()
    for p in sorted(Path(step_dir).glob('*.npy')):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []
        prev = '0' * 64
        for r in self.rows:                           # the chain must verify before anything is appended
            body = {k: v for k, v in r.items() if k != 'hash'}
            assert r['prev'] == prev and r['hash'] == self._h(body), 'ledger chain broken'
            prev = r['hash']
        self.head = prev

    @staticmethod
    def _h(body):
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def add(self, **entry):
        body = dict(entry, prev=self.head, time=time.strftime('%Y-%m-%dT%H:%M:%S'))
        body['hash'] = self._h(body)
        with self.path.open('a') as f:
            f.write(json.dumps(body, sort_keys=True) + '\n')
        self.rows.append(body)
        self.head = body['hash']
        return body

    def last(self, kind):
        return next((r for r in reversed(self.rows) if r['kind'] == kind), None)


# ---------------------------------------------------------------- training: the native trainer, checked

def train(src, out, seed, start, stop, fz, buffer, dump=None):
    """steps start..stop-1 of the schedule from checkpoint src (the state after step start) into out/step_*, one
    checkpoint per step; returns their state hashes."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    cmd = [str(TRAIN), 'reglu-selfimprove-train', str(AGENT_DATA), str(OOD_DATA), str(src), str(out), str(STEPS),
           f'seed={seed}', f'lr={LR}', f'start={start}', f'stop={stop}', f'fuzz={fz}', f'buffer={buffer}', 'every=1']
    if dump:
        cmd.append(f'dump={dump}')
    env = dict(os.environ, TERN_DEVICE='cpu', TERN_THREADS='2', TERN_NO_GPU='1')
    r = subprocess.run(['nice', *cmd], env=env, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout + r.stderr)
    return {s: state_sha(out / f'step_{T0 + s:05d}') for s in range(start + 1, stop + 1)}


def lockstep(prev_dir, next_dir, dump_dir, step, seed):
    """the spec Trainer from checkpoint prev_dir, one step on the batch the native driver dumped for `step`, against
    the native checkpoint next_dir: every file equal."""
    from . import reglu_selfimprove_ref as R
    tr = R.load_trainer(prev_dir, seed=seed)
    p = Path(dump_dir) / f'b{step:05d}'
    tok, tgt, sh, rate = (np.load(f'{p}{x}') for x in ('.tok.npy', '.tgt.npy', '.sh.npy', '.rate.npy'))
    assert int(rate[0]) == R.lr_at(step, STEPS, LR)
    R.step(tr, tok, tgt, sh, int(rate[0]))
    bad = R.differ(R.state(tr), R.checkpoint_state(next_dir))
    if bad:
        raise AssertionError(f'native step {step + 1} differs from the spec in {bad[:5]}')
    return True


# ---------------------------------------------------------------- evaluation (the judge), cached by weights

def weights_of(step_dir):
    from . import reglu_selfimprove_infer as I
    return I.weight_state(step_dir)


def evaluate(step_dir, cases, name, cache):
    """the judge's evaluation of a checkpoint's weights in the circuit, cached by (weights hash, set name)."""
    from . import reglu_selfimprove_infer as I
    from . import reglu_selfimprove_judge as J
    w = weights_of(step_dir)
    key = f'{I.weights_sha(w)[:24]}_{name}'
    f = Path(cache) / f'{key}.json'
    if f.exists():
        rows = json.loads(f.read_text())
    else:
        t0 = time.time()
        res = J.evaluate(w, cases)
        rows = [dict(case=list(c), mode=m, **r) for (c, m), r in res.items()]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rows) + '\n')
        print(f'  eval {name} {Path(step_dir).name}: {sum(r["ok"] for r in rows)}/{len(rows)} '
              f'({time.time() - t0:.0f} s)', flush=True)
    by = {(tuple(r['case']), r['mode']): r for r in rows}
    return np.array([by[(tuple(c), m)]['ok'] for c in cases for m in ('inline', 'token')], np.int64), key


def pins():
    files = ['tfs/reglu_selfimprove_judge.py', 'tfs/reglu_selfimprove_infer.py', 'tfs/reglu_selfimprove_spec.py']
    out = {f: file_sha(REPO / f) for f in files}
    J = REPO / 'build' / 'reglu_selfimprove' / 'infer63'
    out.update({f'infer63/{m}.npz': file_sha(J / f'{m}.npz') for m in ('inline', 'token')})
    out['train_binary'] = file_sha(TRAIN)
    out['split'] = S.split_sha()
    return out


# ---------------------------------------------------------------- one seed

LOCKSTEP_FIRST = 5
LOCKSTEP_LONG = (10, 20)            # seed 10: the first 20 steps


def run_seed(seed, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    led = Ledger(out / 'ledger.jsonl')
    cache = B / 'evals'
    p = pins()
    if not led.rows:
        led.add(kind='start', seed=seed, pins=p, start=str(START), start_state=state_sha(START), steps=STEPS, lr=LR,
                round=ROUND, fuzzer='v1: rand32([8], seed + 131 + inst 2^20, step + 1)', split=S.split_sha())
    assert led.rows[0]['pins'] == p, 'a pinned file changed since the run started'
    labeler, table = Labeler(), repair_table()
    check = tuple(np.load(OOD_DATA / f'train.{k}.npy') for k in ('tokens', 'targets', 'shifts'))
    dev, inr = S.tasks('dev'), S.inrange_dev()
    nlock = LOCKSTEP_LONG[1] if seed == LOCKSTEP_LONG[0] else LOCKSTEP_FIRST

    def segment(name, src, start, stop, inst):
        """train a trajectory's steps start..stop-1 from src, with its buffer, the lockstep checks, the ledger."""
        d = out / name
        buf = d / 'buffer'
        bsha = write_buffer(buf, fuzz_seed(seed, inst), start, stop, labeler, table, check)
        dump = d / 'dump'
        if dump.exists():
            shutil.rmtree(dump)
        dump.mkdir(parents=True)
        hashes = train(src, d / 'ck', seed, start, stop, fuzz_seed(seed, inst), buf, dump)
        checked = []
        for s in range(start, stop):
            if s < nlock or s == stop - 1:
                prev = src if s == start else d / 'ck' / f'step_{T0 + s:05d}'
                lockstep(prev, d / 'ck' / f'step_{T0 + s + 1:05d}', dump, s, seed)
                checked.append(s + 1)
        shutil.rmtree(dump)
        led.add(kind='train', trajectory=name, inst=inst, start=start, stop=stop, src_state=state_sha(src),
                buffer_examples_sha256=bsha, step_states={str(k): v for k, v in hashes.items()},
                lockstep_steps=checked)
        return d / 'ck' / f'step_{T0 + stop:05d}'

    # the loop's state, rebuilt from the ledger (resume)
    cur, cur_step, cand, epoch, reps = START, 0, START, 0, {}
    done = 0
    for r in led.rows:
        if r['kind'] == 'round':
            done = r['round']
            cand = Path(r['cand'])
            cur, cur_step, epoch = Path(r['cur']), r['cur_step'], r['epoch']
            reps = {int(k): (Path(v[0]), v[1]) for k, v in r['reps'].items()}
    for rnd in range(done + 1, ROUNDS + 1):
        s0, s1 = ROUND * (rnd - 1), ROUND * rnd
        print(f'seed {seed} round {rnd}: steps {s0}..{s1}', flush=True)
        cand = segment(f'cand_r{rnd}', cand, s0, s1, 0)
        cd, kd = evaluate(cand, dev, 'dev', cache)
        ud, ku = evaluate(cur, dev, 'dev', cache)
        ci, _ = evaluate(cand, inr, 'inrange_dev', cache)
        ui, _ = evaluate(cur, inr, 'inrange_dev', cache)
        from . import reglu_selfimprove_judge as J
        sel = J.select(cd, ud, ci, ui)
        conf, adopted = None, False
        if sel['passed']:
            gains = [int(cd.sum() - ud.sum())]
            for i in (0, 1):
                inst = 1024 + 2 * epoch + i
                src, at = reps.get(i, (cur, cur_step))
                end = segment(f'rep_e{epoch}_{i}_r{rnd}', src, at, s1, inst) if at < s1 else src
                reps[i] = (end, s1)
                rd, _ = evaluate(end, dev, 'dev', cache)
                gains.append(int(rd.sum() - ud.sum()))
            conf = J.confirm(gains)
            if conf['adopt']:
                cur, cur_step, adopted = cand, s1, True
                epoch, reps = epoch + 1, {}
        led.add(kind='round', round=rnd, step=s1, cand=str(cand), cand_state=state_sha(cand),
                dev_cand=int(cd.sum()), dev_cur=int(ud.sum()), inrange_cand=int(ci.sum()), inrange_cur=int(ui.sum()),
                n_dev=len(cd), n_inrange=len(ci), selection=sel, confirmation=conf, adopted=adopted,
                cur=str(cur), cur_step=cur_step, cur_state=state_sha(cur), epoch=epoch,
                reps={str(k): [str(v[0]), v[1]] for k, v in reps.items()}, judge_pins=pins())
        print(f'  selection {sel}  confirmation {conf}  adopted {adopted}', flush=True)
        if adopted:
            # the adoption: cur's weights, the state the inference circuit's w_* ports are written with
            from . import reglu_selfimprove_infer as I
            led.add(kind='adopt', round=rnd, cur=str(cur), cur_state=state_sha(cur),
                    weights_sha256=I.weights_sha(weights_of(cur)))
    return led


# ---------------------------------------------------------------- final evaluations

def final(seed, out):
    out = Path(out)
    led = Ledger(out / 'ledger.jsonl')
    last = led.last('round')
    assert last and last['round'] == ROUNDS, 'the seed has not finished'
    cache = B / 'evals'
    sets = dict(sealed_primary=S.sealed_primary(), sealed_fresh=S.sealed_fresh(), inrange_test=inrange_test())
    res = {}
    for who, d in (('cur', Path(last['cur'])), ('plain', Path(last['cand'])), ('unchanged', START)):
        for name, cases in sets.items():
            ok, key = evaluate(d, cases, name, cache)
            n = len(cases)
            res[f'{who}.{name}'] = dict(inline=int(ok[0::2].sum()), token=int(ok[1::2].sum()), n=n, key=key)
    led.add(kind='final', results=res)
    (out / 'final.json').write_text(json.dumps(res, indent=1) + '\n')
    return res


def inrange_test():
    _, tests = D.cases()
    return [tuple(c) for fam in ('leaf', 'delegate', 'nested', 'deep', 'chain', 'siblings') for c in tests[fam]]


# ---------------------------------------------------------------- replay

def replay(out):
    """rerun every train segment of the ledger from its source state and check every step's state hash."""
    out = Path(out)
    led = Ledger(out / 'ledger.jsonl')
    seed = led.rows[0]['seed']
    labeler, table = Labeler(), repair_table()
    n = 0
    for r in led.rows:
        if r['kind'] != 'train':
            continue
        d = out / 'replay' / r['trajectory']
        # the segment's source: the checkpoint the ledger names by its hash (the start, or one the run wrote)
        src = next(Path(p) for p in [START, *sorted(out.glob('*/ck/step_*'))] if state_sha(p) == r['src_state'])
        assert state_sha(src) == r['src_state']
        bsha = write_buffer(d / 'buffer', fuzz_seed(seed, r['inst']), r['start'], r['stop'], labeler, table)
        assert bsha == r['buffer_examples_sha256'], r['trajectory']
        hashes = train(src, d / 'ck', seed, r['start'], r['stop'], fuzz_seed(seed, r['inst']), d / 'buffer')
        assert {str(k): v for k, v in hashes.items()} == r['step_states'], r['trajectory']
        n += len(hashes)
        shutil.rmtree(d)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cmd', choices=['run', 'final', 'replay'])
    p.add_argument('--seed', type=int)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.cmd == 'run':
        run_seed(a.seed, a.out)
    elif a.cmd == 'final':
        print(json.dumps(final(a.seed, a.out), indent=1))
    else:
        print('replayed steps', replay(a.out))


if __name__ == '__main__':
    main()
