"""Evaluate the CPU region toy against a fresh-decoder recursive baseline.

python -m tfs.region_eval STEP --nets build/region_toy/nets --out REPORT.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from tern import intref_hybrid_decode as HD
from . import ask_sft as A
from . import region_data as D
from .region import Clock, Nets
from .region_checks import check


def recursive(cfg, params, prompt, limit=400):
    """Independent test baseline: host recursion and separate K/V per call.

    It deliberately does not use the compiled controller or its register state.
    The small grammar is the same as the teacher's; only public answer IDs cross
    the call boundary. No forced answer is supplied by a factual oracle.
    """
    flat = []

    def invoke(question, depth):
        dec = HD.Decoder(cfg, params, tmax=512)
        local = []
        logits = None

        def put(token):
            nonlocal logits
            if len(flat) >= limit:
                raise TimeoutError('baseline token budget')
            flat.append(int(token))
            local.append(int(token))
            logits = dec.step([token])[0]

        for t in question:
            put(t)
        request = None
        publication = None
        quote = False
        while True:
            t = int(np.argmax(logits))
            put(t)
            if request is not None:
                if t == D.GO:
                    q = local[request:-1]
                    request = None
                    if depth == 2 or not q:
                        for t in (D.ERROR, D.DONE):
                            put(t)
                    else:
                        answer = invoke(q, depth + 1)
                        for t in [D.RESULT, *answer, D.DONE]:
                            put(t)
                continue
            if t == D.QUOTE:
                quote = not quote
            elif not quote:
                if t == D.ASK and publication is None:
                    request = len(local)
                elif t == D.PUBLISH and publication is None:
                    publication = len(local)
                elif t == D.RET and publication is not None:
                    return local[publication:-1]

    try:
        answer = invoke(prompt, 0)
        return dict(tokens=flat, answer=answer, halted=True)
    except TimeoutError:
        return dict(tokens=flat, answer=[], halted=False)


def evaluate(step, nets_path):
    cfg, params = HD.load_params(step)
    nets = Nets(nets_path)
    isolation = check(cfg, params, nets)
    one, _, heldout = D.cases()
    episodes = []
    for chain, x in one + heldout:
        prompt = D.prompt(chain, x)
        expected_tokens, _, _, answer = D.teacher(chain, x)
        clock = Clock(cfg, params, nets)
        started = time.monotonic()
        clock.run(prompt)
        seconds = time.monotonic() - started
        started = time.monotonic()
        baseline = recursive(cfg, params, prompt)
        baseline_seconds = time.monotonic() - started
        public = clock.public_answer()
        target = [D.IDS[answer]]
        transcript_match = clock.tokens == baseline['tokens']
        episodes.append(dict(chain=list(chain), subject=x, hops=len(chain), expected=answer,
            answer=[D.VOCAB[t] for t in public], correct=public == target,
            runtime_correct=baseline['answer'] == target, transcript_match=transcript_match,
            root_trace_exact=[t for t, r in zip(clock.tokens, clock.owners) if r == 0] == expected_tokens,
            halted=bool(clock.state['halt']), calls=clock.state['serial'],
            max_depth=max(r['state']['depth'] for r in clock.records),
            tokens=len(clock.tokens), seconds=seconds, baseline_seconds=baseline_seconds,
            forbidden_attention_nonzero=clock.forbidden_nonzero,
            layer_attention_checks=clock.layer_checks,
            token_sha256=hashlib.sha256(np.asarray(clock.tokens, '<i8').tobytes()).hexdigest(),
            transcript=[D.VOCAB[t] for t in clock.tokens],
            owners=clock.owners, registry=clock.registry_events))
        print(f"{len(episodes):2d}/{len(one)+len(heldout)} hops={len(chain)} {x}: "
              f"correct={public == target} parity={transcript_match}", flush=True)
    by_hops = {}
    for hops in range(1, 5):
        rows = [e for e in episodes if e['hops'] == hops]
        by_hops[str(hops)] = dict(total=len(rows), correct=sum(e['correct'] for e in rows),
            runtime_correct=sum(e['runtime_correct'] for e in rows),
            exact_root_traces=sum(e['root_trace_exact'] for e in rows))
    pins = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(step).glob('*.npy'))}
    return dict(checkpoint=Path(step).name, config=dict(dim=cfg.D, layers=cfg.NL, heads=cfg.H,
                vocabulary=cfg.V, training_seq=cfg.T), device='cpu', gpu_used=False,
                checkpoint_sha256=hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest(),
                isolation=isolation, by_hops=by_hops,
                transcript_matches=sum(e['transcript_match'] for e in episodes),
                forbidden_attention_nonzero=sum(e['forbidden_attention_nonzero'] for e in episodes),
                layer_attention_checks=sum(e['layer_attention_checks'] for e in episodes),
                region_seconds=sum(e['seconds'] for e in episodes),
                baseline_seconds=sum(e['baseline_seconds'] for e in episodes), episodes=episodes,
                limitations=['Top-level composition holdout; facts and some child questions seen in training.',
                             'Four-hop cases score bounded-depth refusal, not four-hop semantic accuracy.',
                             'CPU reference decoder only; no Metal attention-mask kernel integration.',
                             'Serial bounded control, no physical cache reclamation, no latent reason_more replacement.'])


def aligned_loss(step, data):
    """Per-document held-out teacher-forced CE, excluding forced/padding targets.

    The native trainer's valid sampler does not use train.starts.npy; its random
    windows can begin inside these short padded rows. This diagnostic measures
    the actual fresh-conversation evaluation setup instead.
    """
    from . import data as DATA
    cfg, params = HD.load_params(step)
    tokens = DATA.read_tokens(Path(data) / 'valid.bin')
    mask = np.fromfile(Path(data) / 'valid.mask.bin', np.uint8)
    starts = np.load(Path(data) / 'valid.starts.npy')
    seq = json.loads((Path(data) / 'region_data.json').read_text())['seq']
    total = 0.0
    count = 0
    for start in starts:
        row = tokens[start:start+seq+1]
        end = int(np.flatnonzero(row == D.PAD)[0])
        dec = HD.Decoder(cfg, params, tmax=512)
        for i in range(end - 1):
            logits = dec.step([int(row[i])])[0].astype(np.float64) / 65536
            if mask[start+i+1]:
                top = logits.max()
                total += top + np.log(np.exp(logits - top).sum()) - logits[row[i+1]]
                count += 1
    return dict(cross_entropy=total/count, supervised_targets=count, documents=len(starts))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', type=Path)
    p.add_argument('--nets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, help='also measure aligned per-document validation loss')
    args = p.parse_args()
    result = evaluate(args.step, args.nets)
    if args.data:
        result['aligned_validation'] = aligned_loss(args.step, args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'episodes'}, indent=2))
