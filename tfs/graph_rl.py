"""On-policy integer RL for M5 graph compositions, with compiled circuit rollouts.

Python orchestrates; hybrid_int_gen/train execute model math on Metal. The six
immutable compiled tool networks execute in tool_nets.c on CPU. No oracle replaces
their outputs. Sampling is unmasked, temperature 1, top-k 0 to match the trainer's
two-level CE distribution. Invalid/reserved/unsupported choices fail the episode.
One batch = several independent prompt groups + graph supervision and language
replay; device microbatches accumulate gradients before one update. This is group-baseline REINFORCE,
not clipped multi-epoch GRPO. Forced outputs and prompts always have zero loss.

python -m tfs.graph_rl prepare --step STEP --out DATA
python -m tfs.graph_rl run --step STEP --data DATA --out RUN --updates 8 \
    --graphs-per-update 4 --microbatch 2 --decoder BIN --trainer BIN --replay CORPUS/train.bin
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

from ternary.paths import ROOT
from . import graphs as G
from . import tooleval as TE
from .tooleval_native import layouts

Q16 = 65536


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=lambda x: int(x)) + "\n")
    temporary.replace(path)


def advantages(rewards):
    """Exact integer group-mean baseline; binary/fixed-point rewards, no std."""
    r = np.asarray(rewards, dtype=np.int64)
    if r.ndim != 1 or len(r) < 2:
        raise ValueError("at least two rewards per group")
    # Keep rounding residual deterministic and bounded; identical rewards -> zero.
    a = r - int(r.sum()) // len(r)
    a[-1] -= int(a.sum())  # distribute the sub-Q16 mean remainder; sum exactly zero
    return a


def policy_batch(samples, rewards, auxiliaries=(), policy_q16=Q16, return_scale=False, normalization="group",
                 pad_to=None, rescale=True):
    """Build shifted targets, masking ALL non-decisions. Each sequence's chosen
    tokens share a group-wide denominator, so identical action prefixes cancel
    under centered advantages. `sequence` reproduces the length-biased pilot.
    Aux coefficients are Q16. HM's
    update normalizes by B*T, so row weights multiply by B*T. No truncation.
    samples: dict(prompt, reply, written); aux: (ids, target_mask, coefficient).
    """
    if len(samples) != len(rewards):
        raise ValueError("group/reward lengths differ")
    if not 0 <= policy_q16 <= Q16:
        raise ValueError("policy weight must be in [0, 1]")
    a = advantages(rewards) * policy_q16 // Q16
    if normalization not in ("group", "sequence"):
        raise ValueError("unknown policy normalization")
    group_tokens = max(1, sum(sum(s["written"]) for s in samples))
    rows = []
    for s, adv in zip(samples, a):
        if len(s["reply"]) != len(s["written"]) or not s["prompt"]:
            raise ValueError("invalid rollout")
        ids = s["prompt"] + s["reply"]
        mask = [0] * len(s["prompt"]) + s["written"]
        denom = group_tokens if normalization == "group" else len(samples) * max(1, sum(mask))
        rows.append((ids, mask, int(adv), denom))
    for ids, mask, coef in auxiliaries:
        if len(ids) != len(mask) or coef < 0:
            raise ValueError("invalid auxiliary sequence")
        rows.append((ids, mask, int(coef), max(1, sum(mask[1:]))))
    T = max(len(ids) - 1 for ids, *_ in rows)
    if pad_to is not None:
        if pad_to < T:
            raise ValueError("padding would truncate a conversation")
        T = pad_to
    N = len(rows) * T
    tok = np.zeros((len(rows), T), np.int64)
    tgt = np.full_like(tok, -1)
    weights = np.zeros_like(tok)
    for i, (ids, mask, coef, divisor) in enumerate(rows):
        m = np.asarray(mask[1:], bool)
        n = len(ids) - 1
        tok[i, :n] = ids[:-1]
        tgt[i, :n] = np.where(m, ids[1:], -1)
        w = round(coef * N / divisor)
        weights[i, :n] = np.where(m, w, 0)
    weights, scale = bounded_weights(weights) if rescale else (weights, 1.0)
    result = (tok, tgt, weights)
    return (result, scale) if return_scale else result


def bounded_weights(weights):
    peak = int(np.abs(weights).max())
    cap = 64 * Q16  # |dlogits| <= 2^24: leave headroom in signed int32.
    scale = min(cap, peak) / max(1, peak)
    if peak > cap:
        # A one-token failed attempt beside long successful ones can need a large
        # N/m weight. Scale the ENTIRE objective, not just that attempt; retain
        # the policy/auxiliary ratio and signs (up to Q16 rounding).
        weights = np.sign(weights) * ((np.abs(weights) * cap + peak // 2) // peak)
    return weights, scale


def grouped_batch(groups, policy_q16=Q16, normalization="group"):
    """Several independent reward groups, equally weighted in one optimizer step.
    All rows retain their own context. A shared T permits device microbatching.
    """
    lengths = [len(s["prompt"]) + len(s["reply"]) - 1 for samples, _, _ in groups for s in samples]
    lengths += [len(ids)-1 for _, _, aux in groups for ids, _, _ in aux]
    T = max(lengths)
    parts = [policy_batch(s, r, aux, policy_q16, normalization=normalization, pad_to=T, rescale=False)
             for s, r, aux in groups]
    if len({p[0].shape[0] for p in parts}) != 1:
        raise ValueError("each graph group must have the same number of rows")
    tok, tgt, weights = (np.concatenate([p[k] for p in parts]) for k in range(3))
    weights, scale = bounded_weights(weights)
    return (tok, tgt, weights), scale


def outcome(case, sample, ts, tok):
    got_calls = [(k, list(t)) for k, t in TE.calls_of(ts, sample["reply"], sample["written"])]
    want_calls = [(k, list(t)) for k, t in case["calls"]]
    prefix = 0
    for got, want in zip(got_calls, want_calls):
        if got != want:
            break
        prefix += 1
    answer = TE.answer_of(ts, sample["reply"], sample["written"], isinstance(case["value"], list), tok)
    exact = got_calls == want_calls
    ok = answer == case["value"]
    valid = not sample["invalid"]
    success = valid and ok and exact and sample["stopped"]
    # Sparse terminal reward plus a bounded, disclosed shaping term for correct
    # call prefixes. Answer-only guessing cannot earn the terminal reward.
    reward = Q16 if success else (Q16 // 5) * prefix // max(1, len(want_calls)) if valid else 0
    return dict(reward=reward, success=success, answer_ok=ok, call_exact=exact,
                prefix=prefix, got=answer, stopped=sample["stopped"], invalid=sample["invalid"])


def curriculum_prefix(case, ts, seed, fraction):
    """Verified completed calls as context; at least one call remains to learn."""
    rng = np.random.default_rng(seed)
    if not fraction or len(case["calls"]) < 2 or rng.random() >= fraction:
        return [], [], 0
    ids, mask = case["teacher"], case["teacher_mask"]
    want = [(kind, list(tokens)) for kind, tokens in case["calls"]]
    cuts, seen = [], set()
    for i in range(1, len(ids)):
        if not mask[i] or mask[i - 1]:
            continue
        calls = TE.calls_of(ts, ids[:i], mask[:i])
        n = len(calls)
        if not 0 < n < len(want) or n in seen:
            continue
        if calls != want[:n]:
            raise ValueError("curriculum prefix differs from the verified graph")
        cuts.append((i, n))
        seen.add(n)
    if not cuts:
        return [], [], 0
    i, n = cuts[int(rng.integers(len(cuts)))]
    return ids[:i], mask[:i], n


def continuation_outcome(case, sample, ts, tok, prefix, prefix_mask, provided_calls):
    scored = {**sample, "reply": prefix + sample["reply"], "written": prefix_mask + sample["written"]}
    result = outcome(case, scored, ts, tok)
    if provided_calls and not result["success"] and not result["invalid"]:
        # Provided calls cannot earn partial reward. Only decisions in the
        # generated continuation contribute to either reward or direct loss.
        result["reward"] = (Q16 // 5) * max(0, result["prefix"] - provided_calls) // max(1, len(case["calls"]) - provided_calls)
    return result


def prepare(step, out, ntrain=128, neval=32, seed=20261115, lengths=(1, 2, 3, 4), exclusions=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ts = G.restrict(layouts(step))
    tok, tm, enc, prompt = G._real(ts, Path(step) / "tokenizer.json")
    used = set()
    for path in exclusions:
        used.update(TE.keys_json(path))
    rng = np.random.default_rng(seed)

    def cases(n, evaluation):
        result = []
        attempts = 0
        while len(result) < n:
            attempts += 1
            if attempts > 500 * n:
                raise RuntimeError("could not fill graph split")
            # Both shape AND wording held out from RL training; a separate test
            # file is never read by the update loop.
            d = G.generate(ts, prompt, enc, tm, rng, "heldout" if evaluation else "train",
                           skills=G.SKILLS, hold=evaluation, lengths=lengths, exclude=used)
            if d is None:
                continue
            ids, mask, subs, info, graph = d
            assert not subs
            used.update(info["keys"])
            result.append(dict(id=f"{'test' if evaluation else 'train'}-{len(result):04d}",
                               prompt=ids[:info["prompt"]], teacher=ids[info["prompt"]:],
                               teacher_mask=mask[info["prompt"]:], calls=G.calls(ts, graph),
                               value=info["value"], shape=info["shape"], text=info["text"],
                               length=info["length"], skills=info["skills"], keys=info["keys"]))
        return result

    train, test = cases(ntrain, False), cases(neval, True)
    assert not {c["shape"] for c in train} & {c["shape"] for c in test}
    dump(out / "train.json", train)
    dump(out / "test.json", test)
    dump(out / "manifest.json", dict(seed=seed, lengths=lengths, train=ntrain, test=neval,
         heldout="graph shapes, phrasing sets and operand keys", exclusions=list(map(str, exclusions)),
         train_sha256=hashlib.sha256((out / "train.json").read_bytes()).hexdigest(),
         test_sha256=hashlib.sha256((out / "test.json").read_bytes()).hexdigest(),
         tokenizer_sha256=hashlib.sha256((Path(step) / "tokenizer.json").read_bytes()).hexdigest(),
         tools_sha256=hashlib.sha256((Path(step) / "tools.json").read_bytes()).hexdigest()))


class _CircuitReuse:
    """Keep the immutable blob and cache alive until the last consumer closes."""
    def __init__(self, circuits, megabytes):
        self.lib, self.blob = circuits.lib, circuits.blob
        # These nets are deterministic functions of features and their own K/V.
        # Binding/copying may share ONLY after exact state comparison, so equal
        # call skeletons with different references still resolve independently.
        # Filesystem, actors and externally effectful tools remain excluded.
        mask = sum(1 << i for i, t in enumerate(circuits.spec_tools)
                   if t.kind in ("calc", "sort", "big", "vm", "bind", "echo")
                   and (t.kind != "echo" or t.lay.HELD is None))
        self.pointer = self.lib.tn_reuse_create(circuits.context, mask, megabytes * 1048576)
        if not self.pointer:
            raise RuntimeError("compiled circuit reuse allocation failed")

    def stats(self):
        return dict(zip(("hits", "misses", "bypasses", "stored_bytes", "peak_bytes", "live_hits"),
                        (int(self.lib.tn_reuse_stat(self.pointer, i)) for i in range(6))))

    def __del__(self):
        if getattr(self, "pointer", None):
            self.lib.tn_reuse_destroy(self.pointer)


class CircuitMismatch(RuntimeError):
    """A compiled output disagrees with the independent specification."""
    def __init__(self, position, compiled, expected):
        self.detail = dict(position=int(position), compiled=int(compiled), expected=int(expected))
        super().__init__(f"compiled/spec mismatch at {position}: {compiled} != {expected}")


class Circuits:
    """Compiled weights shared across independent mutable circuit contexts."""
    def __init__(self, step, work, tmax, reuse_mb=0, profile=False):
        from space.web import toolnets
        if reuse_mb < 0:
            raise ValueError("skill cache size must be nonnegative")
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        lib = work / "tool_nets.dylib"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", *(["-DTN_PROFILE=1"] if profile else []), str(ROOT / "space/web/tool_nets.c"),
                        "-o", str(lib)], check=True, capture_output=True)
        self.ts, tools = toolnets.load(step)
        self.spec_tools = tools
        blob = toolnets.blob(self.ts, tools)
        for t in tools:
            t.net = None  # C owns compact weights; specs need layouts only.
        self.blob = ctypes.create_string_buffer(blob)
        self.tmax = tmax
        self.lib = ctypes.CDLL(str(lib.resolve()))
        for name, args, result in [
            ("tn_init", [ctypes.c_void_p, ctypes.c_int64], ctypes.c_int),
            ("tn_feed", [ctypes.c_int64, ctypes.c_int64], ctypes.c_int),
            ("tn_forced", [], ctypes.c_int64), ("tn_err", [], ctypes.c_int), ("tn_reset", [], None),
            ("tn_context_create", [ctypes.c_void_p, ctypes.c_int64], ctypes.c_void_p),
            ("tn_context_select", [ctypes.c_void_p], None), ("tn_context_destroy", [ctypes.c_void_p], None),
            ("tn_context_live_only", [ctypes.c_void_p, ctypes.c_int], None),
            ("tn_profile_stat", [ctypes.c_int, ctypes.c_int], ctypes.c_int64),
            ("tn_reuse_create", [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64], ctypes.c_void_p),
            ("tn_reuse_attach", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
            ("tn_reuse_destroy", [ctypes.c_void_p], None),
            ("tn_reuse_stat", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int64)]:
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result
        self.context = self.lib.tn_context_create(self.blob, tmax)
        if not self.context:
            raise RuntimeError("compiled circuit initialization failed")
        self.reuse = _CircuitReuse(self, reuse_mb) if reuse_mb else None
        self.execution_seconds = 0.0
        if self.reuse and self.lib.tn_reuse_attach(self.context, self.reuse.pointer):
            raise RuntimeError("compiled circuit reuse identity mismatch")
        self.supported = {x for t in tools for x in range(t.lo, t.lo + t.S)}
        self.reset()

    def fork(self):
        child = object.__new__(Circuits)
        for name in ("blob", "lib", "ts", "spec_tools", "supported", "tmax", "reuse"):
            setattr(child, name, getattr(self, name))
        child.context = self.lib.tn_context_create(self.blob, self.tmax)
        if not child.context:
            raise RuntimeError("compiled circuit context allocation failed")
        child.execution_seconds = 0.0
        if child.reuse and child.lib.tn_reuse_attach(child.context, child.reuse.pointer):
            raise RuntimeError("compiled circuit reuse identity mismatch")
        child.reset()
        return child

    def close(self):
        if getattr(self, "context", None):
            self.lib.tn_context_destroy(self.context)
            self.context = None
            self.reuse = None

    def __del__(self):
        self.close()

    def reset(self):
        if not self.context:
            raise RuntimeError("circuit context is closed")
        self.lib.tn_context_select(self.context)
        self.lib.tn_reset()
        self.pos = 0
        self.specs = [t.spec() for t in self.spec_tools]

    def feed(self, token):
        if not self.context:
            raise RuntimeError("circuit context is closed")
        self.lib.tn_context_select(self.context)
        tick = time.perf_counter()
        failed = self.lib.tn_feed(token, self.pos)
        self.execution_seconds += time.perf_counter() - tick
        if failed or self.lib.tn_err():
            raise RuntimeError(f"compiled circuit failed at position {self.pos}")
        self.pos += 1
        nxt = self.lib.tn_forced()
        expected = next((v for v in [s.feed(token) for s in self.specs] if v is not None), -1)
        if nxt != expected:
            raise CircuitMismatch(self.pos, nxt, expected)
        return int(nxt)


class Runner:
    def __init__(self, step, decoder, circuits, tmax=2048, device="gpu", reuse_prompt=True, trajectory_cache=False):
        from .act_rt import ServePolicy
        self.circuits = circuits
        self.reuse_prompt = reuse_prompt
        self.cached_prompt = None
        self.reused_prefix_tokens = 0
        self.reused_trajectory_tokens = 0
        self.policy = ServePolicy([str(decoder), str(step), f"cfg={step}", f"tmax={tmax}", "raw_policy=1",
                                   f"trajectory_cache={int(trajectory_cache)}"],
                                  env={"TERN_DEVICE": device, "TERN_NO_GPU": "0", "TERN_THREADS": "4",
                                       "TERN_GC_MAX_MB": "512"}, timeout=300)

    def close(self):
        self.policy.close()

    def sample(self, prompt, budget, seed, greedy=False, end_token=None):
        reuse = self.reuse_prompt and self.cached_prompt == list(prompt)
        if not reuse:
            self.policy.request("reset", ("reset",))
            self.cached_prompt = None
        c = self.circuits
        c.reset()
        nxt = -1
        for token in prompt:
            nxt = c.feed(token)
        feed, keep = (list(prompt[-1:]), len(prompt)-1) if reuse else (list(prompt), 0)
        self.reused_prefix_tokens += keep
        reply, written = [], []
        invalid, stopped = False, False
        mismatch = None
        end = prompt[-2] if end_token is None else end_token
        for _ in range(budget):
            forced = nxt >= 0
            if forced:
                token = nxt
                feed.append(token)
            else:
                response = self.policy.request(
                    f"gen keep={keep} ids={','.join(map(str, feed))} n=1 temp={0 if greedy else 1} "
                    f"topk=0 seed={seed} stop=-1", ("end",))
                tokens = [int(x[1]) for x in response if x[0] == "t"]
                self.reused_trajectory_tokens += sum(int(x[1]) for x in response if x[0] == "reused")
                if len(tokens) != 1:
                    raise RuntimeError(f"decoder returned {tokens}")
                token = tokens[0]
                self.cached_prompt = list(prompt)
                keep += len(feed)
                feed = [token]
            reply.append(token)
            written.append(not forced)
            if not forced and (c.ts.M[token] == -1 or (token >= c.ts.v0 and token not in c.supported)):
                invalid = True
                break
            try:
                nxt = c.feed(token)
            except CircuitMismatch as exc:
                # Never emit either the disputed output or an oracle substitute.
                # Keep the triggering decision and full tape for reproduction.
                invalid, mismatch = True, exc.detail
                break
            if not forced and token == end and nxt < 0:
                stopped = True
                break
        sample = dict(prompt=list(prompt), reply=reply, written=written, invalid=invalid, stopped=stopped)
        if mismatch is not None:
            sample["circuit_mismatch"] = mismatch
        return sample

    def sample_group(self, prompt, budget, seeds, greedy=False, end_token=None):
        return [self.sample(prompt, budget, seed, greedy, end_token) for seed in seeds]


class BatchedRunner:
    """Same-prompt attempts decoded together, with private KV and circuit rows.

    Finished lanes are padded only inside the decoder; padding never enters the
    returned tapes or the loss. Forced-only stretches are prefilled together.
    """
    def __init__(self, step, decoder, circuits, rows, tmax=2048, device="gpu", shared=False, prefill=64, profile=False, fused=True):
        from .act_rt import ServePolicy
        if prefill < 1:
            raise ValueError("rollout prefill must be positive")

        class BatchPolicy(ServePolicy):
            def _query_latent(self):
                return False, {}

        self.rows = rows
        self.shared = shared
        self.step = Path(step).resolve()
        self.reload_costs = {}
        self.metadata = self._metadata(self.step)
        self.shared_positions = self.computed_positions = self.prefix_branches = 0
        self.prefix_allocation_seconds = self.prefix_copy_seconds = 0.0
        self.circuits = [circuits.fork() for _ in range(rows)]
        for circuit in self.circuits:
            if isinstance(circuit, Circuits):
                circuit.lib.tn_context_live_only(circuit.context, 1)
        try:
            self.policy = BatchPolicy([str(decoder), str(step), f"cfg={step}", f"tmax={tmax}",
                                       f"rows={rows}", "batch_serve=1", f"batch_share={2 if shared else 0}",
                                       f"prefill={prefill}", f"batch_profile={int(profile)}",
                                       f"batch_fused={int(fused)}", "raw_policy=1"],
                                      env=trainer_env(device), timeout=300)
        except BaseException:
            for circuit in self.circuits:
                circuit.close()
            raise

    @staticmethod
    def _metadata(step):
        """Reload is weight-only: fail before mutation if execution semantics change."""
        result = {}
        for name in ("cfg.npy", "groups.npy", "rope.npy", "qlevels.npy", "window.npy", "ropeint.npy",
                     "rope_glob.npy", "rot.npy", "codegate.npy", "padding.npy", "tokenizer.json",
                     "tools.json", "act.json", "actor_v2.json"):
            path = Path(step) / name
            if not path.exists():
                path = Path(step).parent / name
            result[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        return result

    def reload(self, step):
        step = Path(step).resolve()
        if any(ch in str(step) for ch in "\t\n\r"):
            raise ValueError("checkpoint path cannot contain tabs or newlines")
        metadata = self._metadata(step)
        changed = [k for k in self.metadata if metadata[k] != self.metadata[k]]
        if changed:
            raise ValueError(f"resident decoder metadata changed: {', '.join(changed)}")
        # Even an unchanged checkpoint must start the next update with empty
        # histories. Weight-derived buffers are refreshed by the native process.
        self.reload_costs = {}
        if step != self.step:
            response = self.policy.request(f"reload\t{step}", ("reloaded",))
            self.reload_costs = next((dict(zip(("read", "replace", "convert", "pack"),
                                               (int(v)/1e9 for v in row[1:])))
                                      for row in response if row[0] == "reload_cost"), {})
            self.step = step
        else:
            self.policy.request("reset", ("reset",))
        self.shared_positions = self.computed_positions = self.prefix_branches = 0
        self.prefix_allocation_seconds = self.prefix_copy_seconds = 0.0
        for circuit in self.circuits:
            circuit.reset()

    def close(self):
        self.policy.close()
        for circuit in self.circuits:
            circuit.close()

    def sample_group(self, prompt, budget, seeds, greedy=False, end_token=None):
        if len(seeds) != self.rows:
            raise ValueError("one seed per decoder row required")
        self.policy.request("reset", ("reset",))
        samples = [dict(prompt=list(prompt), reply=[], written=[], invalid=False, stopped=False)
                   for _ in seeds]
        nxt = [-1] * self.rows
        alive = [True] * self.rows
        for circuit in self.circuits:
            circuit.reset()
        for token in prompt:
            for r, circuit in enumerate(self.circuits):
                nxt[r] = circuit.feed(token)
        feed = [token for token in prompt for _ in seeds]
        keep = 0
        stats = [0, 0, 0]
        costs = [0, 0]
        end = prompt[-2] if end_token is None else end_token
        for _ in range(budget):
            if not any(alive):
                break
            chosen = [0] * self.rows
            if any(active and token < 0 for active, token in zip(alive, nxt)):
                active = [int(live and token < 0) for live, token in zip(alive, nxt)]
                response = self.policy.request(
                    f"bgen keep={keep} ids={','.join(map(str, feed))} seeds={','.join(map(str, seeds))} "
                    f"active={','.join(map(str, active))} live={','.join(str(int(x)) for x in alive)} "
                    f"temp={0 if greedy else 1}", ("bend",))
                for row in response:
                    if row[0] == "shared":
                        stats = [int(x) for x in row[1:]]
                    if row[0] == "shared_cost":
                        costs = [int(x) for x in row[1:]]
                chosen = next([int(t) for t in row[1:]] for row in response if row[0] == "bt")
                if len(chosen) != self.rows:
                    raise RuntimeError("decoder returned wrong row count")
                keep += len(feed) // self.rows
                feed = []
            column = []
            for r, (sample, circuit) in enumerate(zip(samples, self.circuits)):
                if not alive[r]:
                    column.append(0)
                    continue
                forced = nxt[r] >= 0
                token = nxt[r] if forced else chosen[r]
                column.append(token)
                sample["reply"].append(token)
                sample["written"].append(not forced)
                if not forced and (circuit.ts.M[token] == -1 or
                                   (token >= circuit.ts.v0 and token not in circuit.supported)):
                    sample["invalid"] = True
                    alive[r] = False
                    continue
                try:
                    nxt[r] = circuit.feed(token)
                except CircuitMismatch as exc:
                    sample["invalid"] = True
                    sample["circuit_mismatch"] = exc.detail
                    alive[r] = False
                    continue
                if not forced and token == end and nxt[r] < 0:
                    sample["stopped"] = True
                    alive[r] = False
            feed.extend(column)
        self.shared_positions += stats[0] - stats[1]
        self.computed_positions += stats[1]
        self.prefix_branches += stats[2]
        self.prefix_allocation_seconds += costs[0] / 1e9
        self.prefix_copy_seconds += costs[1] / 1e9
        return samples


def trainer_env(device):
    return {"TERN_DEVICE": device, "TERN_NO_GPU": "0", "TERN_THREADS": "4", "TERN_GC_MAX_MB": "512"}


def checkpoint_learning_rate(step, trainer):
    """Use the native schedule arithmetic; an arbitrary default can reheat a model."""
    step = Path(step)
    number = re.fullmatch(r'(?:step|resume)_(\d+)', step.name)
    schedule = next((p for p in (step/'sched.npy', step.parent/'sched.npy') if p.exists()), None)
    if not number or schedule is None:
        raise ValueError('cannot infer checkpoint learning rate; pass --lr explicitly')
    iteration = int(number[1])
    result = subprocess.run([str(trainer), 'lr', str(schedule), str(iteration), str(iteration)],
                            capture_output=True, text=True, timeout=30,
                            env={**os.environ, **trainer_env('cpu')})
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith('step ')]
    if result.returncode or len(rows) != 1 or len(rows[0]) != 6 or rows[0][4] != 'lr':
        raise ValueError('trainer cannot report checkpoint learning rate; pass --lr explicitly')
    row = rows[0]
    if int(row[1]) != iteration or int(row[5]) <= 0:
        raise ValueError('invalid checkpoint learning rate; pass --lr explicitly')
    return int(row[5])


def optimizer_options(a, step):
    """Resetting moments must not silently rebase the ternary update's LR scale."""
    step = Path(step).resolve()
    keep = step != Path(a.step).resolve() or getattr(a, "initial_optimizer", "reset") == "preserve"
    peak = getattr(a, "trit_peak", None)
    if peak is None:
        settings = step / "E.tset.txt"
        if settings.exists():
            for line in settings.read_text().splitlines():
                if line.startswith("peak="):
                    peak = int(line.split("=", 1)[1])
                    break
    if peak is None:
        for path in (step / "sched.npy", step.parent / "sched.npy"):
            if path.exists():
                peak = int(np.load(path)[2])
                break
    if peak is None:
        peak = a.lr
    if peak <= 0:
        raise ValueError("ternary update reference learning rate must be positive")
    return [f"from_opt={int(keep)}", f"peak={peak}"]


def load_retention(path, step):
    """Whole original training documents, retaining their original target masks."""
    if not path:
        return []
    data = json.loads(Path(path).read_text())
    for name in ("tokenizer", "tools"):
        digest = hashlib.sha256((Path(step) / f"{name}.json").read_bytes()).hexdigest()
        if data.get(f"{name}_sha256") != digest:
            raise ValueError(f"retention {name} differs from checkpoint")
    docs = data["documents"]
    if not docs:
        raise ValueError("empty retention corpus")
    from tokenizers import Tokenizer
    vocab = Tokenizer.from_file(str(Path(step) / "tokenizer.json")).get_vocab_size()
    for doc in docs:
        ids, mask = doc["ids"], doc["mask"]
        if not 2 <= len(ids) <= 2048 or len(ids) != len(mask):
            raise ValueError("invalid retention document length")
        if any(type(x) is not int or not 0 <= x < vocab for x in ids):
            raise ValueError("invalid retention token")
        if any(x not in (0, 1) for x in mask) or mask[0] or not any(mask):
            raise ValueError("invalid retention target mask")
    return docs


def retention_example(docs, seed, index, weight):
    # Stateless indexing leaves rollout/replay RNG unchanged and reproduces the
    # same original document when resuming an inference-only checkpoint suffix.
    rng = np.random.default_rng([seed, 3000000, index])
    doc = docs[int(rng.integers(len(docs)))]
    return (doc["ids"], doc["mask"], round(weight * Q16)), doc["id"]


def check_monitor(cases, train, budget):
    """An optional same-distribution panel still needs unseen inputs/operands."""
    if not cases or max(len(c['prompt']) for c in cases) + budget >= 2048:
        raise ValueError('invalid monitor length')
    if {tuple(c['prompt']) for c in cases} & {tuple(c['prompt']) for c in train}:
        raise ValueError('monitor prompts overlap training')
    keys = lambda rows: {json.dumps(k, sort_keys=True) for c in rows for k in c['keys']}
    if keys(cases) & keys(train):
        raise ValueError('monitor operands overlap training')


def rollout_budget(train_budget, evaluation_budget, train):
    budget = train_budget or evaluation_budget
    if not 1 <= budget <= evaluation_budget:
        raise ValueError('train-budget must be positive and no larger than evaluation budget')
    if train_budget and max(len(c['teacher']) for c in train) > budget:
        raise ValueError('train-budget cannot fit a verified teacher completion')
    return budget


def persistent_trainer(a, step):
    from .act_rt import ServePolicy

    class Trainer(ServePolicy):
        def _query_latent(self):
            return False, {}  # Training protocol has no actor/latent requests.

    return Trainer([str(a.trainer), "policy_serve", str(step), f"seed={a.seed}", f"lr={a.lr}",
                    f"microbatch={a.microbatch}", *optimizer_options(a, step),
                    f"grad_divisor={getattr(a, 'gradient_divisor', 1)}", "diagnostics=1",
                    "etrit=1", "egamma=0.000125", "elr=0"], env=trainer_env(a.device), timeout=900)


def resumable_records(records):
    """Discard only the log suffix after the last durable optimizer checkpoint.

    Intermediate inference snapshots cannot restart the optimizer. Their updates
    are deterministically replayed from the last full checkpoint after a crash.
    Old process-per-update logs are all durable.
    """
    last = max((i + 1 for i, r in enumerate(records) if r.get("resumable", True)), default=0)
    return records[:last]


def prune_inference_snapshots(out, records):
    """Remove only this run's ephemeral snapshots behind a durable checkpoint.

    All optimizer checkpoints, rollout tapes and training arrays are retained.
    This is opt-in for long runs; a removed snapshot can be reproduced by replay.
    """
    root = Path(out).resolve()
    durable = [r for r in records if r.get('resumable', True)]
    if not durable:
        return
    last = durable[-1]
    checkpoint = Path(last['checkpoint'])
    if not checkpoint.is_dir() or (checkpoint / 'inference_only.txt').exists():
        raise ValueError('cannot prune without a durable checkpoint')
    journal = root / 'inference_pruning.json'
    planned = set(json.loads(journal.read_text())) if journal.exists() else set()
    targets = []
    for record in records:
        if record['iteration'] >= last['iteration'] or record.get('resumable', True) or record.get('checkpoint_pruned'):
            continue
        path = Path(record['checkpoint'])
        if path.is_symlink() or path.resolve().parent != root or path.name != f"step_{record['iteration']:04d}":
            raise ValueError('refusing to prune outside the current run')
        if not (path / 'inference_only.txt').is_file() and str(path) not in planned:
            raise ValueError('refusing to prune an unmarked checkpoint')
        targets.append((record, path))
    # Persist intent before any deletion so interrupted rmtree is resumable.
    planned.update(str(path) for _, path in targets)
    dump(journal, sorted(planned))
    for record, path in targets:
        if path.exists():
            shutil.rmtree(path)
        record['checkpoint_pruned'] = True


def evaluate(step, cases, decoder, circuits, tok, out, budget, device):
    run = None
    rows = []
    try:
        for i, case in enumerate(cases):
            # Bound native decoder lifetime on larger evaluation panels. Each
            # case already resets context; model, order and global seeds stay
            # unchanged across process blocks.
            if i % 64 == 0:
                if run is not None:
                    run.close()
                run = Runner(step, decoder, circuits, device=device)
            sample = run.sample(case["prompt"], budget, 700000 + i, greedy=True)
            rows.append(dict(id=case["id"], length=case["length"], **outcome(case, sample, circuits.ts, tok),
                             sample=sample))
            print(f"eval {i+1}/{len(cases)} success={rows[-1]['success']}", flush=True)
    finally:
        if run is not None:
            run.close()
    summary = {k: sum(r[k] for r in rows) for k in ("success", "answer_ok", "call_exact", "stopped", "invalid")}
    summary["n"] = len(rows)
    summary["circuit_mismatches"] = sum("circuit_mismatch" in r["sample"] for r in rows)
    dump(out, dict(summary=summary, rows=rows))
    return summary


def language_eval(step, a, out):
    """Fixed held-out CE panel; same windows before/after, never used for updates."""
    if not a.language_valid:
        return None
    cmd = [str(a.trainer), "eval", str(step), f"valid={a.language_valid}",
           f"eval_tokens={a.language_tokens}", "batch=2", "seq=128", "noimg=1"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=True,
                            env={**os.environ, "TERN_DEVICE": a.device, "TERN_NO_GPU": "0",
                                 "TERN_THREADS": "4", "TERN_GC_MAX_MB": "512"})
    Path(out).write_text(result.stdout + result.stderr)
    rows = [ln.split() for ln in result.stdout.splitlines() if ln.startswith("eval ")]
    if len(rows) != 1:
        raise RuntimeError("expected one language evaluation result")
    return float(rows[0][3])


def check_corpus(path, tok, v0):
    """Replay must share the base token IDs, even if tool/padding names differ."""
    from tokenizers import Tokenizer
    other = Tokenizer.from_file(str(Path(path).parent / "tokenizer.json"))
    if any(tok.id_to_token(i) != other.id_to_token(i) for i in range(v0)):
        raise ValueError(f"{path}: base tokenizer differs")


def run_training(a):
    from tokenizers import Tokenizer
    step, out, data = Path(a.step).resolve(), Path(a.out).resolve(), Path(a.data)
    if a.lr is None:
        a.lr = (json.loads((out/'config.json').read_text())['lr'] if a.resume
                else checkpoint_learning_rate(step, a.trainer))
        print(f'inherited continuation learning rate: {a.lr} (Q32)', flush=True)
    if any(c in str(out) for c in "\t\r\n"):
        raise ValueError("run output path cannot contain tabs or newlines")
    if a.resume:
        old = json.loads((out / "config.json").read_text())
        legacy_defaults = dict(eval_every=0, initial_optimizer="reset", trit_peak=None, gradient_divisor=1, prefix_curriculum=0.0,
                               retention=None, retention_weight=0.0, monitor=None, train_budget=0, prune_inference=False)
        for key, value in vars(a).items():
            if key not in ("resume", "stop_after") and old.get(key, legacy_defaults.get(key)) != value:
                raise ValueError(f"resume configuration changed: {key}")
        if (out / "result.json").exists():
            raise ValueError("run is already complete")
    out.mkdir(parents=True, exist_ok=a.resume)
    train = json.loads((data / "train.json").read_text())
    test = json.loads((data / "test.json").read_text())
    monitor = json.loads(Path(a.monitor).read_text()) if a.monitor else []
    if monitor:
        check_monitor(monitor, train, a.budget)
        saved = out / 'monitor.json'
        if a.resume and (not saved.exists() or json.loads(saved.read_text()) != monitor):
            raise ValueError('monitor changed after preparation')
        if not a.resume:
            dump(saved, monitor)
    manifest = json.loads((data / "manifest.json").read_text())
    for split in ("train", "test"):
        expected = manifest.get(f"{split}_sha256")
        if expected and hashlib.sha256((data / f"{split}.json").read_bytes()).hexdigest() != expected:
            raise ValueError(f"{split} cases changed after preparation")
    if {c["shape"] for c in train} & {c["shape"] for c in test}:
        raise ValueError("training and held-out graph shapes overlap")
    for name in ("tokenizer", "tools"):
        if hashlib.sha256((step / f"{name}.json").read_bytes()).hexdigest() != manifest[f"{name}_sha256"]:
            raise ValueError(f"{name} differs from prepared curriculum")
    if a.group < 2 or a.graphs_per_update < 1 or a.updates * a.graphs_per_update > len(train):
        raise ValueError("group >= 2 and enough distinct training graphs required")
    rollout_budget(a.train_budget, a.budget, train)
    if a.rollout_mode in ("batched", "combined") and a.group > 32:
        raise ValueError("batched rollouts support up to 32 attempts per graph")
    if a.decoder_mode == "resident" and a.rollout_mode not in ("batched", "combined"):
        raise ValueError("resident decoder currently requires batched or combined rollouts")
    if a.rollout_mode == "trajectory" and a.device != "gpu":
        raise ValueError("trajectory reuse currently requires the GPU grouped decoder")
    if a.updates < 1 or a.microbatch < 1 or a.checkpoint_every < 1 or a.budget < 1 or a.lr < 1 or min(a.hint_weight, a.replay_weight, a.retention_weight) < 0 or not 0 <= a.policy_weight <= 1:
        raise ValueError("positive update/budget/lr and nonnegative auxiliary weights required")
    if a.retention_weight and not a.retention:
        raise ValueError("retention-weight requires a retention corpus")
    retention = load_retention(a.retention, step)
    if a.retention:
        digest = hashlib.sha256(Path(a.retention).read_bytes()).hexdigest()
        pinned = out / "retention_sha256.txt"
        if a.resume and (not pinned.exists() or pinned.read_text().strip() != digest):
            raise ValueError("retention corpus changed after preparation")
        if not a.resume:
            pinned.write_text(digest + "\n")
    if a.eval_every < 0 or (a.eval_every and a.eval_every % a.checkpoint_every):
        raise ValueError("eval-every must be zero or a positive multiple of checkpoint-every")
    if a.stop_after < 0 or a.stop_after > a.updates or a.stop_after % a.checkpoint_every:
        raise ValueError('stop-after must be zero or a full checkpoint iteration within the run')
    if a.gradient_divisor not in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        raise ValueError("gradient-divisor must be a power of two in 1..256")
    if not 0 <= a.prefix_curriculum <= 1:
        raise ValueError("prefix-curriculum must be between zero and one")
    if a.prefix_curriculum and max(len(c["prompt"]) + len(c["teacher"]) for c in train) + a.budget >= 2048:
        raise ValueError("curriculum prefix plus rollout budget exceeds cache length")
    if a.gradient_divisor > 1:
        features = subprocess.run([str(a.trainer), "policy_features"], capture_output=True, text=True, timeout=30)
        if features.returncode or "policy_features gradient_divisor 1" not in features.stdout.splitlines():
            raise ValueError("trainer lacks gradient-divisor support; rebuild examples/hybrid_int_train.tern")
    if max(len(c["prompt"]) for c in train + test) + a.budget >= 2048:
        raise ValueError("prompt plus rollout budget exceeds the runner's 2048-token cache")
    dump(out / "config.json", {**vars(a), "initial_step": str(step), "objective":
         "group-mean REINFORCE + graph CE + language CE + optional retained-tool CE; forced positions excluded",
         "skill_device": "CPU compiled C circuit executor", "policy_device": a.device})
    shutil.copy2(data / "test.json", out / "test.json")
    circuits = Circuits(step, out / "circuits", 2048, reuse_mb=a.skill_cache_mb)
    tok = Tokenizer.from_file(str(step / "tokenizer.json"))
    for path in (a.replay, a.language_valid):
        if path:
            check_corpus(path, tok, circuits.ts.v0)
    if a.replay and a.language_valid and Path(a.replay).resolve() == Path(a.language_valid).resolve():
        raise ValueError("language replay and validation must be separate files")
    # Keep every original skill available, including those outside this RL
    # curriculum. Some archived checkpoints have stale native_bundle references
    # but complete per-tool links beside their model weights.
    from space.web.toolnets import net_dir
    package = out / "skills"
    package.mkdir(exist_ok=a.resume)
    schema = json.loads((step / "tools.json").read_text())
    shutil.copy2(step / "tools.json", package / "tools.json")
    for entry in schema["tools"]:
        target = package / entry["dir"]
        if not target.exists():
            target.symlink_to(net_dir(step, entry["dir"], ()).resolve(), target_is_directory=True)
    language_log = out / "baseline_language.log"
    if a.resume and language_log.exists():
        baseline_language = float(next(ln.split()[3] for ln in language_log.read_text().splitlines()
                                       if ln.startswith("eval ")))
    else:
        baseline_language = language_eval(step, a, language_log)
    print(f"baseline language CE: {baseline_language}", flush=True)
    if a.resume and (out / "baseline.json").exists():
        baseline = json.loads((out / "baseline.json").read_text())["summary"]
    else:
        baseline = evaluate(step, test, a.decoder, circuits, tok, out / "baseline.json", a.budget, a.device)
    baseline_monitor = None
    if monitor:
        if a.resume and (out / 'baseline_monitor.json').exists():
            baseline_monitor = json.loads((out / 'baseline_monitor.json').read_text())['summary']
        else:
            baseline_monitor = evaluate(step, monitor, a.decoder, circuits, tok,
                                        out / 'baseline_monitor.json', a.budget, a.device)
    replay = np.memmap(a.replay, dtype=np.uint32, mode="r") if a.replay else None
    replay_mask = None
    if a.replay:
        mask_path = Path(a.replay).with_suffix(".mask.bin")
        if mask_path.exists():
            replay_mask = np.memmap(mask_path, dtype=np.uint8, mode="r")
            if len(replay_mask) != len(replay):
                raise ValueError("language replay mask length differs")
    rng = np.random.default_rng(a.seed)
    start = time.monotonic()
    records = resumable_records(json.loads((out / "progress.json").read_text())) if a.resume and (out / "progress.json").exists() else []
    completed = len(records)
    if a.stop_after and a.stop_after <= completed:
        raise ValueError('stop-after must be beyond the last completed checkpoint')
    previous_seconds = records[-1]["seconds"] if records else 0
    if records:
        step = Path(records[-1]["checkpoint"])
    trainer = None
    trainer_start_seconds = 0
    if a.trainer_mode == "resident":
        started = time.monotonic()
        trainer = persistent_trainer(a, step)
        trainer_start_seconds = time.monotonic() - started
    try:
        _training_loop(a, step, out, train, circuits, tok, package, replay, replay_mask, rng, retention,
                       records, completed, previous_seconds, start, trainer, trainer_start_seconds)
    finally:
        if trainer is not None:
            trainer.close()
    records = json.loads((out / "progress.json").read_text())
    step = Path(records[-1]["checkpoint"])
    if len(records) < a.updates:
        stopped = dict(stopped_after_checkpoint=len(records), checkpoint=str(step), updates_requested=a.updates)
        dump(out / f'stop_{len(records):04d}.json', stopped)
        print(json.dumps(stopped), flush=True)
        return
    final = evaluate(step, test, a.decoder, circuits, tok, out / "final.json", a.budget, a.device)
    final_monitor = (evaluate(step, monitor, a.decoder, circuits, tok, out / 'final_monitor.json', a.budget, a.device)
                     if monitor else None)
    final_language = language_eval(step, a, out / "final_language.log")
    language_pass = (final_language <= baseline_language + 0.03) if baseline_language is not None else None
    dump(out / "result.json", dict(baseline=baseline, final=final, checkpoint=str(step), updates=records,
         baseline_language_ce=baseline_language, final_language_ce=final_language, language_pass=language_pass,
         baseline_monitor=baseline_monitor, final_monitor=final_monitor,
         promoted=False))


def _training_loop(a, step, out, train, circuits, tok, package, replay, replay_mask, rng, retention,
                   records, completed, previous_seconds, start, trainer, trainer_start_seconds):
    resident = []
    try:
        _training_updates(a, step, out, train, circuits, tok, package, replay, replay_mask, rng, retention,
                          records, completed, previous_seconds, start, trainer, trainer_start_seconds, resident)
    finally:
        for runner in resident:
            runner.close()


def _training_updates(a, step, out, train, circuits, tok, package, replay, replay_mask, rng, retention,
                      records, completed, previous_seconds, start, trainer, trainer_start_seconds, resident):
    keep_decoder = a.decoder_mode != "process" and a.rollout_mode in ("batched", "combined")
    for iteration in range(1, a.updates + 1):
        first = (iteration - 1) * a.graphs_per_update
        cases = train[first:first+a.graphs_per_update]
        if iteration <= completed:
            if replay is not None and a.replay_weight:
                for _ in cases:
                    rng.integers(0, len(replay) - a.replay_length - 1)
            continue
        tick = time.monotonic()
        if resident:
            runner = resident[0]
            runner.reload(step)
        else:
            runner = (BatchedRunner(step, a.decoder, circuits, a.group, device=a.device,
                                    shared=a.rollout_mode == "combined", prefill=a.rollout_prefill)
                      if a.rollout_mode in ("batched", "combined") else
                      Runner(step, a.decoder, circuits, device=a.device,
                             reuse_prompt=a.rollout_mode in ("prefix", "trajectory"),
                             trajectory_cache=a.rollout_mode == "trajectory"))
            if keep_decoder:
                resident.append(runner)
        loaded = time.monotonic()
        circuit_rows = runner.circuits if isinstance(runner, BatchedRunner) else [circuits]
        circuit_start = sum(c.execution_seconds for c in circuit_rows)
        reuse_start = circuits.reuse.stats() if circuits.reuse else {}
        groups, traces = [], []
        try:
            for ci, case in enumerate(cases):
                prefix, prefix_mask, provided = curriculum_prefix(case, circuits.ts, a.seed + 2000000 + first + ci, a.prefix_curriculum)
                samples = runner.sample_group(case["prompt"] + prefix, a.train_budget or a.budget,
                                              [a.seed + (first + ci + 1) * a.group + j for j in range(a.group)],
                                              end_token=case["prompt"][-2])
                scores = [continuation_outcome(case, s, circuits.ts, tok, prefix, prefix_mask, provided) for s in samples]
                rewards = [s["reward"] for s in scores]
                aux = []
                if a.hint_weight:
                    aux.append((case["prompt"] + case["teacher"], [0]*len(case["prompt"]) + case["teacher_mask"],
                                round(a.hint_weight * Q16)))
                if replay is not None and a.replay_weight:
                    offset = int(rng.integers(0, len(replay) - a.replay_length - 1))
                    ids = replay[offset:offset+a.replay_length+1].astype(int).tolist()
                    mask = ([0] + replay_mask[offset+1:offset+a.replay_length+1].astype(int).tolist()
                            if replay_mask is not None else [0] + [1]*a.replay_length)
                    aux.append((ids, mask, round(a.replay_weight * Q16)))
                retention_id = None
                if retention:
                    # Keep zero-weight rows for matched controls: identical
                    # padding, microbatch boundaries and rounding seeds.
                    example, retention_id = retention_example(retention, a.seed, first + ci, a.retention_weight)
                    aux.append(example)
                groups.append((samples, rewards, aux))
                traces.append(dict(case=case, samples=samples, scores=scores, advantages=advantages(rewards).tolist(),
                                   provided_calls=provided, provided_tokens=len(prefix), retention_id=retention_id))
        finally:
            if not keep_decoder:
                runner.close()
        sampled = time.monotonic()
        batch = out / f"batch_{iteration:04d}"
        batch.mkdir(exist_ok=a.resume)
        arrays, gradient_scale = grouped_batch(groups, round(a.policy_weight * Q16), a.normalization)
        if arrays[0].shape[0] % a.microbatch:
            raise ValueError("microbatch must divide the total number of conversation rows")
        for name, arr in zip(("tok", "tgt", "weights"), arrays):
            np.save(batch / f"{name}.npy", arr)
        dump(batch / "rollouts.json", dict(groups=traces))
        updated = bool(np.any(arrays[2]))
        prepared = time.monotonic()
        full = trainer is None or iteration % a.checkpoint_every == 0 or iteration == a.updates
        if updated:
            dest = out / f"step_{iteration:04d}"
            cmd = [str(a.trainer), "policy_step", str(step), str(batch), str(dest),
                   f"iteration={iteration}", f"seed={a.seed}", f"lr={a.lr}",
                   f"microbatch={a.microbatch}",
                   f"grad_divisor={a.gradient_divisor}", "diagnostics=1",
                   *optimizer_options(a, step), "etrit=1", "egamma=0.000125", "elr=0"]
            with (batch / "train.log").open("w") as log:
                if trainer is None:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900,
                                   env={**os.environ, **trainer_env(a.device)})
                else:
                    fields = ["step", str(batch), str(dest), str(iteration), str(int(full))]
                    if any("\t" in f or "\n" in f or "\r" in f for f in fields):
                        raise ValueError("trainer paths cannot contain tabs or newlines")
                    response = trainer.request("\t".join(fields), ("trained",))
                    log.write("\n".join(" ".join(row) for row in response) + "\n")
            dump(dest / "native_bundle.json", dict(version=1, tool_weights=str(package)))
            step = dest
        elif full and trainer is not None and (step / "inference_only.txt").exists():
            # A zero-gradient group must not apply weight decay, but the final
            # checkpoint still needs the resident optimizer state for resume.
            dest = out / f"step_{iteration:04d}"
            trainer.request(f"checkpoint\t{dest}", ("checkpointed",))
            dump(dest / "native_bundle.json", dict(version=1, tool_weights=str(package)))
            step = dest
        rl_groups = sum(bool(a.policy_weight and np.any(advantages(r))) for _, r, _ in groups)
        rec = dict(iteration=iteration, cases=[c["id"] for c in cases], rewards=[r for _, r, _ in groups],
                   advantages=[advantages(r).tolist() for _, r, _ in groups], updated=updated, checkpoint=str(step),
                   shape=list(arrays[0].shape), policy_gradient=bool(rl_groups), rl_groups=rl_groups,
                   microbatches=arrays[0].shape[0] // a.microbatch,
                   reused_prefix_tokens=getattr(runner, "reused_prefix_tokens", 0),
                   reused_trajectory_tokens=getattr(runner, "reused_trajectory_tokens", 0),
                   shared_input_positions=getattr(runner, "shared_positions", 0),
                   computed_input_positions=getattr(runner, "computed_positions", 0),
                   prefix_branches=getattr(runner, "prefix_branches", 0),
                   prefix_allocation_seconds=getattr(runner, "prefix_allocation_seconds", 0),
                   prefix_copy_seconds=getattr(runner, "prefix_copy_seconds", 0),
                   reload_costs=getattr(runner, "reload_costs", {}),
                   circuit_seconds=sum(c.execution_seconds for c in circuit_rows)-circuit_start,
                   skill_reuse=({k: v-reuse_start[k] if k in ("hits", "misses", "bypasses", "live_hits") else v
                                 for k, v in circuits.reuse.stats().items()} if circuits.reuse else {}),
                   resumable=not (step / "inference_only.txt").exists(),
                   timings=dict(decoder_load=loaded-tick, rollouts=sampled-loaded,
                                batch_write=prepared-sampled, train_and_save=time.monotonic()-prepared,
                                trainer_start=trainer_start_seconds if iteration == completed+1 else 0),
                   gradient_scale=gradient_scale,
                   gradient_divisor=a.gradient_divisor,
                   saturations=(np.load(step / "saturations.npy").tolist()
                                if updated and (step / "saturations.npy").exists() else None),
                   backward_scale=(np.load(step / "backward_scale.npy").tolist()
                                   if updated and (step / "backward_scale.npy").exists() else None),
                   scaffolded_groups=sum(g["provided_calls"] > 0 for g in traces),
                   retention_examples=sum(g["retention_id"] is not None and a.retention_weight > 0 for g in traces),
                   unscaffolded_successes=sum(s["success"] for g in traces if not g["provided_calls"] for s in g["scores"]),
                   successes=sum(s["success"] for g in traces for s in g["scores"]),
                   circuit_mismatches=sum("circuit_mismatch" in s for g in traces for s in g["samples"]),
                   forced_tokens_verified=sum(len(s["written"])-sum(s["written"]) for g in traces for s in g["samples"]),
                   seconds=previous_seconds+time.monotonic()-start)
        records.append(rec)
        dump(out / "progress.json", records)
        if full and getattr(a, 'prune_inference', False):
            prune_inference_snapshots(out, records)
            dump(out / 'progress.json', records)
        print(json.dumps(rec), flush=True)
        if a.eval_every and iteration % a.eval_every == 0 and iteration < a.updates:
            # This is a development panel, not an untouched final benchmark.
            # The trainer is idle during evaluation; no optimizer state changes.
            dev_cases = json.loads((out / "test.json").read_text())
            scores = evaluate(step, dev_cases, a.decoder, circuits, tok,
                              out / f"eval_{iteration:04d}.json", a.budget, a.device)
            language = language_eval(step, a, out / f"eval_{iteration:04d}_language.log")
            checkpoint_eval = dict(iteration=iteration, checkpoint=str(step),
                                   tools=scores, language_ce=language)
            if a.monitor:
                checkpoint_eval['monitor'] = evaluate(step, json.loads((out / 'monitor.json').read_text()),
                                                       a.decoder, circuits, tok,
                                                       out / f'eval_{iteration:04d}_monitor.json', a.budget, a.device)
            dump(out / f"eval_{iteration:04d}_summary.json", checkpoint_eval)
            print(json.dumps(dict(development=checkpoint_eval)), flush=True)
        if a.stop_after and iteration >= a.stop_after:
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--step", required=True)
    prep.add_argument("--out", required=True)
    prep.add_argument("--train", type=int, default=128)
    prep.add_argument("--test", type=int, default=32)
    prep.add_argument("--seed", type=int, default=20261115)
    prep.add_argument("--lengths", default="1,2,3,4")
    prep.add_argument("--exclude", action="append", default=[])
    ev = sub.add_parser("evaluate")
    for key in ("step", "cases", "out", "decoder"):
        ev.add_argument(f"--{key}", required=True)
    ev.add_argument("--budget", type=int, default=384)
    ev.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    run = sub.add_parser("run")
    for key in ("step", "data", "out", "decoder", "trainer"):
        run.add_argument(f"--{key}", required=True)
    run.add_argument("--updates", type=int, default=8)
    run.add_argument("--resume", action="store_true", help="resume an interrupted run with identical arguments")
    run.add_argument("--group", type=int, default=4)
    run.add_argument("--graphs-per-update", type=int, default=4)
    run.add_argument("--microbatch", type=int, default=2)
    run.add_argument("--rollout-mode", choices=("sequential", "prefix", "trajectory", "batched", "combined"), default="batched")
    run.add_argument("--skill-cache-mb", type=int, default=0,
                     help="bounded exact compiled pure-skill transition cache; 0 disables")
    run.add_argument("--trainer-mode", choices=("resident", "process"), default="resident")
    run.add_argument("--decoder-mode", choices=("resident", "process"), default="process",
                     help="resident retains batched/combined decoder buffers across weight updates")
    run.add_argument("--rollout-prefill", type=int, default=64,
                     help="prefill chunk capacity for batched/combined inference workspaces; does not truncate context")
    run.add_argument("--checkpoint-every", type=int, default=4, help="full optimizer checkpoint interval; final update always saved")
    run.add_argument('--prune-inference', action='store_true',
                     help='after each durable checkpoint, remove this run\'s older inference-only snapshots; retain optimizer checkpoints and tapes')
    run.add_argument("--eval-every", type=int, default=0,
                     help="development evaluation interval in updates; zero disables; multiple of checkpoint-every")
    run.add_argument("--budget", type=int, default=384)
    run.add_argument("--train-budget", type=int, default=0,
                     help="optional shorter rollout budget; must fit every verified teacher; evaluation keeps --budget")
    run.add_argument('--stop-after', type=int, default=0,
                     help='release resources after this full checkpoint; resume can change this execution limit')
    run.add_argument("--seed", type=int, default=31)
    run.add_argument("--lr", type=int,
                     help="Q32 learning rate; default inherits the source checkpoint schedule's rate at its saved step")
    run.add_argument("--trit-peak", type=int,
                     help="ternary update reference LR (Q32); default inherits checkpoint peak independently of moment reset")
    run.add_argument("--initial-optimizer", choices=("reset", "preserve"), default="reset",
                     help="reset or preserve the starting checkpoint optimizer; subsequent updates always preserve it")
    run.add_argument("--gradient-divisor", type=int, default=16,
                     help="initial power-of-two backward scale reduction; retries saturation, restores gradients before update")
    run.add_argument("--prefix-curriculum", type=float, default=0.0,
                     help="fraction of multi-call training groups started after verified teacher calls; evaluation stays unassisted")
    run.add_argument("--hint-weight", type=float, default=0.05)
    run.add_argument("--policy-weight", type=float, default=1.0, help="0: matched auxiliary-only control")
    run.add_argument("--normalization", choices=("group", "sequence"), default="group")
    run.add_argument("--replay")
    run.add_argument("--replay-weight", type=float, default=0.2)
    run.add_argument("--replay-length", type=int, default=128)
    run.add_argument("--retention", help="checkpoint-bound JSON with complete original tool-training documents and masks")
    run.add_argument("--retention-weight", type=float, default=0.0,
                     help="per-document CE coefficient for original tool replay, separate from language replay")
    run.add_argument("--monitor", help="additional development panel with disjoint prompts/operands; may share training structures")
    run.add_argument("--language-valid")
    run.add_argument("--language-tokens", type=int, default=4096)
    run.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    a = ap.parse_args()
    if a.command == "prepare":
        prepare(a.step, a.out, a.train, a.test, a.seed, tuple(map(int, a.lengths.split(","))), a.exclude)
    elif a.command == "evaluate":
        from tokenizers import Tokenizer
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=False)
        cases = json.loads(Path(a.cases).read_text())
        if max(len(c["prompt"]) for c in cases) + a.budget >= 2048:
            raise ValueError("evaluation exceeds cache length")
        circuits = Circuits(a.step, out / "circuits", 2048)
        tok = Tokenizer.from_file(str(Path(a.step) / "tokenizer.json"))
        evaluate(a.step, cases, a.decoder, circuits, tok, out / "score.json", a.budget, a.device)
    else:
        run_training(a)


if __name__ == "__main__":
    main()
