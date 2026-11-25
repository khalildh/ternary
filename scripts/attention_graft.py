"""Reproduce the full-checkpoint compiled-attention intervention experiment.

Python prepares held-out memory tables/expected answers and analyzes saved traces.
Routing, attention, bridge and model execution run only in native Tern/Metal.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tokenizers import Tokenizer

from grow import core as C
from tern.compiler import build
from ternary.paths import ROOT, BUILD
from tfs.actor_artifact import normalize


MODES = ["original", "disabled", "output_force", "output_residual", "mid_residual", "mid_alpha_zero"]


def expected(memory, start, hops=4):
    addresses, values = [], []
    for _ in range(hops):
        addresses.append(int(start))
        values.append(int(memory[start, 1]))
        start = int(memory[start, 0])
    return addresses, values


def prepare(step, out, heldout=16, seed=20261108):
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(C.run_file(str(step), "tokenizer.json")))
    choices = []
    for word in (" red", " blue", " green", " yellow", " yes", " no", " true", " false"):
        ids = tokenizer.encode(word, add_special_tokens=False).ids
        if len(ids) == 1 and ids[0] not in choices:
            choices.append(ids[0])
        if len(choices) == 4:
            break
    if len(choices) != 4:
        raise ValueError("need four single-token values for exact retrieval scoring")
    rows, rng = 32, np.random.default_rng(seed)
    memory = np.c_[rng.permutation(rows), rng.choice(choices, rows)].astype(np.int64)
    start = int(rng.integers(rows))
    route, values = expected(memory, start)
    cases = [("counterfactual_base", memory.copy(), start)]
    other = next(i for i in range(rows) if expected(memory, i)[1][-1] != values[-1])
    cases.append(("changed_address", memory.copy(), other))
    altered = memory.copy()
    altered[route[-1], 1] = next(i for i in choices if i != values[-1])
    cases.append(("changed_result", altered, start))
    for other in range(rows):
        altered = memory.copy()
        altered[route[1], 0] = other
        if expected(altered, start)[1][-1] != values[-1]:
            break
    else:
        raise ValueError("could not construct causal intermediate-pointer control")
    cases.append(("changed_middle_pointer", altered, start))
    altered = memory.copy()
    unused = next(i for i in range(rows) if i not in route)
    altered[unused, 1] = next(i for i in choices if i != memory[unused, 1])
    cases.append(("changed_unread_value", altered, start))
    for i in range(heldout):
        memory = np.c_[rng.permutation(rows), rng.choice(choices, rows)].astype(np.int64)
        start = int(rng.integers(rows))
        route, _ = expected(memory, start)
        memory[route[-1], 1] = choices[i % len(choices)]
        cases.append((f"heldout_{i}", memory, start))
    np.save(out / "memory.npy", np.asarray([m for _, m, _ in cases]))
    np.save(out / "starts.npy", np.asarray([s for _, _, s in cases], np.int64))
    np.save(out / "keys.npy", np.asarray([[1 if row & (1 << bit) else -1 for bit in range(6)]
                                          for row in range(rows)], np.int64))
    prompt = [0, *tokenizer.encode("Follow four mailbox links. Answer with the stored value.", add_special_tokens=False).ids]
    np.save(out / "prompt.npy", np.asarray(prompt, np.int64))
    metadata = dict(seed=seed, heldout=heldout, rows=rows, hops=4, cut_after_blocks=6, alpha_q16=65536,
                    decisions="teacher supplied initial query; compiled recurrent trit routing thereafter",
                    training="none; no projection/address calibration on these cases",
                    values=[{"id": int(i), "text": tokenizer.decode([i])} for i in choices],
                    cases=[dict(name=name, start=start, addresses=expected(memory, start)[0],
                                values=expected(memory, start)[1], answer=expected(memory, start)[1][-1])
                           for name, memory, start in cases])
    (out / "cases.json").write_text(json.dumps(metadata, indent=2) + "\n")
    wire = out / "router_wire"
    wire.mkdir(exist_ok=True)
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/attention_route_export.tern"),
                             str(wire), str(rows)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    normalize(wire, out / "router.npy")
    return metadata


def summarize(cases, results):
    metadata = json.loads((cases / "cases.json").read_text())
    metrics = np.load(results / "metrics.npy")
    n = len(metrics)
    answer = np.asarray([c["answer"] for c in metadata["cases"][:n]])
    reports = []
    heldout = np.asarray([c["name"].startswith("heldout_") for c in metadata["cases"][:n]])
    for m, mode in enumerate(MODES):
        reports.append(dict(mode=mode, correct=int(np.sum(metrics[:, m, 0] == answer)), cases=n,
                            heldout_correct=int(np.sum(metrics[heldout, m, 0] == answer[heldout])),
                            heldout_cases=int(heldout.sum()),
                            median_end_to_end_ms=float(np.median(metrics[:, m, 2]) / 1e6),
                            total_end_to_end_ms=float(metrics[:, m, 2].sum() / 1e6),
                            model_steps=sorted(set(map(int, metrics[:, m, 3]))),
                            forced_output=bool(np.any(metrics[:, m, 4])), learned_decisions=False))
    final, norm, scale = [np.load(results / (name + ".npy")) for name in ("final", "norm", "scale")]
    for m in (1, 5):
        np.testing.assert_array_equal(final[:, m], final[:, 0])
        np.testing.assert_array_equal(norm[:, m], norm[:, 0])
        np.testing.assert_array_equal(scale[:, m], scale[:, 0])
        np.testing.assert_array_equal(metrics[:, m, 0], metrics[:, 0, 0])
    addresses, values, attention = [np.load(results / (name + ".npy")) for name in ("addresses", "values", "attention")]
    for m in (2, 3, 4, 5):
        for i, case in enumerate(metadata["cases"][:n]):
            np.testing.assert_array_equal(addresses[i, m], case["addresses"])
            np.testing.assert_array_equal(values[i, m], case["values"])
            np.testing.assert_array_equal(np.argmax(attention[i, m], axis=-1), case["addresses"])
            np.testing.assert_array_equal(np.count_nonzero(attention[i, m], axis=-1), np.ones(4, int))
    before, after, qkv, following = [np.load(results / (name + ".npy")) for name in ("before", "after", "qkv", "next")]
    np.testing.assert_array_equal(before[:, 4], before[:, 1])
    changed = lambda a, b: np.count_nonzero(a != b, axis=-1).tolist()
    causal = dict(residual_changed_dimensions=changed(after[:, 4], before[:, 4]),
                  next_layer_qkv_changed_dimensions=changed(qkv[:, 4], qkv[:, 1]),
                  next_layer_residual_changed_dimensions=changed(following[:, 4], following[:, 1]),
                  final_residual_changed_dimensions=changed(final[:, 4], final[:, 1]),
                  disabled_and_zero_bridge_bit_exact=True)
    causal["readout_packed_normalized_words_changed"] = changed(norm[:, 4], norm[:, 1])
    causal["unforced_greedy_token_changes"] = int(np.count_nonzero(metrics[:, 4, 0] != metrics[:, 1, 0]))
    downstream = results / "downstream_attention.npy"
    if downstream.exists():
        outputs = np.load(downstream)
        causal["next_layer_attention_output_changed_dimensions"] = changed(outputs[:, 4], outputs[:, 1])
    golden = cases.parent / "pre_refactor"
    if (golden / "sample.npy").exists():
        for name, array in (("final", final), ("norm", norm), ("scale", scale)):
            old = np.load(golden / (name + ".npy")).reshape(-1)
            np.testing.assert_array_equal(array[:, 0], np.broadcast_to(old, array[:, 0].shape))
        np.testing.assert_array_equal(metrics[:, 0, 0], np.repeat(np.load(golden / "sample.npy")[0], n))
        causal["unmodified_pre_refactor_decoder_bit_exact"] = True
    if n >= 5:
        np.testing.assert_array_equal(final[:5, 0], np.broadcast_to(final[0, 0], final[:5, 0].shape))
        np.testing.assert_array_equal(final[4, 4], final[0, 4])
        np.testing.assert_array_equal(addresses[2, 4], addresses[0, 4])
        assert values[2, 4, -1] != values[0, 4, -1]
        assert np.any(qkv[2, 4] != qkv[0, 4]) and np.any(final[2, 4] != final[0, 4])
        assert np.any(final[1, 4] != final[0, 4]) and np.any(final[3, 4] != final[0, 4])
        causal["address_result_middle_pointer_change_downstream"] = True
        causal["unread_value_counterfactual_has_no_effect"] = True
    execution = json.loads((results / "execution.json").read_text())
    cfg = execution.get("model_cfg", {})
    model_name = f"D{cfg['D']}/L{cfg['layers']}/V{cfg['V']}" if cfg else "actual next6-l8 D768/12-layer/V178605"
    result = dict(model=model_name, conditions=reports, causal=causal,
                  exact_reads="all four routed attention reads exact in every active mode/case",
                  decisions=metadata["decisions"], training=metadata["training"],
                  skills="all22 loaded and BOS-bootstrapped; supplied user task opaque; no TFS skill call positively invoked",
                  bridge="dedicated exact QK channels; Q16 tied-embedding add before block7; normal remaining RMSNorm/int8",
                  conclusion="causal in-forward read demonstrated; no learned routing or benefit claim",
                  accuracy_contract="single next-token exact value; not multi-token natural-language answer scoring",
                  timing_protocol="device-synchronized prompt+read+sample; fixed condition order; medians descriptive, no speedup claim",
                  execution=execution,
                  router_sha256=hashlib.sha256((cases / "router.npy").read_bytes()).hexdigest())
    (results / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def baseline(step, skills, cases, out, reference):
    """Compile the unchanged decoder from a separate historical checkout."""
    if not (reference / "examples/hybrid_int_decode.tern").exists():
        raise ValueError("pre-refactor checkout must contain the original native decoder")
    out.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "examples/attention_graft_run.tern").read_text()
    prefix = source[:source.index("let parent = D.new_opts")]
    prefix = "\n".join(line for line in prefix.splitlines() if "import attention_graft" not in line and "from attention_graft" not in line)
    body = '''
let decoder = D.new_opts(cy, P, 1, len(prompt) + 1, true, [ry[1], ql, 32, 0, -1, 0, ri, 15])
D.load_padding(decoder, a[0])
D.set_lazy(decoder, true)
let components = join(split(trim(read_file(a[1] + "/components.txt")), "\\n"), ",")
let session = Skills.load(a[1], components)
for p in 0..len(prompt) {
    let token = contiguous(prompt[p..p + 1])
    D.step(decoder, token)
    if p == 0 { Skills.step(session, token, tensor([1], "int64")) }
}
let sample = D.skill_sample(decoder, session.composition.output)
save_tensor(a[4] + "/final.npy", decoder.X.X[cfg.NL])
save_tensor(a[4] + "/norm.npy", decoder.QW)
save_tensor(a[4] + "/scale.npy", decoder.QA)
save_tensor(a[4] + "/sample.npy", sample)
print("unmodified pre-refactor full-checkpoint baseline complete")
'''
    path, binary = out / "baseline.tern", out / "baseline"
    path.write_text(prefix + "\n" + body)
    env = {**os.environ, "TERN_PATH": str(reference / "examples")}
    compile_code = "from pathlib import Path; import sys; from tern.compiler import build; s=Path(sys.argv[1]); build(s.read_text(),s.with_suffix(''),s)"
    subprocess.run([sys.executable, "-c", compile_code, str(path)], cwd=ROOT, env=env, check=True)
    result = subprocess.run([str(binary), str(step), str(skills), str(cases), str(cases / "router.npy"), str(out), "1"],
                            env={**env, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"},
                            capture_output=True, text=True, timeout=120)
    (out / "stdout.log").write_text(result.stdout)
    (out / "stderr.log").write_text(result.stderr)
    identity = {"reference_checkout": str(reference), "decoder_sha256": hashlib.sha256(
        (reference / "examples/hybrid_int_decode.tern").read_bytes()).hexdigest(), "exit_code": result.returncode}
    (out / "baseline.json").write_text(json.dumps(identity, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr[-2000:])
    return identity


def stage_calibration(cases, out, train=64, valid=32, seed=20261109):
    """Stage a disjoint bridge-learning pilot; this does not start training."""
    meta = json.loads((cases / "cases.json").read_text())
    choices, rows = [x["id"] for x in meta["values"]], meta["rows"]
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = lambda memory, start: hashlib.sha256(np.asarray(memory, np.int64).tobytes() + np.asarray(start, np.int64).tobytes()).hexdigest()
    seen = {fingerprint(memory, start) for memory, start in zip(np.load(cases / "memory.npy"), np.load(cases / "starts.npy"))}
    for split, count in (("train", train), ("valid", valid)):
        memories, starts, answers = [], [], []
        for i in range(count):
            memory = np.c_[rng.permutation(rows), rng.choice(choices, rows)].astype(np.int64)
            start = int(rng.integers(rows))
            route, _ = expected(memory, start)
            memory[route[-1], 1] = choices[i % 4]
            identity = fingerprint(memory, start)
            if identity in seen:
                raise ValueError("calibration table/query overlaps held-out or another split")
            seen.add(identity)
            memories.append(memory); starts.append(start); answers.append(choices[i % 4])
        np.savez(out / (split + ".npz"), memory=memories, start=starts, answer=answers)
    staged = dict(status="staged-not-trained", seed=seed, train_cases=train, valid_cases=valid,
                  heldout_seed=meta["seed"], parameters="proposed768x4 bridge=3072trits plus fixed scales",
                  exact_train_valid_heldout_overlap=False,
                  frozen="base next6 model, exact router, address keys, memory, all22 skills",
                  learning_scope="value-to-residual bridge only; initial query remains teacher supplied",
                  required_work="native frozen-suffix backprop/adaptor wiring; no such trainer was run",
                  resources="full model resident plus six-block activation/backward buffers; begin bounded pilot before estimating a longer run")
    np.save(out / "prompt.npy", np.load(cases / "prompt.npy"))
    staged["router_sha256"] = hashlib.sha256((cases / "router.npy").read_bytes()).hexdigest()
    staged["files_sha256"] = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                              for name in ("train.npz", "valid.npz", "prompt.npy")}
    (out / "plan.json").write_text(json.dumps(staged, indent=2) + "\n")
    return staged


def run(step, skills, cases, out, limit=21):
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "examples/attention_graft_run.tern"
    binary = out / "attention_graft_run"
    build(source.read_text(), binary, source)
    cmd = ["/usr/bin/time", "-l", str(binary), str(step), str(skills), str(cases), str(cases / "router.npy"), str(out), str(limit)]
    t0 = time.monotonic()
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120,
                            env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    (out / "stdout.log").write_text(result.stdout)
    (out / "stderr.log").write_text(result.stderr)
    cfg = C.load_cfg(str(step))
    execution = dict(command=cmd, wall_seconds=time.monotonic() - t0, exit_code=result.returncode,
                     model_cfg={"D": cfg.D, "layers": cfg.NL, "V": cfg.V},
                     cfg_sha256=hashlib.sha256(Path(C.run_file(str(step), "cfg.npy")).read_bytes()).hexdigest(),
                     source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                         (source, ROOT / "examples/attention_graft.tern", ROOT / "examples/hybrid_int_decode.tern")})
    for name, pattern in (("peak_resident_bytes", r"(\d+)  maximum resident set size"),
                          ("peak_footprint_bytes", r"(\d+)  peak memory footprint")):
        match = re.search(pattern, result.stderr)
        if match: execution[name] = int(match[1])
    (out / "execution.json").write_text(json.dumps(execution, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr[-4000:])
    return summarize(cases, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "baseline", "run", "report", "stage-calibration"])
    parser.add_argument("--step", type=Path, default=BUILD / "skills_native_next6/all_prepared/step_03973")
    parser.add_argument("--skills", type=Path, default=BUILD / "skills_native_next6/all_artifacts")
    parser.add_argument("--cases", type=Path, default=BUILD / "attention_graft/cases")
    parser.add_argument("--out", type=Path, default=BUILD / "attention_graft/results")
    parser.add_argument("--limit", type=int, default=21)
    parser.add_argument("--reference", type=Path, default=ROOT.parent / "codex-actor-architecture")
    args = parser.parse_args()
    if args.action == "prepare": result = prepare(args.step, args.cases)
    elif args.action == "baseline": result = baseline(args.step, args.skills, args.cases, args.out, args.reference)
    elif args.action == "stage-calibration": result = stage_calibration(args.cases, args.out)
    elif args.action == "run": result = run(args.step, args.skills, args.cases, args.out, args.limit)
    else: result = summarize(args.cases, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
