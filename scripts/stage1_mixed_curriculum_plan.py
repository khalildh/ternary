"""Pin a local mixed curriculum and reuse the guarded native input materializer."""

import argparse
from collections import Counter, deque
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

if __package__:
    from .stage1_mixed_input_view import canonical, sha
else:
    from stage1_mixed_input_view import canonical, sha

PROFILE = "integer-hybrid-joint-mixed-teacher-buckets-v1"
CLASSES = ("language_sft", "skill_sft", "actor_phase", "teacher_phase")
BUCKET_SLOTS = (
    "tokens.npy", "targets.npy", "ledger.npy", "initial_z.npy",
    "sft_metadata.jsonl", "sft_manifest.json", "phase_metadata.jsonl", "phase_manifest.json",
)
TEACHER_SLOTS = (*BUCKET_SLOTS, "teacher_metadata.jsonl", "teacher_manifest.json")
PROFILE_PINS = ("renderer_sha256", "tokenizer_sha256", "package_sha256", "runtime_sha256", "operator_sha256", "latent_think_id")


def sealed(root):
    path = root / "manifest.json"
    pin = sha(path)
    if pin != (root / "SEALED.sha256").read_text().strip():
        raise ValueError(f"source manifest seal differs at {root}")
    return json.loads(path.read_text()), pin


def teacher_entry(root, source, row):
    path = root / row["path"]
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError("teacher path leaves its sealed source")
    parts = ["phase-mixed-bucket-v1\nclass:teacher_phase\nstate_encoding:implicit_zero\n"]
    for name in TEACHER_SLOTS:
        file = path / name
        if not file.is_file():
            parts.append(f"{name}:absent\n")
            continue
        pin = sha(file)
        if file.is_symlink() or source["files"][str(file.relative_to(root))] != pin:
            raise ValueError(f"teacher input changed at {file}")
        dtype, shape = "utf8", "-"
        if file.suffix == ".npy":
            array = np.load(file, mmap_mode="r")
            dtype, shape = array.dtype.str, json.dumps(list(array.shape))
        parts.append(f"{name}:{dtype}:{shape}:{file.stat().st_size}:{pin}\n")
    return dict(id=path.name, N=row["N"], K=row["K"], S=row["S"], state_encoding="implicit_zero",
                pin=hashlib.sha256("".join(parts).encode()).hexdigest(), **{"class": "teacher_phase"}), path


def coverage_order(groups, entries, replay_names, replay_share, block, seed):
    """One complete pass over every skill/teacher row and pinned language replay."""
    rng = random.Random(seed)
    if not replay_names <= groups.keys() or replay_names == groups.keys():
        raise ValueError("unknown replay source or no complete-coverage source")
    counts = [entry["S"] for entry in entries]
    core_tokens = sum(
        entries[i]["N"] * counts[i] for name, (_, indices) in groups.items()
        if name not in replay_names for i in indices
    )
    replay_total = math.ceil(core_tokens * replay_share / (100 - replay_share))
    replay_weight = sum(groups[name][0] for name in replay_names)
    for name in replay_names:
        weight, indices = groups[name]
        available = sum(entries[i]["N"] * counts[i] for i in indices)
        target = min(available, math.ceil(replay_total * weight / replay_weight))
        for i in indices:
            counts[i] = min(counts[i], max(1, math.ceil(counts[i] * target / available)))
    queues = {}
    masses = {}
    for name, (_, indices) in groups.items():
        blocks = [(i, min(block, counts[i] - at)) for i in indices for at in range(0, counts[i], block)]
        rng.shuffle(blocks)
        queues[name] = deque(blocks)
        masses[name] = sum(entries[i]["N"] * n for i, n in blocks)
    total = sum(masses.values())
    served = Counter()
    order = []
    if "teacher" in queues:
        early = []
        for k in (1, 2):
            match = next((pair for pair in queues["teacher"] if entries[pair[0]].get("K") == k), None)
            if match is not None:
                queues["teacher"].remove(match)
                early.append(match)
        for i, n in early:
            order.extend([i] * n)
            served["teacher"] += n * entries[i]["N"]
        if not queues["teacher"]:
            del queues["teacher"]
    while queues:
        # Weighted by processed IDs, not by visits to short prompts.
        name = min(queues, key=lambda group: served[group] * total / masses[group])
        i, n = queues[name].popleft()
        order.extend([i] * n)
        served[name] += n * entries[i]["N"]
        if not queues[name]:
            del queues[name]
    if not 1 <= len(order) <= 262144:
        raise ValueError(f"mixed complete-coverage cycle has {len(order)} visits; limit is 262144")
    return order, masses


def stop_at_tokens(order, entries, budget):
    cycle_tokens = sum(entries[i]["N"] for i in order)
    cycles, tail = divmod(budget, cycle_tokens)
    steps = cycles * len(order)
    processed = cycles * cycle_tokens
    if tail:
        for i in order:
            steps += 1
            processed += entries[i]["N"]
            if processed >= budget:
                break
    return steps, processed


def stage(args):
    if not 1 <= args.block <= 128 or (args.tokens is not None and args.tokens <= 0) or not 0 <= args.lr <= args.lr_peak or args.lr_peak <= 0:
        raise ValueError("invalid block, token budget or LR")
    if not 0 <= args.replay_share < 100 or args.checkpoint_tokens <= 0:
        raise ValueError("invalid replay or checkpoint token share")
    entries, locations, sources, groups, seals = [], [], {}, {}, {}
    profile = None
    step = args.step.resolve()
    run = step.parent
    vocab = int(np.load(run / "cfg.npy")[0])

    def include(group, w, entry, path):
        if w <= 0 or (group in groups and groups[group][0] != w):
            raise ValueError("group weight must be positive and consistent")
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"missing regular bucket {path}")
        n, k, rows = (entry[key] for key in ("N", "K", "S"))
        for file, shape, minimum in (("tokens.npy", (rows, n), 0), ("targets.npy", (rows, k + 1, n), -1)):
            array = np.load(path / file, mmap_mode="r", allow_pickle=False)
            if (array.shape != shape or array.dtype.str != "<i8"
                    or int(array.min()) < minimum or int(array.max()) >= vocab):
                raise ValueError(f"source bucket array shape, dtype or vocabulary differs at {path / file}")
        group_entries = groups.setdefault(group, (w, []))[1]
        group_entries.append(len(entries))
        id = group + "_" + entry["id"]
        if id in sources:
            raise ValueError(f"duplicate logical bucket ID {id}")
        item = {key: entry[key] for key in ("class", "state_encoding", "N", "K", "S", "pin")}
        entries.append(dict(id=id, **item))
        locations.append(dict(id=id, path="data/" + id))
        sources[id] = dict(path=str(path), pin=entry["pin"], group=group)

    for group, w, directory in args.k0:
        root = Path(directory).resolve()
        manifest, pin = sealed(root)
        if manifest["kind"] != "sealed-source-k0-windows" or group in seals:
            raise ValueError("unexpected/duplicate ordinary source manifest")
        seals[group] = pin
        for row in manifest["buckets"]:
            path = root / row["path"]
            if not path.resolve().is_relative_to(root):
                raise ValueError("ordinary bucket path leaves source")
            metadata = json.loads((path / "sft_manifest.json").read_text())
            current = {k: metadata[k] for k in PROFILE_PINS}
            if profile is None:
                profile = current
            if current != profile or (path / "bucket.pin").read_text().strip() != row["pin"]:
                raise ValueError("ordinary bucket pin or model profile differs")
            include(group, int(w), row, path)
    root = args.reason.resolve()
    reason, seals["reason"] = sealed(root)
    if profile is None or reason["kind"] != "offline-fuzzer-reason-more-teacher-curriculum":
        raise ValueError("expected ordinary sources plus sealed reason curriculum")
    if reason["source"]["tokenizer.json"] != profile["tokenizer_sha256"]:
        raise ValueError("ordinary and reason tokenizers differ")
    for row in reason["zero_history_teacher_buckets"]:
        entry, path = teacher_entry(root, reason, row)
        include("teacher", args.teacher_weight, entry, path)
    if not 1 <= len(entries) <= 256:
        raise ValueError(f"mixed runner requires at most 256 exact buckets, got {len(entries)}")
    order, cycle_masses = coverage_order(groups, entries, set(args.replay_group), args.replay_share, args.block, args.seed)
    budget = args.tokens if args.tokens is not None else sum(cycle_masses.values())
    steps, processed = stop_at_tokens(order, entries, budget)
    dataset_pin = hashlib.sha256(json.dumps(seals, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    args.out.mkdir(parents=True)
    logical_pin = canonical(args.out / "logical.json", dict(
        version=4, kind="exact-phase-mixed-schedule", training_profile=PROFILE,
        gradient_counter_profile="phase_stride65_global_v1", dataset_canonical_sha256=dataset_pin,
        buckets=entries, order=order,
    ))
    if (args.out / "logical.json").stat().st_size > 1048576:
        raise ValueError("logical schedule exceeds native metadata byte bound")
    mapping_pin = canonical(args.out / "mapping.json", dict(
        version=1, kind="exact-phase-physical-mapping", logical_schedule_sha256=logical_pin, buckets=locations,
    ))
    profile_pin = canonical(args.out / "profile.json", dict(version=1, kind="exact-phase-mixed-data-profile", **profile))
    init = args.init_binary.resolve()
    headers = {}
    for path in [run / "cfg.npy", run / "rope.npy", run / "qlevels.npy",
                 step / "E.ct.npy", step / "E.tst.npy", step / "grp.ct.npy", step / "E.tset.txt"]:
        headers[str(path.relative_to(run))] = dict(sha256=sha(path), size=path.stat().st_size)
    base_clock = int(np.load(step / "grp.ct.npy")[1])
    if vocab != reason["vocabulary"] or sha(run / "tokenizer.json") != profile["tokenizer_sha256"]:
        raise ValueError("selected learner vocabulary/tokenizer differs")
    source = dict(step=str(step), run=str(run), provisional_research_source=True, promoted=False,
                  base_clock=base_clock, E_U_clock=int(np.load(step / "E.tst.npy")[0]),
                  E_SRM_clock=int(np.load(step / "E.ct.npy")[1]), headers=headers,
                  ordinary_data_rng_continuation=False)
    cursors = [0] * len(entries)
    classes, visits = Counter(), Counter()
    for i in range(steps):
        b = order[i % len(order)]
        entry = entries[b]
        classes[entry["class"]] += 1
        visits[sources[entry["id"]]["group"]] += 1
        cursors[b] = (cursors[b] + 1) % entry["S"]
    plan = dict(
        version=2, kind="local-fresh-mixed-curriculum-plan", selected_source=source,
        dataset_content_sha256=dataset_pin, source_seals=seals, data_sources=sources,
        logical_sha256=logical_pin, mapping_sha256=mapping_pin, profile_sha256=profile_pin,
        init_binary=dict(path=str(init), sha256=sha(init)), steps=steps, requested_processed_tokens=budget, planned_processed_tokens=processed,
        checkpoint_every=0, checkpoint_tokens=args.checkpoint_tokens,
        numeric=dict(lr_proposal=args.lr, lr_peak=args.lr_peak),
        full_cycle=dict(visits=len(order), processed_tokens=sum(cycle_masses.values()),
                        processed_by_group=cycle_masses, exact_bucket_block=args.block, seed=args.seed),
        expected_final=dict(class_visits=[classes[k] for k in CLASSES], groups=dict(visits),
                            schedule_position=steps % len(order), bucket_cursors=cursors),
        source_profile="carried full learner optimizer; new AR plus latent teacher objective and fresh cursors",
        runtime_claim="offline teacher labels; no learned benefit, actor phase capture, or serving authority",
    )
    return dict(pilot_sha256=canonical(args.out / "pilot.json", plan), logical_sha256=logical_pin,
                buckets=len(entries), planned_steps=steps, planned_processed_tokens=processed,
                full_cycle=plan["full_cycle"], class_visits=plan["expected_final"]["class_visits"], group_visits=dict(visits))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", type=Path)
    p.add_argument("reason", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--k0", action="append", nargs=3, metavar=("NAME", "WEIGHT", "DIRECTORY"), required=True)
    p.add_argument("--teacher-weight", type=int, default=10)
    p.add_argument("--init-binary", type=Path, required=True)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--tokens", type=int)
    target.add_argument("--full-cycle", action="store_true")
    p.add_argument("--lr", type=int, required=True)
    p.add_argument("--lr-peak", type=int, default=268435)
    p.add_argument("--checkpoint-tokens", type=int, default=1_000_000)
    p.add_argument("--replay-group", action="append", default=[])
    p.add_argument("--replay-share", type=int, default=30)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261109)
    print(json.dumps(stage(p.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
