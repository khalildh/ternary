"""Read-only checkpoint accounting reference; no model execution or GPU import.

NumPy mmap reads array headers without materializing hundreds of MB of masters;
Tern currently has no mmap/header-only tensor loader. Counts are not peak memory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def audit(step, width=64, skill_package=None):
    step = Path(step).resolve()
    tools = json.loads((step / "tools.json").read_text())
    tokenizer = json.loads((step / "tokenizer.json").read_text())
    config = step / "cfg.npy"
    if not config.exists():
        config = step.parent / "cfg.npy"
    cfg = np.load(config, mmap_mode="r").tolist()
    rows = []
    for path in sorted(step.glob("*.npy")):
        if not re.fullmatch(r"(E|grp|proj|\d+\.(qkv|o|xy|C|ga|gm)|gf)\.npy", path.name):
            continue
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        rows.append(dict(name=path.name, shape=list(a.shape), dtype=str(a.dtype),
                         parameters=int(a.size), payload_bytes=int(a.nbytes), file_bytes=path.stat().st_size,
                         retained_trunk=path.stem not in ("E", "grp", "proj")))
    added = tokenizer["added_tokens"]
    padding = set(tools["padding"])
    specials = [t for t in added if t["special"]]
    weight_source = step
    binding = step / "native_bundle.json"
    if binding.exists():
        weight_source = Path(json.loads(binding.read_text())["tool_weights"])
    circuit_files = set()
    missing_native_directories = []
    for field in ("bundle_dir", "call_profile_dir"):
        directory = weight_source / tools["native_runtime"][field]
        if directory.exists():
            circuit_files.update(p.resolve() for p in directory.rglob("*") if p.is_file())
        else:
            missing_native_directories.append(str(directory))
    scales = []
    for row in rows:
        path = step / row['name'].replace('.npy', '.e.npy')
        if path.exists():
            a = np.load(path, mmap_mode='r', allow_pickle=False)
            scales.append(dict(name=path.name, parameters=int(a.size), payload_bytes=int(a.nbytes),
                               file_bytes=path.stat().st_size, retained_trunk=row['retained_trunk']))
    compiled = None
    if skill_package:
        package = Path(skill_package).resolve()
        if (package / 'tools.json').read_bytes() != (step / 'tools.json').read_bytes():
            raise ValueError('compiled skill package has different tool/token metadata')
        files = set()
        for tool in tools['tools']:
            directory = (package / tool['dir']).resolve(strict=True)
            files.update(f.resolve() for f in directory.rglob('*') if f.is_file())
        inventory = []
        for path in sorted(files):
            row = dict(path=str(path), bytes=path.stat().st_size,
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            if path.suffix == '.npy':
                a = np.load(path, mmap_mode='r', allow_pickle=False)
                row.update(shape=list(a.shape), dtype=str(a.dtype), scalar_entries=int(a.size))
            inventory.append(row)
        compiled = dict(package=str(package), components=len(tools['tools']),
                        files=inventory, artifact_bytes=sum(r['bytes'] for r in inventory),
                        tool_metadata_bytes=(package/'tools.json').stat().st_size,
                        scalar_entries=sum(r.get('scalar_entries',0) for r in inventory),
                        note='Compiled circuit tables include indices and constants, not learned model parameters. Session2/call adapters and per-actor states are additional, not included.')
    outer = 2 * 729 * width + 5 * width * width + 2 * cfg[1] * width
    return dict(
        format="tryte-hnet-checkpoint-accounting-v1", checkpoint=str(step), cfg=cfg,
        identity={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (config, step / "tools.json", step / "tokenizer.json", binding) if p.exists()},
        vocabulary=tools["V"], tryte_symbols=729, raw_byte_symbols=256,
        available_nonbyte_symbols=473, special_ids=len(specials), padding_ids=len(padding),
        active_special_ids=sum(t["id"] not in padding for t in specials),
        fits_direct_controls=False, exact_legacy_event_symbols=5,
        native_components=[t["kind"] for t in tools["tools"]],
        matrix_and_gain_inventory=rows,
        base_matrix_gain_parameters=sum(r["parameters"] for r in rows),
        base_matrix_gain_payload_bytes=sum(r["payload_bytes"] for r in rows),
        retained_trunk_matrix_gain_parameters=sum(r["parameters"] for r in rows if r["retained_trunk"]),
        row_scale_inventory=scales,
        base_row_scale_payload_bytes=sum(r['payload_bytes'] for r in scales),
        retained_trunk_row_scale_payload_bytes=sum(r['payload_bytes'] for r in scales if r['retained_trunk']),
        retained_trunk_matrix_gain_payload_bytes=sum(r['payload_bytes'] for r in rows if r['retained_trunk']),
        compiled_skill_package=compiled,
        outer_width=width, outer_float32_parameters=outer, outer_float32_payload_bytes=4 * outer,
        dummy_trunk_head_int8_bytes=729 * cfg[1], control_registry_int8_bytes=tools["V"],
        native_artifact_files=None if missing_native_directories else len(circuit_files),
        native_artifact_file_bytes=None if missing_native_directories else sum(p.stat().st_size for p in circuit_files),
        missing_native_directories=missing_native_directories,
        limits=["No peak CPU/GPU memory measured by this metadata audit.",
                "Parameter counts exclude row-scale and optimizer arrays; inventory identifies exactly what is counted.",
                "Native artifact size is files, not resident actor history/cache size.",
                "Tryte implementation uses float32 outer matrices and unpacked int8 trunk; no packed execution claim.",
                "Legacy frames preserve token identity at five symbols/event; raw bytes do not carry legacy BPE boundaries.",
                "This audit does not execute models; quality/runtime measurements are recorded separately."])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--skill-package")
    a = p.parse_args()
    print(json.dumps(audit(a.checkpoint, a.width, a.skill_package), indent=2))
