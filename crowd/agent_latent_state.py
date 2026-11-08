"""Read-only checks for the native latent-v2 serializer, not donor admission.

This checks persistent representation and rule-state agreement. It does not
establish the module's provenance, its binding to learned base parameters, phase
authorization, resumed execution or model quality. The full-v1 donor contract
continues to reject latent state.
"""
from pathlib import Path
import json

import numpy as np

from crowd import agent_package as P


FILES = frozenset({"meta.npy", "lat.npy", "lat.e.npy", "lat.g.npy", "trit.acc.npy",
                   "trit.meta.npy", "train.meta.npy", "latent.json"})


def inspect_state(step, *, dmodel, layers, expected_files=None):
    """Check STEP/latent at explicit model dimensions; return its byte inventory.

    expected_files is an optional independently trusted inventory, with relative
    latent filenames and {size,sha256} entries. Shape compatibility alone cannot
    bind a module to a particular same-width model or authorize a donor job.
    """
    P._require(type(dmodel) is int and 0 < dmodel and dmodel*dmodel < 2**30,
               "latent model dimension exceeds native U profile")
    P._require(type(layers) is int and layers > 0, "invalid latent model layer count")
    path = Path(step) / "latent"
    P._require(path.is_dir() and not path.is_symlink(), "missing or symlinked latent directory")
    entries = {p.name: p for p in path.iterdir()}
    P._require(set(entries) == FILES and all(p.is_file() and not p.is_symlink() for p in entries.values()),
               "complete native latent-v2 inventory required; no ephemeral state")
    payload_sizes = {"meta.npy": 80, "lat.npy": 2*dmodel*dmodel, "lat.e.npy": 8*dmodel,
                     "lat.g.npy": 8*dmodel, "trit.acc.npy": dmodel*dmodel,
                     "trit.meta.npy": 80, "train.meta.npy": 64}
    P._require((path / "latent.json").stat().st_size <= 16384 and all(
        entries[n].stat().st_size <= size + 65536 for n, size in payload_sizes.items()),
        "latent serialized file exceeds profile size bound")
    inventory = P._files(path)
    P._require(set(inventory) == FILES, "complete native latent-v2 inventory required; no ephemeral state")
    if expected_files is not None:
        P._require(inventory == expected_files, "latent inventory differs from external pin")

    def array(name, dtype, shape):
        value = np.load(path / name, allow_pickle=False, mmap_mode="r")
        P._require(isinstance(value, np.ndarray) and value.dtype == np.dtype(dtype)
                   and value.shape == shape and value.flags.c_contiguous,
                   "latent dtype/shape/order mismatch: " + name)
        P._require((path / name).stat().st_size == value.offset + value.nbytes,
                   "latent array contains trailing non-state bytes: " + name)
        return value

    meta = array("meta.npy", "int64", (10,)).tolist()
    version, layer, kmax, trained, dimension, kind, steps, flips, gain_freeze, scale_freeze = meta
    P._require(version == 2 and kind == 1 and dimension == dmodel,
               "unsupported latent quantization/dimension profile")
    P._require(0 <= layer < layers and 1 <= kmax <= 64 and trained in (0, 1),
               "invalid latent layer/kmax/trained metadata")
    P._require(gain_freeze == scale_freeze == 1, "latent profile requires frozen gains/scales")
    P._require(0 <= steps <= 2**53-1 and 0 <= flips <= steps*dmodel*dmodel,
               "invalid latent optimization counts")
    master = array("lat.npy", "int16", (dmodel, dmodel))
    P._require(np.isin(master, [-256, 0, 256]).all(), "latent master is not exact trit<<8")
    scales = array("lat.e.npy", "int64", (dmodel,))
    P._require(((0 < scales) & (scales < 2**29)).all(), "latent row scale out of range")
    gains = array("lat.g.npy", "int64", (dmodel,))
    P._require(((-2**31+1 <= gains) & (gains <= 2**31-1)).all(), "latent gain out of range")
    accumulators = array("trit.acc.npy", "int8", (dmodel, dmodel))
    rule = array("trit.meta.npy", "int64", (10,)).tolist()
    train = array("train.meta.npy", "int64", (8,)).tolist()
    P._require(rule[0] == train[1] == steps and rule[1] == flips and rule[7] == train[2],
               "latent optimizer count/seed mismatch")
    P._require(abs(rule[7]) <= 6078832729528464400, "latent U seed exceeds native Tern integer range")
    P._require(train[0] == 2 and train[5:] == [0, 1, 1], "unsupported latent training/freeze profile")
    P._require(0 <= train[3] < 2**31 and 0 <= train[4] <= 65536,
               "latent update eta/gamma out of range")
    P._require(0 <= rule[2] < 2**43 and 0 <= rule[3] < 2**31
               and 0 <= rule[4] <= 62 and 0 <= rule[5] <= 2**32 and rule[6] == 5,
               "latent U normalizer/fraction out of range")
    P._require(0 <= rule[8] and 0 <= rule[9] < 2**62 and rule[8]*2**62 + rule[9] < 2**70,
               "latent U mean-square limbs out of range")
    if steps == 0:
        P._require(flips == 0 and rule[2:6] == [0, 0, 0, 0] and rule[8:] == [0, 0]
                   and not np.any(accumulators), "latent initial rule state is not empty")
    else:
        P._require(rule[5] > 0, "trained-step latent U state has no bias weight")
    if trained:
        P._require(steps > 0 and flips > 0 and np.any(master),
                   "latent trained claim lacks effective updates")

    description = json.loads((path / "latent.json").read_text())
    P._require(isinstance(description, dict), "latent JSON metadata must be an object")
    P.canonical(description)  # reject nonfinite/floating or browser-unsafe JSON metadata
    expected = dict(kind="latent", version=2, layer=layer, kmax=kmax, D=dmodel, trained=bool(trained),
                    quantization="trit", training_steps=steps, effective_updates=flips,
                    gains_frozen=True, scales_frozen=True, backward="unrolled_ste_reencode",
                    truncation="prior_commits", benefit="unestablished")
    P._require(set(description) == set(expected) and all(type(description[n]) is type(v)
               and description[n] == v for n, v in expected.items()), "latent JSON/array metadata mismatch")
    return dict(format="native-latent-trit-v2-inspection", files=inventory,
                inventory_sha256=P.digest(inventory), D=dmodel, layers=layers, layer=layer,
                kmax=kmax, trained=bool(trained), optimizer_steps=steps, effective_flips=flips,
                external_inventory_pin_checked=expected_files is not None,
                base_parameter_binding_verified=False, donor_admission=False, quality_established=False)
