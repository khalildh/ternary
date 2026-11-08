"""Serializer corruption fixtures; real native artifacts are checked separately."""
import json

import numpy as np
import pytest

from crowd import agent_latent_state as L
from crowd import agent_package as P


@pytest.fixture
def state(tmp_path):
    p = tmp_path / "step" / "latent"
    p.mkdir(parents=True)
    arrays = {"meta.npy": np.array([2, 1, 2, 1, 4, 1, 2, 3, 1, 1], np.int64),
              "lat.npy": np.diag(np.array([256, 0, 0, 0], np.int16)),
              "lat.e.npy": np.full(4, 1<<24, np.int64), "lat.g.npy": np.full(4, 65536, np.int64),
              "trit.acc.npy": np.zeros((4, 4), np.int8),
              "trit.meta.npy": np.array([2, 3, 256, 128, 8, 33554432, 5, 0, 1, 5], np.int64),
              "train.meta.npy": np.array([2, 2, 0, 65536, 0, 0, 1, 1], np.int64)}
    for name, value in arrays.items():
        np.save(p / name, value)
    description = dict(kind="latent", version=2, layer=1, kmax=2, D=4, trained=True,
                       quantization="trit", training_steps=2, effective_updates=3,
                       gains_frozen=True, scales_frozen=True, backward="unrolled_ste_reencode",
                       truncation="prior_commits", benefit="unestablished")
    (p / "latent.json").write_text(json.dumps(description))
    return p.parent


def test_complete_persistent_state_is_inspected_without_granting_donor_admission(state):
    result = L.inspect_state(state, dmodel=4, layers=2)
    assert result["trained"] and result["optimizer_steps"] == 2
    assert result["files"].keys() == L.FILES
    assert not result["base_parameter_binding_verified"] and not result["donor_admission"]
    assert not result["quality_established"]
    pinned = L.inspect_state(state, dmodel=4, layers=2, expected_files=result["files"])
    assert pinned["external_inventory_pin_checked"]
    assert not pinned["base_parameter_binding_verified"] and not pinned["donor_admission"]


@pytest.mark.parametrize("name,index,value", [
    ("meta.npy", 1, 2), ("meta.npy", 3, 2), ("meta.npy", 6, 3), ("meta.npy", 8, 0),
    ("trit.meta.npy", 1, 4), ("trit.meta.npy", 3, -1), ("trit.meta.npy", 4, 63),
    ("trit.meta.npy", 5, 0), ("trit.meta.npy", 6, 4), ("trit.meta.npy", 8, -1),
    ("trit.meta.npy", 9, 2**62), ("train.meta.npy", 2, 1), ("train.meta.npy", 5, 1),
    ("lat.e.npy", 0, 0), ("lat.g.npy", 0, -2**63), ("lat.npy", (0, 0), 255),
])
def test_rehashed_but_semantically_invalid_state_is_refused(state, name, index, value):
    path = state / "latent" / name
    array = np.load(path)
    array[index] = value
    np.save(path, array)
    # A self-computed new inventory cannot repair semantic optimizer corruption.
    with pytest.raises(ValueError):
        L.inspect_state(state, dmodel=4, layers=2, expected_files=P._files(state / "latent"))


def test_inventory_pin_catches_valid_looking_weight_changes(state):
    pinned = L.inspect_state(state, dmodel=4, layers=2)["files"]
    path = state / "latent/lat.npy"
    array = np.load(path)
    array[0, 0] = -256
    np.save(path, array)
    with pytest.raises(ValueError, match="external pin"):
        L.inspect_state(state, dmodel=4, layers=2, expected_files=pinned)


@pytest.mark.parametrize("change", ["missing", "ephemeral", "eight-fields", "dtype", "json-type", "symlink",
                                   "trailing-bytes", "fortran", "json-size", "seed-range"])
def test_partial_development_or_ephemeral_state_is_refused(state, change):
    p = state / "latent"
    if change == "missing":
        (p / "trit.acc.npy").unlink()
    elif change == "ephemeral":
        np.save(p / "actor.ledger.npy", np.zeros((1, 4), np.int32))
    elif change == "eight-fields":
        np.save(p / "meta.npy", np.load(p / "meta.npy")[:8])
    elif change == "dtype":
        np.save(p / "trit.acc.npy", np.zeros((4, 4), np.int16))
    elif change == "json-type":
        desc = json.loads((p / "latent.json").read_text())
        desc["trained"] = 1
        (p / "latent.json").write_text(json.dumps(desc))
    elif change == "symlink":
        target = state.parent / "outside.npy"
        (p / "lat.npy").rename(target)
        (p / "lat.npy").symlink_to(target)
    elif change == "trailing-bytes":
        with (p / "lat.npy").open("ab") as stream:
            stream.write(b"hidden runtime state")
    elif change == "fortran":
        np.save(p / "lat.npy", np.asfortranarray(np.load(p / "lat.npy")))
    elif change == "json-size":
        (p / "latent.json").write_text(" "*16385)
    else:
        for name, index in [("trit.meta.npy", 7), ("train.meta.npy", 2)]:
            value = np.load(p / name)
            value[index] = 2**63-1
            np.save(p / name, value)
    with pytest.raises(ValueError):
        L.inspect_state(state, dmodel=4, layers=2)
