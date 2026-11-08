import json

import numpy as np
import pytest

from tfs import data


def test_later_wide_split_upgrades_existing_tokens_only(tmp_path):
    data.write_tokens(tmp_path / "train.bin", [0, 3, 65535])
    np.array([0, 1, 1], np.uint8).tofile(tmp_path / "train.mask.bin")
    data.write_tokens(tmp_path / "valid.bin", [177147, 65536, 4])
    data.write_meta(tmp_path, {"kind": "test", "train": {"tokens": 3}})
    np.testing.assert_array_equal(data.read_tokens(tmp_path / "train.bin"), [0, 3, 65535])
    np.testing.assert_array_equal(data.read_tokens(tmp_path / "valid.bin"), [177147, 65536, 4])
    assert (tmp_path / "train.mask.bin").read_bytes() == bytes([0, 1, 1])
    assert json.loads((tmp_path / "meta.json").read_text())["dtype"] == "uint32"


def test_real_vocabulary_selects_wide_storage_even_for_low_ids(tmp_path):
    data.write_tokens(tmp_path / "train.bin", [0, 1], vocabulary=177147)
    assert np.fromfile(tmp_path / "train.bin", np.uint32).tolist() == [0, 1]


def test_calculator_builder_above_uint16_boundary(tmp_path):
    from tokenizers import Tokenizer, models
    from tfs import calc, calc_sft
    vocabulary = {"[UNK]": 0, "<|user|>": 1, "<|assistant|>": 2, "<|end|>": 3,
                  **{f"w{i}": i for i in range(4, 70000)}}
    tok = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tok.add_special_tokens(calc.Layout(70000).tokens())
    tj = tmp_path / "tokenizer.json"
    tok.save(str(tj))
    out = tmp_path / "dataset"
    stats = calc_sft.build(tj, out, sessions=4, valid=2, echo=False)
    assert json.loads((out / "meta.json").read_text())["dtype"] == "uint32"
    for split in ("train", "valid"):
        ids = data.read_tokens(out / f"{split}.bin")
        assert ids.max() >= 70000
        assert ids.max() < tok.get_vocab_size()
        assert len(ids) == stats[split]["tokens"]
        assert len(ids) == len(np.fromfile(out / f"{split}.mask.bin", np.uint8))


@pytest.mark.parametrize("values", [[-1], [4294967296], [1.5]])
def test_invalid_token_ids_are_rejected(tmp_path, values):
    with pytest.raises(ValueError):
        data.write_tokens(tmp_path / "train.bin", values)
    assert not (tmp_path / "train.bin").exists()


def test_dataset_manifest_checks_masks_width_and_split_leakage(tmp_path):
    from tfs.data import validate_dataset, write_tokens
    write_tokens(tmp_path / "train.bin", [0, 70000, 3, 0], vocabulary=80000)
    write_tokens(tmp_path / "valid.bin", [0, 70001, 4, 0], vocabulary=80000)
    np.array([0, 1, 1, 0], np.uint8).tofile(tmp_path / "train.mask.bin")
    np.array([0, 1, 1, 0], np.uint8).tofile(tmp_path / "valid.mask.bin")
    manifest = validate_dataset(tmp_path, 80000, provenance={"seed": 3})
    assert manifest["dtype"] == "uint32"
    assert manifest["splits"]["train"]["supervised_tokens"] == 2
    assert manifest["provenance"]["seed"] == 3
    with pytest.raises(ValueError, match="padding"):
        validate_dataset(tmp_path, 80000, padding=[70000])
    write_tokens(tmp_path / "valid.bin", [0, 70000, 3, 0], vocabulary=80000)
    with pytest.raises(ValueError, match="leakage"):
        validate_dataset(tmp_path, 80000)
    np.array([0, 2, 1, 0], np.uint8).tofile(tmp_path / "train.mask.bin")
    with pytest.raises(ValueError, match="nonbinary"):
        validate_dataset(tmp_path, 80000)
