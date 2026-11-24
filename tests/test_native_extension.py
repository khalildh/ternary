"""Appending fixed skills must retain a tuned model, its actor ABI and IDs."""
import json
import shutil

import numpy as np
import pytest
from tokenizers import Tokenizer

from grow import core as G
from tfs import tools as TL
from tfs.extend_native import extend
from tfs.prepare_native import prepare

from test_tfs_checkpoint import source


@pytest.fixture
def prepared(source, tmp_path):
    output = tmp_path / "prepared/step_1"
    prepare(source, output, kinds=["calc"], actors=3, inbox=2, log=lambda _: None)
    return output


def test_append_dictionary_from_borrowed_bundle_preserves_model_and_actor_abi(prepared, tmp_path):
    borrowed = tmp_path / "trained/step_2"
    borrowed.mkdir(parents=True)
    for item in prepared.iterdir():
        if item.is_file():
            shutil.copy2(item, borrowed / item.name)
    (borrowed / "native_bundle.json").write_text(json.dumps({"version": 1, "tool_weights": str(prepared)}))
    actor_before = json.loads((borrowed / "actor_v2.json").read_text())
    old = TL.Toolset.load(borrowed)
    output = tmp_path / "extended/step_2"
    result = extend(borrowed, output, kinds=["dictionary"],
                    configs={"dictionary": {"entries": [([1, 2], [3, 4, 5]), ([2], [6])] }},
                    log=lambda _: None)
    new = TL.Toolset.load(output)
    assert new.V == result["actual_v"] == 60
    assert new.get("dictionary").lo == old.V == 56
    assert new.get("calc").lo == old.get("calc").lo
    assert new.get("calc").net.ftable.shape[0] == new.V
    assert not (output / "native_bundle.json").exists()
    assert new.padding.tolist() == old.padding.tolist() == [54, 55]
    actor_after = json.loads((output / "actor_v2.json").read_text())
    assert actor_after.pop("checkpoint_v") == new.V
    actor_before.pop("checkpoint_v")
    assert actor_after == actor_before  # No new actor behavior claimed by growth.
    tok_old = Tokenizer.from_file(str(borrowed / "tokenizer.json"))
    tok_new = Tokenizer.from_file(str(output / "tokenizer.json"))
    assert all(tok_new.id_to_token(i) == tok_old.id_to_token(i) for i in range(old.V))
    inputs = np.array([[1, 2, 3, 4]])
    np.testing.assert_array_equal(G.logits(borrowed, inputs), G.logits(output, inputs)[:, :old.V])
    for suffix in ("", ".e", ".m", ".r2hi", ".r2lo", ".tacc"):
        np.testing.assert_array_equal(np.load(output / ("E" + suffix + ".npy"))[:old.V],
                                      np.load(borrowed / ("E" + suffix + ".npy")))
    assert G.load_trainer(str(output)).cfg.V == new.V
    prep = json.loads((output / "native_preparation.json").read_text())
    assert prep["components"] == [tool.kind for tool in new.tools]
    assert prep["vocabulary"] == new.V and prep["parent_preparation"]["vocabulary"] == old.V
    dictionary = new.get("dictionary")
    tokens = [0, *dictionary.lay.call([1, 2]), 3, 4, 5, dictionary.lay.DONE]
    decoder, spec = dictionary.net.decoder(), dictionary.spec()
    for token in tokens:
        code, fire, _ = decoder.step(token)
        got = dictionary.net.decode_code(code) if fire else None
        assert got == spec.feed(token)


def test_existing_skill_cannot_be_silently_reconfigured(prepared, tmp_path):
    output = tmp_path / "replaced/step_1"
    with pytest.raises(ValueError, match="existing skills"):
        extend(prepared, output, kinds=["calc"], configs={"calc": {}}, log=lambda _: None)
    assert not output.exists()


def test_bad_source_reference_fails_before_growth(prepared, tmp_path):
    output = tmp_path / "bad/step_1"
    (prepared / "native_bundle.json").write_text(json.dumps({"version": 1, "tool_weights": "."}))
    with pytest.raises(ValueError, match="cycle"):
        extend(prepared, output, kinds=["dictionary"], configs={"dictionary": {"entries": [([1], [2])]}})
    assert not output.exists()
