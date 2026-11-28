import json

import numpy as np
import pytest

from crowd import agent_package as P
from scripts.webgpu_train.campaign_judge import decide, prepare
from test_agent_package import package, record  # noqa: F401


def test_whole_heldout_windows_preserve_boundaries_and_masks(package, tmp_path):
    path, m = package
    items = []
    for family in ("language.replay", "actor.delegate.depth1", "actor.delegate.depth2"):
        for i in range(2):
            r = record(m, "heldout", family + str(i), family + str(i))
            r["family"] = family
            if i == 1:
                for key in ("token_ids", "loss_mask", "origins"):
                    r[key] = r[key][:-2]
            items.append(dict(record=r))
    records = tmp_path / "heldout.json"
    records.write_text(json.dumps(items))
    output = tmp_path / "evaluation"
    result = prepare(path, records, P.J.file_sha(records), output)
    for g in result["groups"]:
        assert json.loads((output / g["directory"] / "meta.json").read_text())["dtype"] == "uint32"
        tokens = np.fromfile(output / g["directory"] / "valid.bin", "<u4")
        mask = np.fromfile(output / g["directory"] / "valid.mask.bin", np.uint8)
        rows = [x["record"] for x in items if x["record"]["family"] == g["family"]]
        assert len(tokens) == g["eval_tokens"] + 1
        assert sum(mask) == g["supervised_tokens"]
        for i, row in enumerate(rows):
            start, n = i * g["seq"], len(row["token_ids"])
            assert tokens[start:start+n].tolist() == row["token_ids"]
            assert mask[start:start+n].tolist() == row["loss_mask"]
            assert mask[start+g["seq"]] == 0  # no cross-document supervised target
            assert not any(mask[start+n:start+g["seq"]])


def test_gate_rejects_any_family_regression_even_with_macro_gain():
    config = dict(groups=[dict(family=x) for x in ("language", "actors", "skills")],
                  max_family_regression_ppm=0, minimum_macro_gain_ppm=100)
    base = {x: dict(loss_sum_q16=10000, tokens=10) for x in ("language", "actors", "skills")}
    improved = {x: dict(loss_sum_q16=9000, tokens=10) for x in base}
    assert decide(base, improved, config)["approved"]
    assert not decide(base, base, config)["approved"]
    improved["actors"]["loss_sum_q16"] = 10001
    decision = decide(base, improved, config)
    assert not decision["approved"] and decision["macro_gain_passed"]
    assert decision["regressed_families"] == ["actors"]
    improved["actors"]["tokens"] = 9
    with pytest.raises(ValueError, match="token counts"):
        decide(base, improved, config)
