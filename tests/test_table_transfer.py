import gzip
import shutil

import pytest

from scripts.research.field_cpu.table_transfer import answer, build, load
from tfs.table_query import query, train


@pytest.fixture(scope="module")
def model():
    return train()


def test_signed_decimal_reductions(model):
    table = (["region", "net", "net_loss"], [["E", "4", "-8.50"], ["W", "6", "9"], ["E", "7", "-4"]])
    for op, expected in (("highest", "-4"), ("lowest", "-8.5"), ("combined", "-12.5"), ("average", "-6.25")):
        result = query(model, *table, f'{op} net loss for "E"')
        assert result["field"] == "net_loss" and result["result"] == expected and result["rows"] == 2


@pytest.mark.parametrize("text", ["what is net", "median net", "maximum net and loss",
                                  "min net", "total net > 5", 'mean net for "Q"', 'mean net for "E"',
                                  'mean net for "E', "lowest net loss", "highest net where"])
def test_abstention(model, text):
    with pytest.raises(ValueError):
        query(model, ["region", "net", "loss", "code"], [["E", "4", "5", "E"]], text)


@pytest.mark.parametrize("bad", ["NaN", "inf", "rupees", "1e80", "200000000000"])
def test_numeric_limits(model, bad):
    with pytest.raises(ValueError):
        query(model, ["cost"], [[bad]], "total cost")


def test_end_to_end(tmp_path):
    if not all(shutil.which(t) for t in ["gzip", "xz", "bzip2", "grep", "cut"]):
        pytest.skip("requires GNU command fixtures")
    build(tmp_path / "model")
    models = load(tmp_path / "model")
    blob = gzip.compress(b"team|wait_time\nalpha|17\nbeta|32\nalpha|11\n")
    row = answer(models, blob, 'what is the mean wait time for "alpha"?')
    assert row["rows"] == 2 and row["result"] == "14"
    assert row["codec"] == "gzip" and row["delimiter"] == "|"
    with pytest.raises(ValueError, match="format"):
        answer(models, b"not compressed", "highest wait time")
