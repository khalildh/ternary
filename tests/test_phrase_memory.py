import hashlib

import pytest

from tfs.phrase_memory import CAPACITY, Memory, pattern
from tfs.table_dialogue import Dialogue
from tfs.table_query import train


def test_explicit_confirmation_and_slot_transfer():
    d = Dialogue(train(), [["source", "sales", "cost"], ["east", "3", "7"], ["west", "2", "5"]])
    phrase = 'How high did sales get for "east"?'
    assert "abstained" in d.ask_or_clarify(phrase)
    d.specify("sales", "max", "east")
    assert d.phrases.export() == {}
    assert "abstained" in d.ask_or_clarify(phrase)
    for field, value in (("cost", "east"), ("sales", "west")):
        with pytest.raises(ValueError, match="changed"):
            d.specify(field, "max", value, remember=True)
    d.specify("sales", "max", "east", remember=True)
    saved = d.phrases.export()
    assert all(len(digest) == 64 for digest in saved)
    d = Dialogue(train(), [["country", "annual_rain"], ["NZ", "10"], ["UK", "9"]], phrases=saved)
    row = d.ask('How high did annual rain get for "UK"?')
    assert row["confirmed_phrase"] and row["result"] == "9" and row["rows"] == 1
    for changed in ('How high did annual rain get?', 'How high did annual rain get for "NZ" recently?',
                    'How high did annual rain get for "unknown"?', 'How low did annual rain get for "NZ"?'):
        assert "abstained" in d.ask_or_clarify(changed)


def test_conflicts_and_capacity():
    memory = Memory()
    keys = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(CAPACITY+1)]
    for k in keys[:-1]:
        memory.lookup(k, 2)
    before = memory.export()
    assert memory.lookup(keys[0], 2) == 2
    for k in (keys[0], keys[-1]):
        with pytest.raises(ValueError):
            memory.lookup(k, 3)
    assert before == memory.export() == Memory(before).export()


@pytest.mark.parametrize("phrase", ["do not choose cost", "how high did cost and sales get?",
                                    "cost", "cost >= 20", "average cost above 5", 'cost "a" "b"', "rank cost sales"])
def test_invalid_pattern(phrase):
    with pytest.raises(ValueError):
        pattern(["sales", "cost"], phrase)
