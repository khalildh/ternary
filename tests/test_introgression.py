"""Protected memory must compete for the existing field budget."""
import numpy as np
import pytest

from scripts.research.field_cpu.audit import STATE
from scripts.research.field_cpu.introgression import CAPACITY, MAX_SEEN, pack, select, unpack


def state(seen):
    data = np.zeros(1, STATE)
    data["seen"] = seen
    layer = data["layers"]
    layer["mass"][:, :, 0] = seen - 33
    layer["sums"][:, :, 0, ::2] = (seen - 33) * (2**20 - 1)
    layer["sums"][:, :, 0, 1::2] = -(seen - 33) * (2**20 - 1)
    layer["raw"][:, :, 1, ::2] = 2**20 - 1
    layer["raw"][:, :, 1, 1::2] = -(2**20 - 1)
    return data.tobytes()


def test_frozen_budget_and_recovery():
    data = state(MAX_SEEN)
    ids = np.broadcast_to(np.int32(177146), MAX_SEEN)
    frozen = pack(data, ids, range(CAPACITY))
    assert len(frozen) == len(data) == 4203272
    assert unpack(frozen) == data
    with pytest.raises(ValueError):
        unpack(data)
    with pytest.raises(ValueError):
        pack(data, ids, range(CAPACITY+1))
    with pytest.raises(ValueError):
        pack(data, ids, [MAX_SEEN-31])


def test_repetition_across_boundaries():
    ids = np.arange(1024, dtype=np.int32)
    for end in (128, 271, 519, 1024):
        ids[end-10:end] = ids[end-24:end-14]
    assert select(ids) == [96, 239, 487, 992]
    assert select(ids, capacity=2, chunk=128) == [487, 992]
    assert select(ids[:127]) == [95]  # shorter repeat visible at this cutoff
    assert select(np.zeros(20000, dtype=np.int32)) == []
    assert select(np.arange(20000, dtype=np.int32)) == []


def test_select_is_independent_of_batching():
    rng = np.random.default_rng(13)
    ids = rng.integers(0, 90, size=10000, dtype=np.int32)
    for i in range(22, 9950, 52):
        ids[i+16:i+27] = ids[i:i+11]
    expected = select(ids, capacity=80)
    assert len(expected) == 80
    for size in (23, 64, 128, 1024):
        assert select(ids, capacity=80, chunk=size) == expected


def test_model_overlay(tmp_path):
    """A frozen reader needs only its weights, protected snapshot and question."""
    import os
    from pathlib import Path
    import subprocess
    from scripts.research.field_cpu.pilot import encode, tokenizer

    folder = os.environ.get("TERN_PROTECTED_BIN")
    model = os.environ.get("TERN_FIELD_MODEL")
    if not folder or not model:
        pytest.skip("set TERN_PROTECTED_BIN and TERN_FIELD_MODEL")
    model = Path(model)
    tok = tokenizer(model)
    phrase = "The secret passkey for Orange Garden is 69738."
    donor = encode(tok, phrase+" Remember it. "+phrase)
    assert len(donor) >= 32
    ids = np.zeros(128, dtype="<i4")
    ids[:32] = donor[:32]
    snapshot = tmp_path / "frozen"
    snapshot.write_bytes(pack(state(128), ids, [0]))
    query = encode(tok, "\nWhat is the secret passkey for Orange Garden? The secret passkey for Orange Garden is")
    questions = tmp_path / "questions"
    questions.write_text((",".join(map(str, query))+"\n")*2)
    from scripts.research.field_cpu.pilot import MODEL, checked
    binary = tmp_path / "model.bin"
    binary.write_bytes(checked(b"".join((model / f"model.{i:03}.gz").read_bytes() for i in range(6)), MODEL))
    env = dict(os.environ, LD_LIBRARY_PATH=folder+":"+os.environ.get("LD_LIBRARY_PATH", ""), OMP_NUM_THREADS="1")
    lines = subprocess.check_output([Path(folder)/"protected", binary, snapshot, questions, "overlay"],
                                    cwd=tmp_path, env=env, text=True, timeout=90).splitlines()
    assert len(lines) == 2 and lines[0] == lines[1] and lines[0].startswith("128 0 ")
    assert snapshot.read_bytes() == pack(state(128), ids, [0])


def test_world_snapshot_preserves_packed_state():
    from scripts.research.field_cpu import world_snapshot as snapshot
    original = state(4096)
    data = pack(original, np.arange(4096, dtype=np.int32), range(CAPACITY))
    world = "12"*32
    memory = snapshot.read(data, world)
    assert np.all(memory == -2)
    memory[::2] = 30
    updated = snapshot.write(data, world, memory)
    assert len(updated) == len(data)
    assert unpack(updated) == original
    assert np.array_equal(snapshot.read(updated, world), memory)
    with pytest.raises(ValueError):
        snapshot.read(updated, "ab"*32)
    bad = bytearray(updated)
    next(snapshot.tails(bad))[100] ^= 1
    with pytest.raises(ValueError):
        snapshot.read(bad, world)


def test_named_schemas_share_snapshot():
    from scripts.research.field_cpu import schema_memory as schemas, world_snapshot as numeric
    from tfs.relational_world import compile_task, fit, solve

    original = state(4096)
    packed = pack(original, np.arange(4096, dtype=np.int32), range(CAPACITY))
    key = "ab"*32
    memory = numeric.read(packed, key)
    memory[-1] = 17
    model = fit([dict(before=["lost a"], action="find a", after=["found a"])])
    saved = schemas.store(numeric.write(packed, key, memory), "one", model)
    assert np.array_equal(numeric.read(saved, key), memory)
    saved = schemas.store(saved, "two", model)
    memory[0] = 15
    saved = numeric.write(saved, key, memory)
    assert len(saved) == len(packed) and unpack(saved) == original
    assert schemas.load(saved) == {"one": model, "two": model}
    task = dict(initial=["lost b"], actions=["find b"], require=["found b"])
    assert solve(compile_task(schemas.load(saved)["one"], task))["plan"] == ["find b"]
    with pytest.raises(ValueError, match="full"):
        schemas.store(saved, "x"*25000, model)
    bad = bytearray(saved)
    next(schemas.regions(bad))[20] ^= 1
    with pytest.raises(ValueError, match="damaged"):
        schemas.load(bad)


def test_table_alias_memory_after_repack():
    import gzip
    import shutil
    from scripts.research.field_cpu import schema_memory
    from scripts.research.field_cpu.table_dialogue import session
    from scripts.research.field_cpu.table_transfer import build, load
    from tempfile import TemporaryDirectory

    if not all(shutil.which(t) for t in ("gzip", "xz", "bzip2", "cut", "grep")):
        pytest.skip("requires command-line tools")
    with TemporaryDirectory() as tmp:
        from pathlib import Path
        path = Path(tmp)/"model"
        build(path)
        models = load(path)
    original = state(4096)
    packed = pack(original, np.arange(4096, dtype=np.int32), range(CAPACITY))
    packed = schema_memory.store(packed, "existing", {"retained": True})
    data = gzip.compress(b"team,time,cost\nA,1,1\nB,5,7\n")
    dialogue, key = session(models, data, packed)
    dialogue.teach("latency", "min", 1)
    updated = schema_memory.store(packed, key, dialogue.aliases)
    restored, key2 = session(models, data, updated)
    assert key == key2
    assert restored.teach("latency", "max", 5) == ["time"]
    assert restored.ask("total latency")["result"] == "6"
    assert schema_memory.load(updated)["existing"] == {"retained": True}
    assert len(updated) == len(packed) and unpack(updated) == original
    other, other_key = session(models, gzip.compress(b"region,time\nA,3\n"), updated)
    assert other_key != key and not other.aliases
