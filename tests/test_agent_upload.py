import hashlib

import pytest

from crowd.agent_upload import ChunkUpload


def sha(data):
    return hashlib.sha256(data).hexdigest()


def test_chunks_are_bounded_authenticated_ordered_and_idempotent(tmp_path):
    u = ChunkUpload(tmp_path / "upload", chunk_bytes=4, max_bytes=10)
    data = b"0123456789"
    with pytest.raises(ValueError, match="ticket"):
        u.put("wrong", 0, 10, sha(data[:4]), data[:4])
    with pytest.raises(ValueError, match="incomplete"):
        u.finish(u.ticket, sha(data))
    with pytest.raises(ValueError, match="budget"):
        u.put(u.ticket, 0, 11, sha(data[:4]), data[:4])
    with pytest.raises(ValueError, match="order"):
        u.put(u.ticket, 4, 10, sha(data[4:8]), data[4:8])
    assert not u.path.exists()
    assert u.put(u.ticket, 0, 10, sha(data[:4]), data[:4]) == 4
    assert u.put(u.ticket, 0, 10, sha(data[:4]), data[:4]) == 4
    with pytest.raises(ValueError, match="retried chunk"):
        u.put(u.ticket, 0, 10, sha(b"xxxx"), b"xxxx")
    with pytest.raises(ValueError, match="size changed"):
        u.put(u.ticket, 4, 9, sha(data[4:8]), data[4:8])
    assert u.put(u.ticket, 4, 10, sha(data[4:8]), data[4:8]) == 8
    assert u.put(u.ticket, 8, 10, sha(data[8:]), data[8:]) == 10
    assert u.path.read_bytes() == u.finish(u.ticket, sha(data)) == data
    u.path.write_bytes(b"changed!!!")
    with pytest.raises(ValueError, match="reassembled"):
        u.finish(u.ticket, sha(data))
    u.clear()
    assert not u.path.exists()
