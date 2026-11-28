import shutil

import pytest

from crowd import agent_package as P
from scripts.webgpu_train.dependencies import verify


def test_logical_dependencies_survive_relocation_and_reject_tampering(tmp_path):
    original = tmp_path / "original"
    source = original / "source"
    campaign = original / "campaign"
    source.mkdir(parents=True)
    campaign.mkdir()
    (source / "judge.py").write_text("pinned source")
    (campaign / "trainer").write_bytes(b"native trainer")
    pins = {"source/judge.py": P.J.file_sha(source / "judge.py"),
            "campaign/trainer": P.J.file_sha(campaign / "trainer")}
    moved = tmp_path / "moved"
    shutil.move(original, moved)
    verify(pins, moved / "campaign", moved / "source")
    (moved / "source/judge.py").write_text("different source")
    with pytest.raises(ValueError, match="dependency changed"):
        verify(pins, moved / "campaign", moved / "source")


@pytest.mark.parametrize("name", ["/source/x", "source/../x", "source/x/../../x", "unknown/x", "source\\x"])
def test_dependency_paths_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError, match="dependency path"):
        verify({name: "a" * 64}, tmp_path, tmp_path)


def test_dependency_symlink_cannot_escape(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"external")
    (root / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        verify({"source/link": P.J.file_sha(outside)}, tmp_path, root)
