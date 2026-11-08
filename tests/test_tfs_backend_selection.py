"""Selecting native model decode must not silently discard compiled skills."""
import pytest

from chat import engine


@pytest.mark.parametrize("marker", ["tools.json", "tfs/meta.npy"])
@pytest.mark.parametrize("kind", ["compiled", "interp", "mlx"])
def test_unsupported_skill_backend_fails_explicitly(tmp_path, monkeypatch, marker, kind):
    p = tmp_path / marker
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{}")
    monkeypatch.setattr(engine, "is_hybrid", lambda _: True)
    with pytest.raises(NotImplementedError, match="does not yet execute"):
        engine.open_backend(kind, str(tmp_path))
