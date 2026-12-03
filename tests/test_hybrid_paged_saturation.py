from test_ptrit import compiled, interpret, ROOT


def test_paged_saturation(monkeypatch, tmp_path):
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    source = (ROOT / "tests/hybrid_paged_saturation.tern").read_text()
    expected = ("paged saturation exact\n", 0)
    assert interpret(source) == expected
    assert compiled(source, tmp_path) == expected
