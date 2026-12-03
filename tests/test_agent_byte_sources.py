"""Storage-backed donor verification uses bounded reads and unchanged identities."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_storage_byte_sources():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    result = subprocess.run([node, str(Path(__file__).with_name("byte_sources_check.js"))],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "PASS:" in result.stdout
