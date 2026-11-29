"""Checkpoint streaming retains the coordinator's exact delta wire format."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_streamed_delta_transport():
    node=shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    result=subprocess.run([node,str(Path(__file__).with_name("storage_transport_check.js"))],
                          capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    assert "PASS:" in result.stdout
