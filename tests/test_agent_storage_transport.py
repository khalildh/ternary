"""Checkpoint streaming retains the coordinator's exact delta wire format."""
from pathlib import Path
import shutil
import subprocess
import pytest


def _run_node(script, timeout):
    node=shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    result=subprocess.run([node,str(Path(__file__).with_name(script))],
                          capture_output=True,text=True,timeout=timeout)
    assert result.returncode==0,result.stderr
    assert "PASS:" in result.stdout


def test_streamed_delta_transport():
    _run_node("storage_transport_check.js", 60)


def test_donor_download_progress():
    _run_node("donor_download_progress_check.js", 30)
