import subprocess
import sys

import pytest

from scripts.webgpu_train.campaign_control import stop_owned
from scripts.webgpu_train.campaign_round import atomic, identity


def test_stop_requires_identity_and_expected_command_then_stops_only_owned_child(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "campaign-control-test"], start_new_session=True)
    path = tmp_path / "child.json"
    try:
        birth = identity(child.pid)
        atomic(path, dict(pid=child.pid, identity="a different process birth"))
        assert not stop_owned(path, "campaign-control-test")
        assert child.poll() is None
        atomic(path, dict(pid=child.pid, identity=birth))
        with pytest.raises(ValueError, match="expected campaign component"):
            stop_owned(path, "not-the-owned-command")
        assert child.poll() is None
        assert stop_owned(path, "campaign-control-test", group=True)
        child.wait(timeout=5)
    finally:
        if child.poll() is None: child.kill(); child.wait(timeout=5)
