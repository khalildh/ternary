"""The chat.<module> shims of the modules moved to lens/ (docs/organization.md, step 9): importing the old path gives
the lens module itself (so attributes set on either are one), and `python -m chat.<module>` runs it."""

import importlib
import subprocess
import sys

import pytest

from ternary.paths import ROOT

MOVED = ["attribution", "dla", "neurons", "neuron_graph", "tuned_lens", "patching", "head_survey", "sinks",
         "dictionaries", "explain", "nla", "nla_train", "inspector", "mcp_server", "weak", "develop", "numerics"]


@pytest.mark.parametrize("name", MOVED)
def test_import_is_the_lens_module(name):
    old = importlib.import_module(f"chat.{name}")
    assert old is importlib.import_module(f"lens.{name}")
    exec(f"from chat import {name} as m", g := {})
    assert g["m"] is old


@pytest.mark.parametrize("name", ["dictionaries", "mcp_server", "tuned_lens"])
def test_python_m_old_path(name):
    r = subprocess.run([sys.executable, "-m", f"chat.{name}", "--help"], cwd=ROOT, capture_output=True, text=True,
                       timeout=120)
    new = subprocess.run([sys.executable, "-m", f"lens.{name}", "--help"], cwd=ROOT, capture_output=True, text=True,
                         timeout=120)
    assert r.returncode == 0 and new.returncode == 0, r.stderr + new.stderr
    assert r.stdout == new.stdout and "usage:" in r.stdout
