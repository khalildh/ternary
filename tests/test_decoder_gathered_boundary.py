"""Reject a trainer-global gathered head before creating a decoder context."""
import os
from pathlib import Path
import subprocess
import sys


def test_decoder_rejects_gathered_head_before_allocation(tmp_path):
    root = Path(__file__).resolve().parents[1]
    src = tmp_path / "reject_gathered.tern"
    src.write_text('''import hybrid_int_model as HM
import hybrid_int_decode as Dec
let c = HM.cfg_of(tensor([64,32,2,2,6,4,1,16,127,0,32,4], "int64"))
HM.use_gathered()
let d = Dec.new(c, HM.params([], []), 1, 16, true)
panic("gathered decoder was accepted")
''')
    env = dict(os.environ, TERN_PATH=str(root / "examples"), TERN_DEVICE="cpu", TERN_NO_GPU="1")
    result = subprocess.run([sys.executable, "-m", "tern", str(src)], cwd=root, env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert "decoder requires full vocabulary logits; gathered training head is enabled" in result.stderr
