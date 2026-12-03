"""Cross-language admission for exact recomputation, without extra trainer authority."""
import json
import shutil
import subprocess

import pytest

from crowd import agent_package as A
from test_agent_package import package, dataset  # noqa: F401


@pytest.mark.parametrize("opts,valid", [
    ("attn=recompute attn_chunk=32 layer_recompute=1", True),
    ("attn=stored attn_chunk=0 layer_recompute=0", True),
    ("attn=fast", False), ("attn_chunk=32769", False),
    ("layer_recompute=2", False), ("attn_chunk=-1", False),
    ("attn=recompute attn=stored", False), ("from=/untrusted", False),
])
def test_memory_options_match_python_and_browser(package, tmp_path, monkeypatch, opts, valid):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    p, m = package
    d, ch = dataset(tmp_path, m)
    monkeypatch.setattr(A, "_check_native_roles", lambda *_: None)
    args = dict(job_id="memory-options", steps=1, seq=4, seed=3, expires_at=1000,
                curriculum_sha256=ch, opts=opts)
    if valid:
        job = A.make_job(p, d, **args)
        assert job["opts"] == opts
    else:
        with pytest.raises(ValueError):
            A.make_job(p, d, **args)
    script = """
const A = require('./crowd/static/agent_package.js');
try { const args=A.trainingArgs(JSON.parse(process.argv[1]),{run:'/run',state:'/state',data:'/data'});
console.log(JSON.stringify({valid:true,args})); }
catch(e) { console.log(JSON.stringify({valid:false})); }
"""
    result = subprocess.run([node, "-e", script, json.dumps(args)], cwd=A.J.ROOT,
                            capture_output=True, text=True, check=True, timeout=20)
    got = json.loads(result.stdout)
    assert got["valid"] is valid
    if valid:
        assert got["args"] == ["train", "/run"] + A.J.job_args("/state", "/data", 1, 4, 3, opts)
