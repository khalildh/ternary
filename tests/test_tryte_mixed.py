"""Mixed byte text / framed native events: no loss-mask provenance inference."""
import os
from pathlib import Path
import subprocess
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
CPU_ENV={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'1'}


@pytest.mark.parametrize('compiled',[False,True])
def test_mixed_codec_and_isolated_actors(compiled):
    command=[sys.executable,'-m','tern.test']
    if compiled:command.append('--compiled')
    command.append('examples/tryte_mixed_test.tern')
    result=subprocess.run(command,cwd=ROOT,
        env=CPU_ENV,
        capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert '1 passed' in result.stdout
