"""Check generation source roles and EOS handling without a model fixture."""
from pathlib import Path
import os
import subprocess
import sys


def test_prefix_sample_source_and_owned_end(tmp_path):
    root = Path(__file__).resolve().parents[1]
    program = (root / 'examples/skill_session2_generate.tern').read_text()
    kernels = program[program.index('gpu kernel prepare('):program.index('gpu kernel record(')]
    check = kernels + '''
let prefix = tensor([0,2,4], "int64")
let sampled = tensor([17], "int64")
let control = tensor([0], "int64")
let token = zeros("int64", [1])
let role = zeros("int64", [1])
let outer = zeros("int64", [1])
for p in 0..5 {
    if p == 4 { sampled[0] = 18; control[0] = 1 }
    launch(prepare, 1, prefix, sampled, control, token, role, outer, p, 3)
    if p == 0 { assert(token[0] == 0 & role[0] == 0 & outer[0] == 1, "MODEL BOS") }
    if p == 1 { assert(token[0] == 2 & role[0] == 1 & outer[0] == 0, "opaque user") }
    if p == 2 { assert(token[0] == 4 & role[0] == 1 & outer[0] == 0, "opaque role marker") }
    if p == 3 { assert(token[0] == 17 & role[0] == 0 & outer[0] == 1, "actual MODEL sample") }
    if p == 4 { assert(token[0] == 18 & role[0] == 1 & outer[0] == 1, "actual forced sample") }
}
let owner = tensor([-1], "int64")
let stopped = zeros("int64", [1])
for t in [0,1,2,3,4,5,17] {
    token[0] = t
    for r in [0,1] {
        role[0] = r
        for o in [-1,3] {
            owner[0] = o
            stopped[0] = 0
            launch(stop, 1, token, role, owner, stopped)
            let expected = 0
            if r == 0 & o < 0 & t <= 4 { expected = 1 }
            assert(stopped[0] == expected, "forced or owned END must not stop")
        }
    }
}
print("source and EOS exact")
'''
    # One statement per line in Tern, including test setup.
    check = check.replace('; ', '\n')
    path = tmp_path / 'control.tern'
    path.write_text(check)
    result = subprocess.run([sys.executable, '-m', 'tern', str(path)], cwd=root,
        env={**os.environ, 'TERN_DEVICE': 'cpu', 'TERN_NO_GPU': '1'},
        capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'source and EOS exact'
