"""Crowd training (docs/crowd_training.md): examples/crowd_net.tern, crowd_sim.tern, crowd_tool.tern, crowd_worker.tern
and the coordinator crowd/server.py.

- The simulation prints the same results interpreted and compiled, in every mode.
- A job replayed by the tool gives the same bytes interpreted and compiled (what the coordinator's check relies on);
  a checkpoint's text reads back to the same text; merging one fork in lambda space returns that fork exactly.
- End to end: a coordinator, two honest workers and a lazy one (returns the checkpoint untrained) over HTTP: the
  training finishes, the honest workers' results are accepted and the lazy worker is caught and banned.

MNIST is replaced by a small synthetic set (random int8 images, labels from a fixed random linear map) so the test
needs no data.
"""

import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

EX = ROOT / "examples"
needs_compiled = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled programs")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("crowd_data")
    rng = np.random.default_rng(0)
    proj = rng.standard_normal((784, 10))
    for name, n in (("tr", 600), ("te", 200)):
        x = rng.integers(0, 128, (n, 784)).astype(np.int8)
        np.save(d / f"x{name}.npy", x)
        np.save(d / f"y{name}.npy", np.argmax(x.astype(np.float64) @ proj, 1).astype(np.int64))
    return d


def interp(prog, *args):
    p = subprocess.run([sys.executable, "-m", "tern", str(EX / prog), *map(str, args)], capture_output=True,
                       text=True, cwd=ROOT, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def compiled(tmp, prog):
    exe = tmp / prog.replace(".tern", "")
    if not exe.exists():
        build((EX / prog).read_text(), str(exe), EX / prog)
    return exe


def run(exe, *args):
    p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def result_line(out):
    line = [l for l in out.splitlines() if l.startswith("RESULT")][0]
    return line[:line.index(" secs=")]


@needs_compiled
@pytest.mark.parametrize("mode,frac", [("lam", 5), ("trit", 0), ("sync", 5), ("single", 0)])
def test_sim_interpreted_equals_compiled(tmp_path, data, mode, frac):
    args = (mode, 2, 3, frac, 12, 150, 1, 1, 16, data, 2)
    a = interp("crowd_sim.tern", *args)
    b = run(compiled(tmp_path, "crowd_sim.tern"), *args)
    assert a.splitlines()[:-1] == b.splitlines()[:-1]
    assert result_line(a) == result_line(b)


@needs_compiled
@pytest.mark.parametrize("frac", [0, 5])
def test_tool_replay_roundtrip_and_merge(tmp_path, data, frac):
    tool = compiled(tmp_path, "crowd_tool.tern")
    c0 = tmp_path / "c0.txt"
    run(tool, "init", 2, 16, 32, frac, 3, c0)
    job = tmp_path / "job.txt"
    job.write_text("job 0-0\nround 0\nsteps 4\ndseed 11\nuseed 12\nt0 0\ntotal 40\n")
    r1, r2 = tmp_path / "r1.txt", tmp_path / "r2.txt"
    run(tool, "replay", c0, job, data, r1)
    interp("crowd_tool.tern", "replay", c0, job, data, r2)
    assert r1.read_bytes() == r2.read_bytes()
    assert r1.read_bytes() != c0.read_bytes()
    # one fork merged alone is itself (lambda space), and the text reads back to itself
    m = tmp_path / "m.txt"
    run(tool, "merge", "lam", 100, c0, m, r1)
    assert m.read_bytes() == r1.read_bytes()
    # two different forks: a different checkpoint that passes the format check
    job.write_text("steps 4\ndseed 21\nuseed 22\nt0 0\ntotal 40\n")
    run(tool, "replay", c0, job, data, r2)
    for mode in ("lam", "trit"):
        run(tool, "merge", mode, 100, c0, m, r1, r2)
        assert run(tool, "check", c0, m).strip() == "ok"
        assert m.read_bytes() not in (r1.read_bytes(), r2.read_bytes())
    out = run(tool, "eval", m, data).split()
    assert out[0] == "test" and out[2] == "200"


@needs_compiled
def test_tool_check_rejects_garbage(tmp_path, data):
    tool = compiled(tmp_path, "crowd_tool.tern")
    c0 = tmp_path / "c0.txt"
    run(tool, "init", 1, 8, 16, 5, 3, c0)
    bad = tmp_path / "bad.txt"
    lines = c0.read_text().split("\n")
    lines[2] = lines[2][:-1] + "7"            # a trit byte out of range
    bad.write_text("\n".join(lines))
    p = subprocess.run([str(tool), "check", c0, bad], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode != 0


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode()


@needs_compiled
def test_end_to_end(tmp_path, data, monkeypatch):
    from crowd import server

    worker = compiled(tmp_path, "crowd_worker.tern")
    monkeypatch.setattr(server, "BUILD", str(tmp_path))
    port = free_port()
    a = ["--port", str(port), "--workers-per-round", "2", "--local", "3", "--rounds", "3", "--layers", "1",
         "--hidden", "16", "--batch", "32", "--dir", str(tmp_path / "srv"), "--data", str(data)]
    co = server.Coordinator(server.parse_args(a))
    httpd = server.ThreadingHTTPServer(("127.0.0.1", port), server.make_handler(co))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        # the lazy worker takes a job first and returns the checkpoint as it got it
        job = get(f"{base}/api/job?worker=lazy")
        fields = dict(l.split(" ", 1) for l in job.strip().split("\n"))
        ck = get(base + fields["ckpt"])
        req = urllib.request.Request(f"{base}/api/result?worker=lazy&job={fields['job']}", data=ck.encode(),
                                     method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.read().decode().startswith("rejected")
        procs = [subprocess.Popen([str(worker), base, name, str(data)], cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for name in ("alice", "bob")]
        for p in procs:
            out, err = p.communicate(timeout=300)
            assert p.returncode == 0, err[-2000:]
            assert "training is finished" in out
        st = json.loads(get(f"{base}/api/status"))
        assert st["done"] and st["round"] == 3 and len(st["history"]) == 4
        assert st["workers"]["lazy"]["banned"]
        assert st["workers"]["alice"]["jobs"] + st["workers"]["bob"]["jobs"] >= 6
        assert st["workers"]["alice"]["rejected"] == st["workers"]["bob"]["rejected"] == 0
        assert get(f"{base}/api/job?worker=alice").startswith("done")
        assert "Crowd training" in get(base + "/")
    finally:
        httpd.shutdown()

