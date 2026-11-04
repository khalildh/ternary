"""Crowd training (docs/crowd_training.md): examples/crowd_net.tern, crowd_sim.tern, crowd_tool.tern, crowd_worker.tern
and the coordinator crowd/server.py.

- The simulation prints the same results interpreted and compiled, in every mode.
- A job replayed by the tool gives the same bytes interpreted and compiled (what the coordinator's check relies on);
  a checkpoint's text reads back to the same text; merging one fork in lambda space returns that fork exactly.
- Merging by groups (sums per group, added, then finished: what sub-coordinators would do) gives the same bytes as
  one merge of all forks.
- tern/std/sha256.tern matches FIPS 180-4 / hashlib (tests/sha256_std_test.tern, interpreted and compiled).
- The torrent of a checkpoint: bencode round trip, pieces that hash the served bytes, the web seed URL; the
  coordinator serves byte ranges (what web seeds fetch).
- End to end: a coordinator (merging in groups), two honest workers and a lazy one (returns the checkpoint
  untrained) over HTTP: the training finishes, the honest workers' results are accepted and the lazy worker is
  caught and banned. One worker reads round 0 from a torrent folder (a correct file), the other finds a corrupted
  one there and falls back to HTTP.
- In a browser (headless Chromium through Node's playwright): the /train page trains with the tool compiled to
  WebAssembly, and the coordinator verifies its results by native replay.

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
@pytest.mark.parametrize("mode", ["lam", "trit"])
def test_grouped_merge_equals_central(tmp_path, data, mode):
    tool = compiled(tmp_path, "crowd_tool.tern")
    c0 = tmp_path / "c0.txt"
    run(tool, "init", 2, 16, 32, 5, 3, c0)
    rs = []
    for k in range(5):
        job = tmp_path / f"j{k}.txt"
        job.write_text(f"steps 3\ndseed {11 * k + 1}\nuseed {13 * k + 2}\nt0 0\ntotal 30\n")
        rs.append(tmp_path / f"r{k}.txt")
        run(tool, "replay", c0, job, data, rs[-1])
    central = tmp_path / "central.txt"
    run(tool, "merge", mode, 100, c0, central, *rs)
    a, b, c = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt"
    run(tool, "sums", a, rs[0], rs[1])
    run(tool, "sums", b, rs[2])
    run(tool, "sums", c, rs[3], rs[4])
    ab, abc = tmp_path / "ab.txt", tmp_path / "abc.txt"
    run(tool, "addsums", ab, a, b)
    run(tool, "addsums", abc, ab, c)
    grouped = tmp_path / "grouped.txt"
    run(tool, "finish", mode, 100, c0, grouped, abc)
    assert grouped.read_bytes() == central.read_bytes()


@pytest.mark.parametrize("mode", [None, "--compiled"])
def test_sha256_std(mode):
    if mode and not target.RUNS_COMPILED:
        pytest.skip("needs a target that runs compiled programs")
    r = subprocess.run([sys.executable, "-m", "tern.test", *filter(None, [mode]), "tests/sha256_std_test.tern"],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "5 passed, 0 failed" in r.stdout


def test_bencode_roundtrip():
    from crowd import torrent

    x = {"a": [1, -2, b"xy", {"k": "v"}], "b": 0}
    assert torrent.bdecode(torrent.bencode(x)) == {b"a": [1, -2, b"xy", {b"k": b"v"}], b"b": 0}
    meta, ih = torrent.make(b"z" * 70000, "f.txt", "http://h/ckpt/0", ["ws://t"])
    t = torrent.bdecode(meta)
    assert t[b"url-list"] == [b"http://h/ckpt/0"] and len(t[b"info"][b"pieces"]) == 40 and len(ih) == 40
    assert "ws=http%3A%2F%2Fh%2Fckpt%2F0" in torrent.magnet(ih, "f.txt", "http://h/ckpt/0", "http://h/torrent/0", [])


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
         "--hidden", "16", "--batch", "32", "--dir", str(tmp_path / "srv"), "--data", str(data),
         "--group-size", "1", "--trackers", ""]
    co = server.Coordinator(server.parse_args(a))
    import secrets
    assert isinstance(co.verify_rng, secrets.SystemRandom) and co.a.probation == 2   # (the replay draw: not from --seed)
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
        # the torrent and the web seed's byte ranges
        import hashlib
        from crowd import torrent
        raw = urllib.request.urlopen(f"{base}/ckpt/0", timeout=30).read()
        t = torrent.bdecode(urllib.request.urlopen(f"{base}/torrent/0", timeout=30).read())
        P = t[b"info"][b"piece length"]
        assert t[b"info"][b"length"] == len(raw) and t[b"url-list"] == [f"{base}/ckpt/0".encode()]
        assert b"".join(hashlib.sha1(raw[i:i + P]).digest() for i in range(0, len(raw), P)) == t[b"info"][b"pieces"]
        req = urllib.request.Request(f"{base}/ckpt/0", headers={"Range": "bytes=10-29"})
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.status == 206 and r.read() == raw[10:30]
        assert fields["sha256"] == hashlib.sha256(raw).hexdigest()
        # torrent folders: alice's holds round 0 as published, bob's a corrupted copy
        for name, body in (("alice", raw), ("bob", raw[:-2] + b"0\n")):
            (tmp_path / name).mkdir()
            (tmp_path / name / "crowd_ckpt_0.txt").write_bytes(body)
        procs = [subprocess.Popen([str(worker), base, name, str(data), "0", str(tmp_path / name)], cwd=ROOT,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for name in ("alice", "bob")]
        outs = {}
        for name, p in zip(("alice", "bob"), procs):
            out, err = p.communicate(timeout=300)
            assert p.returncode == 0, err[-2000:]
            assert "training is finished" in out
            outs[name] = out
        assert "round 0 checkpoint from the torrent folder" in outs["alice"]
        assert "torrent folder" not in outs["bob"]
        st = json.loads(get(f"{base}/api/status"))
        assert st["done"] and st["round"] == 3 and len(st["history"]) == 4
        assert st["workers"]["lazy"]["banned"]
        assert st["workers"]["alice"]["jobs"] + st["workers"]["bob"]["jobs"] >= 6
        assert st["workers"]["alice"]["rejected"] == st["workers"]["bob"]["rejected"] == 0
        assert get(f"{base}/api/job?worker=alice").startswith("done")
        assert "Crowd training" in get(base + "/")
        assert len(st["checkpoints"]) == 4 and st["checkpoints"][0]["round"] == 3
    finally:
        httpd.shutdown()



def _node_playwright():
    """A Node.js with the playwright module and its browser (to drive a page), or None."""
    import shutil
    node = shutil.which("node")
    if not node:
        return None
    r = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, timeout=60)
    return node if r.returncode == 0 else None


@needs_compiled
@pytest.mark.parametrize("bits", [64, 32])
def test_browser_worker(bits, tmp_path, data, monkeypatch):
    """The coordinator's /train page in headless Chromium: the page trains every job with examples/crowd_tool.tern
    compiled to WebAssembly (docs/wasm.md), its big matmuls on WebGPU (SwiftShader here, when Chromium has it), and
    its first results (probation) are verified by native replay, so the browser's bytes are the native tool's.
    bits=32: the page forced onto the 32-bit build (?wasm32=1: what Safari and iPhones get), CPU only."""
    from tests.test_wasm import CHROMIUM_WEBGPU
    from crowd import server
    from tern import wasm

    why = wasm.available()
    if why:
        pytest.skip(f"WebAssembly toolchain: {why}")
    node = _node_playwright()
    if node is None:
        pytest.skip("needs Node.js with playwright (and its Chromium)")
    monkeypatch.setattr(server, "BUILD", str(tmp_path))
    port = free_port()
    a = ["--port", str(port), "--workers-per-round", "2", "--local", "3", "--rounds", "2", "--layers", "1",
         "--hidden", "16", "--batch", "32", "--dir", str(tmp_path / "srv"), "--data", str(data), "--trackers", ""]
    co = server.Coordinator(server.parse_args(a))
    httpd = server.ThreadingHTTPServer(("127.0.0.1", port), server.make_handler(co))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    script = tmp_path / "drive.js"
    script.write_text(f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch({{args: {json.dumps(CHROMIUM_WEBGPU)}}}); const p = await b.newPage();
  await p.goto('http://127.0.0.1:{port}/train?gpu_min=0{"&wasm32=1" if bits == 32 else ""}');  // (every int8 / trit product on the GPU, when there is one)
  await p.fill('#name', 'tab'); await p.click('#start');
  for (let i = 0; i < 240; i++) {{
    await p.waitForTimeout(500);
    if (/finished|error/.test(await p.textContent('#state'))) break;
  }}
  console.log(await p.textContent('#state'));
  console.log(await p.textContent('#device'));
  await b.close();
}})();
""")
    try:
        r = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=300, cwd=ROOT)
        assert "training is finished" in r.stdout, r.stdout + r.stderr
        device = r.stdout.strip().splitlines()[-1]
        assert device.startswith("GPU") or device.startswith("CPU only"), device
        if bits == 32:
            assert "32-bit build" in device, device
        st = json.loads(get(f"http://127.0.0.1:{port}/api/status"))
        assert st["done"] and st["round"] == 2
        w = st["workers"]["tab"]
        assert w["jobs"] == 4 and w["verified"] >= 2 and w["rejected"] == 0
    finally:
        httpd.shutdown()
