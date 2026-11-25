"""Actual exported skill weights through the native integer Tern circuit engine."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT
from tfs import calc as C
from tfs import circuit as CI
from tfs.native import export_composition, export_net, write_artifact


def run(path, tokens, out, *, binary=None, inputs=None):
    argv = [str(path), str(tokens), str(out), *([str(inputs)] if inputs is not None else [])]
    cmd = [str(binary)] if binary else [sys.executable, "-m", "tern", str(ROOT / "examples/skill_run.tern")]
    r = subprocess.run([*cmd, *argv], cwd=ROOT, capture_output=True, text=True, timeout=90,
                       env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    return r


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    if not target.RUNS_COMPILED or sys.platform != "darwin":
        pytest.skip("native Metal requires macOS")
    if os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("GPU disabled")
    exe = tmp_path_factory.mktemp("native_skill_bin") / "skill_run"
    source = ROOT / "examples/skill_run.tern"
    build(source.read_text(), exe, source)
    return exe


def test_explicit_transition_artifact(tmp_path):
    p = tmp_path / "graph.npy"
    write_artifact(p, wires=5, constants=[(0, 1)], inputs=[1, 2], outputs=[3, 4],
                   operations=[(1, 3, [(1, 1), (2, -1)], [(0, 1)]),
                               (2, 4, [(3, 1)], [(3, 1)])], capacity=3)
    np.save(tmp_path / "tokens.npy", np.zeros(3, np.int64))
    np.save(tmp_path / "inputs.npy", np.array([[5, 2], [-3, 4], [2, 2]], np.int64))
    run(p, tmp_path / "tokens.npy", tmp_path / "out.npy", inputs=tmp_path / "inputs.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), [[3, 9], [-7, 0], [0, 0]])


def test_nontrit_coefficient_rejected(tmp_path):
    with pytest.raises(ValueError, match="trit"):
        write_artifact(tmp_path / "bad.npy", wires=3, constants=[(0, 1)], outputs=[2],
                       operations=[(1, 2, [(1, 2)], [(0, 1)])])


def test_device_input_selects_feature_row(tmp_path):
    p = tmp_path / "graph.npy"
    write_artifact(p, wires=3, feature_wires=[1], features=[[11], [22], [33]],
                   inputs=[0], outputs=[1], token_input=0, capacity=2)
    np.save(tmp_path / "tokens.npy", np.zeros(2, np.int64))
    np.save(tmp_path / "inputs.npy", np.array([[2], [1]], np.int64))
    run(p, tmp_path / "tokens.npy", tmp_path / "out.npy", inputs=tmp_path / "inputs.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), [[33], [22]])


def test_composition_is_executed_as_weights(tmp_path):
    from types import SimpleNamespace
    from tfs import tools as TL
    ts = TL.Toolset.plan(70, ["calc", "json", "fs"])
    for t in ts.tools:
        if TL.mode(t) == "mask":
            t.net = SimpleNamespace(deny_w=list(range(ts.Mk[t.kind].shape[1])), active_w=0)
        else:
            t.net = SimpleNamespace()
    rows, expected = [], []
    for case in range(3):
        fields, outs, masks = [], [], []
        for i, t in enumerate(ts.tools):
            fire = int(case == 1 and TL.mode(t) != "mask")
            token = i + 3
            code = np.array([2 * ((token >> b) & 1) - 1 for b in range(ts.nb)]) * fire
            outs.append((code, fire))
            fields.extend([*code, fire, ts.nb * (1 - fire)])
            if TL.mode(t) == "mask":
                deny = np.zeros(len(t.net.deny_w), np.int64)
                deny[-1] = int(case == 2)
                active = int(case == 2)
                fields.extend([*deny, active])
                masks.append((deny, active))
            else:
                masks.append(None)
        gated = ts.arbitrate(outs)
        code = sum(c for c, _ in gated)
        forced_id = sum(1 << b for b in range(ts.nb) if code[b] > 0)
        denied = -ts.M.copy()
        if not any(f for _, f in outs):
            for t, mask in zip(ts.tools, masks):
                if mask is not None:
                    d, active = mask
                    denied += ts.Mk[t.kind] @ d - ts.U[t.kind] * active
        from tfs.flow import enabled_after
        owner = next((t.kind for t, (_, f) in zip(ts.tools, gated) if f), None)
        expected.append([sum(f for _, f in gated), forced_id, *np.maximum(denied, 0), *enabled_after(ts, owner)])
        rows.append(fields)
    export_composition(ts, tmp_path / "graph.npy", capacity=3)
    np.save(tmp_path / "tokens.npy", np.zeros(3, np.int64))
    np.save(tmp_path / "inputs.npy", np.asarray(rows, np.int64))
    run(tmp_path / "graph.npy", tmp_path / "tokens.npy", tmp_path / "out.npy", inputs=tmp_path / "inputs.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)


def test_native_soft_attention_tie(tmp_path, binary):
    p = tmp_path / "graph.npy"
    write_artifact(p, wires=3, inputs=[1], outputs=[2], capacity=2,
                   heads=[dict(depth=1, hd=1, q=[], k=[], v=[1], o=[2])])
    np.save(tmp_path / "tokens.npy", np.zeros(2, np.int64))
    np.save(tmp_path / "inputs.npy", np.array([[0], [3]], np.int64))
    run(p, tmp_path / "tokens.npy", tmp_path / "out.npy", binary=binary, inputs=tmp_path / "inputs.npy")
    # Actual integer softmax averages two equal keys, then rounds half up.
    # An argmax replacement incorrectly returns0 for the second position.
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), [[0], [2]])


def test_native_calculator_all_wires(tmp_path, binary):
    """8-digit multiplication exceeds float32/float64 exact integer ranges.

    Every wire (including unused/inexact attention reads) is compared, not merely
    the answer. This detects replacing integer softmax with argmax.
    """
    lay = C.Layout(70)
    C.export(tmp_path / "calc", lay, 70 + C.S)
    net = CI.Circuit(tmp_path / "calc", C.features(lay), 70 + C.S)
    tokens = [0, *lay.call(99999999, "mul", 99999999)]
    spec = C.Spec(lay)
    nxt = None
    for t in tokens:
        nxt = spec.feed(t)
    while nxt is not None:
        tokens.append(nxt)
        nxt = spec.feed(nxt)
    expected = net.forward(tokens)["vals"].T
    export_net(net, tmp_path / "graph.npy", capacity=len(tokens), all_wires=True)
    np.save(tmp_path / "tokens.npy", np.array(tokens, np.int64))
    r = run(tmp_path / "graph.npy", tmp_path / "tokens.npy", tmp_path / "out.npy", binary=binary)
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)
    assert "gpu" in r.stderr.lower() or "metal" in r.stderr.lower(), r.stderr


def test_native_context_and_opaque_clock(tmp_path, monkeypatch):
    if sys.platform != "darwin" or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal requires macOS")
    p = tmp_path / "graph.npy"
    write_artifact(p, wires=3, feature_wires=[1], features=[[11], [22], [33]],
                   inputs=[0], outputs=[2], token_input=0, capacity=4,
                   heads=[dict(depth=1, hd=1, q=[], k=[], v=[1], o=[2])])
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    prog = ROOT / "tests/skill_context.tern"
    binary = tmp_path / "contexts"
    build(prog.read_text(), binary, prog)
    r = subprocess.run([str(binary), str(p)], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "TERN_DEVICE": "gpu"}, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "opaque clock gating" in r.stdout


def test_native_virtual_file_projection_and_attention(tmp_path, monkeypatch):
    if sys.platform != "darwin" or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal requires macOS")
    from tfs import net as N, disk
    from tfs.native import export_virtual_projector
    N.export(tmp_path / "fs", 70)
    net = N.Net(tmp_path / "fs")
    text = [2, 3, 4]
    entries = disk.virtual_block(net, 0, text)
    lay = net.lay
    tokens = [0, lay.WRITE, 1, lay.MOUNT, lay.END, lay.new(0), lay.READ, 1, lay.END,
              lay.DATA, *text, lay.DONE]
    expected = net.forward(tokens, virtual=entries)["vals"].T
    export_net(net, tmp_path / "graph.npy", capacity=len(tokens), all_wires=True, virtual_capacity=8)
    meta = export_virtual_projector(net, tmp_path / "projector.npy")
    np.save(tmp_path / "rows.npy", np.array([[token,pos] for pos,token in entries], np.int64))
    np.save(tmp_path / "maps.npy", np.array([[m['head'],0,m['key_offset'],m['value_offset'],0]
                                            for m in meta['head_map']], np.int64))
    np.save(tmp_path / "tokens.npy", np.array(tokens, np.int64))
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    prog = ROOT / "tests/skill_pages.tern"
    binary = tmp_path / "pages"
    build(prog.read_text(), binary, prog)
    r = subprocess.run([str(binary), str(tmp_path / "graph.npy"), str(tmp_path / "projector.npy"),
                        str(tmp_path / "rows.npy"), str(tmp_path / "maps.npy"), str(tmp_path / "tokens.npy"),
                        str(tmp_path / "out.npy"), str(tmp_path / "projection.npy")],
                       capture_output=True, text=True, timeout=60,
                       env={**os.environ, "TERN_DEVICE":"gpu"}, cwd=ROOT)
    assert r.returncode == 0, r.stdout+r.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)
    reference = []
    for m in meta['head_map']:
        key,value = net.virtual_kv(net.heads[m['head']], entries)
        reference.extend([key,value])
    np.testing.assert_array_equal(np.load(tmp_path / "projection.npy"), np.concatenate(reference, axis=1))


def test_native_http_byte_tape_projection_and_parser(tmp_path, monkeypatch):
    if sys.platform != "darwin" or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal requires macOS")
    from tfs import fetch2 as F2, fetch2_fuzz as FZ
    from tfs.native import export_virtual_projector
    lay = F2.Layout(124, 70, [("ok", 1)])
    V = 124 + F2.S
    F2.export(tmp_path / "http", lay, V, ["https://wx.test"])
    net = F2.Fetch2Net(tmp_path / "http", lay, V)
    tokens, tapes, forced = FZ.run_call(lay, "https://wx.test/x", [FZ.ok(b"<p>ok .</p>")],
                                      allow=["https://wx.test"])
    assert len(tapes) == 1 and tokens[-1] == lay.f.DONE
    expected = net.forward(tokens, tapes=tapes)["vals"].T
    entries = F2.tape_entries(tapes[0][1])
    export_net(net, tmp_path / "graph.npy", capacity=len(tokens), all_wires=True,
               virtual_capacity=len(entries))
    meta = export_virtual_projector(net, tmp_path / "projector.npy")
    np.save(tmp_path / "rows.npy", np.array([[0,pos,*window] for pos,window in entries], np.int64))
    np.save(tmp_path / "maps.npy", np.array([[m['head'],0,m['key_offset'],m['value_offset'],0]
                                            for m in meta['head_map']], np.int64))
    np.save(tmp_path / "tokens.npy", np.array(tokens, np.int64))
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    prog = ROOT / "tests/skill_pages.tern"
    binary = tmp_path / "http_pages"
    build(prog.read_text(), binary, prog)
    r = subprocess.run([str(binary), str(tmp_path / "graph.npy"), str(tmp_path / "projector.npy"),
                        str(tmp_path / "rows.npy"), str(tmp_path / "maps.npy"), str(tmp_path / "tokens.npy"),
                        str(tmp_path / "out.npy"), str(tmp_path / "projection.npy"), str(tapes[0][0])],
                       capture_output=True, text=True, timeout=60,
                       env={**os.environ, "TERN_DEVICE":"gpu"}, cwd=ROOT)
    assert r.returncode == 0,r.stdout+r.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)
    reference = []
    for m in meta['head_map']:
        key,value = net.virtual_kv(net.heads[m['head']], entries)
        reference.extend([key,value])
    np.testing.assert_array_equal(np.load(tmp_path / "projection.npy"), np.concatenate(reference, axis=1))
