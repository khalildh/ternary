"""Reproduce the CPU field pilot from the pinned public next6 browser export.

See docs/integer_field.md. No networking. Writes a new directory of inference
weights, token streams, predictions and losses. Never use as a training resume.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL = "4e4b10d9d5aeb4636fd7c3715d8cff43d95900dbd657875bca18d6ca5b768d36"
TOKENIZER = "cfe397671ee05abf93bb11196659abd535e2d05983d85758c9c4f74da664cffe"


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("expected the pinned next6-l8 export (see docs/integer_field.md)")
    return gzip.decompress(data)


def unpack(src, run):
    """Inverse of space/web/export_web.py for one verified blob only."""
    data = checked(b"".join((src / f"model.{i:03}.gz").read_bytes() for i in range(6)), MODEL)
    offset = 0

    def read(shape, dtype="i8"):
        nonlocal offset
        v = np.frombuffer(data, dtype, int(np.prod(shape)), offset).reshape(shape)
        offset = (offset + v.nbytes + 15) // 16 * 16
        return v

    _, V, D, L, H, DH, F, K, C, D0, G, S, Q, T, A = map(int, read(32)[:15])
    step = run / "step"
    step.mkdir(parents=True)

    def put(name, value):
        np.save(step / f"{name}.npy", value)

    def weight(name, h, w):
        put(name, read((h, w), "i1").astype("i2") * 256)
        put(name + ".e", read(h))

    np.save(run / "cfg.npy", [V, D, L, H, F, K, 1, 1024, C, 0, D0, G])
    put("qlevels", [Q])
    put("rope", [1024, 8192])
    packed = read((V, D // 4), "u1")
    embedding = np.empty((V, D), "i2")
    for j in range(4):
        embedding[:, j::4] = np.array([0, 256, -256], dtype="i2")[(packed >> (2 * j)) & 3]
    put("E", embedding)
    put("E.e", read(V))
    weight("grp", G, D)
    members = read((G, S), "i4")
    groups = np.zeros(V, "i8")
    groups[members] = np.arange(G)[:, None]
    put("groups", groups)
    put("gf", read(D))
    window = [A]
    for l in range(L):
        for name in ["ga", "gm"]:
            put(f"{l}.{name}", read(D))
        for name, h, w in [("qkv", 3*D, D), ("o", D, D), ("xy", 2*F, D), ("C", D, F*F)]:
            weight(f"{l}.{name}", h, w)
        window.extend(read(H).tolist())
    put("window", window)
    from tern.intref_hybrid_decode import rope_tables
    for table in rope_tables(T, DH, 1024, 8192):
        np.testing.assert_array_equal(table, read((T, DH // 2, 2), "i4"))
    assert offset == len(data)
    return step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("exe", type=Path)
    args = p.parse_args()
    tok = Tokenizer.from_str(checked((args.model / "tokenizer.json.gz").read_bytes(), TOKENIZER).decode())
    step = unpack(args.model, args.out)

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    doc = encode((ROOT / "docs/long_context.md").read_text())
    prefix = encode("Read the following and remember the passkey.\n")
    fact = encode("The secret passkey is 73921. Remember it. The secret passkey is 73921.\n")
    query = encode("\nWhat is the secret passkey? The secret passkey is")
    answer = encode(" 73921")
    results = {}

    def evaluate(name, ids, frame, wells, start, extra=()):
        path = args.out / name
        np.save(path, ids)
        cmd = [args.exe.resolve(), step, frame, 1, wells, str(path) + ".npy", path, *extra]
        subprocess.run(list(map(str, cmd)), check=True)
        loss = np.load(str(path) + "_loss.npy")[start:-1]
        pred = np.load(str(path) + "_pred.npy")[start:-1]
        correct = (pred == ids[start + 1:]).sum()
        results[name] = dict(tokens=len(ids), frame=frame, wells=wells, scored=len(loss),
                             correct=int(correct), nats=round(float(loss.mean()), 6),
                             input_sha256=hashlib.sha256(np.asarray(ids, "<i8").tobytes()).hexdigest())
        print(f"{name}: {loss.mean():.5f} nats, {correct}/{len(loss)} top-1", flush=True)

    for label, wells in [("full", 0), ("window", 0), ("field", 64), ("few", 16)]:
        evaluate(label, doc[:768], 768 if label == "full" else 577, wells, 577)
    for variant, filler in [("key", []), ("late", doc[600:664])]:
        intro = prefix + filler + fact
        context = intro + doc[:600]
        probe = context + query + answer
        schedule = ["recall", len(intro), len(fact), len(context), len(probe)]
        for label, wells in [("full", 0), ("window", 0), ("field", 64), ("recall", 64)]:
            evaluate(variant + "_" + label, probe, len(probe) if label == "full" else 577, wells,
                     len(probe) - len(answer) - 1, schedule if label == "recall" else ())
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
