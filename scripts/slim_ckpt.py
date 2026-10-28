"""A slim, inference-only export of an integer hybrid checkpoint, and back (docs/slim_ckpt.md).

    uv run python scripts/slim_ckpt.py pack RUN/step_NNNNN OUT [--archive zst|xz|both|none]
    uv run python scripts/slim_ckpt.py unpack SLIM|SLIM.tar.zst|SLIM.tar.xz OUT
    uv run python scripts/slim_ckpt.py readme SLIM [--note FILE] [--archive xz]
    uv run python scripts/slim_ckpt.py logits RUN/step_NNNNN OUT.npy [--tokens N] [--offset K]
    uv run python scripts/slim_ckpt.py upload ARCHIVE [FILE ...] --repo ORG/NAME --path-in-repo DIR

pack / unpack / verify of the tensors are examples/slim_ckpt.tern (compiled, built once into build/; --interp: the
interpreter). This script makes the directories, writes the README, compresses (tar with zstd -19 / xz -9), computes
the spec decoder's logits (tern/intref_hybrid_decode.py) and uploads. Python because these spawn processes (tar, zstd,
xz, the tern program: tern has no process builtin), call the numpy spec and huggingface_hub.

OUT of pack is a run directory: OUT/cfg.npy, groups.npy, qlevels.npy, rope.npy, window.npy, rope_glob.npy, diffusion.npy, tokenizer.json (the run's), and
OUT/step_NNNNN with E.t5 (trit W8) / NAME.w8.npy (int8 W8), NAME.e.npy and the gains. unpack writes a run directory
whose step_NNNNN holds int16 P = W8 << 8 (rshr(P, 8) = W8), the scales and gains: an inference-only checkpoint.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PROG = os.path.join(ROOT, "examples", "slim_ckpt.tern")
SOURCES = [PROG] + [os.path.join(ROOT, "examples", f) for f in
                    ("hybrid_int_model.tern", "hybrid_int_kernels.tern", "int_params.tern", "trit_update.tern")]


def tern_cmd(interp=False):
    """The tern program: compiled (built into build/slim_ckpt when a source is newer) or interpreted."""
    if interp:
        return [sys.executable, "-m", "tern", PROG]
    from ternary.paths import BUILD
    exe = os.path.join(str(BUILD), "slim_ckpt")
    if not os.path.exists(exe) or os.path.getmtime(exe) < max(os.path.getmtime(f) for f in SOURCES):
        from tern.compiler import build
        os.makedirs(os.path.dirname(exe), exist_ok=True)
        with open(PROG) as f:
            build(f.read(), exe, PROG)
    return [exe]


def run_tern(mode, src, step, out, interp=False):
    r = subprocess.run([*tern_cmd(interp), mode, src, step, out], cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        raise SystemExit(f"slim_ckpt.tern {mode} failed:\n{r.stderr[-3000:]}")
    return r.stdout


def split_ckpt(ckpt):
    ckpt = os.path.abspath(ckpt.rstrip("/"))
    run, name = os.path.split(ckpt)
    if not name.startswith("step_"):
        raise SystemExit(f"{ckpt}: want RUN/step_NNNNN")
    return run, name[len("step_"):]


def find_step(run):
    steps = [d for d in os.listdir(run) if d.startswith("step_") and os.path.isdir(os.path.join(run, d))]
    if len(steps) != 1:
        raise SystemExit(f"{run}: want exactly one step_NNNNN, found {steps}")
    return steps[0][len("step_"):]


def du(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


def archive(out, kind):
    """out.tar.zst / out.tar.xz of the directory out (its name as the archive's top directory); sizes."""
    parent, name = os.path.split(os.path.abspath(out))
    tar = os.path.join(parent, name + ".tar")
    with tarfile.open(tar, "w", format=tarfile.PAX_FORMAT) as t:
        t.add(out, arcname=name, filter=lambda i: (setattr(i, "uid", 0), setattr(i, "gid", 0),
                                                    setattr(i, "uname", ""), setattr(i, "gname", ""), i)[-1])
    sizes = {"tar": os.path.getsize(tar)}
    if kind in ("zst", "both"):
        subprocess.run(["nice", "zstd", "-19", "-T2", "-q", "-f", tar, "-o", tar + ".zst"], check=True)
        sizes["tar.zst"] = os.path.getsize(tar + ".zst")
    if kind in ("xz", "both"):
        subprocess.run(["nice", "xz", "-9", "-T2", "-k", "-f", tar], check=True)
        sizes["tar.xz"] = os.path.getsize(tar + ".xz")
    os.remove(tar)
    return sizes


def readme(out, step, note=""):
    cfg = [int(x) for x in np.load(os.path.join(out, "cfg.npy"))]
    q = os.path.join(out, "qlevels.npy")
    r = os.path.join(out, "rope.npy")
    ql = [int(x) for x in np.load(q)] if os.path.exists(q) else None
    rope = [int(x) for x in np.load(r)] if os.path.exists(r) else None
    s = os.path.join(out, "step_" + step)
    files = sorted(os.listdir(s))
    w8 = [f for f in files if f.endswith(".w8.npy")]
    name = os.path.basename(os.path.abspath(out))
    a_note = f"\n{note.strip()}\n" if note else ""
    keys = ["V (vocabulary)", "D (width)", "NL (layers)", "H (heads)", "F (code width)", "KVQ (K/V levels)",
            "B (train batch)", "T (train window)", "CQ (code levels)", "DI (image features)", "D0 (base width)",
            "NG (head groups)", "NE (experts per layer)", "GATE (per-head output gates)"]
    rows = "\n".join(f"| {k} | {v} |" for k, v in zip(keys, cfg))
    tok = os.path.join(out, "tokenizer.json")
    import hashlib
    sha = hashlib.sha256(open(tok, "rb").read()).hexdigest() if os.path.exists(tok) else "(none)"
    text = f"""# {name}: slim inference-only integer hybrid checkpoint (step {step})

The integer-only ternary hybrid transformer of the `ternary` repository (examples/hybrid_int_train.tern), its
checkpoint `step_{step}` reduced to what inference reads, bit for bit: per weight matrix the forward's int8 copy
W8 = rshr(P, 8) of the int16 master P and its int64 Q32 row scale, and the int64 Q16 gains. The training state
(the rule's `.m`, `.ct`, `.r2hi` / `.r2lo`, E's `.tacc` / `.tst` / `.tr2*`) is not included: this cannot resume
training.

## Files

- `cfg.npy`, `groups.npy`, `qlevels.npy`, `rope.npy`, `window.npy`, `rope_glob.npy`, `diffusion.npy`, `tokenizer.json`: the run's
  files, byte for byte (those the run has)
- `step_{step}/E.t5`: the tied embedding / head E's W8, all in {{-1, 0, +1}} (trit E), as packed trits: 5 trits per
  byte (`.t5`, tern/storage.py: byte = sum_i (t_i + 1) 3^i, little-endian digits, row-major)
- `step_{step}/NAME.w8.npy`: W8 of the other {len(w8)} matrices, int8 (qkv, o, xy, C per layer; grp, proj)
- `step_{step}/NAME.e.npy`: the row scales (int64 Q32); `step_{step}/{{L.ga, L.gm, gf}}.npy`: the gains (int64 Q16)

## Config (cfg.npy)

| field | value |
|---|---|
{rows}

qlevels.npy = {ql} (quantized queries), rope.npy = {rope} ([T0, L]: YaRN for L positions over the trained T0).
Tokenizer: `tokenizer.json` (sha256 {sha}), ids 0 .. V - 1 (V = 3^11 = 177147).

## Unpack

```sh
tar -xJf {name}.tar.xz                 # (a .tar.zst: zstd -dc {name}.tar.zst | tar -x)
uv run python scripts/slim_ckpt.py unpack {name} runs/{name}-full      # in the ternary repository
# or straight from the archive: uv run python scripts/slim_ckpt.py unpack {name}.tar.xz runs/{name}-full
```

unpack (examples/slim_ckpt.tern) writes `runs/{name}-full/step_{step}` with int16 `NAME.npy` = W8 << 8 (so
rshr(P, 8) = (256 W8 + 128) >> 8 = W8 exactly), the scales and gains, and the run files next to it: a checkpoint
directory that every inference path of the repository loads as it is.

## Run

```sh
uv run python -m chat --model runs/{name}-full/step_{step}                       # browser chat
uv run python -m tern.compiler examples/hybrid_int_gen.tern --run -- runs/{name}-full/step_{step} ids=0 n=40
uv run python -m tern.intref_hybrid_decode runs/{name}-full/step_{step} --ids 0 --n 20   # numpy spec decoder
```

Verified: the unpacked checkpoint's W8, scales and gains equal the original's (examples/slim_ckpt.tern verify), and
the spec decoder's integer logits equal the original's on held-out text (scripts/slim_ckpt.py logits).
{a_note}"""
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(text)


def cmd_pack(a):
    run, step = split_ckpt(a.ckpt)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    os.makedirs(os.path.join(out, "step_" + step))
    run_tern("pack", run, step, out, a.interp)
    readme(out, step)
    print(f"slim: {out}: {du(out)} bytes")
    if a.archive != "none":
        for k, v in archive(out, a.archive).items():
            print(f"{k}: {v} bytes")


def cmd_readme(a):
    """Rewrite SLIM/README.md (with --note: a paragraph appended, e.g. the measured verification) and, with
    --archive, the archives."""
    out = os.path.abspath(a.slim)
    readme(out, find_step(out), open(a.note).read() if a.note else "")
    if a.archive != "none":
        for k, v in archive(out, a.archive).items():
            print(f"{k}: {v} bytes")


def cmd_unpack(a):
    src = os.path.abspath(a.slim)
    tmp = None
    if os.path.isfile(src):
        tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(a.out)))
        with tarfile.open(src) if not src.endswith(".zst") else _zst_tar(src) as t:
            t.extractall(tmp, filter="data")
        (top,) = os.listdir(tmp)
        src = os.path.join(tmp, top)
    step = find_step(src)
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, "step_" + step), exist_ok=True)
    run_tern("unpack", src, step, out, a.interp)
    if os.path.exists(os.path.join(src, "README.md")):
        shutil.copy(os.path.join(src, "README.md"), os.path.join(out, "README.md"))
    if tmp:
        shutil.rmtree(tmp)


def _zst_tar(path):
    p = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE)
    return tarfile.open(fileobj=p.stdout, mode="r|")


def cmd_verify(a):
    run, step = split_ckpt(a.ckpt)
    run_tern("verify", run, step, os.path.abspath(a.other), a.interp)


def cmd_logits(a):
    """The spec decoder's logits (tern/intref_hybrid_decode.py Decoder, one token per step: head=two, qlevels and YaRN
    from load_params / ckpt_kw) of N tokens of data/next-pile/valid.bin, saved as int64 (N, V)."""
    from tern import intref_hybrid_decode as HD
    from ternary.paths import DATA
    tok = np.memmap(os.path.join(str(DATA), "next-pile", "valid.bin"), dtype=np.uint32, mode="r")
    tok = np.asarray(tok[a.offset:a.offset + a.tokens]).astype(np.int64)
    cfg, par = load_params_mmap(a.ckpt)
    dec = HD.Decoder(cfg, par, rows=1, tmax=len(tok), qlevels=cfg.qlevels, window=cfg.window)
    del par
    out = np.lib.format.open_memmap(a.out, mode="w+", dtype=np.int64, shape=(len(tok), cfg.V))
    gl = []
    for i, t in enumerate(tok):
        out[i] = np.asarray(dec.step([int(t)]))[0]
        if getattr(cfg, "NG", 0):
            gl.append(np.asarray(dec.gl[0]))
        if i % 50 == 0:
            print(f"{i}/{len(tok)}", flush=True)
    out.flush()
    np.save(a.out + ".tokens.npy", tok)
    if gl:
        np.save(a.out + ".gl.npy", np.stack(gl))
    print(f"{a.out}: logits {out.shape}")


def load_params_mmap(d):
    """HD.load_params with the int16 masters memory-mapped (not copied to int64: E alone would be 1.1 GB; the
    Decoder keeps only W8 = H.w8(P)), the same cfg attributes."""
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    cfg = H.Cfg.load(os.path.dirname(os.path.abspath(d)))
    cfg.yarn = HD.rope_of(d)
    cfg.groups = HD.load_groups(d) if getattr(cfg, "NG", 0) else None
    cfg.qlevels = HD.qlevels_of(d)
    cfg.window = HD.window_of(d)
    cfg.ropeint = HD.ropeint_of(d)
    cfg.rope_glob = HD.rope_glob_of(d)
    par = {}
    for n, _, _ in H.mat_names(cfg):
        par[n] = np.load(os.path.join(d, n + ".npy"), mmap_mode="r")
        par[n + ".e"] = np.load(os.path.join(d, n + ".e.npy")).astype(np.int64)
    for n in H.gain_names(cfg):
        par[n] = np.load(os.path.join(d, n + ".npy")).astype(np.int64)
    return cfg, par


def cmd_upload(a):
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.model_info(a.repo)
    assert info.private is True, f"{a.repo} is not private: not uploading"
    for f in [a.archive, *a.files]:
        dst = f"{a.path_in_repo.rstrip('/')}/{os.path.basename(f)}"
        api.upload_file(path_or_fileobj=f, path_in_repo=dst, repo_id=a.repo, repo_type="model",
                        commit_message=f"{a.path_in_repo}: {os.path.basename(f)}")
        print(f"uploaded {a.repo}/{dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--archive", default="both", choices=["zst", "xz", "both", "none"])
    p = sub.add_parser("readme")
    p.add_argument("slim")
    p.add_argument("--note", help="a file whose text is appended to the README")
    p.add_argument("--archive", default="none", choices=["zst", "xz", "both", "none"])
    p = sub.add_parser("unpack")
    p.add_argument("slim")
    p.add_argument("out")
    p = sub.add_parser("verify", help="W8, scales, gains and run files of CKPT equal OTHER (a run dir)'s")
    p.add_argument("ckpt")
    p.add_argument("other")
    p = sub.add_parser("logits")
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--offset", type=int, default=0)
    p = sub.add_parser("upload")
    p.add_argument("archive")
    p.add_argument("files", nargs="*")
    p.add_argument("--repo", required=True)
    p.add_argument("--path-in-repo", required=True)
    for s in sub.choices.values():
        s.add_argument("--interp", action="store_true", help="the tern interpreter instead of the compiled program")
    a = ap.parse_args()
    {"pack": cmd_pack, "readme": cmd_readme, "unpack": cmd_unpack, "verify": cmd_verify, "logits": cmd_logits, "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    main()
