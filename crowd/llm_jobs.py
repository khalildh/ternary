"""The LLM crowd's jobs, natively: the job's options, running one (the trainer), merging a round, evaluating a state.

Shared by the coordinator (crowd/llm.py) and the training-dynamics experiment (scripts/research_crowd/llm_dynamics.py).
The model work is tern: examples/hybrid_int_train.tern (the trainer: a job is `train`, the round's loss is `eval`)
and examples/crowd_llm_tool.tern (the job's windows, the format checks, the merge). Python only spawns them.
docs/crowd_training.md "Training the LLM" has the design.
"""

import hashlib
import os
import json
import shutil
import subprocess
import sys
from pathlib import Path

from ternary.paths import BUILD, ROOT

TRAINER_SRC = ROOT / "examples" / "hybrid_int_train.tern"
TOOL_SRC = ROOT / "examples" / "crowd_llm_tool.tern"
# the run-level files a state needs beside its step dir's (the trainer finds them in STATE or its parent): copied into
# every round's state, so a state dir is complete by itself
RUN_FILES = ["cfg.npy", "rope.npy", "qlevels.npy", "window.npy", "diffusion.npy", "ropeint.npy", "rope_glob.npy",
             "codegate.npy", "groups.npy"]
# the continued pretraining's options of next6 (docs/long_context_phase.md), at the crowd's short windows: trit E with
# the run's kept settings (from_opt=1 reads E.tset.txt), block diffusion every 4th step, a constant lr (wsd without
# warmup or decay; next6-l8 ended its decay at lr_min = 0.1 x 268435)
DEFAULT_OPTS = "etrit=1 mixed=4 dlen=128 dblock=16 mask_id=8 lr=26843"


def build_native():
    """The trainer and the tool, compiled (once per source change: ternc's cache)."""
    from tern.compiler import build
    out = {}
    for name, src in (("hybrid_int_train", TRAINER_SRC), ("crowd_llm_tool", TOOL_SRC)):
        exe = Path(BUILD) / "crowd_llm" / name
        exe.parent.mkdir(parents=True, exist_ok=True)
        # built beside it and renamed over it (a new inode): rewriting a binary in place that another process may be
        # running gets the next exec of it killed on macOS (its cached code signature no longer matches)
        tmp = exe.with_name(f"{name}.{os.getpid()}.tmp")
        build(src.read_text(), str(tmp), src)
        if exe.exists() and exe.read_bytes() == tmp.read_bytes():
            tmp.unlink()
        else:
            os.replace(tmp, exe)
        out[name] = exe
    return out


def state_files(d):
    """The files of a state dir that a job's result has (the trainer's RUN/step_NNNNN), sorted."""
    return sorted(p.name for p in Path(d).iterdir()
                  if p.is_file() and (p.name not in RUN_FILES or p.name == "groups.npy") and not p.name.startswith("."))


def complete_state(step_dir, out, copy=False):
    """A self-contained state dir: step_dir's files and its run's RUN_FILES, as hard links (read only: nothing may
    write into them, or the original changes too) or with copy=True as copies."""
    step_dir, out = Path(step_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    put = shutil.copyfile if copy else link_or_copy
    for p in step_dir.iterdir():
        if p.is_file():
            put(p, out / p.name)
    for f in RUN_FILES:
        if not (out / f).exists() and (step_dir.parent / f).exists():
            put(step_dir.parent / f, out / f)
    return out


def link_or_copy(src, dst):
    """dst as a hard link to src (else a copy). Write a linked name only through write_new()."""
    dst = Path(dst)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def write_new(path, data):
    """data as a new file at path (a new inode: a hard link that was there keeps its contents)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def job_args(state, data, steps, seq, seed, opts=DEFAULT_OPTS, lora_from=None, eval_tokens=None):
    """The trainer's arguments after `train RUN` for a job: S steps of batch 1 over the job's windows, in order."""
    a = [f"from={state}", "from_opt=1", f"data={data}", f"starts={data}/starts.npy", "batch=1", f"seq={seq}",
         f"tokens={steps * seq}", "sched=wsd", "warmup_tokens=0", f"ckpt_every={steps}",
         f"eval_tokens={eval_tokens or seq}", "resume_dir=0", f"seed={seed}"] + opts.split()
    if lora_from:      # (the base frozen, with a fresh optimizer: no trit E update either)
        a = [x for x in a if x != "from_opt=1" and not x.startswith("etrit=")] + [f"lora_from={lora_from}", "save_base=0"]
    return a


def run(cmd, log=None, threads=2, timeout=None, env=None, device="cpu"):
    """Run a tern program (nice). device: TERN_DEVICE, cpu or gpu (the trainer's GPU path gives the same integers:
    docs/wasm.md "Training on WebGPU"; a native Metal job takes ~7 s and ~4.4 GB, the CPU's ~125 s and ~12 GB)."""
    e = {**os.environ, "TERN_DEVICE": device, "TERN_THREADS": str(threads), **(env or {})}
    p = subprocess.run(["nice"] + [str(c) for c in cmd], capture_output=True, text=True, env=e, timeout=timeout,
                       cwd=ROOT)
    if log:
        Path(log).write_text(p.stdout + p.stderr)
    evidence = e.get('TERN_GPU_EVIDENCE_LOG')
    if evidence and device == 'gpu':
        # Optional private qualification evidence. run() normally returns only
        # stdout, so its caller otherwise loses the native CUDA launch log.
        with Path(evidence).open('a') as stream:
            stream.write(json.dumps(dict(executable=str(cmd[0]), operation=str(cmd[1]),
                returncode=p.returncode, kernel_launches=p.stderr.count('gpu: kernel '))) + '\n')
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} {cmd[1] if len(cmd) > 1 else ''}: exit {p.returncode}: "
                           f"{(p.stderr or p.stdout).strip()[-600:]}")
    return p.stdout


def run_job(trainer, run_dir, state, data, steps, seq, seed, opts=DEFAULT_OPTS, lora_from=None, threads=2, device="cpu"):
    """Run a job; returns (the result dir RUN/step_NNNNN, the trainer's output)."""
    run_dir = Path(run_dir)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    out = run([trainer, "train", run_dir] + job_args(state, data, steps, seq, seed, opts, lora_from),
              threads=threads, device=device)
    return run_dir / f"step_{steps:05d}", out


def evaluate(trainer, state, data, eval_tokens, seq, lora_from=None, threads=2, device="cpu"):
    """The trainer's eval of a state (base + adapters with lora_from) on DATA/valid.bin: nats per token."""
    cmd = [trainer, "eval", state, f"data={data}", f"eval_tokens={eval_tokens}", "batch=1", f"seq={seq}"]
    if lora_from:
        cmd.append(f"lora_from={lora_from}")
    for ln in run(cmd, threads=threads, device=device).splitlines():
        if ln.startswith("eval "):
            return float(ln.split()[3])
    raise RuntimeError("eval: no loss line")


def frac(x):
    """x (a number, or a string such as 0.7 or 7/10) as the merge's N/D."""
    from fractions import Fraction
    f = Fraction(str(x)).limit_denominator(10000)
    return f"{f.numerator}/{f.denominator}"


def merge(tool, out, names, round_state, results, threads=2, momentum="mean", base=None, outer=None, clip=0):
    """The round's next state (crowd_llm_tool merge) over the file names `names`; momentum: the next state's momentum,
    mean | zero | first (the results' mean, zero, the first result's). base: the results' base when it isn't
    round_state (jobs handed out a round early: each result applied as its change from base onto round_state).
    outer: dict(lr=, beta=, om_in=DIR or None, om_out=DIR): DiLoCo's outer Nesterov step on the masters' averaged
    change (docs/crowd_training.md "The outer optimizer"). clip: each result's change of the masters scaled down to at
    most clip x the median result's norm (0: off). Prints the results' norms either way."""
    out = Path(out)
    nf = out.with_name(out.name + ".names.txt")
    nf.write_text("".join(n + "\n" for n in names))
    mo = [] if momentum == "mean" else [f"momentum={momentum}"]
    if base is not None and Path(base) != Path(round_state):
        mo.append(f"from={base}")
    if outer:
        Path(outer["om_out"]).mkdir(parents=True, exist_ok=True)
        mo +=["outer=nesterov", f"outer_lr={frac(outer['lr'])}", f"outer_beta={frac(outer['beta'])}",
               f"om_out={outer['om_out']}"] + ([f"om_in={outer['om_in']}"] if outer.get("om_in") else [])
    if clip:
        mo.append(f"clip={frac(clip)}")
    return run([tool, "merge", out, nf, round_state] + mo + list(results), threads=threads)


def merge_norms(out):
    """The results' norms (in units of the base's row scales) from a merge's output: [int]."""
    for ln in out.splitlines():
        if ln.startswith("norms of the results' master changes: "):
            return [int(x) for x in ln.split(": ", 1)[1].split(" (")[0].split()]
    return []


def check(tool, names, round_state, result, steps, nfile, ref=None):
    """crowd_llm_tool check; ref: a verified result of the round (its rule step counts are every result's)."""
    Path(nfile).write_text("".join(n + "\n" for n in names))
    return run([tool, "check", nfile, round_state, result, steps] + ([ref] if ref else [])).strip()


def mix(a, b, c):
    return ((a * 1000003 + b) * 1000033 + c) % 2147483646 + 1    # a Park-Miller state (1 .. 2^31 - 2)


def bundle(d, names=None):
    """The files of d (or `names` of them) as one byte string: per file `NAME SIZE\\n` then its bytes, in name order.
    A result's SHA-256 is its bundle's; the upload and the download formats are bundles (crowd/static/llm_worker.js)."""
    d = Path(d)
    names = sorted(names if names is not None else [p.name for p in d.iterdir() if p.is_file()])
    parts = []
    for n in names:
        b = (d / n).read_bytes()
        parts += [f"{n} {len(b)}\n".encode(), b]
    return b"".join(parts)


def unbundle(data, d):
    """Write a bundle's files into d; returns their names."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    i, names = 0, []
    while i < len(data):
        j = data.index(b"\n", i)
        name, size = data[i:j].decode().rsplit(" ", 1)
        if "/" in name or name.startswith(".") or not name:
            raise ValueError(f"bad file name in a bundle: {name!r}")
        size = int(size)
        if j + 1 + size > len(data):
            raise ValueError("a truncated bundle")
        write_new(d / name, data[j + 1:j + 1 + size])
        names.append(name)
        i = j + 1 + size
    return names


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def manifest(d, names):
    """A state's manifest: per file `NAME SIZE SHA256\n`, in name order. A state's (a round's, a result's) identity is
    its SHA-256 (manifest_sha), so a worker hashes file by file and may leave files out of an upload (--momentum zero)
    while still naming the whole result."""
    d = Path(d)
    return "".join(f"{n} {(d / n).stat().st_size} {file_sha(d / n)}\n" for n in sorted(names))


def manifest_sha(d, names):
    return sha256_bytes(manifest(d, names).encode())


def free_memory_percent():
    if sys.platform == "linux":
        from scripts.local_native_archive_guard import linux_free_percent
        return linux_free_percent()
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
        for ln in out.splitlines():
            if "free percentage" in ln:
                return int(ln.split(":")[1].strip().rstrip("%"))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return 100
