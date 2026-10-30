"""Assemble the Hugging Face Space's repository from this one, and push it (docs/hf_space.md).

    uv run python space/make_space.py OUT                       # OUT: the Space's files (the docker build context)
    docker build --platform linux/amd64 -t tern-chat OUT        # then: docker run -e HF_TOKEN -p 7860:7860 tern-chat
    uv run python space/make_space.py OUT --push USER/NAME      # create the Space (private) if needed and upload OUT
    uv run python space/make_space.py OUT --static RUN/step_NNNNN [--push USER/NAME]   # the in-browser Space

--static: a static Space (free hosting): space/web/static (the page, the Web Worker, decoder.js / decoder.wasm built
by space/web/build_wasm.sh, tokenizers.js) and OUT/model, the weights of the checkpoint for the browser
(space/web/export_web.py), kept inside the (private) Space repository.

Docker (the default), only the sources the Space needs: tern/ (the language: the compiler, the x86-64 translation, the C runtime, std),
the decoder's tern programs, chat/ (server, engine, client), the lens/ modules chat/server.py imports, ternary/, and
space/. No weights: app.py downloads the slim export at start. A Space created here is private; this script never
changes the visibility of an existing one.

Python, not tern: it calls huggingface_hub.
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "chat/__init__.py", "chat/engine.py", "chat/server.py", "chat/sampling.py", "chat/claude.py", "chat/evals.py",
    "chat/static/index.html",
    "lens/__init__.py", "lens/inspector.py", "lens/numerics.py", "lens/patching.py", "lens/tuned_lens.py",
    "ternary/__init__.py", "ternary/paths.py", "ternary/tokens.py", "ternary/corpus.py",
    *(f"examples/{p}.tern" for p in ("hybrid_int_gen", "hybrid_int_decode", "hybrid_int_model", "hybrid_int_kernels",
                                     "int_params", "trit_update", "slim_ckpt")),
    "space/app.py", "space/make_space.py",
]
TREES = ["tern"]
SKIP = ("__pycache__", ".pyc", ".DS_Store")


def assemble(out):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    for f in FILES:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, out / f)
    for t in TREES:
        shutil.copytree(ROOT / t, out / t, ignore=shutil.ignore_patterns(*(f"*{s}" for s in SKIP)))
    shutil.copy2(ROOT / "space" / "Dockerfile", out / "Dockerfile")
    shutil.copy2(ROOT / "space" / "README.md", out / "README.md")
    (out / ".dockerignore").write_text("model/\nbin/\n**/__pycache__\n")
    n = sum(1 for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {n} files, {size / 1e6:.1f} MB")


def assemble_static(out, ckpt, tmax=2048):
    import subprocess
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "space" / "web" / "static", out, ignore=shutil.ignore_patterns(*(f"*{s}" for s in SKIP)))
    for f in ("decoder.js", "decoder.wasm"):
        if not (out / f).exists():
            sys.exit(f"space/web/static/{f} missing: run sh space/web/build_wasm.sh")
    shutil.copy2(ROOT / "space" / "web" / "README.md", out / "README.md")
    subprocess.run([sys.executable, str(ROOT / "space" / "web" / "export_web.py"), str(ckpt), str(out / "model"),
                    "--tmax", str(tmax)], check=True)
    (out / ".gitattributes").write_text("*.gz filter=lfs diff=lfs merge=lfs -text\n*.wasm filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {sum(1 for p in out.rglob('*') if p.is_file())} files, {size / 1e6:.1f} MB")


def push(out, repo, sdk="docker"):
    from huggingface_hub import HfApi
    api = HfApi()
    if not api.repo_exists(repo, repo_type="space"):
        api.create_repo(repo, repo_type="space", space_sdk=sdk, private=True)
        print(f"created {repo} (private)")
    if not api.space_info(repo).private:
        sys.exit(f"{repo} is public: not uploading (docs/hf_space.md: the Space stays private)")
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(out), delete_patterns=["*"],
                      commit_message="Update the Space from the ternary repository (space/make_space.py)")
    print(f"pushed https://huggingface.co/spaces/{repo}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--push", metavar="USER/NAME", help="upload to this Space (created private if missing)")
    p.add_argument("--static", metavar="CKPT", help="the in-browser static Space of this checkpoint")
    p.add_argument("--tmax", type=int, default=2048, help="--static: the context")
    a = p.parse_args()
    if a.static:
        assemble_static(a.out, a.static, a.tmax)
    else:
        assemble(a.out)
    if a.push:
        push(a.out, a.push, "static" if a.static else "docker")


if __name__ == "__main__":
    main()
