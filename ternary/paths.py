"""Where things are: this checkout's sources, and the large local artifacts every checkout shares.

    from ternary.paths import ROOT, DATA, RUNS, BUILD

ROOT is the checkout this file is in: the main checkout, or a git worktree under .claude/worktrees/ (its own sources:
examples/, tests/, tern/, ...). data/, runs/ and build/ are git-ignored, so they exist only where they were made,
usually the main checkout; a worktree often has data/ as a symlink and no runs/ at all. DATA, RUNS and BUILD are this
checkout's directory when it has one (a symlink counts) and the main checkout's otherwise, so a script or test run
from a worktree finds the checkpoints and corpora without a hardcoded /Volumes/... path.

MAIN, the main checkout, is found the way `git rev-parse --git-common-dir` finds it, without running git: a worktree's
.git is a file naming its git dir (<main>/.git/worktrees/<name>), whose commondir file points at <main>/.git. A plain
clone (a cloud container) is its own main checkout. TERNARY_MAIN=<dir> overrides it.

Paths only: importing this creates nothing. tern/ doesn't use it (the language imports nothing from the rest of the
repo).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main_checkout(root=ROOT):
    """The main checkout of the repository that root (a checkout) belongs to; root itself if it is one."""
    if os.environ.get("TERNARY_MAIN"):
        return Path(os.environ["TERNARY_MAIN"]).resolve()
    git = root / ".git"
    try:
        if not git.is_file():
            return root
        gitdir = Path(git.read_text().split("gitdir:", 1)[1].strip())
        gitdir = gitdir if gitdir.is_absolute() else (root / gitdir).resolve()
        common = Path((gitdir / "commondir").read_text().strip())
        common = common if common.is_absolute() else (gitdir / common).resolve()
    except (OSError, IndexError):  # not a worktree's .git file: treat root as the main checkout
        return root
    return common.parent if common.name == ".git" else root


MAIN = main_checkout()


def shared(name, root=ROOT, main=MAIN):
    """root/name if this checkout has it (a file, directory or symlink), else the main checkout's main/name."""
    p = root / name
    return p if p.exists() or p.is_symlink() else main / name


DATA = shared("data")  # corpora, tokenizers, check data (git-ignored)
RUNS = shared("runs")  # training runs and checkpoints (git-ignored)
BUILD = shared("build")  # compiled programs and exports (git-ignored)
