"""ternary/paths.py: the checkout's root, and data/ / runs/ / build/ found in the main checkout from a worktree."""

import subprocess
from pathlib import Path

from ternary import paths

ROOT = Path(__file__).resolve().parent.parent


def test_root_is_this_checkout():
    assert paths.ROOT == ROOT
    assert (paths.ROOT / "tern" / "interp.py").is_file()


def test_main_matches_git():
    """MAIN is the parent of `git rev-parse --git-common-dir`, in the main checkout and in a worktree alike."""
    out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                         capture_output=True, text=True)
    if out.returncode != 0:
        return  # (not a git checkout: an export)
    assert paths.MAIN == Path(out.stdout.strip()).resolve().parent


def fake_repo(tmp_path):
    main = tmp_path / "main"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (main / ".git" / "worktrees" / "wt" / "commondir").write_text("../..\n")
    wt = main / ".claude" / "worktrees" / "wt"
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'wt'}\n")
    return main.resolve(), wt


def test_worktree_finds_main(tmp_path, monkeypatch):
    monkeypatch.delenv("TERNARY_MAIN", raising=False)
    main, wt = fake_repo(tmp_path)
    assert paths.main_checkout(wt) == main
    assert paths.main_checkout(main) == main  # (.git is a directory: the main checkout itself)
    plain = tmp_path / "plain"
    plain.mkdir()
    assert paths.main_checkout(plain) == plain  # no .git at all
    (plain / ".git").write_text("not a gitdir line\n")
    assert paths.main_checkout(plain) == plain


def test_shared_prefers_the_checkouts_own(tmp_path, monkeypatch):
    monkeypatch.delenv("TERNARY_MAIN", raising=False)
    main, wt = fake_repo(tmp_path)
    (main / "runs").mkdir()
    (main / "data").mkdir()
    (wt / "data").symlink_to(main / "data")
    (wt / "build").mkdir()
    m = paths.main_checkout(wt)
    assert paths.shared("runs", wt, m) == main / "runs"  # the worktree has none
    assert paths.shared("data", wt, m) == wt / "data"  # its symlink
    assert paths.shared("build", wt, m) == wt / "build"  # its own


def test_override(tmp_path, monkeypatch):
    monkeypatch.setenv("TERNARY_MAIN", str(tmp_path))
    assert paths.main_checkout(ROOT) == tmp_path.resolve()
