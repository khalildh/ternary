import pytest

from scripts.research.field_cpu.git_config_plan import (
    BASE, REVIEW, TOOLS, fixture, git, head, learn, propose, repository, verified,
)


def test_learn_and_preserve_dirty_index_and_worktree():
    slots = TOOLS[::-1]
    plan = learn(slots)
    assert plan["status"] == "solved" and len(plan["ids"]) == 3
    original = fixture(51).replace(b"/opt/work51", b"/home/project one")
    with repository(original) as root:
        base = head(root)
        (root / "notes").write_bytes(b"staged notes\n")
        git(root, "add", "notes")
        (root / "notes").write_bytes(b"unstaged notes\n")
        (root / "service.conf").write_bytes(b"local changes\n")
        index = (root / ".git/index").read_bytes()
        assert propose(root, base, slots, plan["ids"]) == "created"
        assert (root / ".git/index").read_bytes() == index
        assert (root / "service.conf").read_bytes() == b"local changes\n"
        assert (root / "notes").read_bytes() == b"unstaged notes\n"
        assert git(root, "show", REVIEW+":notes").stdout == b"unrelated\n"
        assert git(root, "show", REVIEW+":service.conf").stdout == fixture(51, True).replace(
            b"/opt/work51", b"/home/project one")
        assert head(root) == base


def test_incomplete_plan_and_stale_base():
    with repository(fixture(15)) as root:
        base = head(root)
        assert propose(root, base, TOOLS, [0, 1]) == "rejected"
        git(root, "commit", "--allow-empty", "-m", "Competing update")
        advanced = head(root)
        assert base != advanced
        assert propose(root, base, TOOLS, [0, 1, 2]) == "refused"
        assert head(root) == advanced
        assert git(root, "show-ref", "--verify", REVIEW, check=False).returncode
        assert not git(root, "status", "--porcelain").stdout


def test_existing_review_ref_preserved():
    with repository(fixture(3)) as root:
        base = head(root)
        git(root, "update-ref", REVIEW, base)
        assert propose(root, base, TOOLS, [0, 1, 2]) == "refused"
        assert git(root, "rev-parse", REVIEW).stdout.strip().decode() == base


@pytest.mark.parametrize("old,new", [(b"# service", b"# replaced"), (b"keep3", b"overwrite"),
                                     (b"retries = 3", b"retries = 8"),
                                     (b"retries = 3", b"retries = 3\n\tretries = 3")])
def test_invalid_migrations(old, new):
    assert not verified(fixture(3), fixture(3, True).replace(old, new))
