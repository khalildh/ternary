"""Content pins with logical roots, so relocation does not change judge authority.

Host filesystem verification only. Neither root can escape through a symlink.
"""
from pathlib import Path, PurePosixPath

from crowd import agent_package as P


def manifest(campaign, source):
    campaign, source = Path(campaign), Path(source)
    paths = [("campaign/" + name, campaign / name) for name in
             ("native/hybrid_int_train", "native/crowd_llm_tool")]
    # Session2 verification imports tfs's artifact checkers, and native role
    # admission imports grow/tern's existing parameter-layout reference. Keep
    # those transitive dependencies portable and pinned too.
    for module in ("crowd", "ternary", "tfs", "grow", "tern"):
        paths.extend(("source/" + p.relative_to(source).as_posix(), p)
                     for p in sorted((source / module).rglob("*.py")))
    name = "scripts/webgpu_train/dependencies.py"
    paths.append(("source/" + name, source / name))
    return {name: P.J.file_sha(path) for name, path in paths}


def verify(entries, campaign, source):
    roots = {"campaign": Path(campaign).resolve(), "source": Path(source).resolve()}
    for name, pin in entries.items():
        rel = PurePosixPath(name)
        P._require(not rel.is_absolute() and len(rel.parts) >= 2 and
                   all(x not in (".", "..") for x in rel.parts) and
                   rel.parts[0] in roots and "\\" not in name, "invalid dependency path")
        root = roots[rel.parts[0]]
        path = root.joinpath(*rel.parts[1:]).resolve()
        P._require(path.is_relative_to(root), "dependency escapes its root")
        P._require(P.J.file_sha(path) == pin, "judge dependency changed: " + name)
