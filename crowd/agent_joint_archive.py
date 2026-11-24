"""Whole-byte joint archive rollback; no live-serving or quality admission.

Large packages require the same external resource lease as materialization.
Restore callers must quiesce readers/writers: directory replacement has a short
rename gap and is deliberately not advertised as an atomic live-service switch.
"""
from pathlib import Path
import shutil
import tempfile

from crowd import agent_package as P
from crowd import agent_joint_package as J


def snapshot(source,out,*,expected_id,max_package_bytes=64<<20):
    source,out=Path(source),Path(out)
    P._disjoint(source,out)
    P._require(not out.exists() and not out.is_symlink(),"fresh joint snapshot destination required")
    manifest=J.check_source_package(source,expected_id,max_package_bytes=max_package_bytes)
    # Claim the destination atomically before cleanup can own it. A concurrent
    # creator's FileExistsError must not enter our remove-partial-copy handler.
    out.mkdir()
    try:
        shutil.copytree(source,out,dirs_exist_ok=True)
        P._require(J.check_source_package(out,expected_id,max_package_bytes=max_package_bytes)==manifest,
                   "joint snapshot metadata differs")
        J.check_source_package(source,expected_id,max_package_bytes=max_package_bytes)
        return manifest
    except Exception:
        if out.exists():shutil.rmtree(out)
        raise


def restore(saved,destination,*,expected_id,expected_current_id=None,quiesced,
            max_package_bytes=64<<20):
    """Restore a separately trusted archive after validation, preserving failed swaps.

    An existing destination must itself match the separately expected current
    joint package ID. An unrelated directory is never removed. The saved archive
    is read-only, and staging/backup directories stay on the destination device.
    """
    saved,destination=Path(saved),Path(destination)
    P._require(quiesced is True,"joint archive restore requires quiesced readers/writers")
    P._disjoint(saved,destination)
    P._require(not destination.is_symlink(),"joint archive destination cannot be a symlink")
    target=J.check_source_package(saved,expected_id,max_package_bytes=max_package_bytes)
    existing=destination.exists()
    P._require(existing == (expected_current_id is not None),"explicit current package pin required for replacement")
    if existing:J.check_source_package(destination,expected_current_id,max_package_bytes=max_package_bytes)
    temp=Path(tempfile.mkdtemp(prefix="joint-restore-",dir=destination.parent))
    staged,backup=temp / "restored",temp / "previous"
    installed=False
    try:
        shutil.copytree(saved,staged)
        J.check_source_package(staged,expected_id,max_package_bytes=max_package_bytes)
        J.check_source_package(saved,expected_id,max_package_bytes=max_package_bytes)
        # Recheck the expected current bytes after copying, before the first
        # destructive rename. Quiescence remains an operator-owned requirement.
        if existing:
            J.check_source_package(destination,expected_current_id,max_package_bytes=max_package_bytes)
            destination.rename(backup)
        else:
            P._require(not destination.exists() and not destination.is_symlink(),"joint destination appeared during restore")
        try:
            staged.rename(destination)
            installed=True
            J.check_source_package(destination,expected_id,max_package_bytes=max_package_bytes)
        except Exception:
            if installed:
                destination.rename(temp / "failed-install")
                installed=False
            if backup.exists():backup.rename(destination)
            raise
        receipt=dict(restored_package_id=expected_id,previous_package_id=expected_current_id,
            restored_files=len(target["files"]),exact_archive_restoration=True,
            qualification=target["qualification"],live_serving_switch=False,quality_promotion=False)
        shutil.rmtree(temp)
        return target,receipt
    except Exception:
        # A failed backup rename must never delete the previous package. Keep
        # that directory and its path available to the caller for recovery.
        if backup.exists():
            raise RuntimeError("joint archive restore failed; previous package retained at "+str(backup))
        shutil.rmtree(temp)
        raise
