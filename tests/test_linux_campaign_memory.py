"""Container memory observations must enforce the same 25% campaign floor."""
from pathlib import Path

import pytest

from scripts.local_native_archive_guard import linux_free_percent


def fixture(tmp_path, membership='0::/\n'):
    proc, cg = tmp_path / 'proc', tmp_path / 'cgroup'
    (proc / 'self').mkdir(parents=True)
    cg.mkdir()
    (proc / 'meminfo').write_text('MemTotal: 100000 kB\nMemAvailable: 80000 kB\n')
    (proc / 'self/cgroup').write_text(membership)
    return proc, cg


def counters(directory, limit, used, v1=False):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ('memory.limit_in_bytes' if v1 else 'memory.max')).write_text(str(limit))
    (directory / ('memory.usage_in_bytes' if v1 else 'memory.current')).write_text(str(used))


def test_container_pressure_overrides_large_host(tmp_path):
    proc, cg = fixture(tmp_path)
    counters(cg, 1000, 760)
    assert linux_free_percent(proc, cg) == 24


def test_parent_limit_is_not_hidden_by_child_headroom(tmp_path):
    proc, cg = fixture(tmp_path, '0::/parent/child\n')
    counters(cg / 'parent/child', 1000, 100)
    counters(cg / 'parent', 2000, 1800)
    counters(cg, 'max', 0)
    assert linux_free_percent(proc, cg) == 10


def test_host_pressure_still_limits_unbounded_container(tmp_path):
    proc, cg = fixture(tmp_path)
    counters(cg, 'max', 1)
    assert linux_free_percent(proc, cg) == 80


def test_v1_memory_controller(tmp_path):
    proc, cg = fixture(tmp_path, '5:memory:/job\n')
    counters(cg / 'memory/job', 1000, 900, v1=True)
    assert linux_free_percent(proc, cg) == 10


def test_namespace_root_limit_is_observed(tmp_path):
    proc, cg = fixture(tmp_path, '0::/../../host/job\n')
    counters(cg, 1000, 950)
    assert linux_free_percent(proc, cg) == 5


@pytest.mark.parametrize('failure', ['missing_host', 'missing_usage', 'bad_limit', 'bad_membership'])
def test_bad_observation_never_reports_unlimited_memory(tmp_path, failure):
    proc, cg = fixture(tmp_path)
    counters(cg, 1000, 500)
    if failure == 'missing_host': (proc / 'meminfo').unlink()
    if failure == 'missing_usage': (cg / 'memory.current').unlink()
    if failure == 'bad_limit': (cg / 'memory.max').write_text('broken')
    if failure == 'bad_membership': (proc / 'self/cgroup').write_text('broken')
    with pytest.raises(RuntimeError, match='observation unavailable'):
        linux_free_percent(proc, cg)
