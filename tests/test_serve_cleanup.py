"""ServePolicy never leaves its serve process behind: close() ends a child that ignores `quit` (SIGTERM, then
SIGKILL), close_all() closes every live policy (what atexit and the SIGTERM / SIGINT handlers run), and a parent
killed by SIGTERM takes its serve child with it. The child is a stand-in that speaks serve's `ready` line and
refuses unknown requests, as the compiled decoder does; it ignores `quit` to force the escalation."""

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from ternary.paths import ROOT

from tfs import act_rt as AR

STUBBORN = textwrap.dedent("""
    import signal, sys, time
    print("ready 512", flush=True)
    if "--ignore-term" in sys.argv:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for line in sys.stdin:
        f = line.split()
        if f and f[0] != "quit":
            print("error unknown request " + f[0], flush=True)
    time.sleep(60)                         # quit: stays up (the stub's misbehaviour)
""")


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def wait_dead(pid, t=8.0):
    end = time.monotonic() + t
    while alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    return not alive(pid)


@pytest.mark.parametrize("ignore_term", [False, True])
def test_close_escalates(ignore_term):
    cmd = [sys.executable, "-c", STUBBORN] + (["--ignore-term"] if ignore_term else [])
    p = AR.ServePolicy(cmd, timeout=10)
    pid = p.proc.pid
    assert p in AR.ServePolicy.live and alive(pid)
    t0 = time.monotonic()
    p.close(grace=0.5)
    assert wait_dead(pid, 3) and p not in AR.ServePolicy.live
    assert time.monotonic() - t0 < 5
    p.close()                              # idempotent


def test_close_all_closes_every_live_policy():
    ps = [AR.ServePolicy([sys.executable, "-c", STUBBORN], timeout=10) for _ in range(2)]
    pids = [p.proc.pid for p in ps]
    AR.close_all()
    assert all(wait_dead(pid, 8) for pid in pids) and not (set(ps) & AR.ServePolicy.live)


def test_killed_parent_takes_the_child():
    """A Python parent that starts a ServePolicy and is then sent SIGTERM (the memory guard): the handlers close
    the serve process before the parent dies."""
    parent = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from tfs import act_rt as AR
        p = AR.ServePolicy([sys.executable, "-c", {STUBBORN!r}], timeout=10)
        print(p.proc.pid, flush=True)
        time.sleep(60)
    """)
    proc = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
    child = int(proc.stdout.readline())
    assert alive(child)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=20)
    assert wait_dead(child, 8), "the serve child outlived its killed parent"
