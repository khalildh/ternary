"""GPU work brackets in runs/night.log (other jobs time the GPU): `with bracket("what"):` writes "factedit start
(what)" and "factedit done" on the way out, also on failure. With EDIT_NIGHT_WAIT=1 it first waits while the log's
latest "cot start", "selfhost check start" or "longtrain start" has no matching "done" (off by default: the GPU is
used regardless, the brackets only mark the time)."""

import contextlib
import os
import re
import time
from datetime import datetime
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "runs" / "night.log"
BLOCKERS = ("cot", "selfhost check", "longtrain")


def _line(msg):
    with open(LOG, "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def blocked():
    if not LOG.exists():
        return None
    open_ = {}
    for ln in LOG.read_text().splitlines():
        for b in BLOCKERS:
            if re.match(rf"^\S+ \S+ {re.escape(b)} start\b", ln):
                open_[b] = True
            elif re.match(rf"^\S+ \S+ {re.escape(b)} done\b", ln):
                open_[b] = False
    return next((b for b, v in open_.items() if v), None)


@contextlib.contextmanager
def bracket(what, gap=None, log=print):
    """gap: seconds to wait before starting (a gap between brackets; default 0, 60 with EDIT_NIGHT_WAIT=1)."""
    wait = os.environ.get("EDIT_NIGHT_WAIT") == "1"
    time.sleep(gap if gap is not None else (60 if wait else 0))
    while wait and (b := blocked()):
        log(f"[night] waiting: open '{b} start'")
        time.sleep(60)
    _line(f"factedit start ({what})")
    try:
        yield
    finally:
        _line("factedit done")
