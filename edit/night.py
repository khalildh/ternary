"""GPU work brackets in runs/night.log (other jobs time the GPU): `with bracket("what"):` waits while the log's latest
"cot start", "selfhost check start" or "longtrain start" has no matching "done", writes "factedit start (what)",
and "factedit done" on the way out, also on failure."""

import contextlib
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
def bracket(what, gap=60, log=print):
    """gap: seconds to wait before starting (a gap between brackets)."""
    time.sleep(gap)
    while (b := blocked()):
        log(f"[night] waiting: open '{b} start'")
        time.sleep(60)
    _line(f"factedit start ({what})")
    try:
        yield
    finally:
        _line("factedit done")
