"""Reinspect a changing trusted compressed file before each dialogue turn."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys

from tfs.table_dialogue import Dialogue
from .table_dialogue import respond
from .table_transfer import inspect_table, load


class LiveTable:
    def __init__(self, models, path, *, error_budget=0, track_changes=False, recheck_after=0, adaptive=False):
        self.adaptive = adaptive
        self.policy, self.language = models
        self.path = path
        self.recheck_after = recheck_after
        self.track_changes = track_changes or bool(recheck_after)
        self.error_budget = 1 if self.track_changes else error_budget
        self.invalidate()

    def invalidate(self):
        self.digest = self.dialogue = self.revision = self.info = None

    def turn(self, item):
        try:
            data = self.path.read_bytes()
            digest = hashlib.sha256(data).digest()
            if digest != self.digest:
                self.invalidate()
                table, info = inspect_table(self.policy, data)
                if any(len(row) != len(table[0]) for row in table):
                    raise ValueError("ragged table")
                self.dialogue = Dialogue(self.language, table, error_budget=self.error_budget,
                                         track_changes=self.track_changes, recheck_after=self.recheck_after,
                                         adaptive=self.adaptive)
                self.info = info
                self.digest = digest
                self.revision = secrets.token_hex(16)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            self.invalidate()
            return dict(abstained=str(exc))

        meta = dict(revision=self.revision, **self.info)
        if item == {}:
            return dict(fields=self.dialogue.headers.copy(), **meta)
        if isinstance(item, dict):
            item = item.copy()
            if item.pop("revision", None) != self.revision:
                return dict(abstained="missing or stale revision", fields=self.dialogue.headers.copy(), **meta)
        try:
            return dict(**respond(self.dialogue, item), **meta)
        except (TypeError, ValueError) as exc:
            return dict(abstained=str(exc), **meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("--error-budget", type=int, choices=(0, 1), default=0)
    p.add_argument("--track-changes", action="store_true",
                   help="recheck settled aliases after conflicting feedback, implies --error-budget 1")
    checks = p.add_mutually_exclusive_group()
    checks.add_argument("--adaptive", action="store_true", help="learn a check interval per alias")
    checks.add_argument("--recheck-after", type=int, default=0,
                   help="revalidate each alias after N uses, implies --track-changes (0 disables)")
    args = p.parse_args()
    if args.recheck_after < 0:
        p.error("--recheck-after must be nonnegative")
    live = LiveTable(load(args.models), args.table, error_budget=args.error_budget,
                     track_changes=args.track_changes, recheck_after=args.recheck_after, adaptive=args.adaptive)
    for line in sys.stdin:
        try:
            response = live.turn(json.loads(line))
        except json.JSONDecodeError as exc:
            response = dict(abstained=str(exc))
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
