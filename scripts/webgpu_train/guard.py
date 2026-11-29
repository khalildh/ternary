"""Mac qualification wrapper using the repository's existing process-tree guard.

One browser/native sequence, ten minutes by default and 16 GiB process-tree RSS,
with the shared-machine 25% free-memory floor. Does not schedule other jobs.
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_qualification_guard import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=600,
                        help="wall-clock limit, 60..1800 seconds (default: 600)")
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 60 <= args.seconds <= 1800:
        parser.error("--seconds must be between 60 and 1800")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a qualification command after --")
    environment = {**os.environ, "TERN_THREADS":"1", "TERN_GC_MAX_MB":"256", "TERN_GC_GROWTH":"2"}
    sys.exit(run(command, args.output, seconds=args.seconds, rss_mib=16384, environment=environment,
                 lease="user-authorized M5c browser qualification; operator serializes heavy work"))
