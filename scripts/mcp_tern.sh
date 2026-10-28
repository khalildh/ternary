#!/usr/bin/env bash
# Start the MCP server written in tern (lens/tern/mcp_server.tern), compiled: build/mcp_server is rebuilt (~5 s) when
# it is missing or older than its sources, then it replaces this shell. Arguments go to the server (--url URL).
# .mcp.json runs this; the Python server (python -m lens.mcp_server) answers the same (tests/test_mcp_tern.py).
set -euo pipefail
cd "$(dirname "$0")/.."
bin=build/mcp_server
srcs=(lens/tern/mcp_server.tern lens/tern/pyjson.tern tern/std/http.tern tern/std/json.tern tern/std/prelude.tern
      tern/compiler.py tern/x86.py tern/rt.c tern/rt_std.c)
stale=0
[ -x "$bin" ] || stale=1
if [ "$stale" = 0 ]; then
    for s in "${srcs[@]}"; do
        if [ "$s" -nt "$bin" ]; then stale=1; break; fi
    done
fi
if [ "$stale" = 1 ]; then
    mkdir -p build
    uv run python -m tern.compiler lens/tern/mcp_server.tern -o "$bin" >&2
fi
exec "$bin" "$@"
