"""A stand-in for `claude -p ... --output-format stream-json` (tests/test_chat_claude.py): it records its argv, then
answers like Claude Code would, calling the inspector's MCP server of its --mcp-config for real (one tool call).

FAKE_CLAUDE_LOG: a file each run appends {"argv", "pid", "cwd"} to. FAKE_CLAUDE_MODE: "answer" (default), "hang"
(prints the init line and sleeps, to be killed), "fail" (exits with code 3 after a line on stderr)."""

import json
import os
import re
import subprocess
import sys
import time
import uuid


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def opt(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def mcp_call(config, name, arguments):
    """Start the config's MCP server, initialize it and call one tool: the result's text."""
    srv = json.load(open(config))["mcpServers"]["ternary-inspector"]
    env = {**os.environ, **srv.get("env", {})}
    p = subprocess.Popen([srv["command"], *srv["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                         text=True)
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "fake", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": name, "arguments": arguments}}]
    out, _ = p.communicate("".join(json.dumps(m) + "\n" for m in msgs), timeout=60)
    resp = [json.loads(line) for line in out.splitlines()]
    return resp[-1]["result"]


def main():
    argv = sys.argv[1:]
    log = os.environ.get("FAKE_CLAUDE_LOG")
    if log:
        with open(log, "a") as f:
            f.write(json.dumps({"argv": argv, "pid": os.getpid(), "cwd": os.getcwd()}) + "\n")
    mode = os.environ.get("FAKE_CLAUDE_MODE", "answer")
    session = opt(argv, "--resume") or str(uuid.uuid4())
    emit({"type": "system", "subtype": "init", "session_id": session, "model": "fake-claude",
          "tools": ["mcp__ternary-inspector__inspect", "mcp__ternary-inspector__position"],
          "mcp_servers": [{"name": "ternary-inspector", "status": "connected"}]})
    if mode == "hang":
        time.sleep(120)
        return
    if mode == "fail":
        sys.stderr.write("fake failure\n")
        sys.exit(3)
    prompt = argv[argv.index("-p") + 1]
    m = re.search(r"trace '([0-9a-f]+)'", prompt)
    pos = re.search(r"position (\d+)", prompt)
    if m:
        name, args = "position", {"trace": m.group(1), "pos": int(pos.group(1)) if pos else 0}
    else:
        name, args = "inspect", {"text": "the cat"}
    for t in ("Let me look ", "at the trace."):
        emit({"type": "stream_event", "session_id": session,
              "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}}})
    emit({"type": "assistant", "session_id": session, "message": {"content": [
        {"type": "text", "text": "Let me look at the trace."},
        {"type": "tool_use", "id": "toolu_1", "name": f"mcp__ternary-inspector__{name}", "input": args}]}})
    res = mcp_call(opt(argv, "--mcp-config"), name, args)
    emit({"type": "user", "session_id": session, "message": {"content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": res["content"], "is_error": res["isError"]}]}})
    data = json.loads(res["content"][0]["text"])
    top = data["logit_lens"][-1]["top"][0][0] if name == "position" else data["positions"][-1]["token"]
    answer = (f"At **layer 1, position {args.get('pos', 0)}** the logit lens' top token is `{top}`.\n\n"
              "- the residual stream grows over the layers\n- position 2 matters too\n\n"
              "| head | weight |\n|---|---|\n| 0 | 0.5 |\n| 1 | 0.25 |\n\n"
              "```\nlayer 0 -> layer 1\n```\nThat is all.")
    for i in range(0, len(answer), 20):
        emit({"type": "stream_event", "session_id": session,
              "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": answer[i:i + 20]}}})
    emit({"type": "assistant", "session_id": session, "message": {"content": [{"type": "text", "text": answer}]}})
    emit({"type": "result", "subtype": "success", "is_error": False, "session_id": session, "result": answer,
          "total_cost_usd": 0.0123, "duration_ms": 2345, "num_turns": 2})


if __name__ == "__main__":
    main()
