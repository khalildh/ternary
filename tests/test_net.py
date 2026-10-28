"""stdin by lines (read_line) and the network: the TCP builtins (tcp_connect / tcp_send / tcp_recv / tcp_close) and
the HTTP client tern/std/http.tern on them, against a local Python HTTP server. Differential: the compiled program's
output must equal the interpreter's (docs/LANGUAGE.md section 14, "Standard input and the network")."""

import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

pytestmark = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled code")


def interp(src, tmp_path, stdin=b"", args=()):
    p = tmp_path / "prog.tern"
    p.write_text(src)
    r = subprocess.run([sys.executable, "-m", "tern", str(p), *args], input=stdin, capture_output=True, timeout=120,
                       cwd=ROOT)
    return r.stdout.decode(), r.returncode, r.stderr.decode()


def compiled(src, tmp_path, stdin=b"", args=()):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe), *args], input=stdin, capture_output=True,
                       timeout=90)
    return r.stdout.decode(), r.returncode, r.stderr.decode()


def same(src, tmp_path, stdin=b"", args=()):
    a = interp(src, tmp_path, stdin, args)
    b = compiled(src, tmp_path, stdin, args)
    assert a[:2] == b[:2], (a, b)
    return a


# ------------------------------------------------------------------ read_line

ECHO = """
let n = [0]
while true {
    match read_line() {
        Some(line) => {
            n[0] = n[0] + 1
            print(format("{} [{}] {}", n[0], line, len(line)))
        }
        None => { break }
    }
}
print("end", n[0])
"""


@pytest.mark.parametrize("data", [b"", b"\n", b"one\ntwo\n", b"a\r\nb\r\n\r\nlast", "h\u00e9 \u20ac\n".encode(),
                                  b"x" * 100000 + b"\ny"])
def test_read_line(data, tmp_path):
    out, code, _ = same(ECHO, tmp_path, data)
    lines = data.decode().split("\n")
    if lines[-1] == "":
        lines.pop()
    want = [f"{i + 1} [{l.removesuffix(chr(13))}] {len(l.removesuffix(chr(13)).encode())}" for i, l in enumerate(lines)]
    assert code == 0 and out.splitlines() == [*want, f"end {len(lines)}"]


@pytest.mark.parametrize("data, msg", [(b"ok\n\xff\xfe\n", "read_line(): not valid UTF-8"),
                                       (b"a\x00b\n", "read_line(): contains a NUL byte")])
def test_read_line_errors(data, msg, tmp_path):
    for run in (interp, compiled):
        out, code, err = run(ECHO, tmp_path, data)
        assert code == 1 and msg in err, (run, err)


@pytest.mark.parametrize("mode", ["interpreted", "compiled"])
def test_read_line_flushes_stdout(mode, tmp_path):
    """A prompt printed before read_line reaches a pipe before the program waits (a line protocol works)."""
    src = """
while true {
    print("ready")
    match read_line() {
        Some(l) => { print("got " + l) }
        None => { break }
    }
}
"""
    p = tmp_path / "prog.tern"
    p.write_text(src)
    if mode == "compiled":
        build(src, tmp_path / "prog")
        cmd = [str(tmp_path / "prog")]
    else:
        cmd = [sys.executable, "-m", "tern", str(p)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        assert proc.stdout.readline() == "ready\n"
        proc.stdin.write("x\n")
        proc.stdin.flush()
        assert proc.stdout.readline() == "got x\n"
        assert proc.stdout.readline() == "ready\n"
        proc.stdin.close()
        assert proc.wait(30) == 0
    finally:
        proc.kill()


# ------------------------------------------------------------------ TCP and HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, data, status=200, ctype="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def chunked(self):
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        data = "h\u00e9llo\nw\u00f6rld\n\u20ac end".encode()
        for i in range(0, len(data), 3):                  # chunks that split characters
            c = data[i:i + 3]
            self.wfile.write(b"%x\r\n" % len(c) + c + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def do_GET(self):
        if self.path.startswith("/get"):
            return self.reply(("path=" + self.path).encode())
        if self.path == "/chunked":
            return self.chunked()
        if self.path == "/close":                          # no length: the body ends with the connection
            self.send_response(200)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write("to the end \u00e9\n".encode())
            self.close_connection = True
            return
        if self.path == "/big":
            return self.reply(("0123456789" * 50000).encode())
        self.reply(b'{"error": "not found"}', 404, "application/json")

    def do_POST(self):
        got = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/sse":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for i in range(3):
                self.wfile.write(b'data: {"i": %d}\n\n' % i)
                self.wfile.flush()
                time.sleep(0.01)
            self.close_connection = True
            return
        self.reply(b"got " + got + b" " + self.headers.get("Content-Type", "").encode())


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


HTTP = """
import http
let base = args()[0]
fn show(r) {
    match r {
        Ok(x) => { print(x.status, x.reason, unwrap_or(http.header(x.headers, "content-type"), "-"), len(x.body), x.body) }
        Err(e) => { print("ERR", e) }
    }
}
show(http.get(base + "/get?" + http.urlencode([("a b", "\u00e9&x"), ("n", "3")])))
show(http.post_json(base + "/post", "{\\"k\\": \\"v\u00e9\\"}"))
show(http.get(base + "/chunked"))
show(http.get(base + "/close"))
show(http.get(base + "/missing"))
match http.get(base + "/big") {
    Ok(r) => { print(r.status, len(r.body), substr(r.body, 0, 12)) }
    Err(e) => { print("ERR", e) }
}
show(http.get("ftp://x"))
fn lines(method, url) {
    let s = http.open(method, url, "{}", [("Content-Type", "application/json")], 5000)?
    let out: list[str] = []
    while true {
        match http.read_line(s)? {
            Some(l) => { push(out, l) }
            None => { break }
        }
    }
    http.close(s)
    return Ok(out)
}
print(lines("POST", base + "/sse"))
print(lines("GET", base + "/chunked"))
"""


def test_http(server, tmp_path):
    out, code, _ = same(HTTP, tmp_path, args=[server])
    assert code == 0
    assert out.splitlines() == [
        "200 OK text/plain 28 path=/get?a+b=%C3%A9%26x&n=3",
        '200 OK text/plain 33 got {"k": "v\u00e9"} application/json',
        "200 OK - 21 h\u00e9llo", "w\u00f6rld", "\u20ac end",
        "200 OK - 14 to the end \u00e9", "",
        '404 Not Found application/json 22 {"error": "not found"}',
        "200 500000 012345678901",
        "ERR http: not an http:// URL: ftp://x",
        'Ok(["data: {"i": 0}", "", "data: {"i": 1}", "", "data: {"i": 2}", ""])',
        'Ok(["h\u00e9llo", "w\u00f6rld", "\u20ac end"])',
    ]


TCP = """
let port = parse_int(args()[0])
let h = unwrap(tcp_connect("127.0.0.1", port, 5000))
print(tcp_send(h, str_bytes("ping\\n")))
let got = unwrap(tcp_recv(h, 100))
print(bytes_str(got))
print(len(unwrap(tcp_recv(h, 100))))         # the peer closed: the end of the stream
tcp_close(h)
tcp_close(h)                                  # closed: ignored
print(tcp_send(h, str_bytes("x")), tcp_recv(h, 4))
print(tcp_connect("127.0.0.1", parse_int(args()[1]), 5000))
match tcp_connect("127.0.0.1", parse_int(args()[2]), 300) {
    Ok(s) => { print(tcp_recv(s, 10)) }      # the peer accepts but never answers
    Err(e) => { print(e) }
}
"""


def test_tcp(tmp_path):
    srv = socket.create_server(("127.0.0.1", 0))
    mute = socket.create_server(("127.0.0.1", 0))
    closed = socket.create_server(("127.0.0.1", 0))
    closed_port = closed.getsockname()[1]
    closed.close()                                         # nothing listens there

    def serve():
        for _ in range(2):                                 # one connection per run (interpreted, compiled)
            c, _ = srv.accept()
            c.sendall(b"pong " + c.recv(100))
            c.close()

    threading.Thread(target=serve, daemon=True).start()
    try:
        out, code, _ = same(TCP, tmp_path, args=[str(srv.getsockname()[1]), str(closed_port),
                                                 str(mute.getsockname()[1])])
    finally:
        srv.close()
        mute.close()
    ebadf = 'Err("[Errno 9] Bad file descriptor")'
    assert code == 0 and out.splitlines() == ["Ok(5)", "pong ping", "", "0", f"{ebadf} {ebadf}",
                                              'Err("[Errno 111] Connection refused")' if sys.platform == "linux"
                                              else 'Err("[Errno 61] Connection refused")', 'Err("timed out")']


@pytest.mark.parametrize("src, msg", [
    ('print(tcp_connect("127.0.0.1", 70000, 0))', "tcp_connect(): port 70000 out of range 0..65535"),
    ("print(tcp_recv(0, 0))", "tcp_recv(): max 0 must be at least 1"),
    ("let b = ints_zeros(1)\nb[0] = 300\nprint(tcp_send(0, b))", "tcp_send(): value 300 at 0 is not a byte"),
])
def test_tcp_runtime_errors(src, msg, tmp_path):
    for run in (interp, compiled):
        out, code, err = run(src, tmp_path)
        assert code == 1 and msg in err, (run, err)


@pytest.mark.parametrize("mode", ["", "--compiled"])
def test_http_std_tern_tests(mode):
    """tests/http_std_test.tern (URLs, query strings, the body framing) under tern.test."""
    r = subprocess.run([sys.executable, "-m", "tern.test", *filter(None, [mode]), "tests/http_std_test.tern"],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0 and "0 failed" in r.stdout, r.stdout + r.stderr
