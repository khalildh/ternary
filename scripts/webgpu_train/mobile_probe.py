"""Bounded HTTP host for an explicitly started mobile capability check."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import uuid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path); p.add_argument("results", type=Path)
    p.add_argument("--port", type=int, default=8781)
    args = p.parse_args(); args.results.mkdir(parents=True, exist_ok=True)
    routes = {"/": Path(__file__).with_suffix(".html"),
              **{"/async_probe." + ext: args.build / ("async_probe." + ext) for ext in ("js", "wasm")}}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, mime):
            self.send_response(status); self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path not in routes: return self.reply(404, b"Not found", "text/plain")
            mime = "application/wasm" if path.endswith(".wasm") else "text/javascript" if path.endswith(".js") else "text/html"
            self.reply(200, routes[path].read_bytes(), mime)

        def do_POST(self):
            try: n = int(self.headers.get("Content-Length", "0"))
            except ValueError: n = 0
            if self.path != "/result" or not 0 < n <= 65536 or self.headers.get("Transfer-Encoding"):
                return self.reply(400, b"Invalid request", "text/plain")
            self.connection.settimeout(10)
            try: result = json.loads(self.rfile.read(n))
            except (ValueError, OSError): return self.reply(400, b"Invalid JSON", "text/plain")
            if not isinstance(result, dict): return self.reply(400, b"Expected object", "text/plain")
            receipt = uuid.uuid4().hex
            (args.results / (receipt + ".json")).write_text(json.dumps(result, indent=2))
            self.reply(200, json.dumps(dict(receipt=receipt)).encode(), "application/json")

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__": main()
