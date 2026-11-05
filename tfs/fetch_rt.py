"""The fetch tool's runtime (docs/tfs_fetch.md): what the weights cannot do. After the compiled net
(examples/wire/fetch_net.tern, tfs/fetch.py) has forced <|fetch_data|> for an allowed call, the runtime fetches the
page, turns it into token ids and pages them into the net's copy head; the net then copies them exactly.

    f = Fetcher(allow, encode, v0, cache="pages.tfs", log="fetch.jsonl")   # encode: text -> the model's token ids
    pager = enable(model, allow, fetcher=f)        # a tfs/model.py ToolModel: its fetch net rebuilt for `allow`
    dec = model.decoder(); dec.fetch = pager       # every allowed call on dec is fetched and paged in

The runtime's checks, every one of them again here although the net made the call (defense in depth):

- the URL's origin is on the allowlist (the same rule as the net: tfs/fetch.py verdict);
- the host's addresses are all public (`ipaddress` is_global): no loopback, private, link-local, multicast or
  reserved address, and the connection goes to the address that was checked (no DNS rebinding between the check and
  the connect). Only tests turn this off (allow_private=True), and only they may map an origin to a local server
  (resolve={"https://wx.test": "http://127.0.0.1:PORT"});
- redirects: at most max_redirects, each one's target on the allowlist (and checked again); anything else fails;
- caps: max_bytes of body (cut there), max_tokens of page (cut there, <|fetch_cut|> at the end), timeout seconds per
  connection step and for the whole fetch (the fetcher process is killed past it);
- status 200 and a text/html, text/plain or xml content type, else the fetch fails;
- the page's ids are base-vocabulary ids that are not special tokens: a page that spells "<|fs_delete|>" or "<|end|>"
  is text, never a tool call or a turn boundary (the tokenizer's added tokens are dropped from it).

A failed fetch pages in <|fetch_fail|>: the net copies it like any page, so the model sees that the call failed.
Successful pages are cached in a TFS1 image (tfs/disk.py), one file per URL, beside a JSON index of the URLs: the
cache persists, a page is deleted exactly (`PageCache.delete`), the image is shared between processes (a file lock;
tfs/shared.py can merge copies of it) and committed like any image (examples/tfs_proof.tern commit). Every fetch is
logged with the SHA-256 of its page's ids (3-byte little endian, as in the image), the runtime's commitment to what it
paged in.

Plain http:// is fetched by examples/fetch_page.tern (compiled once where compiled programs run, else interpreted);
https:// by Python's urllib (tern's http module has no TLS), through the environment's proxy if there is one, and its
text extracted by the same tern program. Python here is glue: sockets for the address check, spawning the fetcher,
the tokenizer, file locks.
"""

import hashlib
import ipaddress
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ternary.paths import BUILD, ROOT

from . import disk as DK
from . import fetch as F

TOOL = ROOT / "examples" / "fetch_page.tern"
_build_lock = threading.Lock()


class Refused(Exception):
    pass


def tool_cmd():
    """examples/fetch_page.tern: its compiled binary where compiled programs run, else the interpreter."""
    from tern import target
    if os.environ.get("TFS_TOOL") == "interp" or not target.RUNS_COMPILED:
        return [sys.executable, "-m", "tern", str(TOOL)]
    exe = BUILD / "fetch_page" / "fetch_page"
    deps = [TOOL, ROOT / "tern" / "std" / "http.tern"]
    with _build_lock:
        if not exe.exists() or exe.stat().st_mtime < max(p.stat().st_mtime for p in deps):
            from tern.compiler import build
            from .shared import _flock
            exe.parent.mkdir(parents=True, exist_ok=True)
            with _flock(exe.parent / ".build.lock"):
                if not exe.exists() or exe.stat().st_mtime < max(p.stat().st_mtime for p in deps):
                    tmp = exe.with_name(f".fetch_page.{os.getpid()}")
                    build(TOOL.read_text(), str(tmp), str(TOOL))
                    os.replace(tmp, exe)
    return [str(exe)]


def origin_of(url):
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    port = f":{u.port}" if u.port else ""
    return f"{u.scheme.lower()}://{host}{port}"


def public_address(host, port, allow_private=False):
    """The first address of host, after checking that every address it resolves to is public."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise Refused(f"cannot resolve {host}: {e}") from e
    addrs = [ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos]
    if not addrs:
        raise Refused(f"no address for {host}")
    if not allow_private:
        bad = [str(a) for a in addrs if not a.is_global or a.is_multicast]
        if bad:
            raise Refused(f"{host} resolves to a non-public address ({', '.join(bad)})")
    return str(addrs[0])


def page_hash(ids):
    return hashlib.sha256(b"".join(int(t).to_bytes(3, "little") for t in ids)).hexdigest()


class PageCache:
    """Fetched pages in a TFS1 image: one file per URL (its path: 8 base-vocabulary ids from the URL's SHA-256, its text:
    the page's ids), and IMAGE.urls.json: {url: {path, sha256, fetched, final}}. Writes under a file lock, atomically."""

    def __init__(self, path, v0):
        self.path, self.v0 = Path(path), v0
        self.index_path = Path(str(path) + ".urls.json")
        self.lock = Path(str(path) + ".lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def key(self, url):
        h = hashlib.sha256(url.encode()).digest()
        return tuple(int.from_bytes(h[3 * i:3 * i + 3], "little") % self.v0 for i in range(8))

    def _load(self):
        files = DK.load(self.path)[1] if self.path.exists() else []
        index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}
        return files, index

    def _save(self, files, index):
        DK.save(self.path, self.v0, files)
        tmp = self.index_path.with_name(self.index_path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(index, indent=1, sort_keys=True))
        os.replace(tmp, self.index_path)

    def get(self, url):
        from .shared import _flock
        with _flock(self.lock, shared=True):
            files, index = self._load()
        e = index.get(url)
        if e is None:
            return None
        k = tuple(e["path"])
        for p, t in files:
            if p == k:
                assert page_hash(t) == e["sha256"], f"{self.path}: the page of {url} does not match its hash"
                return list(t)
        return None

    def put(self, url, ids, final=None):
        from .shared import _flock
        k = self.key(url)
        with _flock(self.lock):
            files, index = self._load()
            files = [(p, t) for p, t in files if p != k] + [(k, tuple(int(x) for x in ids))]
            index[url] = {"path": list(k), "sha256": page_hash(ids), "fetched": time.time(), "final": final or url}
            self._save(files, index)

    def delete(self, url):
        """Remove a URL's page from the image and the index (True if it was there)."""
        from .shared import _flock
        with _flock(self.lock):
            files, index = self._load()
            e = index.pop(url, None)
            if e is None:
                return False
            files = [(p, t) for p, t in files if p != tuple(e["path"])]
            self._save(files, index)
            return True

    def urls(self):
        return sorted(self._load()[1])


class Fetcher:
    """URL -> the page's token ids (base ids, or [<|fetch_fail|>]; <|fetch_cut|> last when cut). See the module."""

    def __init__(self, allow, encode, v0, lay=None, special=(), cache=None, log=None, max_bytes=256 * 1024,
                 max_tokens=1024, timeout=10.0, max_redirects=3, allow_private=False, resolve=None):
        self.allow = F.parse_allow(allow)
        self.encode, self.v0 = encode, v0
        self.lay = lay or F.Layout(v0)
        self.special = set(int(x) for x in special)
        self.cache = PageCache(cache, v0) if isinstance(cache, (str, Path)) else cache
        self.log = Path(log) if log else None
        self.max_bytes, self.max_tokens, self.timeout = int(max_bytes), int(max_tokens), float(timeout)
        self.max_tokens = min(self.max_tokens, F.PMAX - 1)
        self.max_redirects = int(max_redirects)
        self.allow_private = bool(allow_private)
        self.resolve = dict(resolve or {})
        if self.resolve and not self.allow_private:
            raise ValueError("fetch: resolve= maps origins to other addresses: tests only (allow_private=True)")
        self.records = []

    # ---- the pieces
    def allowed(self, url):
        return url is not None and F.verdict(url, self.allow) == "ok"

    def get(self, url):
        """One GET (no redirect followed): {status, type, location, bytes, cut, text}; Refused on a check."""
        u = urllib.parse.urlsplit(url)
        target = self.resolve.get(origin_of(url))
        cu = urllib.parse.urlsplit(target) if target else u
        scheme, host = cu.scheme, cu.hostname
        port = cu.port or (443 if scheme == "https" else 80)
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        path = urllib.parse.quote(path, safe="/?=&%:~.-_+,;@!$'()*")     # a redirect's path: no spaces, no CR / LF
        if scheme == "http":
            addr = public_address(host, port, self.allow_private)
            cmd = [*tool_cmd(), addr, str(port), u.hostname, path, str(self.max_bytes), str(int(self.timeout * 1000))]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout + 5, cwd=ROOT)
            except subprocess.TimeoutExpired as e:
                raise Refused("timed out") from e
            if r.returncode != 0 or r.stdout.startswith("error"):
                raise Refused((r.stdout.strip() or r.stderr.strip()[-300:] or "the fetcher failed")[:300])
            return parse_head(r.stdout)
        if scheme == "https":
            return self._https(url, host, port)
        raise Refused(f"scheme {scheme}")

    def _https(self, url, host, port):
        proxied = bool(urllib.request.getproxies().get("https"))
        try:
            public_address(host, port, self.allow_private)
        except Refused:
            if not proxied:
                raise                    # behind a proxy the proxy resolves (and local DNS may not): docs/tfs_fetch.md

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        opener = urllib.request.build_opener(NoRedirect)
        req = urllib.request.Request(url, headers={"User-Agent": "tern-fetch", "Accept": "text/html, text/plain",
                                                   "Accept-Encoding": "identity"})
        t0 = time.time()
        try:
            resp = opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            resp = e
        except (urllib.error.URLError, OSError) as e:
            raise Refused(str(e)[:300]) from e
        with resp:
            body = resp.read(self.max_bytes + 1)
            if time.time() - t0 > self.timeout:
                raise Refused("timed out")
            ctype = resp.headers.get("Content-Type", "")
            out = {"status": resp.status if hasattr(resp, "status") else resp.code, "type": ctype,
                   "location": resp.headers.get("Location"), "cut": int(len(body) > self.max_bytes)}
        body = body[:self.max_bytes]
        out["bytes"] = len(body)
        text = body.decode("utf-8", errors="ignore").replace("\0", " ")
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(text)
        try:
            html = ["html"] if any(k in ctype.lower() for k in ("html", "xml")) else []
            r = subprocess.run([*tool_cmd(), "--text", f.name, *html], capture_output=True, text=True,
                               timeout=self.timeout + 5, cwd=ROOT)
        finally:
            os.unlink(f.name)
        if r.returncode != 0:
            raise Refused("text extraction failed")
        out["text"] = r.stdout.strip()
        return out

    def ids(self, text):
        """The page's ids: the tokenizer's, without special / added tokens and ids outside the base vocabulary."""
        return [int(t) for t in self.encode(text) if 0 <= int(t) < self.v0 and int(t) not in self.special]

    # ---- the whole fetch
    def fetch(self, url):
        """(ids, record). Never raises: a refused or failed fetch is [<|fetch_fail|>]."""
        lay = self.lay
        rec = {"time": time.time(), "url": url, "final": url, "cached": False}
        try:
            if not self.allowed(url):
                raise Refused("not on the allowlist")
            if self.cache is not None:
                hit = self.cache.get(url)
                if hit is not None:
                    rec.update(cached=True, status=200)
                    return self._done(hit, rec)
            cur = url
            for hop in range(self.max_redirects + 1):
                r = self.get(cur)
                if r["status"] in (301, 302, 303, 307, 308) and r.get("location"):
                    nxt = urllib.parse.urljoin(cur, r["location"])
                    if origin_of(nxt) not in self.allow:
                        raise Refused(f"redirect off the allowlist: {nxt[:200]}")
                    if hop == self.max_redirects:
                        raise Refused("too many redirects")
                    cur = nxt
                    continue
                break
            rec.update(final=cur, status=r["status"], bytes=r.get("bytes"))
            if r["status"] != 200:
                raise Refused(f"status {r['status']}")
            t = r.get("type", "").lower()
            if t and not any(k in t for k in ("text/html", "text/plain", "xml")):
                raise Refused(f"content type {t[:80]}")
            ids = self.ids(r["text"])
            cut = bool(r.get("cut")) or len(ids) > self.max_tokens
            ids = ids[:self.max_tokens] + ([lay.CUT] if cut else [])
            rec["cut"] = cut
            if self.cache is not None:
                self.cache.put(url, ids, cur)
            return self._done(ids, rec)
        except Refused as e:
            rec["error"] = str(e)
            return self._done([lay.FAIL], rec)

    def _done(self, ids, rec):
        rec.update(tokens=len(ids), sha256=page_hash(ids))
        self.records.append(rec)
        if self.log is not None:
            with open(self.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return list(ids), rec

    def page(self, url):
        return self.fetch(url)[0]


def parse_head(out):
    head, _, text = out.partition("\n\n")
    r = {"text": text.strip(), "location": None}
    for line in head.splitlines():
        k, _, v = line.partition(" ")
        if k in ("status", "bytes", "cut"):
            r[k] = int(v)
        elif k in ("type", "location"):
            r[k] = v
    return r


class Pager:
    """The runtime beside a merged decoder (tfs/model.py FSDecoder.fetch): after a step at which the fetch net's forced
    <|fetch_data|> survived the arbiter (not a call quoted by the filesystem), fetch the call's URL and page its ids
    into the copy head (one page at a time: the next fetch replaces it)."""

    def __init__(self, tools, fetcher):
        self.tools, self.fetcher = tools, fetcher
        self.i = next(i for i, t in enumerate(tools.tools) if t.kind == "fetch")
        self.tool = tools.tools[self.i]

    def after(self, fdec, outs):
        code, fire = self.tools.arbitrate(outs)[self.i]
        net, lay = self.tool.net, self.tool.lay
        if fire != 1 or net.decode_code(code) != lay.DATA:
            return None
        d = fdec.decs[self.i]
        url = F.call_url(lay, d.tokens)
        ids, rec = self.fetcher.fetch(url)
        net.page(d, F.virtual_page(lay, ids))
        fdec.fetched.append({"pos": d.pos - 1, **rec})
        return rec


def enable(model, allow, fetcher=None, net_dir=None):
    """Give a merged model's fetch tool the allowlist `allow` (its net built again: the allowlist is in the net) and
    return the Pager for `fetcher` (None: no runtime; with an empty allowlist every call is denied, nothing fetched)."""
    t = model.tools.get("fetch")
    if t is None:
        raise ValueError("the model has no fetch tool (tfs.merge --tools fetch)")
    allow = F.parse_allow(allow)
    if allow != t.allow or t.net is None:
        d = Path(net_dir or tempfile.mkdtemp(prefix="tfs_fetch_net_"))
        t.allow = allow
        t.export(d)
        t.load(d)
    return Pager(model.tools, fetcher) if fetcher is not None else None


def for_chat(model, tok, allow=None, cache=None, log=None, **caps):
    """The chat backend's fetch runtime (tfs/chat.py): (Pager or None, the allowed origins). Off unless origins are
    given: a model with the fetch tool then gets a net that denies every call, and nothing is fetched. Never the
    tests' loopback exception: only public addresses are fetched from the chat. A model with fetch v2 (fetch2,
    docs/tfs_fetch2.md) gets v2's runtime (tfs/fetch2_rt.py) instead, one with fetch v3 (docs/tfs_fetch3.md) v3's."""
    if model.tools.get("dns") is not None:          # DNS in the net (docs/tfs_dns.md): on with a resolver only
        from . import dns_rt
        return dns_rt.for_chat(model, tok, allow, cache=cache, log=log, **caps)
    if model.tools.get("fetch3") is not None:
        from . import fetch3_rt
        return fetch3_rt.for_chat(model, tok, allow, cache=cache, log=log, **caps)
    if model.tools.get("fetch2") is not None:
        from . import fetch2_rt
        return fetch2_rt.for_chat(model, tok, allow, cache=cache, log=log, **caps)
    caps.pop("agent", None)                         # v1's fetcher sends its own User-Agent (tern-fetch)
    if model.tools.get("fetch") is None:
        if allow:
            raise ValueError("--fetch-allow: the model has no fetch tool (tfs.merge --tools fetch)")
        return None, []
    allow = F.parse_allow(allow)
    if not allow or tok is None:
        enable(model, [])
        return None, []
    special = list(tok.get_added_tokens_decoder())
    f = Fetcher(allow, lambda s: tok.encode(s, add_special_tokens=False).ids, model.tools.v0,
                lay=model.tools.get("fetch").lay, special=special, cache=cache, log=log, **caps)
    return enable(model, allow, fetcher=f), allow
