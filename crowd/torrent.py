"""BitTorrent metadata for crowd checkpoints (docs/crowd_training.md "Sharing checkpoints by torrent").

Each round's checkpoint is published as a single-file v1 torrent whose web seed (BEP 19, `url-list`) is the
coordinator's own /ckpt/R URL, so the first downloader gets the pieces over HTTP and later ones from peers. Browsers
join through WebTorrent (WebRTC, WebSocket trackers); native clients (aria2c, Transmission) through the usual
trackers. Peers can't forge a checkpoint: pieces are SHA-1 checked by the client, and the worker checks the whole
file against the SHA-256 the coordinator publishes.

Python because it is the coordinator's (crowd/server.py): bencode and SHA-1 over bytes it already holds.
"""

import hashlib
from urllib.parse import quote

PIECE = 1 << 16   # 64 KiB pieces: a few to a few thousand per checkpoint


def bencode(x):
    if isinstance(x, int):
        return b"i%de" % x
    if isinstance(x, str):
        x = x.encode()
    if isinstance(x, bytes):
        return b"%d:%s" % (len(x), x)
    if isinstance(x, list):
        return b"l" + b"".join(bencode(v) for v in x) + b"e"
    if isinstance(x, dict):
        items = sorted((k.encode() if isinstance(k, str) else k, v) for k, v in x.items())
        return b"d" + b"".join(bencode(k) + bencode(v) for k, v in items) + b"e"
    raise TypeError(type(x))


def bdecode(b):
    def go(i):
        c = b[i:i + 1]
        if c == b"i":
            j = b.index(b"e", i)
            return int(b[i + 1:j]), j + 1
        if c == b"l":
            out, i = [], i + 1
            while b[i:i + 1] != b"e":
                v, i = go(i)
                out.append(v)
            return out, i + 1
        if c == b"d":
            out, i = {}, i + 1
            while b[i:i + 1] != b"e":
                k, i = go(i)
                v, i = go(i)
                out[k] = v
            return out, i + 1
        j = b.index(b":", i)
        n = int(b[i:j])
        return b[j + 1:j + 1 + n], j + 1 + n
    v, end = go(0)
    if end != len(b):
        raise ValueError("trailing bytes")
    return v


def make(data: bytes, name: str, web_seed: str, trackers: list[str]):
    """The .torrent bytes and the info hash (hex) of one file."""
    pieces = b"".join(hashlib.sha1(data[i:i + PIECE]).digest() for i in range(0, max(len(data), 1), PIECE))
    info = {"name": name, "length": len(data), "piece length": PIECE, "pieces": pieces}
    meta = {"info": info, "url-list": [web_seed], "created by": "ternary crowd"}
    if trackers:
        meta["announce"] = trackers[0]
        meta["announce-list"] = [[t] for t in trackers]
    return bencode(meta), hashlib.sha1(bencode(info)).hexdigest()


def magnet(infohash: str, name: str, web_seed: str, torrent_url: str, trackers: list[str]):
    parts = [f"xt=urn:btih:{infohash}", f"dn={quote(name)}"]
    parts += [f"tr={quote(t, safe='')}" for t in trackers]
    parts += [f"ws={quote(web_seed, safe='')}", f"xs={quote(torrent_url, safe='')}"]
    return "magnet:?" + "&".join(parts)
