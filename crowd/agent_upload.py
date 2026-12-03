"""Bounded, sequential HTTP upload spooling; no model or update semantics."""
import hashlib
import hmac
from pathlib import Path
import secrets


class ChunkUpload:
    def __init__(self, path, *, chunk_bytes, max_bytes):
        if not 1 <= chunk_bytes <= 16 << 20 or max_bytes < chunk_bytes:
            raise ValueError("invalid chunk upload budget")
        self.path = Path(path)
        if self.path.exists():
            raise ValueError("upload spool already exists")
        self.chunk_bytes, self.max_bytes = chunk_bytes, max_bytes
        self.ticket = secrets.token_urlsafe(32)
        self.received = 0
        self.total = None
        self.hashes = {}

    def authenticate(self, ticket):
        if not isinstance(ticket, str) or not hmac.compare_digest(self.ticket, ticket):
            raise ValueError("upload ticket differs")

    def put(self, ticket, offset, total, digest, body):
        self.authenticate(ticket)
        if (type(offset) is not int or type(total) is not int or
                not 0 <= offset < total <= self.max_bytes or offset % self.chunk_bytes or
                len(body) != min(self.chunk_bytes, total - offset)):
            raise ValueError("chunk offset/size exceeds upload budget")
        actual = hashlib.sha256(body).hexdigest()
        if actual != digest:
            raise ValueError("chunk digest differs")
        if self.total is not None and self.total != total:
            raise ValueError("upload size changed")
        if offset in self.hashes:
            if self.hashes[offset] != actual:
                raise ValueError("retried chunk differs")
            return self.received
        if offset != self.received:
            raise ValueError("chunk is out of order")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("xb" if offset == 0 else "ab") as stream:
            stream.write(body)
        self.total = total
        self.hashes[offset] = actual
        self.received += len(body)
        return self.received

    def finish(self, ticket, digest):
        self.authenticate(ticket)
        if self.total is None or self.received != self.total:
            raise ValueError("upload is incomplete")
        # The ordinary verifier consumes a bounded compressed bundle. Preserve
        # its existing full-update identity/replay checks after reassembly.
        with self.path.open("rb") as stream:
            data = stream.read(self.max_bytes + 1)
        if len(data) != self.total or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("reassembled upload differs")
        return data

    def clear(self):
        self.path.unlink(missing_ok=True)
