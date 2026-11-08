"""Offline immutable tables for compiled native actor registry frontends.

Runtime decoding, schema checks and dispatch belong to Tern circuits. This file
only serializes tokenizer/approved-definition data and stable identities.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def byte_alphabet():
    """The reversible ByteLevel alphabet; never decode individual UTF8 fragments."""
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    points, extra = direct.copy(), 0
    for value in range(256):
        if value not in direct:
            direct.append(value)
            points.append(256 + extra)
            extra += 1
    return dict(zip(direct, map(chr, points)))


def export_token_bytes(tokenizer_file, directory):
    """Freeze exact raw byte pieces and existing single-byte token IDs on disk."""
    tokenizer_file, directory = Path(tokenizer_file), Path(directory)
    raw = json.loads(tokenizer_file.read_text())
    if raw["model"]["type"] != "BPE" or raw.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError("compiled actor registry currently requires ByteLevel BPE")
    alphabet = byte_alphabet()
    reverse = {character: value for value, character in alphabet.items()}
    vocab = raw["model"]["vocab"]
    specials = {int(t["id"]): t["content"] for t in raw.get("added_tokens", [])}
    tokens = {int(value): token for token, value in vocab.items()}
    tokens.update(specials)
    if set(tokens) != set(range(len(tokens))):
        raise ValueError("tokenizer IDs must be contiguous")
    pieces, offsets = [], []
    for index in range(len(tokens)):
        if index in specials:
            piece = specials[index].encode("utf8")
        else:
            try:
                piece = bytes(reverse[c] for c in tokens[index])
            except KeyError as error:
                raise ValueError("base token outside ByteLevel alphabet") from error
        offsets.append((len(pieces), len(piece)))
        pieces.extend(piece)
    byte_ids = np.asarray([vocab[alphabet[value]] for value in range(256)], np.int64)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "token_piece_offsets.npy", np.asarray(offsets, np.int64))
    np.save(directory / "token_piece_bytes.npy", np.asarray(pieces, np.uint8))
    np.save(directory / "byte_token_ids.npy", byte_ids)
    identity = dict(version=1, kind="bytelevel-token-pieces", tokens=len(tokens), bytes=len(pieces),
                    max_piece_bytes=max(length for _, length in offsets),
                    tokenizer_sha256=hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
                    files={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                           for name in ("token_piece_offsets.npy", "token_piece_bytes.npy", "byte_token_ids.npy")})
    (directory / "token_bytes.json").write_text(json.dumps(identity, indent=2) + "\n")
    return identity


def definition(name, description, params, returns, capability, operation=0):
    """Match PR285's stable definition ID; add an explicit compiled binding."""
    if not 0 <= capability <= 4294967295 or not 0 <= operation <= 255:
        raise ValueError("compiled registry binding outside bounded capability/op range")
    properties, required = {}, []
    for key, typ in params.items():
        if not typ.startswith("?"):
            required.append(key)
        typ = typ.lstrip("?")
        if typ.startswith("enum:"):
            properties[key] = {"type": "string", "enum": typ[5:].split("|")}
        elif typ in ("int", "str"):
            properties[key] = {"type": {"int": "integer", "str": "string"}[typ]}
        else:
            raise ValueError("registry schema outside the advertised bounded types")
    schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    record = dict(name=name, description=description, input_schema=schema, returns=returns)
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return {"id": hashlib.sha256(canonical.encode()).hexdigest()[:12], **record,
            "binding": {"capability": int(capability), "operation": int(operation)}, "where": "compiled-weights"}
