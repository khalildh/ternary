"""Offline UTF8-byte field embeddings for the native compiled skill pipeline.

Runtime conversion is a device gather from these immutable tables, never Python
text/token parsing. ByteLevel BPE pieces are decoded to raw bytes before UTF8
validation over the complete field; no Unicode normalization is performed.
"""
import json
from pathlib import Path

import tempfile

import numpy as np

from . import token_bytes as shared

VERSION = 'utf8-bytes-v2'


def byte_alphabet():
    return {character:byte for byte,character in shared.byte_alphabet().items()}


def _validate_byte_ids(byte_ids,base_vocabulary,*,tokenizer_json,spans,payload):
    if type(base_vocabulary) is not int or base_vocabulary < 256:
        raise ValueError('invalid original base vocabulary bound')
    if len(set(map(int,byte_ids))) != 256 or any(not 0 <= int(x) < base_vocabulary for x in byte_ids):
        raise ValueError('canonical byte IDs must be distinct ordinary original-vocabulary IDs')
    spec = json.loads(Path(tokenizer_json).read_text())
    special = {row['id'] for row in spec.get('added_tokens',[]) if row.get('special')}
    if special.intersection(map(int,byte_ids)):
        raise ValueError('canonical byte ID is a special control token')
    for byte,index in enumerate(byte_ids):
        offset,length = map(int,spans[int(index)])
        if length != 1 or int(payload[offset]) != byte:
            raise ValueError('canonical byte embedding is not idempotent')


def tables(tokenizer_json,base_vocabulary):
    """Offline reference helper using the same exporter as the actor frontend."""
    with tempfile.TemporaryDirectory() as temporary:
        shared.export_token_bytes(tokenizer_json,temporary)
        path = Path(temporary)
        arrays = tuple(np.load(path/name) for name in
                       ('token_piece_offsets.npy','token_piece_bytes.npy','byte_token_ids.npy'))
    _validate_byte_ids(arrays[2],base_vocabulary,tokenizer_json=tokenizer_json,spans=arrays[0],payload=arrays[1])
    return arrays


def export(tokenizer_json,out,*,base_vocabulary):
    out = Path(out)
    metadata = shared.export_token_bytes(tokenizer_json,out)
    byte_ids = np.load(out/'byte_token_ids.npy')
    _validate_byte_ids(byte_ids,base_vocabulary,tokenizer_json=tokenizer_json,
                       spans=np.load(out/'token_piece_offsets.npy'),payload=np.load(out/'token_piece_bytes.npy'))
    manifest = dict(version=VERSION,tokenizer_sha256=metadata['tokenizer_sha256'],
                    base_vocabulary=base_vocabulary,vocabulary=metadata['tokens'],
                    unicode_normalization='none; exact UTF8 bytes',tables=metadata['files'],
                    byte_count=metadata['bytes'],max_token_bytes=metadata['max_piece_bytes'],
                    scope='immutable field embeddings; compiled routing, UTF8 validation and runtime replay required')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def reference_ids(token_ids,spans,payload,byte_ids):
    """Offline dataset/evaluation oracle; not the production converter."""
    result = []
    for token in token_ids:
        if not 0 <= token < len(spans):
            raise ValueError('field token outside immutable vocabulary')
        offset,length = map(int,spans[token])
        if length == 0:
            raise ValueError('field token has no byte representation')
        result.extend(int(byte_ids[int(byte)]) for byte in payload[offset:offset+length])
    return result
