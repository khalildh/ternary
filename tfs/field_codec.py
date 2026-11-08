"""Offline UTF8-byte field embeddings for the native compiled skill pipeline.

Runtime conversion is a device gather from these immutable tables, never Python
text/token parsing. ByteLevel BPE pieces are decoded to raw bytes before UTF8
validation over the complete field; no Unicode normalization is performed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

VERSION = 'utf8-bytes-v2'


def byte_alphabet():
    direct = [*range(33,127),*range(161,173),*range(174,256)]
    codepoints = direct[:]
    extra = 0
    for byte in range(256):
        if byte not in direct:
            direct.append(byte)
            codepoints.append(256+extra)
            extra += 1
    return {chr(codepoint):byte for byte,codepoint in zip(direct,codepoints)}


def tables(tokenizer_json,base_vocabulary):
    tokenizer_json = Path(tokenizer_json)
    spec = json.loads(tokenizer_json.read_text())
    if spec.get('decoder',{}).get('type') != 'ByteLevel' or not isinstance(spec['model']['vocab'],dict):
        raise ValueError('canonical byte fields require a pinned ByteLevel vocabulary')
    vocab = spec['model']['vocab']
    alphabet = byte_alphabet()
    special = {int(row['id']):row['content'] for row in spec.get('added_tokens',[]) if row.get('special')}
    pieces = {int(index):piece for piece,index in vocab.items()}
    for row in spec.get('added_tokens',[]):
        index = int(row['id'])
        if index in pieces and pieces[index] != row['content']:
            raise ValueError('tokenizer has conflicting added-token content')
        pieces[index] = row['content']
    if type(base_vocabulary) is not int or not 256 <= base_vocabulary <= max(pieces)+1:
        raise ValueError('invalid original base vocabulary bound')
    byte_ids = np.full(256,-1,np.int64)
    for character,byte in alphabet.items():
        index = vocab.get(character,-1)
        if not 0 <= index < base_vocabulary or index in special:
            raise ValueError(f'ordinary base vocabulary lacks canonical byte{byte}')
        byte_ids[byte] = index
    spans = np.zeros((max(pieces)+1,2),np.int64)
    payload = bytearray()
    for index,piece in pieces.items():
        if index in special:
            raw = piece.encode('utf8')
        else:
            try:
                raw = bytes(alphabet[character] for character in piece)
            except KeyError as exc:
                raise ValueError('ordinary token is outside the ByteLevel alphabet') from exc
        spans[index] = len(payload),len(raw)
        payload.extend(raw)
    return spans,np.frombuffer(payload,dtype=np.uint8).astype(np.int64),byte_ids


def export(tokenizer_json,out,*,base_vocabulary):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    arrays = dict(zip(('token_spans','token_bytes','byte_token_ids'),tables(tokenizer_json,base_vocabulary)))
    hashes = {}
    for name,array in arrays.items():
        file = out/(name+'.npy')
        np.save(file,array)
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest = dict(version=VERSION,tokenizer_sha256=hashlib.sha256(Path(tokenizer_json).read_bytes()).hexdigest(),
                    base_vocabulary=base_vocabulary,vocabulary=len(arrays['token_spans']),
                    unicode_normalization='none; exact UTF8 bytes',tables=hashes,
                    byte_count=len(arrays['token_bytes']),max_token_bytes=int(arrays['token_spans'][:,1].max()),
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
