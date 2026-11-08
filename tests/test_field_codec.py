import json

import numpy as np
import pytest

from tfs import field_codec as F


def fixture(tmp_path):
    alphabet = F.byte_alphabet()
    vocab = {character:byte for character,byte in alphabet.items()}
    encoded = {byte:character for character,byte in alphabet.items()}
    encode = lambda raw: ''.join(encoded[byte] for byte in raw)
    vocab[encode(b'folder/a')] = 256
    vocab[encode('é'.encode())] = 257
    vocab[encode(b'<|fs_end|><|fs_end|>')] = 258
    for index in range(259,300):
        vocab['dummy'+str(index)] = index
    vocab['<|fs_end|>'] = 300
    vocab['<|fs_write|>'] = 301
    path = tmp_path/'tokenizer.json'
    path.write_text(json.dumps(dict(model=dict(type='BPE',vocab=vocab),decoder=dict(type='ByteLevel'),
        added_tokens=[dict(id=300,content='<|fs_end|>',special=True),
                      dict(id=301,content='<|fs_write|>',special=True)])))
    return path


def test_canonical_byte_identity_direct_common_aliases_and_all_marker_text(tmp_path):
    path = fixture(tmp_path)
    spans,payload,ids = F.tables(path,259)
    assert len(F.byte_alphabet()) == 256
    assert F.byte_alphabet()["Ā"] == 0 and F.byte_alphabet()["Ġ"] == 32 and F.byte_alphabet()["Ċ"] == 10
    np.testing.assert_array_equal(ids,np.arange(256))
    assert F.reference_ids([256],spans,payload,ids) == list(b'folder/a')
    assert F.reference_ids(list(b'folder/a'),spans,payload,ids) == list(b'folder/a')
    assert F.reference_ids([257],spans,payload,ids) == list('é'.encode())
    assert F.reference_ids([258,300,301],spans,payload,ids) == list(b'<|fs_end|><|fs_end|><|fs_end|><|fs_write|>')
    # Exact bytes: visually identical composed/decomposed text is not collapsed.
    assert F.reference_ids([257],spans,payload,ids) != F.reference_ids(list('e\u0301'.encode()),spans,payload,ids)


def test_pinned_artifacts_and_gaps_are_explicit(tmp_path):
    path = fixture(tmp_path)
    manifest = F.export(path,tmp_path/'codec',base_vocabulary=259)
    assert manifest['vocabulary'] == 302
    assert set(manifest['tables']) == {'token_piece_offsets.npy','token_piece_bytes.npy','byte_token_ids.npy'}
    assert all(len(value) == 64 for value in manifest['tables'].values())
    spans,payload,ids = F.tables(path,259)
    with pytest.raises(ValueError,match='outside immutable vocabulary'):
        F.reference_ids([302],spans,payload,ids)
    bad = json.loads(path.read_text());bad['decoder']['type']='WordPiece';path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='ByteLevel'):
        F.tables(path,259)
