"""Registry data is frozen offline; JSON string semantics execute trit weights."""
import json
import subprocess
import sys

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from ternary.paths import ROOT, BUILD
from tfs.actor_artifact import WireGraph
from tfs.actor_registry import byte_alphabet, definition, export_token_bytes
from tfs.act_rt import ToolSpec, tool_id


def test_definition_ids_match_advertised_pr285_registry():
    params = {"a": "int", "op": "enum:add|sub|mul|div", "b": "int", "extra": "?str"}
    record = definition("calc", "exact integer arithmetic", params, "int", capability=3)
    legacy = ToolSpec("calc", "exact integer arithmetic", params, "int", lambda **_: "")
    assert record["id"] == tool_id(legacy)
    assert record["input_schema"]["required"] == ["a", "op", "b"]
    assert not record["input_schema"]["additionalProperties"]
    assert record["binding"] == {"capability": 3, "operation": 0}
    assert definition("renamed", record["description"], params, "int", 3)["id"] != record["id"]


def check_piece_export(tokenizer_file, out):
    tk = Tokenizer.from_file(str(tokenizer_file))
    meta = export_token_bytes(tokenizer_file, out)
    offsets, pieces, byte_ids = [np.load(out / name) for name in
                                ("token_piece_offsets.npy", "token_piece_bytes.npy", "byte_token_ids.npy")]
    for text in ['{"tool":"calc","arguments":{"a":12}}', 'quote \\" and 世界 😀', "\n\t zero\x00"]:
        ids = tk.encode(text, add_special_tokens=False).ids
        raw = b"".join(bytes(pieces[start:start + length]) for start, length in offsets[ids])
        assert raw.decode("utf8") == tk.decode(ids, skip_special_tokens=False)
        assert tk.decode(byte_ids[list(raw)].tolist(), skip_special_tokens=False) == raw.decode("utf8")
    assert offsets.shape == (tk.get_vocab_size(), 2) and len(byte_ids) == 256
    assert meta["files"] and meta["tokenizer_sha256"]


def test_bytelevel_piece_tables_preserve_partial_utf8_tokens(tmp_path):
    alphabet = byte_alphabet()
    tk = Tokenizer(models.BPE({alphabet[i]: i for i in range(256)}, []))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    tk.save(str(path))
    check_piece_export(path, tmp_path / "pieces")


def test_actual_next6_tokenizer_piece_export(tmp_path):
    path = BUILD / "skills_native_next6/all_prepared/step_03973/tokenizer.json"
    if not path.exists():
        pytest.skip("local full-model tokenizer not present")
    check_piece_export(path, tmp_path)


@pytest.fixture(scope="module")
def string_decoder(tmp_path_factory):
    directory = tmp_path_factory.mktemp("actor_json_strings")
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_json_string_export.tern"),
                             str(directory), "64"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return WireGraph(directory)


def decode(net, raw):
    state, payload, done = np.zeros(9, np.int64), [], 0
    for byte, eof in [*( (b, 0) for b in raw), (0, 1)]:
        out = net.step(np.r_[state, byte, eof])
        state = out[:9]
        payload.extend(out[10:10 + int(out[9])].tolist())
        done += int(out[14])
    return state, bytes(payload), done


def test_compiled_json_string_decoder_matches_json_unicode_and_escapes(string_decoder):
    values = ["", "plain", 'A"\\/\b\f\n\r\t', "Hello 世界", "𝄞 😀", "<|act_spawn|><|calc|>", "\x00\x7f"]
    rng = np.random.default_rng(133)
    alphabet = list("ab\n\t\x00\"\\世界😀𝄞")
    for _ in range(100):
        values.append("".join(alphabet[int(i)] for i in rng.integers(len(alphabet), size=int(rng.integers(0, 12)))))
    for text in values:
        for ascii_only in (True, False):
            raw = json.dumps(text, ensure_ascii=ascii_only).encode("utf8")
            state, result, done = decode(string_decoder, raw)
            assert state[8] == 0 and done == 1, (raw, state.tolist())
            assert result == json.loads(raw).encode("utf8")
            assert state[7] == len(result)


@pytest.mark.parametrize("raw", [b'noquote', b'"short', b'"\\q"', b'"\\u12zz"', b'"\\ud800"',
                                  b'"\\udc00"', b'"\\ud800\\u0020"', b'"\x01"', b'"\xc0\x80"',
                                  b'"\xe0\x80\x80"', b'"\xed\xa0\x80"', b'"\xf4\x90\x80\x80"'])
def test_bad_strings_fail_without_recovery_or_side_effects(string_decoder, raw):
    state, _, _ = decode(string_decoder, raw)
    assert state[8] > 0
    after = string_decoder.step(np.r_[state, 34, 0])
    np.testing.assert_array_equal(after[:9], state)
    assert not after[9:].any()


def test_decoded_byte_bound_is_enforced_before_emission(string_decoder):
    state, result, done = decode(string_decoder, json.dumps("a" * 65).encode())
    assert state[8] == 5 and done == 0 and result == b"a" * 64
