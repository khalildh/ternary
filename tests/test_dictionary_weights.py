"""Finite dictionary contents and lookup compiled to trit weights, including Metal."""
import sys

import numpy as np
import pytest

from scripts.research_dictionary import measure as D
from test_parallel import needs_gpu


@pytest.fixture(scope='module')
def reference(tmp_path_factory):
    out = tmp_path_factory.mktemp('dictionary-reference')
    D.run([sys.executable, '-m', 'tern', D.SOURCE, D.DICTIONARY, out])
    return out, D.Reference(out)


def test_all_definitions_and_unknown_mutations(reference):
    _, ref = reference
    entries = D.read_entries()
    assert len(entries) == 50
    cases, unknown = D.cases(entries)
    assert unknown >= 300
    bits = np.asarray([D.encode(w, p) for w, p in cases], np.int64)
    want = np.asarray([D.expected(entries, w, p) for w, p in cases], np.int64)
    assert np.array_equal(ref(bits), want)
    assert set(entries) >= {'act', 'action', 'actor', 'cat', 'catalog', 'weight', 'weights'}
    assert ref.meta[5] == 50 and ref.coeff.dtype == np.int8


def test_byte_codec_rejects_offsets_and_overlong_keys_do_not_alias(reference):
    _, ref = reference
    for offset in (-1, 128):
        with pytest.raises(ValueError, match='offset'):
            D.encode('actor', offset)
    words = ['actor'+'\0'*32, 'cat\0', 'catx', 'café', 'Actor', '']
    assert not ref([D.encode(w, 0) for w in words]).any()


def test_export_rejects_ambiguous_or_unrepresentable_dictionary(tmp_path):
    for contents in ('cat\tone\ncat\ttwo\n', 'a'*17+'\ttoo long\n', 'cat\t'+'x'*128+'\n'):
        source = tmp_path/'bad.tsv'
        source.write_text(contents)
        with pytest.raises(RuntimeError, match='dictionary:'):
            D.run([sys.executable, '-m', 'tern', D.SOURCE, source, tmp_path])


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    needs_gpu()
    out = tmp_path_factory.mktemp('dictionary-metal')
    weights, runner = D.export(out)
    return out, weights, runner


def test_native_export_and_metal_match_every_case(native, reference):
    out, weights, runner = native
    old, _ = reference
    for p in old.glob('*.npy'):
        assert p.read_bytes() == (weights/p.name).read_bytes()
    assert not (out/'compiler-input.tsv').exists()
    entries = D.read_entries()
    cases, _ = D.cases(entries)
    bits = np.asarray([D.encode(w, p) for w, p in cases], np.int64)
    want = np.asarray([D.expected(entries, w, p) for w, p in cases], np.int64)
    assert np.array_equal(D.metal(runner, weights, bits, out/'proof'), want)


def test_kernel_simulator_matches_native_metal(native):
    out, weights, runner = native
    bits = np.asarray([D.encode('ephemeral', 0)], np.int64)
    src, dst = out/'sim-input.npy', out/'sim-output.npy'
    np.save(src, bits)
    D.run([sys.executable, '-m', 'tern', D.RUNNER, weights, src, dst])
    assert np.array_equal(np.load(dst), D.metal(runner, weights, bits, out/'sim-compare'))


def test_changed_definition_is_retrieved_only_from_changed_weights(native):
    out, original, runner = native
    entries = D.read_entries()
    entries['ephemeral'] = 'present only in the second compiled dictionary'
    source, changed = out/'changed.tsv', out/'changed-weights'
    changed.mkdir()
    source.write_text(''.join(f'{w}\t{d}\n' for w,d in entries.items()))
    D.run([out/'dictionary-export', source, changed])
    source.unlink()
    assert (changed/'term_w.npy').read_bytes() != (original/'term_w.npy').read_bytes()
    cases = [(word, p) for word in ('ephemeral', 'actor', 'notaword') for p in range(128)]
    inputs = np.asarray([D.encode(w, p) for w,p in cases], np.int64)
    want = np.asarray([D.expected(entries, w, p) for w,p in cases], np.int64)
    assert np.array_equal(D.metal(runner, changed, inputs, out/'changed-proof'), want)
