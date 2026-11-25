"""Offline dictionary-weight experiment: compiler processes + NumPy reference.

The production lookup and data are compiled by dictionary_net.tern; the native
runner evaluates only trit ReGLUs on Metal. Python supplies test inputs/oracles.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from tern.compiler import build
from ternary.paths import ROOT

SOURCE = ROOT / 'examples/wire/dictionary_net.tern'
RUNNER = ROOT / 'examples/wire/dictionary_gpu.tern'
DICTIONARY = ROOT / 'examples/wire/dictionary50.tsv'


def run(command, *, cwd=ROOT, env=None):
    result = subprocess.run(list(map(str, command)), cwd=cwd, env=env,
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f'{command[0]} exited {result.returncode}:\n{result.stdout}\n{result.stderr}')
    return result


def read_entries(path=DICTIONARY):
    pairs = [line.split('\t') for line in path.read_text().splitlines() if line]
    assert len(pairs) == len(dict(pairs)), 'duplicate dictionary key'
    return dict(pairs)


def encode(word, offset):
    """Mechanical byte/bit encoding only: no word normalization or lookup."""
    if not 0 <= offset < 128:
        raise ValueError('offset must be in 0..127')
    data = word.encode('utf-8')
    bits = [(byte >> b) & 1 for byte in data[:16].ljust(16, b'\0') for b in range(8)]
    # Overlong keys receive a length (31) no stored key can match.
    length = min(len(data), 31)
    return bits + [(length >> b) & 1 for b in range(5)] + [(offset >> b) & 1 for b in range(7)]


def expected(entries, word, offset):
    text = entries.get(word)
    if text is None:
        return [0] * 11
    data = text.encode()
    byte = data[offset] if offset < len(data) else 0
    return [1, int(offset < len(data)), int(offset == len(data)), *[(byte >> b) & 1 for b in range(8)]]


class Reference:
    """Generic sparse ReGLU evaluator, with no dictionary access."""
    def __init__(self, directory):
        def load(name): return np.load(Path(directory) / f'{name}.npy', allow_pickle=False)
        self.meta = load('meta')
        assert self.meta[0] == 1
        self.inputs, self.outputs = load('input_w'), load('output_w')
        self.ops, self.terms, self.coeff = load('ops').reshape(-1, 4), load('term_w'), load('term_c')
        self.layers = load('layers').reshape(-1, 2)
        assert self.coeff.dtype == np.int8 and np.isin(self.coeff, [-1, 1]).all()
        # Check export topology: every read is from an input, constant 1, or an earlier layer.
        available = {0, *self.inputs.tolist()}
        assert len(available) == len(self.inputs) + 1
        for start, count in self.layers:
            layer = self.ops[start:start+count]
            writes = layer[:, 0].tolist()
            assert len(set(writes)) == len(writes) and not available.intersection(writes)
            for _, left, gate, end in layer:
                assert 0 <= left <= gate <= end <= len(self.terms)
                assert set(self.terms[left:end].tolist()) <= available
            available.update(writes)
        assert available == set(range(int(self.meta[1])))

    def __call__(self, inputs):
        inputs = np.asarray(inputs, np.int64)
        assert inputs.ndim == 2 and inputs.shape[1] == self.meta[2] and np.isin(inputs, [0, 1]).all()
        out = []
        for start in range(0, len(inputs), 256):
            chunk = inputs[start:start+256]
            values = np.zeros((len(chunk), self.meta[1]), np.int64)
            values[:, 0] = 1
            values[:, self.inputs] = chunk
            for wire, left, gate, end in self.ops:
                a = (values[:, self.terms[left:gate]] * self.coeff[left:gate]).sum(axis=1)
                b = (values[:, self.terms[gate:end]] * self.coeff[gate:end]).sum(axis=1)
                values[:, wire] = a * np.maximum(b, 0)
            out.append(values[:, self.outputs])
        return np.concatenate(out)


def export(out, dictionary=DICTIONARY):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    interpreted, native = out/'interpreted', out/'weights'
    interpreted.mkdir(); native.mkdir()
    # Export from a disposable source; inference receives neither its path nor text.
    temporary = out/'compiler-input.tsv'
    temporary.write_bytes(dictionary.read_bytes())
    run([sys.executable, '-m', 'tern', SOURCE, temporary, interpreted])
    exporter, runner = out/'dictionary-export', out/'dictionary-gpu'
    build(SOURCE.read_text(), exporter, str(SOURCE))
    build(RUNNER.read_text(), runner, str(RUNNER))
    print(run([exporter, temporary, native]).stdout.strip(), flush=True)
    temporary.unlink()
    for p in interpreted.glob('*.npy'):
        assert p.read_bytes() == (native/p.name).read_bytes(), f'export parity: {p.name}'
    return native, runner


def metal(runner, weights, inputs, directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    outputs, logs = [], []
    for i, start in enumerate(range(0, len(inputs), 2048)):
        src, dst = directory/f'input-{i}.npy', directory/f'output-{i}.npy'
        np.save(src, inputs[start:start+2048])
        result = run([runner, weights, src, dst], cwd=directory,
                     env={**os.environ, 'TERN_DEVICE': 'gpu', 'TERN_GPU_LOG': '1',
                          'TERN_GPU_MSL_DUMP': str(directory/'kernels.metal')})
        assert 'gpu: kernel reglu' in result.stderr, 'native Metal dispatch not observed'
        outputs.append(np.load(dst, allow_pickle=False))
        logs.append(result.stdout + result.stderr)
    (directory/'dispatch.log').write_text('\n'.join(logs))
    return np.concatenate(outputs)


def cases(entries, seed=7):
    # Exhaust every representable cursor, including after the terminator.
    result = [(word, pos) for word in entries for pos in range(128)]
    unknown = {'', 'Cat', 'ACTOR', 'ephemerall', 'a'*32, 'café', 'actor\0', 'cat\0dog'}
    for word in entries:
        unknown.update([word[:-1], word+'s', word+'x', 'x'+word])
    rng = np.random.default_rng(seed)
    for _ in range(200):
        word = str(rng.choice(list(entries)))
        i = int(rng.integers(len(word)))
        unknown.add(word[:i] + chr(int(rng.integers(97, 123))) + word[i+1:])
    unknown.difference_update(entries)
    result.extend((word, pos) for word in sorted(unknown) for pos in (0, 1, 63, 127))
    rng.shuffle(result)  # Changing query order must not leak previous lookup state.
    return result, len(unknown)


def measure(out):
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('use a new or empty output directory')
    entries = read_entries()
    assert len(entries) == 50
    weights, runner = export(out)
    ref = Reference(weights)
    queries, unknowns = cases(entries)
    inputs = np.asarray([encode(word, pos) for word, pos in queries], np.int64)
    oracle = np.asarray([expected(entries, word, pos) for word, pos in queries], np.int64)
    t0 = time.monotonic()
    cpu = ref(inputs)
    assert np.array_equal(cpu, oracle), 'compiled CPU weights disagree with independent dictionary'
    cpu_seconds = time.monotonic()-t0
    t0 = time.monotonic()
    gpu = metal(runner, weights, inputs, out/'inference-without-source')
    assert np.array_equal(gpu, oracle), 'Metal weights disagree with independent dictionary'
    gpu_seconds = time.monotonic()-t0
    # Reconstruct complete definitions from the outputs, not the oracle strings.
    indexed = {case: row for case, row in zip(queries, gpu)}
    decoded = {}
    for word in entries:
        answer = bytearray()
        for pos in range(128):
            row = indexed[word, pos]
            if row[2]: break
            assert row[0] == row[1] == 1
            answer.append(sum(int(bit) << b for b, bit in enumerate(row[3:])))
        decoded[word] = answer.decode()
    assert decoded == entries
    report = dict(entries=len(entries), exact_definitions=len(decoded), unknown_words=unknowns,
                  query_cursor_pairs=len(queries), layers=int(ref.meta[4]), wires=int(ref.meta[1]),
                  nonzero_trit_connections=len(ref.coeff), weight_artifact_bytes=sum(p.stat().st_size for p in weights.glob('*.npy')),
                  cpu_reference_seconds=cpu_seconds, metal_process_wall_seconds=gpu_seconds,
                  metal_dispatch_observed=True, source_removed_before_inference=True,
                  all_output_cells_equal=True, learned_model_tested=False,
                  artifacts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in weights.glob('*.npy')},
                  decoded_examples={w:decoded[w] for w in ('actor','dictionary','ephemeral','trie')})
    (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('build/dictionary50-proof'))
    measure(parser.parse_args().out)
