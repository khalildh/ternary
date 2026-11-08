# A 50-word dictionary compiled into weights

This experiment compiles both a finite dictionary and its exact lookup program
into sparse trit ReGLU weights, then evaluates those weights with integer Metal
kernels. The 50 brief definitions in `examples/wire/dictionary50.tsv` are authored
for this fixture. No training or network requests are involved.

```sh
uv run python -m scripts.research_dictionary.measure --out build/dictionary50-proof
uv run pytest -q -n0 tests/test_dictionary_weights.py
```

The exporter is `examples/wire/dictionary_net.tern`. At build time it shares word
prefixes, compares exact byte/length bits, and constructs a definition ROM selected
by the matched word and output cursor. Every nonzero connection is -1 or +1. The
only constant cell is 1: there is no definition byte array or integer character
table in the runtime. The sparse weights' coefficients and connection positions
encode the words and definitions.

The exported parameters are evaluated by `examples/wire/dictionary_gpu.tern`.
Its kernels only seed input wires, evaluate generic
`left_sum * max(gate_sum, 0)` operations, and gather output wires. The CPU loads
parameters, encodes input bytes, submits GPU work, and renders output bits. It
does not match words or select/copy dictionary entries. Native compiled `launch`
requires Metal; the harness checks that Metal dispatch was observed.

The lookup ABI uses 16 query bytes as 128 bits, five length bits, and seven
definition-cursor bits. Its eleven outputs are `found`, `emit`, `done`, and eight
next-byte bits. A hit emits exactly one byte at each cursor before the definition
length; at its end `done=1`. Later cursors have `found=1` but neither `emit` nor
`done`. Unknown words have all outputs zero. Matching is case sensitive, with no
stemming or normalization. The codec rejects cursors outside 0..127 and makes
overlong queries miss rather than alias a truncated key. Only canonical bit
inputs are supported. Definitions may contain 1..127 UTF-8 bytes.

## Measured result

On the Apple M4 Pro, seed 7, the first run reconstructed **50/50 complete
definitions** exactly on Metal and rejected **397 distinct unknown words**.
It checked all 128 cursor positions for every entry, plus four cursors per
unknown word, in shuffled query order: **7,988 query/cursor pairs**, with every
output cell matching an independent dictionary oracle and NumPy circuit evaluator.

The circuit has 3,871 wires, 17 layers and 17,162 nonzero trit connections. Exported
`.npy` artifacts occupy 276,274 bytes, including int64 sparse indices and headers;
that figure is not a packed-trit model size. Four native processes together took
about 1.32 seconds, including startup, Metal pipeline setup, input/output files,
and dispatch. This is a correctness probe, not a model decoding throughput claim.

Example outputs:

```text
actor      -> an independent worker that communicates by messages
dictionary -> a collection that maps words to their meanings
ephemeral  -> lasting for a very short time
trie       -> a tree that shares prefixes among stored keys
```

The harness compares interpreter/native exporter artifacts byte for byte and
removes its temporary TSV compiler input before inference. Tests additionally
replace one definition, compile a second set of weights, delete that source, and
verify that the same GPU runner returns the new definition. Kernel simulation
is also compared with native Metal. Results, hashes, inputs, outputs, generated
Metal, and dispatch logs stay under the ignored output directory.

This is a standalone compiled lookup circuit, **not yet a registered skill in
the transformer decoder**. It does not test a learned policy's calls or use of
definitions. Next integration work would add the token protocol/readout and
merge adapter, certify native decoder replay, then train calls with held-out
dictionary words. A larger dictionary needs measured circuit size and lookup
costs; this fixture does not establish that scaling result.
