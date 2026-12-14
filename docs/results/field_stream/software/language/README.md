# Frozen next6 request transfer

The existing next6-l8 CPU model encodes each complete request independently.
A pooled 768-component integer feature vector feeds a margin perceptron
trained on 40 short requests. Its serialized Tern graph outputs one of
decline, minimum, maximum, sum or mean. A lexical classifier uses the same
training pairs. Neither readout is authorized to run commands in this test.
The intent benchmark does not measure schema binding or numerical execution.

On Linux, use the pinned browser export described in docs/integer_field.md.
Run from the repository root in the project Python environment.

```sh
gcc -O3 -fPIC -fwrapv -DFIELD_SCALAR -fopenmp -shared scripts/research/field_cpu/stream.c -o /tmp/language.so
OMP_NUM_THREADS=4 python -m scripts.research.field_cpu.language_probe "$model" /tmp/language.so /tmp/language-run
```

The initial splits were fixed in commit 45035af before scoring. The direct
split changes fields. Transfer rephrases the requested operation. After this
first comparison both classifiers receive all 40 labeled transfer requests.
The integer readout is rebuilt from a saved 80-record replay buffer. Two
additional hand-written splits compare both versions on identical inputs.
Reuse keeps much of the phrasing and changes the fields. Novel changes the
wording further. These are development probes, not an independent corpus.
Some prompts admit more than one interpretation. Every label and prediction
is in requests.jsonl. The module writes the equivalent grouped requests.json.

| Split | Lexical | Frozen features | Lexical after feedback | Frozen after feedback |
| --- | ---: | ---: | ---: | ---: |
| Direct | 18/20 | 16/20 | | |
| Transfer | 8/40 | 9/40 | | |
| Reuse | 4/20 | 5/20 | 20/20 | 19/20 |
| Novel | 3/20 | 10/20 | 10/20 | 11/20 |

Each split includes 20% unsupported requests. Declining every request
would score 8/40 on transfer. Requiring both original classifiers to agree
did exactly that. After correction, the frozen-feature model made eight
wrong nonzero suggestions on novel requests, including two unsupported
requests. The lexical classifier made two. The learned head remains an
offline experiment. No changes are made to the model weights or the
persistent field. The program checks byte equality of the field after
feature extraction. Its separate replay file is outside the field budget.
