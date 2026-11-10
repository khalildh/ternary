# Relative context of every span token

This implements the corrected design: **no span selection and no single segmentation**. From the same 18-sentence, 358-character corpus, it retains every contiguous span of length 1–5 starting at every position. These are 1,610 overlapping span occurrences representing 560 distinct span-token types. Each occurrence is connected to **every immediately adjacent span** of length up to five on its left and right. The resulting relation is a sparse observed triple `(left span token, center span token, right span token)` with a count. Sentence IDs are used transiently to construct adjacency but are not keys in the saved memory.

The memory contains 21,428 distinct observed triples. Materialized arrays take 214,280 bytes for triple coordinates and counters, 65,856 bytes for left/right pair counts used by compositional queries, and 35,904 bytes for dense width-64 ternary code vectors. The compressed `.npz` file, including the span vocabulary, is **81,258 bytes**. Python build objects and temporary memory are excluded. This is much smaller than the earlier 4.85 MB repeated sparse ternary tensor, but the two structures are **not functionally identical**: this one stores exact span-ID relationships without the tensor's repeated-write noise resilience.

## Observed and composed relationships

With left span `red ` and right span ` run`, the exact triple memory returns both `fox` and `wolf`. It returns all observed center spans, not a forced single answer.

The pair `uick ` (the five-character suffix of `quick `) and ` run` has **no exact stored triple**. Yet `fox` and `wolf` each occur separately after `uick ` and before ` run`, so combining the two observed pair relationships proposes both. The same process proposes `fox` and `wolf` for the unseen pair `red ` / ` jum`. These are candidate recombinations, not proof that the complete sequence occurred or that it is true. A one-character `f` fragment also appears lower in the candidate list.

The learned relative-context profiles of `fox` and `wolf` are identical in this designed corpus (cosine 1.0), and their sparse ternary codes share four signed trits. `fox` is less similar to its own fragments: profile cosine 0.4165 with `fo` and 0.5143 with `ox`. Thus the context of an entire span can differ from that of overlapping fragments, even though all remain tokens.

The five-character limit excludes `rabbit` as a single span token. For unseen `hite ` / ` hid` and `imid ` / ` hop`, the system proposes `hare`; it cannot propose the six-character `rabbit` as one token. The model still contains its shorter pieces. Larger spans or a recursive composition rule would be needed to make longer units.

This is a small hand-designed corpus, not a language benchmark. The composed score is a simple intersection of separately observed left and right associations. It is not a probability and can produce false combinations. The saved memory is a compact sparse span relation, while the earlier letter memory remains the mechanism tested for filling missing characters in noisy text.

## Reproduce

```sh
python all_span_token_context.py --corpus concept_space_corpus.txt --output all_span_token_context_results.json --memory-file all_span_token_context_memory.npz
```
