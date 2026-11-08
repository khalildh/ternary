# Extending a trained native skill checkpoint

`tfs.extend_native` appends a new compiled skill to a checkpoint that already
contains skills and native actors. It preserves existing token IDs, learned
model rows, optimizer state and actor protocol claims. It exports every fixed
skill again at the new grouped vocabulary width. The source checkpoint and
earlier runs remain separate.

This is offline preparation using the existing Python checkpoint and tokenizer
tools. Runtime model, skill execution and token arbitration remain in Tern.
It does not combine learned weights from another fine-tune, train new calls,
or establish a new capability's accuracy.

```sh
python -m tfs.extend_native SOURCE_STEP NEW_RUN/step_00224 \
  --tools dictionary --configs dictionary_configs.json
```

The configuration file contains tool constructor configurations. For example,
`{"dictionary":{"entries":[[[12,34],[56,78]]]}}` uses encoded keys and bodies.
For transfer between independently prepared vocabularies, encode content using
the common original tokenizer and check every content ID belongs to that base
vocabulary. Do not copy a donor checkpoint's tool IDs or native graph artifacts.

The helper:

- Validates the source manifest and immutable weight-source reference chain.
- Rejects replacement of an existing tool kind rather than silently ignoring its
  new configuration.
- Appends after the entire old vocabulary, including actor blocks and padding.
  Existing padding remains reserved.
- Grows grouped heads, embeddings and their optimizer state using the existing
  checkpoint growth implementation. Old unnormalized scores remain exact;
  normalized probabilities and generated choices can change as vocabulary grows.
- Re-exports old and new skill graphs at the final vocabulary. It removes the
  copied old-schema bundle reference because the new directory now owns its
  complete exported skill weights.
- Updates vocabulary bounds in actor metadata while preserving its action and
  unsupported-action claims, then rebuilds discovery tables.
- Saves `native_extension.json` and a current `native_preparation.json` with the
  previous preparation retained as provenance.

Decoder `load_cfg` accepts a run directory, a prepared checkpoint containing
`cfg.npy`, or an ordinary trainer checkpoint sharing its parent's `cfg.npy`.
A checkpoint-local configuration takes priority. Parameter selection still uses
the explicit checkpoint path.

Focused tests cover a borrowed trained bundle with grouped heads, trit embeddings
and optimizer state: old IDs, scores and actor ABI are preserved; the new
dictionary circuit executes exactly; the grown optimizer loads; invalid reference
cycles and silent tool replacements are rejected. Configuration resolution is
checked in the interpreter and native compiler, including missing-file refusal.

The consolidated PR287–294 runtime was also replayed with the preserved full
next6 checkpoint (`D768/L12/V178605`, selected step00224) and all22 components.
Eight held-out cases retained8/8 final answers and6/8 exact reference workflows.
All629 recorded token/forcing/control rows were bit-identical to the earlier
evaluation. That replay verifies the existing checkpoint on the consolidated
runtime; it is not evidence for the appended dictionary or later actor/latent
changes. Raw local evidence is under
`build/stage1/postmerge_model_shards/`. The completed run used one case per
process,140.38s summed execution and minimum31%free memory. An earlier multi-case
attempt was stopped by the25%memory guard and is retained separately.
