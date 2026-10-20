# How the repository is organized, and what to change

The repo grew fast: 30 top-level directories, many agents committing in parallel. This page lists the organization
problems, measured, and a ranked plan: for each change the evidence, the proposed layout, the cost (files, imports,
`python -m` commands, doc links, tests that change; counted with `git grep` on 2026-10-19, branch `reorg`), the
merge-conflict risk with the work in flight, and how to roll it out in small steps that each pass
`scripts/check.py`. The ranking is value against cost. Several changes are not worth making, and say so.

Done on branch `reorg` (low risk): `ternary/paths.py` and the hardcoded paths, 94 duplicated `ROOT` definitions,
the 8 `ROOT / "runs"` writers on `RUNS`, the 10 no-op `sys.path` lines in tests, `examples/README.md`, CLAUDE.md's
Layout for the undocumented directories, the pyproject description (section "Done"). The user's decisions on
the rest are in "Decisions".

## Decisions (2026-10-19)

1. Steps 8 (shared base) and 9 (chat split) are approved, to start after the current branches (`tasm`, `tfront`,
   `mac-fixes`) merge: 8 first, then 9 in a window when no one works in `chat/`.
2. The interpretability package is called `lens`.
3. The shared package stays `ternary/` (settled): shared Python code for the experiments and tools (paths, tokenizer,
   corpora), not the language, which stays `tern/`. CLAUDE.md's Layout says so explicitly.
4. Outputs written as `ROOT / "runs" / ...`, and every other run directory, go to `RUNS` (the main checkout's
   `runs/` from a worktree): done.
5. No `wire/` move for now (step 10 dropped).
6. Steps 6 and 7 done now; step 5 (`.gitignore`) waits for `trit-tree-grow` to merge.

## Ranking

| # | change | value | cost | conflict risk now | verdict |
|---|---|---|---|---|---|
| 1 | `ternary/paths.py`, no hardcoded `/Volumes/...` | high: worktrees and other machines find `runs/`, `build/` | 6 files | low | **done** |
| 2 | `ROOT` from `ternary.paths` | low-medium: one definition instead of 115 | 94 files, one line each | low (skipped files on open branches) | **done** (94 of 115) |
| 3 | CLAUDE.md Layout: the 8 missing directories, `ternary/`, `scripts/` | medium: agents find things | 1 file | low | **done** |
| 4 | pyproject description | low | 1 line | none | **done** |
| 5 | `.gitignore`: one pattern for compiled programs under `examples/` | low-medium: no more one-line additions per program (9 so far) | 1 file | `.gitignore` is edited on `trit-tree-grow` | do after that merges |
| 6 | `examples/README.md`: an index (libraries / programs / projects) | medium: the 18 libraries are findable | 1 new file | none | **done** |
| 7 | drop the 10 redundant `sys.path.insert(ROOT)` in tests | low | 10 files | low | **done** |
| 8 | shared base in `ternary/`: tokenizer + chat render, corpora | medium-high: removes the tokenizer / corpus edges of the cycles; prerequisite for 9 | 52 import sites, with shims | medium (chat, phase0, triadic are active) | **done** (a-c; d, the shims' removal, later); the model-level cycles remain: 8e |
| 9 | split `chat/` into the harness and an interpretability package | high: `chat/` is 85% not chat | 17 modules, 357 references in 70 files, 98 `python -m chat.*` commands, `.mcp.json` | high (chat serving work is active) | **done** (`lens/`, with shims); the server's routes still import lens: 9b |
| 10 | `examples/wire/` + `wire_patch/` + `wire_stark/` → one top-level `wire/` | medium | 201 files moved, 374 references in 138 files | low-medium | **not now** (decision 5) |
| 11 | move the 18 tern libraries out of `examples/` | low | every importing program needs `TERN_PATH`: 41 programs, 299 references in 132 files, 30 `TERN_PATH=examples` uses | medium | **not worth it**: do 6 instead |
| 12 | rename `phase0/` / `phase2/` | low: names are odd, contents documented | 371 + 194 references in 138 + 47 files, 165 `python -m phase*` commands, users' muscle memory | medium | **not worth it**: CLAUDE.md describes both |
| 13 | group the research directories under `research/` | low-medium: 30 → ~14 top-level entries | ~950 references, ~165 `python -m` commands, every package's imports | medium-high | **not worth it** |
| 14 | `docs/` subfolders | low | 934 references to `docs/*.md` in 505 files (602 of them in code comments, 432 code files) | high (every doc-touching branch) | **not worth it**: llms.txt already indexes; group it by section instead |
| 15 | move committed run logs out of git | low: 777 KB (triadic/results 397 KB, 224 files; mergelab/results 380 KB, 17 files) | 241 files, 4 docs cite them | low | **not worth it**: they back the tables in triadic/README.md and docs/research_q6; policy below |

## 1-2. Path handling (done)

**Problem.** 162 module-level `X = Path(__file__)...` definitions; 115 are exactly
`ROOT = Path(__file__).resolve().parent.parent` (78 in tests). 35 files manipulate `sys.path`. Six files hardcoded
`/Volumes/PRO-G40/Code/ternary` (the survey said four): `phase0/export_t5.py`, `tests/test_storage.py`,
`triadic/lm_trigram.py`, `scripts/research/{tritq,ctxlen,ctxgpu}.py`. They were hardcoded because a worktree has
no `runs/` and `build/` (git-ignored, they exist only in the main checkout) and only a symlinked `data/`.

**Change.** `ternary/paths.py`: `ROOT` (this checkout), `MAIN` (the main checkout, found like
`git rev-parse --git-common-dir`: the worktree's `.git` file and its `commondir`, read without running git;
`TERNARY_MAIN` overrides), and `DATA` / `RUNS` / `BUILD`: this checkout's directory when it has one (a symlink
counts), else the main checkout's. In the main checkout and in a cloud clone everything is `ROOT/...` as before.
`tests/test_paths.py` checks it against `git rev-parse` and on a fake worktree. `tern/` doesn't use it.

The six hardcoded paths now use `RUNS` / `BUILD` / `DATA`; `ctxlen.py` and `tritq.py` also wrote their results to a
cwd-relative `runs/`, now `RUNS`. 94 of the 115 files with the exact `ROOT` line import it instead; skipped: `tern/`
(must stay independent), `scripts/` (run as scripts: the repo isn't on `sys.path` before the line that puts it there),
files that put `ROOT` on `sys.path` themselves (3 in phase2, 11 tests), `tests/test_grow.py` (also a script),
`tests/test_vlm.py` / `tests/test_bytelevel.py` (edited on open branches), `bench/chat_checks.py` (`ROOT` unused).

**New code** should use `from ternary.paths import ROOT, DATA, RUNS, BUILD`. The 8 files that wrote
`ROOT / "runs" / ...` now use `RUNS` (decision 4): `bench/run.py`, `chat/__main__.py` (`--bench`),
`ebm/digits.py`, `sam/digits.py`, `phase2/check_train_int.py`, `phase2/repro.py`, `tests/test_hybrid_decode.py`,
`tests/test_hybrid_sparse.py` (the real checkpoint). So do the other run directories: `phase0/train.py`'s
`RUNS_DIR` (used by phase0 / phase2 trainers), the `<repo>/runs/<sub>` constants of anomaly/, htm/ and
triadic/ (dual_memory, sam_codes, sam_mqar), `os.path.join(ROOT, "runs", ...)` in evo/ and ecoc/ (scripts: they now
put the repo on `sys.path` first), `scripts/research_q1/ties_summary.py`, and the cwd-relative `runs/...` defaults of
bilinear/, edit/, phase0/babi_rl.py, phase2/{analyze_equal_memory,checkpoint_fused,max_model}.py and
triadic/{gen_digits,gen_mnist,gen_sweep,vlm_memory_data}.py, which now hold from any directory. Left as is:
run paths passed as arguments, and tests' own temp `runs/`.

## 5-7. Small follow-ups

- **`.gitignore`.** Compiled programs land next to their sources (`tern.compiler x.tern` writes `x`); 9 are listed one
  by one, and every new compiled example adds a line (the open `trit-tree-grow` branch adds the 10th). No tracked
  file under `examples/` lacks an extension, so `examples/**/*` + `!examples/**/` + `!examples/**/*.*` ignores
  exactly the binaries. One commit, after `trit-tree-grow` merges.
- **`examples/README.md` (done).** `examples/` has 79 top-level programs; 18 of them are libraries imported by other
  programs (`trit_update` by 15, `int_tensor` 8, `attn_model` 6, `hybrid_int_kernels` / `hybrid_int_model` /
  `hybrid_model` / `int_params` / `triadic_memory` 5, `chat_gen` / `hybrid_int_decode` 4, `tinystories` 3,
  `corpus` / `int_decode` / `int_tensor_trainer` 2, `bpe_train` / `hybrid_kernels` / `int_gpu` / `int_init` 1), plus
  the projects `wire/` (201 files), `algorithms/`, `tensor_logic/`. A README with three lists (libraries and their
  importers, programs by topic, projects) gives the separation without moving anything.
- **`sys.path` in tests (done).** `pyproject.toml` sets `pythonpath = ["."]`, so `sys.path.insert(0, str(ROOT))` in 10
  tests was a no-op: removed, their `ROOT` from `ternary.paths`, and the `# noqa: E402` comments that no longer
  apply. (`tests/test_grpo.py` and `tests/test_multicore.py` insert `tests/`: kept.)

## 8. A shared base package (`ternary/`)

**Problem.** Package-level import cycles (no import-time cycle: the back edges are lazy imports inside functions):

- `phase0 → chat`: `phase0/{babi,babi_rl,finetune_chat,nla_prep,stepwise}.py` import `chat.prompts` (5),
  `chat.engine` (3), `chat.sampling` (2), `chat.tuned_lens` (1);
- `chat → phase0`: `chat/engine.py`, `chat/tuned_lens.py` import `phase0.data`; `chat → triadic`: `chat/engine.py`
  imports `triadic.export_attn`;
- `triadic → phase0`: 15 imports (`phase0.data` 7 files, `phase0.model` 5, `phase0.train`, `phase0.finetune_chat`);
  `phase0 → triadic`: `triadic.hybrid_ref` from 3 files;
- `bilinear`, `edit`, `bench`, `nla` import `chat.prompts` for the tokenizer only.

What everyone shares is small: `chat/prompts.py` (128 lines: `Tokenizer`, `render`, `render_template`, `BOS`, the
stop strings; 20 importers, 13 outside chat) and the corpus side of `phase0/data.py` (`TokenStream` 15 imports,
`vocab_size` 9, `set_corpus` / `CORPUS` / `CORPUS_HELP` 7, `DATA_DIR`, `EOT`, `tokenizer_path`).

**Change.**

```
ternary/paths.py       (done)
ternary/tokens.py      Tokenizer, render, render_template, BOS, CHAT_STOPS, TEMPLATE_STOPS   <- chat/prompts.py
ternary/corpus.py      TokenStream, corpus registry (CORPUS, set_corpus, vocab_size, ...)    <- phase0/data.py
                       (the download / encode pipelines stay in phase0/*_data.py)
```

Possibly later `ternary/config.py` for `ModelConfig` (phase0.model, 28 importers), only if the MLX model and the
integer specs converge on one config; today they don't, so not proposed.

**Cost.** About 60 import lines. `python -m phase0.data` (the download pipeline) is unchanged. `chat/prompts.py`
and the moved part of `phase0/data.py` stay as re-export shims (`from ternary.tokens import *`) until the open
branches that import them have merged, then go.

**Rollout.** (a) add `ternary/tokens.py` with the code, `chat/prompts.py` re-exports: one commit, check passes
trivially; (b) switch importers outside chat (13 files), one commit per package; (c) same for `ternary/corpus.py`;
(d) remove the shims when `git grep` finds no users on main or open branches.

**Risk.** Medium: chat, phase0 and triadic are the most active areas. The shims make each step mergeable
independently of open branches.

**Done (2026-10-19).** (a) `ternary/tokens.py` (the code of `chat/prompts.py`, which re-exports it with `ROOT`);
(b) 26 files import it: `chat/` itself, `bench/`, `bilinear/`, `nla/`, `phase0/`, the tests; `edit/` stays on the
`chat.prompts` shim while the open `fact-edit-undo-scale` branch edits it. (c) `ternary/corpus.py` (corpus_dir,
set_corpus, tokenizer_path, vocab_size, TokenStream, DATA_DIR = `ternary.paths.DATA`, EOT, CORPUS, CORPUS_HELP);
`phase0/data.py` keeps the TinyStories download / tokenizer training / encoding and re-exports the rest, its `CORPUS`
a module `__getattr__` so it follows `set_corpus`; 26 files import `ternary.corpus`. MLX is imported only when
`TokenStream` makes a batch, so `phase0.data` and the data preparation modules (web_data, mix_data, sft_data,
vlm_data, babi) now import without MLX, and `chat/dictionaries.py`'s copy of the layout (kept because phase0.data
imported MLX) is gone. (d) The shims go when no open branch imports `chat.prompts` or phase0.data's corpus names.

**Measured after (same AST scan of top-level packages).**

- `chat → phase0`: gone (was `chat/engine.py`, `chat/tuned_lens.py` → `phase0.data`). So `phase0 ↔ chat` is no longer a
  cycle; `phase0 → chat` remains one-way: `phase0/{babi,nla_prep,stepwise}.py` run models through `chat.engine` /
  `chat.sampling` / `chat.tuned_lens` (evaluation tools using the harness, not shared format).
- `triadic → phase0`: from 15 imports to 9, none for data or the tokenizer: `phase0.model` (ModelConfig, EPS, MLP,
  Attention: 5 files), `phase0.finetune_chat.masked_loss` and `phase0.train.make_optimizer` (`hybrid_ref`),
  `phase0.web_data` (`fork_merge_data`), `phase0.data.bpe_tokenizer` (`q5_corpus`).
- `phase0 → triadic`: unchanged, 3 files (`babi_rl`, `finetune_chat`, `nla_prep` → `triadic.hybrid_ref` /
  `export_attn`: fine-tuning and probing the hybrid). So `triadic ↔ phase0` remains a cycle, at the model level.
- `chat → triadic`: unchanged (`chat/engine.py` loads attention runs with `triadic.export_attn`), so
  `chat → triadic → phase0 → chat` is still a cycle through those model edges.
- `bilinear`, `bench`, `nla` no longer import `chat` for the tokenizer; what is left is real use of chat's tools
  (`chat.dictionaries`, `chat.engine`, `chat.nla_train`), which step 9 moves to `lens/`.

**8e (not approved, a proposal).** The remaining cycles are one thing: the hybrid's MLX trainer lives in `triadic/`
(`train_memory.py`, `hybrid_ref.py`, `export_attn.py`) but is built from `phase0`'s model blocks and training helpers,
and `phase0`'s chat / bAbI fine-tuning trains it back. Breaking them means either moving the shared MLX model pieces
(`ModelConfig`, the blocks, `masked_loss`, `make_optimizer`; about 30 importers) into a package of their own, or moving
the hybrid trainer and its fine-tuning scripts into one package. Both are model-code moves in the busiest
directories, larger than 8a-c, with no runtime problem to fix (every back edge is a lazy import). Recommendation:
leave them until there is a reason to touch that code anyway.

## 9. Split `chat/`

**Problem.** `chat/` is 17k lines; the harness (`server.py`, `engine.py`, `prompts.py`, `sampling.py`, `evals.py`,
`claude.py`, `__main__.py`, `static/index.html`) is ~2.5k. The rest is interpretability: `attribution`, `dla`,
`neurons`, `neuron_graph`, `tuned_lens`, `patching`, `head_survey`, `sinks`, `dictionaries`, `explain`, `nla`,
`nla_train`, `inspector`, `mcp_server`, `weak`, `develop`, `numerics`, and `static/inspect.html` (3.2k lines).
`chat/server.py` imports four of them eagerly (`inspector`, `numerics`, `patching`, `tuned_lens`) and eight lazily
for its `/api/...` routes.

**Proposed layout.**

```
chat/      server, engine, sampling, evals, claude, __main__, static/index.html   (the harness)
lens/      attribution, dla, neurons, neuron_graph, tuned_lens, patching, head_survey, sinks, dictionaries,
           explain, nla, nla_train, inspector, numerics, weak, develop, mcp_server, static/inspect.html
           + nla/mlx_nla.py -> lens/nla_mlx.py (the MLX side of nla_train)
```

The name is `lens` (decision 2).
The server's interpretability routes move with them: `lens/routes.py` registers handlers on the chat server, so
`chat` doesn't import `lens` and `lens` imports `chat.engine` (or, after step 8, only `ternary`).

**Cost.** 17 modules and one HTML file moved; 357 references in 70 files (19 in chat, 21 tests, 16 docs, 3
bilinear, 2 nla, CLAUDE.md, llms.txt, pyproject's `nla` extra comment, `.mcp.json`); 98 `python -m chat.*`
command strings, ~88 of them for the moved modules (`chat.nla` 20, `chat.tuned_lens` 12, `chat.develop` 12,
`chat.dictionaries` 11, `chat.nla_train` 10, `chat.explain` 10, `chat.neurons` 9, ...); 46 relative imports inside
chat. Outside the repo: anyone's MCP config that runs `python -m chat.mcp_server`. Stubs `chat/<name>.py` that run
`lens.<name>` keep old commands working for one cycle.

**Rollout.** After step 8. One commit per cluster, each passing the check: (a) `lens/` with the route registry, the
server unchanged; (b) dictionaries + attribution + neuron_graph + inspector + inspect.html (the inspector);
(c) tuned_lens + patching + dla + sinks + head_survey + numerics; (d) nla + nla_train + explain + weak + develop +
`nla/`; (e) mcp_server and `.mcp.json`; (f) stubs out after a cycle.

**Risk.** High while chat serving / GRPO work is in flight (agents `tern-chat-serving`, `grpo-v2`, `tern-grpo`
are active): wait until those branches merge, then do (a)-(e) in one sitting with nobody else in `chat/`.

**Done (2026-10-19)**, in four commits instead of the clusters above (no open branch touched `chat/`):
(1) `git mv` of the 17 modules and `static/inspect.html` to `lens/` (history follows: `git log --follow
lens/dictionaries.py`), their imports of the harness made absolute (`chat.engine`, `chat.server`, `chat.claude`),
the server importing them from `lens`, loading its optional ones as `lens.<name>` and serving `/inspect` from
`lens/static/`, the MCP server started as `lens.mcp_server`, and the importers in `bilinear/`, `nla/`, `phase0/` and
the tests; (2) shims `chat/<module>.py`: importing one puts the `lens` module itself in `sys.modules` (one module
object, so monkeypatching either path works), and `python -m chat.<module>` runs `lens.<module>`'s main through
`runpy` (`tests/test_lens_shims.py`); (3) docs, llms.txt, CLAUDE.md, docstrings, argparse prog names and the
servers' hints say `lens/` and `python -m lens.X` (66 files, 346 references); provenance labels written into output
files (`"chat.dictionaries numpy"`, `"chat.explain audit"`, `"chat.nla"`) and committed logs keep the old names;
(4) `.mcp.json`. `nla/` (the MLX side of `nla_train`) stays a package of its own. `chat/` is now 2.6k lines of
harness plus 17 eleven-line shims.

**Measured after.** `chat → lens` 2 files (`chat/server.py` imports `inspector`, `numerics`, `patching`, `tuned_lens`
at the top and eight more lazily for its routes; `chat/__main__.py` imports `lens.explain` for `--explain`).
`lens → chat` 10 files: `chat.engine` (open_backend, run_tokenizer, hybrid_info: running models), `chat.server`
(`ApiError` in `neurons`, `nla_train`; `Chat` in `explain`'s CLI), `chat.claude` (`nla`). So `chat ↔ lens` is a
package cycle, all back edges lazy, as `chat`'s own modules were before the move. `bilinear`, `nla` and `phase0`
import `lens` for real tools; `bench` and `edit` only the harness (`chat.engine`, `chat.sampling`, `chat.prompts`).

**9b (a proposal, not approved).** Breaking `chat ↔ lens` takes the route registry of the plan: `lens/routes.py`
registers the `/inspect` and `/api/...` handlers on the server (the server would no longer import `lens`), and
`ApiError` moves to a small module both use. It is a rewrite of `chat/server.py`'s dispatch (about 40 routes), so
it's worth doing only if `chat/` must run without `lens/` or the server grows again.

## 10. One `wire/` project

`examples/wire/` (201 files: 60 programs, `cvk_models/` 29, `cvk_progs/` 33, `tprog_models/` 14, `tprog_progs/` 40,
`vm_src/` 25) is a whole project, with its Python patch tool in `wire_patch/` and its Rust prover in `wire_stark/`.
`wire/` (tern programs) + `wire/patch/` + `wire/stark/` would put it in one place. Its programs import each other
relative to the main file (`import cvk_progs.self_rand_v`), so they move intact; they import `trit_update` through
`TERN_PATH=examples`, which keeps working. Cost: 374 references in 138 files (most in `docs/wire*.md`, 10 files),
`examples/wire/` paths in tests. Value medium, risk low-medium. Not now (decision 5).

## 11-15. Not worth it

- **Libraries out of `examples/` (11).** tern resolves `import x` next to the importing file, next to the main
  file, then `TERN_PATH`, then `tern/std/` (`tern/modules.py`). The 41 programs that import a library work today
  because they sit in the same directory. Moving the libraries to `lib/` means `TERN_PATH=lib` on every command
  (hundreds of doc lines), or teaching `tern/modules.py` about the repo's layout, which would couple the language to
  this repo. The README index (6) gives the separation for free.
- **Renaming `phase0` / `phase2` (12).** phase0 is the data pipelines and the MLX model/trainer, phase2 the fused /
  merging / reproducibility experiments. Better names exist (`lm/`), but 565 references, 165 `python -m` commands
  and every agent's habits would change, for a name.
- **`research/` (13).** Each research directory is a package run with `python -m <dir>.<module>`; nesting them
  changes every command and import (~950 references) to save top-level entries. CLAUDE.md now describes every
  directory, which is what the flat list lacked.
- **`docs/` subfolders (14).** References to `docs/<name>.md` are everywhere, mostly in code comments, so a move
  is a 500-file diff conflicting with every branch. The families are already visible by prefix (`integer_*` 7,
  `wire_*` 10, `research_*` 7, `sae*` 3, `nla*` 3). If navigation is the problem, give llms.txt section headings
  (language / integer model / training / interpretability / research / side projects).
- **Run logs (15).** Policy instead of a move: raw logs go to `runs/` (git-ignored); commit only the summary table a
  doc quotes, in `<project>/results/` or the doc itself.

## Target tree

```
tern/            the language (imports nothing else in the repo)
ternary/         shared Python: paths (done), tokens, corpus (step 8)
chat/            chat harness (step 9, done: server, engine, sampling, evals, static/index.html; shims)
lens/            interpretability tools from chat/ (step 9, done); nla/ stays beside it
phase0/ phase2/  MLX: data pipelines, model, training; fused / merging / reproducibility (names kept)
triadic/         triadic memory, and the hybrid's MLX trainer (train_memory.py, hybrid_ref.py, export_attn.py)
examples/        tern programs + the libraries they import (examples/README.md index), algorithms/, tensor_logic/
examples/wire/   (stays; wire_patch/ and wire_stark/ stay top-level: decision 5)
anomaly/ bench/ bilinear/ bytelevel/ ebm/ ecoc/ edit/ evo/ grow/ htm/ mergelab/ sae/ sam/ trimem/
                 research side projects, flat, each described in CLAUDE.md
docs/            flat; indexed by llms.txt
scripts/ tests/ benchmarks/ fuzz/
data/ runs/ build/   git-ignored; from a worktree via ternary.paths
```

## Conflict risk, measured

On 2026-10-19 the branches with commits not in `no-gpu`: `trimem`, `trimem-zero` (new `trimem/`, `tests/test_trimem.py`,
`tests/test_vlm.py`, `examples/hybrid_int_*.tern`, `tern/intref_hybrid.py`), `dual-check` (`triadic/`), `repr-bytes`
and `ternary-code-head` (`bytelevel/`, `tests/test_bytelevel*.py`), `trit-tree-grow` (`.gitignore`,
`examples/trit_tree/`), `tfront` (`scripts/tparse_corpus.py`), and uncommitted work in `tern/` (`tasm`, `tfront`
and two agent worktrees). The changes done here avoid all of those files. Re-measure before each later step:

```sh
for b in $(git for-each-ref --format='%(refname:short)' refs/heads refs/remotes); do
  mb=$(git merge-base $b main) && [ "$(git rev-list --count $mb..$b)" != 0 ] &&
  echo "$b: $(git diff --name-only $mb $b | cut -d/ -f1 | sort | uniq -c | tr '\n' ' ')"; done
```

## Done (branch `reorg`)

1. `ternary/paths.py` + `tests/test_paths.py`.
2. The six hardcoded paths.
3. CLAUDE.md Layout: `edit/`, `bench/`, `nla/`, `mergelab/`, `ecoc/`, `wire_patch/`, `wire_stark/`, `fuzz/`,
   `ternary/`, `scripts/`. (`trimem/` arrives with its branch, which should add its own line.)
4. pyproject description.
5. `ROOT` from `ternary.paths` in 94 files.
6. The 8 `ROOT / "runs"` writers on `RUNS`, then every other run directory (35 files); the 10 no-op `sys.path` lines in tests; `examples/README.md`.
7. Step 8 (a-c): `ternary/tokens.py`, `ternary/corpus.py`, 52 import sites.
8. Step 9: `lens/`, shims, docs and commands, `.mcp.json`.
