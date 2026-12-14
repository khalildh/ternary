# Tensor discovery on file tools

Run `python -m scripts.research.field_cpu.software_eval /tmp/new-run` on Linux
with gzip, xz, bzip2 and sha256sum. Outputs include the saved graphs, probe
history, per-episode traces and summary. All operations use fixed argument
vectors in disposable directories. No user string becomes a command.

The graph requests experiments by integer tool ID and a five-bit file mask.
It finds a successful state and flips each fact separately. It infers
conjunctive requirements, exclusions and set/clear effects, suppresses
observed conflicting effects, constructs all edges and selects actions.
The model assumes unconditional effects and fully observed preconditions
during calibration. Sampling one-bit neighbors cannot detect all interactions.
The host supplies a catalog of six command wrappers, constructs fixtures
including compatible decoder input, invokes commands, materializes successful
stdout as files and reports file existence or rejection. The graph never
receives command strings, preconditions, effects, archive format or payload.
This experiment learns behavior within a curated catalog. It does not invent
command lines or discover installed programs.

The 36 probes use one calibration payload. After reload we test 30 new binary
payloads per mode with tool order shuffled once (seed 219). Round trips start
with the source and require an archive, restored copy, new digest and successful
check. Hidden-format runs start with an unlabeled archive and a trusted digest.
The decoder must recover the original bytes before the checksum can pass.
An independent check compares file contents with the original. In unreliable
runs each attempt has a seeded 25% chance of reporting failure without running
the command. Each failure penalizes the tool among same-length paths, with at
most five failures per tool and 24 steps per task. This uses action history,
without explicitly estimating the hidden format.

- All 30 round trips and 30 hidden-format tasks passed.
- 29 of 30 unreliable tasks passed. In episode 15 all five correct decoder
  attempts coincided with injected failures. Three deliberately changed
  payloads produced zero false verifications.
- A separate integer intent classifier uses word and bigram counts from 21
  example requests. The host tokenizes and rejects common negations and compound
  requests. The graph scores five intents including abstention. Accepted
  predictions are executed against disposable fixtures. On the 22 development
  requests 11 of 16 supported tasks passed and all six unsupported requests
  were declined. The other five were abstentions. These examples informed
  preprocessing changes and are not a blind language benchmark. The classifier
  cannot handle arbitrary instructions. Never treat it as an authorization layer.

## Hidden context across files

Run `python -m scripts.research.field_cpu.context_eval /tmp/new-stream`.
The tensor graph groups tools with identical learned transition columns.
It maintains bounded costs for which tool will work. A failure adds two
bits of cost, modeling a one-in-four transient failure. A success favors
that tool with odds capped at 16 to 1. These are heuristic scores.
A second tensor tracks transitions between successful tools in each group,
halving a row at eight observations. Its most frequent next tools receive
priority on the next file. No file name, codec ID or stream schedule is
provided to the planner. Host code copies memory between episodes.

Seed 701 uses the same files and fault positions across three policies per
condition. Each cell below gives total attempts / successful tasks out of
60. Reset forgets earlier files, carry retains the last costs and adaptive
uses the learned transition counts. The paired.json file includes first
decoder accuracy. The simulator cycles codecs in a fixed order.

| Files per format | Fault probability | Reset | Carry | Adaptive |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 180 / 60 | 298 / 60 | 125 / 60 |
| 1 | 0.25 | 275 / 59 | 342 / 60 | 206 / 58 |
| 10 | 0 | 180 / 60 | 136 / 60 | 134 / 60 |
| 10 | 0.25 | 257 / 60 | 184 / 60 | 178 / 60 |

Adaptive memory reduced attempts in all four conditions. It also completed
one fewer task than reset on the noisy rotating stream. Failures consume
attempts and the retry cap is unchanged. These experiments do not establish
a universal reliability improvement or arbitrary hidden-state inference.

## Online request grounding in a second tool catalog

Run `python -m scripts.research.field_cpu.text_tools /tmp/new-text-run` with
GNU sed, sort, uniq, wc and sha256sum. The catalog supplies fixed filenames,
arguments and stdout destinations. No command or rule is selected by parsing
the user's text. The graph learns the effects of five shuffled actions with
35 real probes against temporary files. The host supplies demonstration
pairs of a phrase and one requested artifact. Twenty teaching ticks set bits
in a 4,096-by-6 association matrix. No vocabulary rebuild, host-side
classifier fit or graph recompilation is needed to teach another word.

At inference the host case-folds and hashes unigrams and rejects a small set
of negations and unsupported alternatives. The integer graph ignores tokens
associated with multiple artifacts and unions the remaining goals. It emits
no action for an unknown request. The same graph selects experiments, learns
file transitions, derives goal states and plans. Execution reports return
through the graph. Actual output bytes are compared with an independent
Python calculation after each request.

The first development run scored 8/12. Varying the demonstration framing to
make filler words ambiguous raised this to 11/12, including three expected
abstentions. See requests.json for every prompt and trace. The unseen
paraphrase "Remove all repetitions" still produced no plan. Both compound
requests for a count and hash ran five commands. A separate reload test
teaches an arbitrary new alias without changing graph construction.

These hand-written prompts were used for development. This is a small
associative vocabulary with no syntax or broad semantic understanding.
Collisions, ambiguous instructions and unsupported modifiers can cause extra
or incorrect actions. Keep execution confined to the disposable fixtures.

## Finding options in live manuals

Run on GNU/Linux with coreutils installed under /usr/bin.

```sh
python -m scripts.research.field_cpu.manual_tools 'first 2 lines then count words' $'one two\nthree\nfour five\n'
python -m scripts.research.field_cpu.manual_eval /tmp/manual.json
```

The host reads the installed help text for head, tail, wc, cat and uniq.
A generic grammar extracts 25 short options with matching long names and
either no argument or a bounded numeric argument. A host tokenizer supplies
word features, counts and sequential clauses separated by "then". Each
stage's tensor graph ranks manual entries by weighted overlap, eliminates
options inconsistent with example outputs and abstains on tied scores.
When asked to clarify an ambiguity it selects the probe that separates the
most candidate pairs. The optional callback supplies the desired output.
The host runs subprocesses with fixed binaries and bounded stdin in isolated
directories. No shell, input paths or free-form arguments are passed through.

The 18 development requests in manual.json each have eight new ASCII inputs.
The selected command is frozen before replay. Results count a request only
when all eight outputs match the independent reference. Documentation alone
resolved 12 requests. Giving the target output for a shared sample resolved
17. The sample happened to have equal word and newline counts. One additional
graph-selected example for "how many tokens are there" resolved the tie.
This last condition therefore used 19 labeled example pairs across 18 tasks.
The reference functions supplied those labels. A real ambiguous request
needs a user or other source of desired behavior. These are single-filter
tasks. A separate test checks a two-stage pipeline with a new argument.

The grammar covers a subset of GNU help syntax. Manual ranking is lexical,
and evidence on a few samples can leave distinct behaviors indistinguishable.
This is a constrained programming-by-example experiment, with no claim of
general language comprehension or execution outside the listed binaries.

## Recovering order from final outputs

Run `python -m scripts.research.field_cpu.pipeline_discovery /tmp/pipelines.json`.
This experiment supplies one count (3) and a callback that returns desired
bytes for a selected input. Task descriptions and intermediate labels are
withheld from the learner. The host enumerates 172 one- and two-command
programs containing exactly one numeric option, executes all of them on
six possible probe inputs and groups equivalent outputs. The tensor graph
selects informative inputs, eliminates programs that disagree with the
callback, and stops when no input separates the survivors. A unique shortest
survivor wins. Equal-length ties abstain. Exhaustive probing costs many more
subprocess executions than there are calls to the labeling callback.

The graph used 17 labeled outputs across ten tasks. It returned seven
programs which reproduced all 70 corresponding test outputs on fresh data.
Counting abstentions as failures gives 70/100. It distinguished numbering
before and after taking the last three lines, and rendering tabs before
and after byte clipping. Two byte-count tasks tied with character counts
under the C locale and ASCII probes. Numbering before taking the first
three lines tied with taking the first three lines before numbering.
For the final-byte task the shortest-program preference selected one
single-command survivor among 13 matches. A finite probe set cannot prove
equivalence on arbitrary inputs. See pipelines.json for the programs,
probe IDs and held-out results.

## Searching beyond two commands

Run `python -m scripts.research.field_cpu.semantic_eval /tmp/semantic.json`.
Seven deterministic GNU filters can repeat up to six times. The 12 targets
are specified by final bytes computed in Python. Search gets no intermediate
targets, program lengths or action IDs. The host interns each distinct tuple
of intermediate outputs on the training files. For pure deterministic filters,
every continuation of identical tuples yields identical training outputs.
Breadth-first expansion visits the shallowest representative first. Tern's
integer shortest-path graph plans through those tuples with six Bellman
rounds. This preserves the minimum training length, including the identity
program. It can choose the wrong representative on unseen inputs.

There are 137,256 nonempty strings of one through six actions. Even sharing
prefixes, expanding every string on three files would evaluate 411,768
single-file transitions before caching. The three-example graph contained
754 states and 2,849 edges. Search used 5,740 external command invocations
across the one- and three-example builds combined. The counts are measured
cache misses. They exclude independent test replay. This comparison is a
work count, not a wall-time speedup. State growth can still be exponential.
Search fails explicitly at the configured state limit. Never use this cache
for stateful or nondeterministic operations.

On the same 12 new files per target (seed 741), one training example yielded
100/144 correct outputs and three yielded 136/144. At least one discovered
plan required six commands. See semantic.json for per-target lengths and
tool IDs. The tensor graph breaks ties by tool order, so these counts measure
behavioral generalization without requiring unique programs.

For refinement each task starts with one example. A failing training case
from three initial files and 24 additional stress files (seed 901) forces
a rebuild with the counterexample included. Only these labeled training
cases guide search. The 12 tasks took 20 search rounds in total. Cumulative
search and training checks used 11,718 external calls including the initial
benchmarks. A separate 18-file split per target (seed 1016) gave 210/216
correct outputs for the three-example plans and 216/216 after refinement.
An earlier split contained a training duplicate and was discarded. The
evaluator checks that the final split is unique and disjoint from all previous
inputs. This is an ASCII text-filter benchmark with hand-selected targets.
It does not establish general equivalence, unbounded synthesis or language
comprehension.

## Recurrent search with no explicit depth limit

Run `python -m scripts.research.field_cpu.frontier_eval /tmp/frontier.json`
with GNU cut and util-linux rev. In this variant the tensor graph owns the
FIFO cursor, action selection, exact duplicate checks on byte vectors, parent
links, termination and backtracking. The host serializes bytes, runs fixed
filters, grows storage when requested and reads out the reversed action IDs.
The graph can be saved with a pending result and resumed. Storage grows by
recompiling the same recurrence at a larger capacity and copying its state.

Each target trims a different pair of margins from 32 ASCII characters,
optionally reversing the result. The two available actions discard the first
character or reverse a line. Only two input/output pairs reach the solver.
Each input uses distinct characters, making the margin boundaries observable.
The program needs at least one cut per discarded character and a reversal
to change which end is trimmed. A second reversal restores forward order
when required. These long programs use repeated simple operations.

| Shortest length | Probed transitions | Distinct states | Held-out outputs |
| ---: | ---: | ---: | ---: |
| 8 | 87 | 59 | 10/10 |
| 19 | 622 | 349 | 10/10 |
| 25 | 1,109 | 604 | 10/10 |

The shared deterministic filter cache incurred 2,218 subprocess calls during
search. Test replay runs the actual commands again. See frontier.json for
the exact programs. These are separate tasks from the previous six-command
benchmark. Tests compare exact shortest programs against Python BFS for 168
start/goal cases across 12 randomly generated finite domains.

The graph has no fixed program horizon. A shortest simple path still fits
within the number of discovered output states. The default limit is 4,096
states. Queue exhaustion returns unreachable only after every stored state
has been expanded and no new state is pending. Capacity and intermediate
byte-width failures have distinct statuses. The table is scanned linearly
each tick, and space grows with the number and size of observations. Search
assumes pure deterministic filters and fully observed outputs. It does not
solve arbitrary or unbounded program synthesis.

## Observing hidden state before a single attempt

Run the following three conditions on Linux with gzip, bzip2, xz, grep and cut.

```sh
python -m scripts.research.field_cpu.active_import /tmp/import-a
python -m scripts.research.field_cpu.active_import /tmp/import-b --budget 96
python -m scripts.research.field_cpu.active_import /tmp/import-c --budget 96 --odds 3
```

Each file has an unknown codec and one of four delimiters. One import
attempt must produce the second column exactly. The graph can first ask
binary questions via 15 read-only probes. Each probe invokes either a codec
test or decompression followed by a literal separator check. The twelve
candidate actions decompress and extract a column. These are host-supplied
wrappers. Calibration measures every sensor and action against one labeled
fixture per combination and one unsupported case. The graph receives only
binary calibration matrices and subsequent answers, with shuffled columns.

Assuming equal case priors and independent sensor errors, Tern accumulates
mismatch counts. Integer weights approximate the relative likelihood of
each case. The policy probes the most balanced split of remaining weight,
breaking ties in favor of less-used sensors. It commits when one action
covers at least 99% of the weight, rejects when unsupported rows carry at
least 99%, and otherwise abstains at exhaustion. This threshold depends on
the model assumptions. Duplicate rows count as separate prior mass.

Seed 449 supplies 60 fresh supported payloads and 12 random unsupported
blobs. Paired noise sequences flip sensor answers independently of actual
command success. The action runs once with no injected errors. At 25%
noise, the three runs in observation.json gave the following results.

| Assumed error | Probe cap | Exact imports | Unsupported declined | Probes per supported file |
| --- | ---: | ---: | ---: | ---: |
| 10% | 24 | 39/60 | 8/12 | 14.5 |
| 10% | 96 | 51/60 | 7/12 | 16.8 |
| 25% | 96 | 59/60 | 12/12 | 24.5 |

The conservative policy made one wrong commitment at 25% noise. It passed
60/60 imports and declined all unsupported blobs at both zero and 10%
noise. More probes alone did not prevent errors from an overconfident
model. This measures simulated sensor corruption in a known family of
formats. It does not cover adversarial inputs, correlated failures or
open-world recognition of unsupported data.

## Asking about columns from unfamiliar experiments

Use trusted, small UTF-8 tables only. The following example asks about real
experiment data. The format graph is calibrated once on synthetic files and
the language graph is trained on 16 phrases about inventory and shipping.

```sh
pkg=scripts.research.field_cpu
python -m $pkg.table_transfer /tmp/table-model build
gzip -c experiments/sparse_associative_memory/nway_results/summary.csv > /tmp/nway.gz
python -m $pkg.table_transfer /tmp/table-model ask /tmp/nway.gz 'What is the average margin for "clean"?'
python -m $pkg.table_eval /tmp/table-eval
```

The query matched 48 rows in the mode column, with average margin about
16,246.5677. The policy infers codec and delimiter via binary observations
before parsing the table. Headers, field positions and category values are
absent from training. Host code binds one complete normalized header and
an optional double-quoted value present in a unique column. The language
graph selects minimum, maximum, sum or mean from a single learned cue.
A reduction graph computes masked integer sums, extrema and counts. Host
code rounds values to eight decimal places before aggregation and divides
the final numerator by the scale and, for means, the row count. The CLI
reports the field, filter, operation, count and detected format to make
interpretation errors visible. Integer overflow risks cause abstention.

Seed 899 tested 12 development questions on four committed Tern tables,
each in three compressed formats with shuffled columns. Across these
questions all twelve codec and delimiter combinations occur. Comparing
with independent SQLite expressions yielded 36/36 correct without sensor
noise and 36/36 at 10% simulated independent answer flips. Scoring checks
the field, operation, category, condition column, row count, file format
and result within floating-point tolerance. All ten unsupported prompts
were declined. See tables.json for question-level results and table_eval.py
for the reference expressions. The benchmark uses a narrow request grammar.
Partial header synonyms, arbitrary filters, joins and broad conversational
language are outside this evaluation. The language interface can still
misinterpret a request. The tool runs local decompression in memory and
assumes trustworthy inputs.

## Teaching field phrases and asking follow-up questions

After building the table model and nway.gz above, run this example with a
trusted packed snapshot. Omit both snapshot flags for an in-memory session.

```sh
python -m scripts.research.field_cpu.table_dialogue /tmp/table-model /tmp/nway.gz --snapshot "$packed" --out taught.state <<'EOF_INPUT'
{"phrase":"separation score","operation":"max","expected":"78124.0640625"}
"average separation score for \"clean\""
"and for \"swap2\"?"
"what about the minimum?"
"overall?"
{"phrase":"quality","operation":"max","expected":1}
"average quality"
EOF_INPUT
```

Teaching requires an unfamiliar phrase, an operation (min, max, mean or
sum), an expected number and optionally a category. The host computes
the aggregate for each numeric field. The graph intersects matching fields
with the prior candidates, using a host tolerance of 1e-8. If several
fields remain, the host suggests a next operation distinguishing the most
pairs on the current data. A contradictory answer leaves prior evidence
intact. This is supervised elimination and a coincidental unique match
can be wrong. Confirm the returned field before relying on the result.

The example identifies margin from its maximum. The two means use 48 rows
each. The subsequent minimum is -121.75416667 for swap2, and -128.32083333
over all 168 rows. Both exact and support_exact have maximum 1 and identical
unfiltered aggregates, so the quality question abstains. Explicit category
and operation fragments reuse only the last successful answer. A complete
new question starts without inheriting a filter.

The snapshot stores candidate field names keyed by the sorted original
header names. Datasets with the same headers share these definitions, so
use separate snapshots for different meanings. Reordering columns is
supported. Dialogue context and filters do not persist. On the 4,194,304-token
field, restarting retained the margin alias while the unpacked field,
numeric memory and previously saved transport rules stayed unchanged.
The snapshot remained 4,203,272 bytes. The JSON-lines interface supports
these specific correction and follow-up forms, not unrestricted dialogue.

## Remembering a clarification across fields

For an unanswered question with one literal field, a structured reply may
explicitly opt into remembering the wording. For example, send these three
JSON lines to the table dialogue command above.

```jsonl
"How high did margin get?"
{"field":"margin","operation":"max","remember":true}
"How high did load get?"
```

The host replaces the unique header and optional quoted category with
separate slots, case folds and hashes the remaining token sequence. A Tern
graph looks up and inserts digests and operation labels, refusing conflicting
labels or more than 64 records. New wording requires a new clarification.
Existing query parsing runs first. A remembered answer includes
`confirmed_phrase: true`. Omit `remember` to resolve only the current question.
A correction that changes the field or category cannot teach a template.
Only teach phrases whose full meaning is captured by the specified reduction.
The grammar cannot detect every unsupported modifier.

The digest records use the shared packed schema region and transfer across
tables using that snapshot. Field values and literal question text are not
stored in these records. Hashing is not a privacy guarantee. Use trusted
snapshots only. Storage can fill first if other schemas already use the space.

Run `python -m scripts.research.field_cpu.phrase_eval /tmp/table-model "$packed"`
on a snapshot without preexisting phrase records. Four explicit confirmations
on the nway margin column were applied after reload to nine other fields in
three experiment tables. On these constructed examples, answers matching the
field, operation, row count and SQLite result increased from 0/36 to 36/36.
All 36 requests with an additional "after Tuesday" condition abstained.
See phrases.json. This measures exact wording reuse across different fields,
not comprehension of new paraphrases. The tested snapshot stayed at 4,203,272
bytes.

### Active questions for ambiguous field names

The dialogue CLI accepts optional category values with a numeric correction.
For a table with columns group, x, y and rows A,1,7 and B,7,1, send

```json
{"phrase":"delay","operation":"sum","expected":8,"probe_categories":["A","B"]}
```

Both fields fit every whole-table statistic. The response suggests
`next_operation` min and `next_category` A. A correction with category A,
operation min and expected value 7 identifies y. Supply probe_categories
again on later corrections to keep those questions available.

Host code enumerates aggregates for the supplied categories and the full
table. A serializable Tern graph compares exact integer numerators for each
pair of fields, allowing for the answer tolerance. It chooses the first
question separating the most pairs, or abstains if none separate. Cost is
quadratic in candidate fields per question. The test with eight hidden
fields and six categories resolved all eight possibilities in three
follow-ups each using simulated correct answers. This assumes a stable table.

### Recovering from one inaccurate answer

Pass `--error-budget 1` to the dialogue CLI to tolerate one incorrect
numeric reply per alias. The default remains zero. The evidence graph counts
mismatches separately for each possible field. It removes invalid fields
immediately and rules out a valid field on the second mismatch. A reply
that would eliminate all fields raises an error and leaves evidence intact.
The same question may be asked again. Only the surviving candidates enter
the snapshot. Mismatch counts reset on reload and eliminated fields stay
eliminated.

Run `python -m scripts.research.field_cpu.noisy_fields` to reproduce
noisy_fields.json. For each of eight hidden fields, the initial sum is
correct and one binary follow-up is flipped at each possible turn in
separate trials. The default made 24 wrong identifications in 24 trials.
With one error allowed, all 48 trials succeeded, including the same first
three error positions. Clean runs took six questions instead of three.
Faulted runs took five to seven. The counts differ because later errors
are reachable only in the longer dialogues. Repeated systematic mistakes
or a changing table can still lead to an incorrect identification.

### Replanning after file replacements

For a trusted compressed file that may change between turns, run

```sh
python -m scripts.research.field_cpu.live_table /tmp/table-model data.bin
python -m scripts.research.field_cpu.live_eval /tmp/table-model
```

The first command takes JSON lines. Send `{}` to get the current fields and
revision or send a question as a JSON string. Include the returned
`revision` in every teaching or clarification object. After a stale reply,
check the new data and supply a fresh answer. Reusing an old answer with
a new token defeats the check. Live sessions keep their state in memory.

The host reads and hashes the entire file once per turn. A changed digest
drops prior aliases, noise counts, learned phrases and pending questions.
The Tern policy then selects probes to infer the codec and delimiter again.
Missing or invalid input clears the session. Use atomic file replacements.
Answers describe the bytes read at the start of each turn. Changes that are
reverted between reads are invisible, and recompression alone causes a reset.

The second command reproduces live.json. It shuffles 12 codec/delimiter
combinations and replaces a real file between synthetic dialogue turns.
All 11 stale corrections were rejected. New corrections for the same alias
identified the intended column and answered the follow-up correctly in all
11 cases. A fixed session retained the old data throughout each change.
This tests observable file changes with a known tool set. It does not
detect a change in meaning when the file stays identical.

### Changes in the meaning of a field alias

Use `--track-changes` with live_table to recheck a settled alias when a
numeric correction disagrees with its current field and fits a different
field. This implies a one-reply error budget. The tensor graph reopens
valid alternatives, counts the conflicting answer as evidence and starts
a new round of clarification. The dialogue clears the pending request and
last result so a follow-up cannot silently use the old interpretation.
Unrelated aliases are retained. A correction matching no valid column is
rejected in this mode.

Reproduce shifts.json with
`python -m scripts.research.field_cpu.alias_shifts /tmp/table-model`.
The experiment keeps one compressed file fixed and tests all 12 ordered
pairs among four columns with distinct values. After two replies teaching
the original column, each trial supplies three more numeric replies.

| Replies | Fixed mapping correct | Tracking correct |
|---|---:|---:|
| New, new, new | 0/12 | 12/12 |
| New, old, old (one outlier) | 12/12 | 12/12 |
| New, old, new (one outlier after a change) | 0/12 | 12/12 |

Tracking suspended the alias after the first conflict in all 36 trials.
A separate test covers three equal column distributions distinguishable
only by category. Feedback is simulated. The controller requires evidence
of disagreement and cannot infer a silent change. Two consistent mistakes
can still establish the wrong mapping.

### Checking an alias before reuse

The live_table option `--recheck-after N` enables change tracking and
suspends a learned alias before its next use after N successful answers.
Zero disables scheduled checks. Follow-ups count toward the same limit.
The host counts uses, clears old evidence and enumerates numeric fields.
Tern selects a distinguishing question using the most recent nonempty
probe_categories supplied for the alias. If no question separates the
fields, the alias stays ambiguous. A table with just one numeric field
has no alternative to test.

Supply fresh numeric corrections with the revision and phrase returned
by the check. Once a single candidate remains, repeat the complete
request. The previous conversational filter is discarded.

Run `python -m scripts.research.field_cpu.alias_rechecks /tmp/table-model`
to reproduce rechecks.json. Each interval covers twelve dialogues of
twelve queries each over two columns with identical distributions. The
intended column switches once at every possible position after query one,
plus one dialogue without a switch. Simulated replies are accurate.

| Uses between checks | Stale answers / 144 | Worst per dialogue | Extra replies |
|---|---:|---:|---:|
| Disabled | 66 | 11 | 0 |
| 6 | 30 | 5 | 24 |
| 3 | 12 | 2 | 72 |
| 1 | 0 | 0 | 264 |

Every check took two replies because live change tracking tolerates one
mistake. Initial teaching is excluded from the extra replies. These
numbers depend on the switch schedule and on receiving fresh feedback.

### Learning when to check

Use `--adaptive` in live_table to learn a separate interval for each
alias. The option enables change tracking and is mutually exclusive with
`--recheck-after`. Host code counts successful uses. A serializable Tern
graph tracks observed field changes and elapsed uses between resolutions,
starting with one change in 16 uses. Only settled answers update the
estimate. Multiple switches between observations can cancel out.

For observed rate p the graph selects the smallest integer k from 1 to 8
minimizing 2/k + 4p(k−1). This approximates a check costing two replies
and stale answers costing eight replies each, with stale probability
increasing linearly since the last check. These costs are experimental
assumptions. Harder ambiguities may require more replies.

Run `python -m scripts.research.field_cpu.adaptive_checks /tmp/table-model`.
See adaptive.json for all intervals. Six aliases have independent switch
probabilities of 0, 1, 5, 15, 35 and 50 percent per turn, hidden from
the policy. Each receives 80 requests. All simulated replies are correct.

The live file dialogue ran one seed, with 43 stale answers and 338 extra
replies for adaptive checks. The replay matched the stale and reply counts
for every policy and alias on that seed. The table below uses graph replay
with a two-reply oracle over 100 seeds including the live seed, totaling
48,000 requests per policy. Initial teaching is excluded.

| Interval | Stale answers | Extra replies | Weighted cost |
|---|---:|---:|---:|
| Disabled | 17,122 | 0 | 136,976 |
| 1 | 0 | 94,800 | 94,800 |
| 2 | 4,276 | 46,800 | 81,008 |
| 3 | 6,370 | 31,200 | 82,160 |
| Adaptive | 4,755 | 34,472 | 72,512 |

The best fixed cost occurred at two uses. Adaptive checks saved 12,328
replies while producing 479 more stale answers. The ranking depends on
the cost assumptions and switch distribution.

### Relearning pipelines when commands move

Run `python -m scripts.research.field_cpu.tool_drift` to reproduce drift.json.
The agent sees three numbered slots and two before/after byte examples.
A tensor frontier discovers a five-call program to remove the first two
rows and last row while preserving order. The harness invokes real tac,
tail and sort binaries over stdin. It randomly reassigns their slots
between requests, keeping each assignment stable during a request.
The evaluation uses 36 fresh files with 8–25 distinct numeric rows
each and seven hidden reassignments. Expected test bytes are used only
for scoring.

| Policy | Wrong outputs | Rediscoveries | Subprocess calls |
|---|---:|---:|---:|
| Frozen plan | 25 | 0 | 310 |
| Check examples every request | 0 | 7 | 1,673 |
| Adaptive example checks | 7 | 3 | 893 |
| Adaptive checks and stage monitor | 0 | 7 | 1,493 |
| Stage monitor alone | 0 | 7 | 1,393 |

The adaptive scheduler from the alias experiment receives program IDs
instead of column IDs. Its cost assumptions are unchanged. For monitoring,
host code records the change in line count and four first/last row
comparisons per stage. A tensor graph selects features consistent across
both example runs and flags violations before releasing output. The host
discards a flagged result, reruns synthesis with a fresh cache and retries
once. A second violation causes abstention. All policies answered every
request on this seed. Counts include discovery and verification calls.

This experiment uses trusted, side-effect-free filters. Replaying a
pipeline with external writes would require different safeguards.
Boundary checks can miss interior changes and can reject valid files
with repeated rows. Tests cover all 30 directed layout changes using
in-process stand-ins, plus a repeated-row abstention case.

### Checking every row in a learned pipeline

Run `python -m scripts.research.field_cpu.row_faults` to reproduce
row_faults.json. The optional `Agent("rows")` policy records intermediate
bytes from two demonstrations and each new run. The host assigns equal
integer IDs to byte-identical rows within each trace, including blank
records. A Tern graph infers how many rows each stage removes and whether
it copies a contiguous run from the front or back, starting at offsets
zero through three. It requires a unique rule per stage that fits both
examples. All output positions must agree with the rule. Unresolved
violations cause abstention after one rediscovery and retry.

| Four trials per case | Boundary monitor | Row monitor |
|---|---|---|
| Identical rows | 4 abstentions | 4 correct |
| Interior substitution once | 4 wrong | 4 correct after retry |
| Interior substitution on both attempts | 4 wrong | 4 abstentions |

The harness runs real command-line filters and injects a changed record
in the middle of the first stage's output on payload files. Discovery
examples stay intact. This experiment assumes nonempty files of LF-terminated
records and a fixed number of rows removed per stage. Arbitrary
sorts, content transformations and data-dependent selections fall outside
this rule family. Holding full traces increases memory use with file size
and program length.

### Sorting and removing adjacent duplicates

Run `python -m scripts.research.field_cpu.order_eval` to reproduce
order.json. The ordered policy adds three candidates to the slice rules.
The graph compares the first differing byte of adjacent records to detect
ascending or descending C-locale order and verifies record multiplicities
against the input. A separate candidate counts consecutive runs and checks
that the output contains one copy of each run in its original order.
The host encodes raw bytes and exact record IDs. Tern selects a unique
rule per stage using two demonstration traces. Ambiguity causes a retry
and then abstention if it persists.

The task is to produce the distinct records in ascending order without
the smallest record. The frontier receives two input/output examples and
three opaque slots backed by GNU sort, uniq and tail. Each of six slot
arrangements starts with a fresh agent. On five new files per arrangement
the learned three-call pipeline returned 30/30 correct results with no
retries. Test records include blank lines, prefixes, NUL and high bytes.
Python sorting and set operations are used only to score final test output.

The ordered policy requires nonempty LF-terminated files throughout,
at most 256 rows per stage and at most 512 bytes per record. Frequency
and run checks use quadratic space in the number of rows. Numeric sorting,
field-specific sort keys and locale-dependent collation remain outside
the learned rule family.

### Discovering an unknown stable sort key

Run `python -m scripts.research.field_cpu.key_eval` to reproduce keys.json.
This separate experiment asks whether a graph can infer the key column,
comparison mode and direction of a stable sort, then predict the complete
output on new inputs. The host frames TSV fields, validates signed decimal
integer strings, assigns identical records the same ID and marshals bytes.
The Tern graph parses digits, compares raw bytes and numeric values, and
computes stable ranks using the original position as the tie breaker.
It scores probes by the number of candidate pairs with different predicted
outputs. A selector graph chooses a probe. Each reply eliminates inconsistent
rules. Prediction requires one surviving rule and uses the original records
in the graph's predicted order.

The harness hides one of 12 GNU sort configurations behind a callback.
Three candidate columns, two modes and two directions are known in advance.
The probe pool contains one ambiguous example and five seeded eight-row
files. One selected probe identified each configuration. Across ten shared
held-out inputs per configuration, Tern reproduced 120/120 outputs exactly.
The GNU calls on those files provide scoring references only. This count
covers ten distinct held-out tables, each evaluated under all 12 rules.

The experiment uses stable C-locale sorts, one key, 1–8 columns, up to
128 rows and at most ten digits per field with an optional minus sign.
The numeric and bytewise modes see the same integer strings. Pairwise
comparison uses quadratic space in row count. An unfamiliar operation
can agree with a candidate on a finite probe pool. No general guarantee
of equivalence follows from identification.

### Learning byte filters before planning

Run `python -m scripts.research.field_cpu.induce_filters` to reproduce
induction.json. Five shuffled GNU tr and sed filters implement deletion,
substitution, expansion, run compression and a context-dependent rewrite.
The learner receives callbacks and the alphabet `Aab_1`. It gets no command
names, flags or list of transformation types.

The host enumerates the empty input, all single bytes and all pairs.
A Tern graph checks that extending each observed prefix preserves the earlier
output, then extracts the additional bytes for each transition. The resulting
table becomes a constant in a second graph. It looks up emissions for every
pair of previous and current bytes in parallel. The host packs the bytes
and rejects unseen inputs. Three longer checks per tool test the one-byte
context assumption before search.

Each tool required 31 discovery calls and three validation calls. On 20
shared held-out strings of length 12–49, all 100 predictions agreed with
the real filters. A tensor frontier received two before/after examples
and explored 209 transitions across 97 states using the learned graphs.
Each transition evaluated both examples without a subprocess. The selected
four-command program was executed with the real binaries and matched an
independent Python reference on all 20 held-out inputs. Discovery, validation
and scoring still use subprocesses. No runtime speedup is assumed.

This model requires deterministic, prefix-preserving output, an empty
initial response and at most one preceding input byte of context. Finite
checks can miss violations. The default probe output bound is eight bytes.
Probe count grows quadratically with alphabet size. A larger alphabet or
a different task may make direct tool execution cheaper.

### Discovering hidden filter state

Run `python -m scripts.research.field_cpu.hidden_eval` to reproduce
hidden.json. Each probe starts a fresh GNU process. The host caches
responses to input prefixes and extensions. A Tern graph subtracts the
prefix output, compares residual byte sequences, assigns equivalent
histories to states and selects the next unrepresented history to probe.
The host adds suffixes of a failed validation string as distinguishing
tests. A second serializable graph executes the resulting transitions
one byte at a time. The host drives this loop and collects emitted bytes.

The first four validation strings failed to distinguish changing the
second b on a line from changing every second b. That two-state model
matched only 1/13 development files. Adding runs of six copies of every
alphabet symbol exposed the error and produced a three-state model.
The development set includes a 1,024-byte gap between relevant symbols.

| GNU filter | States | Discovery and check calls | Development exact / 13 | Fresh exact / 20 |
|---|---:|---:|---:|---:|
| Change third a per line | 4 | 222 | 13 | 20 |
| Delete underscores | 1 | 53 | 13 | 20 |
| Squeeze consecutive b | 2 | 88 | 13 | 20 |
| Change second b per line | 3 | 203 | 13 | 20 |

After refining validation, a separate seed generated 20 new files of
50–300 bytes. On two planning examples the frontier explored 80
transitions using learned models. The selected four-command pipeline,
executed with real tools, matched an independent reference on all 20
fresh files. Probe counts exclude the separate baselines and scoring.

This assumes deterministic, resettable, prefix-preserving tools over a
supplied alphabet. Checks serve as training feedback and cannot establish
equivalence on every input. Discovery defaults to 16 states, 2,000
distinct queries and 64 output bytes per probe. Execution can process
much longer streams. The hidden state is within a single invocation.

### Persistent tool sessions and unexpected rollbacks

Run `python -m scripts.research.field_cpu.sqlite_session` to reproduce
sessions.json. Each action is a separate call on a persistent SQLite
connection. Two connections share an isolated temporary database. The
writer adjusts a counter bounded to 0–3, commits or rolls back through
four shuffled action slots. Three designated read-only calls expose the
writer's value, the reader's committed value and the transaction flag.

Learning starts from reset between probe sequences. The learner discovered
20 states from 1,004 sequences. The host extracts the transition and sensor
tables by running the learned model on every state. A serializable policy
graph propagates distances backwards from a target observation, matches
the latest readings and selects a shortest next action. Unknown, ambiguous
or unreachable observations stop execution. The host rereads all three
sensors between actions and after the last action.

Evaluation starts without giving the agent the action history. It covers
four committed values, five pending conditions (no transaction or one of
four pending values) and four target values. Success requires the target
to be visible on the other connection with no transaction left open.

| Execution | Correct / 80 | Rollbacks injected | Action calls |
|---|---:|---:|---:|
| Clean | 80 | 0 | 154 |
| Replay clean plan after disturbance | 38 | 48 | 154 |
| Reobserve and replan | 80 | 48 | 206 |

A single rollback was injected after the first action leaving a transaction
open. The other 32 tasks never triggered the fault. The longest recovery
used five actions. Counts exclude sensor calls. This tests observable
session state and a controlled disturbance. It assumes exclusive access
between reads and a resettable training fixture. All writes and rollbacks
are confined to disposable test data. This policy has no mechanism to
preserve unrelated pending edits in a shared database.

### Acting with only the committed value visible

Run `python -m scripts.research.field_cpu.sqlite_session --partial` to
reproduce partial.json. Training still uses all three sensors. Execution
reads only the second connection's committed value. Five learned states
can initially produce the same reading. The planner tracks the compatible
set, and the tensor frontier searches for sequences that bring the whole
set to a unique goal. It executes one action and filters again. An
unexpected reading reopens compatible states. The full goal still requires
the writer and reader to agree with no transaction open.

| Execution | Verified / 80 | Reported done | Actions |
|---|---:|---:|---:|
| Require unique initial reading | 0 | 0 | 0 |
| Track possible states | 80 | 80 | 230 |
| Track possible states, inject 60 rollbacks | 80 | 80 | 380 |
| Drop first command silently | 64 | 80 | 320 |
| Model one silent drop, drop first command | 80 | 80 | 346 |

The 16 false completions motivated `allow_drop=True`. The graph keeps
separate sets for histories where the drop is still possible and histories
where it has occurred. Search disallows a terminal sequence if a dropped
command could leave a wrong state with the same reading as success.
Different readings allow replanning. The runner reports completion only
when every remaining possibility is the goal.

In separate trials we dropped one action at every position of each clean
plan produced with drop tracking, including the final command. The harness
verified all 250/250 results independently, with at most six actions.
These trials include the first-position cases. There is no guarantee for
multiple drops, simultaneous faults, or inaccurate models. This bounded
search can abstain or exhaust its budget. As above, actions may commit or
discard pending work and are exercised only on isolated test data.

### Hiding writer sensors during learning and execution

Run `python -m scripts.research.field_cpu.sqlite_session --reader-only`
to reproduce reader_only.json. Only the committed value is available to
the agent. Four action slots return a constant acknowledgement. The
fixture rejects calls to the writer-value and transaction-flag sensors.
The harness still prepares isolated test states, injects faults and
independently checks transaction closure after execution.

Each action followed by a reader query is supplied as a distinguishing
suffix during discovery. Tern learns 16 states in 682 resettable probe
sequences. The goal requires the target reading to remain unchanged after
any single modeled action. This extra requirement is evaluated on the
learned transitions without issuing speculative commands on the live
session. It is specific to the counter task.

An independent audit after evaluation compared the reader signatures of
all 20 physical states and their 80 outgoing transitions. Every signature
matched a unique learned state and all 80 successor signatures agreed.
For each counter value, an open transaction with no net change and a
closed transaction give identical readings even after a subsequent
action. The four pairs collapse into shared states. A stable reading
alone cannot certify that a transaction is closed.

| Reader-only evaluation | Independently verified |
|---|---:|
| Clean tasks | 80/80 |
| Rollback schedule (60 triggered) | 80/80 |
| First command dropped, no drop tracking | 64/80 |
| First command dropped, one-drop tracking | 80/80 |
| One drop at every reachable position, separate trials | 250/250 |

The last row includes first-command trials. The same counts held with
`--seed 7`, `--seed 17` and `--seed 781`. These change the assignment of
commands to slots and the validation probes. The experiment still assumes
a resettable training environment, a fixed action vocabulary and a
deterministic system apart from the specified execution faults.

### Learning during one continuous SQLite session

Run `python -m scripts.research.field_cpu.continuous_eval` to reproduce
continuous.json. Each policy gets ten disposable databases, seeds 0–9.
Within each database 120 goals run on one uninterrupted writer/reader
pair. The harness shuffles four action slots initially and again after
40 and 80 goals. It never restores a fixture or announces the change.
The agent sees the committed value only. Each goal differs from the
previous goal. Every policy has a ceiling of 128 action calls per goal.

A recurrent Tern graph records the last observed destination and visit
count for each starting value and action sequence. It propagates values
backwards from the goal, chooses a path if one exists and otherwise tries
a least-visited sequence. The host supplies seeded tie breaks, executes
the chosen sequence until the first visible change, and sends the new
reading back to the graph. Learned edges can be overwritten after a failed
prediction. This approach models observed changes. It does not recover
the full hidden state table from the reset-based experiment.

| Policy | Verified / 1,200 | Action calls | Unverified starts | False success |
|---|---:|---:|---:|---:|
| Forget pairs at each new goal | 1,178 | 37,535 | 5 | 0 |
| Retain individual actions | 1,116 | 46,395 | 18 | 0 |
| Retain action pairs | 1,186 | 13,155 | 4 | 0 |

For retained pairs, action calls per ten-goal block summed across all
30 slot assignments fell from 6,881 to 3,384 to 1,622 to 1,268. Counts
exclude reads. There were no separate training sequences. The reader-only
reset experiment used 682 training sequences on different tasks, so its
probe count cannot be directly compared with these action counts.

After a budget failure, the next target may already be visible despite
a pending transaction. The runner reports such starts as unverified.
For retained pairs ten other goals exhausted the action budget. The
independent evaluator requires no open writer transaction. This fixture
makes every visible change a commit. Other systems may lack that property.
Exploration may commit or discard work, so the harness runs on temporary
data only.

### Isolating exploration from published SQLite edits

Run `python -m scripts.research.field_cpu.isolated_session` to reproduce
isolated.json. This experiment creates its own temporary source database.
The agent retains its graph state across 120 goals. Each goal gets a
private SQLite backup and two private connections for exploration. The
host keeps a read snapshot of the source open. It verifies completion,
the clone's committed value and the absence of a pending transaction.
Then it attempts a single conditional counter update in the source
transaction. SQLite rejects stale write upgrades in WAL mode. A conflict
requires a new attempt from a fresh snapshot.

The agent made 1,317 exploratory action calls. The host published 104
verified edits. Sixteen attempts reached their budget without changing
the source data version. Every sixth goal had a two-action limit and the
others allowed 128 actions. An unrelated marker row was checked after
every attempt. Tests cover competing commits, restored values, uncommitted
writes, unrelated edits, incorrect results, exceptions and pending changes.

This tests a host-side publication protocol on a trusted, single-row
counter fixture with no triggers. Only the verified counter value crosses
the boundary. The host knows how to write that value directly. Copying
the database costs storage and time, and long read snapshots can delay
WAL cleanup. The protocol cannot isolate arbitrary callbacks, file edits
or network effects. The experiment provides no production database CLI.

### Learning a Git configuration migration

Run `python -m scripts.research.field_cpu.git_config_plan` to reproduce
git_config.json. The harness creates disposable local repositories and
exposes five shuffled, fixed Git config operations as numbered slots.
Two before/after examples specify a migration. The tensor frontier
learns a three-call plan that removes legacy.trace, renames the legacy
section to worker and sets worker.retries to 3. Two distractors remove
the path or set the wrong retry count.

Each trial uses a new committed service.conf. Exploratory edits run on
temporary files. An independent host verifier parses Git settings, rejects
duplicate keys and compares unrelated lines byte for byte. The expected
test file is used only for scoring. A private Git index builds a commit
based on main. A single update-ref transaction verifies the base and
creates a new review branch. The harness never checks out or pushes it.

All 12 proposals across three layouts matched the reference and left
main and the working tree unchanged. Tests also cover stale base commits,
existing review refs, incomplete plans and preservation of local staged
and unstaged changes. Uncommitted changes are excluded from the proposal.
A refused ref update can leave unreachable Git objects.

This is a trusted fixture with a regular 100644 file, a fixed section
format and an explicit migration contract. It does not isolate arbitrary
repository hooks or commands. The CLI takes no external repository path.

### Learning the migration verifier

Run `python -m scripts.research.field_cpu.contract_eval` to reproduce
contracts.json. Each of three migrations gets two input/output examples
and a fresh set of five shuffled Git commands. The tensor frontier learns
a program. A separate graph learns the expected edit for each addressed
line from those same examples and checks the proposed result before a
local review branch can be created. The original Git benchmark retains
its explicit verifier by default.

Host code parses a restricted syntax, aligns headers by section position
and settings by key within that section, and interns complete lines.
Tern selects copy, removal or constant replacement. Copy takes priority
when a constant was unchanged in every example. The host emits the
selected lines and compares exact bytes. Extra input keys, comments and
blank lines must survive unchanged. Missing demonstrated keys, duplicate
keys and changed input section sequences are rejected.

Across worker, storage and service migrations, all 12 held-out proposals
matched the independent fixture outputs. The learned checks rejected
60/60 corruptions affecting extra keys, comments, paths, unrelated values
or requested constants. All trials used disposable local repositories.

The experiment supplies task-specific command options. The verifier
shares the examples with the planner, so an incorrect demonstration can
mislead both. This rule family cannot infer conditional replacements,
arbitrary insertions, reordering or general Git configuration syntax.

### Binding edits from installed Git help

Run `python -m scripts.research.field_cpu.git_discovery` to reproduce
discovery.json. Each migration supplies two demonstrations. The harness
reads the C-locale Action section of Git config help and counts required
arguments. Only eight explicitly allowed flags can enter the probe set.
The host tries matching arities on a temporary sample configuration.
A serializable graph selects the first flag producing the exact desired
sample output for each primitive edit. On the installed Git version it
chose --rename-section, --unset and --replace-all. A single-key removal
probe cannot distinguish --unset from --unset-all.

The host binds section names, keys and replacement values from the
contract graph, considering names before and after a rename. The
frontier finds an ordering by executing candidates on private files.
A missing required capability stops planning. The 12 held-out review
proposals matched all expected bytes across three migrations. A separate
test found a two-call plan for two replacements without a rename.

The experiment removes per-task command lists. Git, the flag allowlist,
the three sample edit effects and their argument shapes are supplied.
This is scoped to simple trusted configurations and the documented
help format. It does not infer arbitrary CLI syntax or permissions.

### Composing configuration requests

Run `python -m scripts.research.field_cpu.config_requests` to reproduce
requests_config.json. Six labeled examples supply two clause forms each
for renaming a section, removing a setting and assigning a numeric value.
Host code extracts argument positions from those demonstrations, normalizes
case and separates clauses. A serializable tensor graph requires a unique
full match for each clause and returns argument positions in canonical
order. For example, “use 16 for threads” and “set threads to 16” return
the same arguments.

The host renders the edits on two sample inputs. Git option discovery and
the tensor frontier use those examples to synthesize a program. Before
creating a local review branch the host checks the proposed file against
the interpreted request. Unspecified sections trigger a question with
the available names. The caller supplies the section separately along
with the original request. A rename supplies the scope for all clauses.

Four new combinations of familiar clauses used backend, queue, logging,
threads and 16 in place of training arguments. All 12 proposals across
three files matched the expected bytes. The test rejected ten unsupported
requests. A simulated answer to one missing-section question produced
three correct single-setting proposals. These are constructed cases,
with repeated input files and known clause templates. Unseen paraphrases,
free-form conditions and arbitrary edits remain unsupported. All proposals
use disposable local repositories.

### Teaching a new phrasing

In `tests/test_config_requests.py::test_paraphrases_transfer_to_git`, three
previously rejected clauses each get one trusted restatement in familiar
language. For example, “make 12 the value of workers” is paired with “set
workers to 12”. The host tokenizes and checks for overlapping templates.
The integer graph compares argument IDs against demonstration words to infer
slots and their order. The learned grammar can be saved and loaded.

The combined request “get rid of logging, make 16 the value of threads and
switch from backend to queue” used fresh arguments and produced the expected
file on all three held-out Git fixtures. This tests one composition on three
file variants. A teacher must supply an accurate equivalent clause using
the same argument words. The system cannot verify semantic equivalence or
infer unseen wording without that help.

### Learning clauses from file changes

Run `python -m pytest -n0 -q tests/test_config_grounding.py`. The learner
starts with an empty phrasebook, one request (“make 3 the retries limit,
retire trace and move legacy over to worker”) and two trusted before/after
file pairs. The existing contract graph infers changed lines. Host code
maps those rules to the supported rename, remove and numeric set operations
and tokenizes clauses. A second graph counts argument occurrences and selects
a unique one-to-one assignment across up to 120 permutations (five clauses).
Training requires exact replay of both changes.

After saving and reloading the grammar, all six clause orders parsed correctly
on each of two new schemas. One order per schema ran through Git planning,
producing six correct review branches across six disposable repositories.
Tests also cover ambiguous assignments, conflicting meanings, cross-section
edits, missing arguments and formatting changes that cannot be replayed.

The paired files supply supervision. Each changed argument must appear once
in its clause, and subsequent requests must reuse learned wording. A unique
alignment cannot establish the meaning of arbitrary modifiers. This experiment
assumes trusted demonstrations and a restricted configuration format.

### Relative instructions from contrasting examples

Run `python -m pytest -n0 -q tests/test_relative_requests.py`. The three
verbs “double”, “bump” and “reset” all first appear with a change from
4 to 8. The numeric graph rejects this evidence alone and repeated copies
of it. With a second key starting at 5, the observed outputs 10, 9 and 8
respectively distinguish doubling, adding four and assigning eight.
The graph tries integer slopes from 0 through 16 and checks whether each
slope has a consistent offset across all observations. This identifies a
unique rule within that family. Two points cannot establish that a real
operation is linear.

After reloading the numeric graphs, each verb was combined with a deletion
and a section rename on three unseen snapshots. All nine three-command
plans produced the expected file in temporary Git repositories. A separate
test rejected a stale plan for six jobs against a file containing seven.
The caller then replanned and proposed fourteen jobs.

The host identifies a single changed numeric key per teaching pair, groups
demonstrations by phrase, and binds the graph prediction to Git options.
The learner requires consistent wording and unsigned inputs and outputs of
at most six digits. The verifier checks the exact snapshot and rendered
target. The tests use separate expected bytes to check the predictions.

### Choosing Git probes under one measurement error

Run `python -m scripts.research.field_cpu.active_numeric` to reproduce
[active_numeric.json](active_numeric.json). Three Git config read modes emit
different byte counts for repeated fixed-size entries. Each trial adds 1, 2,
4 or 8 bytes to one of the first three measurements. The learner sees only
input counts and measured sizes. Two initial inputs are fixed. The graph
derives intercepts from both, counts each rule once, retains rules with at
most one disagreement, and selects an unused input separating the most
remaining pairs. The host calls Git and rebuilds the graph after each reply.

Across 36 trials, all three strategies predicted 72 held-out sizes correctly.
With an assumed affine relationship, adaptive selection used 125 calls
versus 143 for fixed order with the same stopping rule. The stricter default
required three agreeing observations and used 144 calls. Probe counts exclude
evaluation and migration commands. Nine default-mode predictions also drove
three-command migrations in disposable Git repositories. The language binding
and mapping from row count to buffer size were supplied by the experiment.

The default rejected a quadratic counterexample that the faster mode accepted.
Three agreeing points still cannot prove linearity. These results cover
integer slopes 0 through 16, one injected error, and fixed-size records.

### Rechecking hidden tool behavior before publication

Run `python -m scripts.research.field_cpu.git_drift` to reproduce
[git_drift.json](git_drift.json). The harness switches among three Git
config output modes without passing the mode to the planner. Across nine
runs, each four-task sequence starts with one known rule. A change occurs
before the first, second or third verification measurement. After applying
the planned commands privately, a Tern graph compares the observed sizes at
5, 11 and 16 rows with every cached rule. Only a unique match to the active
rule allows publication. The host retries with a matching cached rule or
runs numeric discovery again, keeping the original Git base pinned.

All 36 review branches matched independent Git measurements at 13 rows.
There were 18 new rules learned across independent runs, six direct cache
hits and 12 returns to a known rule after fresh discovery. The 306 measured
calls exclude initial learning, edit planning and independent evaluation.
Separate tests withheld publication after three unstable attempts and
preserved a competing commit made during relearning.

The switches are scripted and the read modes use fixed-size input records.
The check samples three points and assumes the external behavior stays
stable after the last sample. Git's atomic ref transaction protects the
repository base, but cannot lock an external tool's behavior.

### Retry decisions in the recurrent graph

The Git drift experiment now compiles one controller per proposal in
`tfs/rule_monitor.py`. Its recurrent state holds the active rule index,
cached predictions, remaining verification attempts and current phase.
One step consumes a batch of measurements or a discovery result. The graph
chooses whether to verify again, request discovery, authorize publication
or stop. A newly learned rule must pass another verification. Only a
verification consumes an attempt, so a budget of N allows at most 2N−1
controller steps. The host runs the requested operations, stores the rule
objects and enforces Git's checks. Numeric probe execution and the loop
that feeds observations to the numeric learner still run in Python.

Run `python -m pytest -n0 -q tests/test_rule_controller.py tests/test_git_drift.py`.
The controller tests compare every transition of 125 three-input sequences
against a reference policy for two attempts. They also exercise serialization,
failed discovery and terminal states. The Git experiment retains the same
36 migration cases and concurrent-update and instability checks.

### Recurrent numeric discovery

The inner learner now compiles a single graph per search. Each tick stores
one reply and emits the next probe or a terminal result. The graph owns the
four observation slots, support threshold, probe budget and final slope and
offset. Python dispatches each requested measurement, validates the reply
and packages the accepted coefficients as a two-operation prediction graph.
The outer retry controller and this learner still use separate graphs.

Run `python -m pytest -n0 -q tests/test_numeric_discovery.py`. An independent
set-based reference checks full probe traces on 2,000 seeded trials with
varying pools and up to three perturbed responses. All traces matched
(1,642 accepted and 358 declined). Agreement measures policy equivalence.
Recovery is only guaranteed within the assumed family and error budget.

A local CPU microbenchmark against commit 2225aff used the eight inputs in
`active_numeric.POOL`, a callback returning 7x−2 and predictions at 42.
Median times over five batches of 100 searches and 1,000 predictions per
batch were 1.26 ms per search and 268 µs per prediction before, versus
2.25 ms and 8.6 µs after. The new graph evaluates the full search even on
the first reply. Repeated predictions benefit from dropping the search
workspace (55 operations down to two). These timings exclude external tools.

### One graph for verification and discovery

The Git drift runner now uses `rule_monitor.fused_controller`. It copies the
two component DAGs into one serializable graph at compile time. Each tick
consumes one measurement. The graph assembles verification batches, selects
discovery probes, resets observation history between searches and gates cache
updates. A failed search or an out-of-range prediction cannot insert a rule.
With three verification attempts, three checks per attempt and four discovery
probes per retry, the upper bound is 17 measurements per proposal.

Run `python -m pytest -n0 -q tests/test_fused_discovery.py tests/test_git_drift.py`.
The reloaded graph matched the separate controllers on complete query traces,
events and final policy state in 120 seeded scenarios with hidden changes and
a possible measurement error. The tests also exercise failure followed by
successful relearning, out-of-range predictions and the 36 Git migrations.

The host dispatches measurements, stores exported predictors, synthesizes
Git plans on request and checks repository consistency. The numeric search
and retry decisions now share one graph. Both component DAGs run on every
tick, so this change does not establish a speedup.

### Learning path transformations from GNU tools

Run `python -m scripts.research.field_cpu.path_requests`. The harness probes
`basename`, `dirname`, and two `cut` modes on three relative paths per mode.
The learner receives only paired strings. Python splits components and
assigns token IDs. The integer graph evaluates 576 possible contiguous spans
whose inclusive endpoints count from the left or right. A query succeeds
only when every surviving span yields the same nonempty output. For example,
two examples with two components cannot distinguish the second component
from the last one on a longer path. A three-component example can.

Each mode supplied a rule for a three-edit request in a disposable Git
repository. All 12 proposals matched expected files across three held-out
paths per mode. The verifier calls the tool again on the actual path before
creating a review branch. Switching from basename to dirname at verification
blocked publication in a separate test.

The commands, probe inputs, phrase binding and section scope are supplied.
This covers simple relative paths with at most 12 components. It does not
infer arbitrary string rewrites or filesystem semantics. The example uses
a direct output check and does not automatically retrain after drift.

### Recovering from a changed path tool

Pass `attempts=2` to `path_requests.migrate` to allow one recovery. The
default still rejects a changed output immediately. On a failed target
check the recurrent graph resets its candidate mask and requests separate
probe paths in a fixed order. At least two probes must identify a unique
span before it requests a replan. Only a new check of the actual target
can authorize publication. Git verifies the original base across retries.

Run `python -m pytest -n0 -q tests/test_path_requests.py`. All 12 ordered
switches among the four GNU modes recovered on `dist/code/new/site.css`
using four tool observations each (initial check, two probes, final check).
The tests also cover ambiguous and unsupported replies, a second switch,
a concurrent Git update and a reloaded graph with two relearning cycles.
These controlled switches exercise one held-out path where all four modes
give distinct answers. Recovery assumes the tool stabilizes and its new
behavior fits a contiguous span. A change after the last check can escape
detection.

### Adaptive path probes

Run `python -m scripts.research.field_cpu.path_selection` to reproduce
[path_selection.json](path_selection.json). Recovery starts with the first
supplied probe. At compilation, the host groups candidate spans by their
outputs for each path, including a group for undefined results. After each
reply the recurrent graph ranks unused paths by the largest group of rules
that could survive. It chooses the smallest such group, breaking ties by
input order. Set `adaptive=False` on `path_edit.recovery` for fixed order.

The experiment replays measured GNU outputs for 24 permutations of four
paths and four tool changes on one target. Both policies recovered in all
96 cases. Adaptive selection used 204 independent probes versus 252 in
fixed order, a 19% reduction. Including initial and final target checks,
the totals were 396 and 444 observations respectively. The original pool
with distinct depths already required only two training probes. Savings
depend on redundant choices in the supplied pool. These are query counts,
with no claim about execution time.

A live Git test switches from dirname to basename and checks the exact
review file. The graph probes `a/b`, skips `c/d` and `x/y/y`, selects
`m/n/o`, and verifies the target again before publication.

### Discovering a path rule without examples or a probe list

Call `path_requests.migrate(root, None, options, observe, attempts=2)` to
start without a learned path rule and allow one retry. Omitted probe lists
now use generated paths. Explicit lists retain the previous selector.
The host reserves distinct component names absent from the task path.
The graph starts with all 12 components and then synthesizes a prefix
between two and eleven components. For each depth, it groups surviving
anchor pairs by their predicted endpoints, counting undefined outputs
as a separate group. It minimizes the largest group, preferring more
defined outputs and then shorter paths on ties. The host renders token
IDs and dispatches a supplied command. Neither the command identity nor
its result for the task path is used to fit a rule.

Run `python -m pytest -n0 -q tests/test_generated_paths.py`. Across four
GNU command modes and three held-out paths, all 12 disposable Git migrations
matched the expected files. Each used two synthetic probes and one target
check. A separate switch from basename to dirname required six observations
including both target checks. The depth selector matched an independent
reference for all 78 possible nonempty first spans. The test also covers
serialization and a reply outside the span family.

This experiment supplies the operation binding, tool adapter and grammar
of contiguous spans. It generates diagnostic strings within that grammar.
It does not discover arbitrary commands or create filesystem paths.

### Selecting and composing anonymous path tools

Run `python -m scripts.research.field_cpu.path_programs`. The harness
shuffles four GNU command modes and exposes them as numbered callbacks.
Each is characterized with two generated probes. The planner receives
two input/output examples of the desired transformation, with no tool IDs
or action sequence labels. It separately infers a goal rule for checking
the final path. No tool is run on the target during discovery or search.

The compiled search graph connects the breadth-first frontier to the
learned span masks. It simulates candidate actions, compares all example
outputs, and traces a shortest program. Python ticks the graph, then
executes the selected program on the actual task path during verification
of a private three-edit Git migration. A mismatch prevents publication.
The execution check is important because agreement on two paths alone
cannot establish general correctness.

Five goals across three seeded tool shuffles produced 15 correct review
files on one held-out ten-component path. Each selected path program took
four calls. One selected the fourth component from the end by applying
dirname three times followed by basename. A separate single-tool test
recovered program lengths zero through eight. Tests also cover reloading
the graph, missing capabilities, ambiguous rules, search capacity and a
tool swap between planning and publication.

The host supplies the approved command adapters, the phrase binding and
paired goal examples. Each tool must fit a contiguous span model. The
search is bounded to 128 states by default. These tests do not establish
open-ended command discovery or natural-language planning.

### Planning from path instructions

Run `python -m scripts.research.field_cpu.path_language` to reproduce
[path_language.json](path_language.json). Four phrase templates have two
teaching counts each, with two paired paths per count. Tern identifies the
span endpoints in those examples and learns whether each endpoint stays
fixed, advances or retreats as the number changes. The harness splits
requests into clauses, passes the numeric arguments to the learned graphs
and applies the resulting spans in order. It generates planning examples
at depths 11 and 12. No additional goal examples are supplied at test time.

For example, “Drop the last 3 components then keep component 4 from the end”
produced a seven-call program over anonymous commands. All six requests
matched expected files on one ten-component target with shuffled GNU tool
IDs. Program lengths ranged from five to seven, excluding discovery probes
and Git operations. A separate test checks the reloaded phrase models on
220 single-clause cases at depths 3 through 12. Seven invalid requests
failed before tool calls.

This is transfer of counts and clause combinations within learned wording.
The teaching groups, variable positions identified by digits, tool adapters
and Git migration wrapper are supplied. A request must produce a nonempty
span on the target and both generated examples. The experiment does not
measure comprehension of unfamiliar paraphrases.

### Transferring individual words between path requests

Run `python -m scripts.research.field_cpu.path_paraphrases` to reproduce
[path_paraphrases.json](path_paraphrases.json). Five trusted lessons each
introduce one word in a familiar clause, with two input/output paths and
no operation label. A tensor graph matches both the known words and the
observed transformation to one template. The host records the substitution
at that word position. A lookup inside the serialized grammar applies
learned substitutions before matching the complete clause.

For example, “select” was taught with “component” and “start”, while
“element” was taught with “keep” and “end”. Together they support “select
element 5 from the end”. The original grammar declined all six evaluation
requests. The augmented grammar produced six correct Git proposals on one
target with shuffled command IDs, using five to seven path calls each.
A reload test checked 40 count and direction combinations. Eight negative
cases stopped before any tool call, including swapped words and negation.

This relies on the teaching pairs being accurate and on substitutions
preserving meaning at the same position across templates. It cannot
establish general synonymy, handle arbitrary word order or infer meanings
for words absent from both the grammar and lessons.

### Learning a change of word order from path effects

Run `python -m scripts.research.field_cpu.path_order` to reproduce
[path_order.json](path_order.json). One additional lesson pairs “from the
start keep component 2” with two path changes. The training graph checks
the demonstrated effect and requires a one-to-one alignment of the words
and numeric slot with one existing template. The resulting grammar tries
both the original order and the learned permutation, then maps the count
slot back to the original input. It rejects ambiguous matches.

All four new requests were declined before the lesson and produced correct
Git files afterward. They combined the new order with the previous word
lessons and used five to seven path commands on one target. The reloaded
grammar accepted exactly two of the 720 permutations of “select element 4
from the end”. Both returned the fourth component from the end. Tests also
cover 24 count and direction combinations and six invalid requests that
must stop before tool invocation.

This experiment supports one learned permutation for clauses of the same
length. The teaching phrase must use canonical vocabulary and unambiguous
word positions. The language model assumes that applying the permutation
to another matching template preserves meaning. It cannot infer arbitrary
syntax or verify the accuracy of a teacher's examples.

### Learning shorter and longer phrases

Run `python -m scripts.research.field_cpu.path_phrases` to reproduce
[path_phrases.json](path_phrases.json). Three additional lessons introduce
“get rid of”, “hold on to” and “counting backwards”. Each includes a clause
and two paired paths. The training graph finds the unique matching path
effect and locates the changed span by comparing the common prefix and
suffix. The host compiles those substitutions into a graph that matches
phrases, packs the rewritten words and restores the original count position.
Overlapping matches and excess words cause rejection.

All four requests declined by the previous grammar produced correct Git
proposals after teaching. Programs took five to seven path calls on one
target. The reloaded graph passed 48 count and direction checks. Ten invalid
requests failed before command probes. The experiment assumes one contiguous
substitution per trusted lesson, with the numeric argument outside that span.
It does not establish unrestricted paraphrase comprehension.

### Separating several new phrases in one lesson

Run `python -m scripts.research.field_cpu.path_multi` to reproduce
[path_multi.json](path_multi.json). After matching an observed path effect,
the training graph aligns shared words and the count slot. It assigns
each unmatched word to the gap between consecutive matches. The host
groups words by gap ID and compiles each pair of spans as a substitution.
Repeated or out-of-order matches, one-sided gaps, and conflicting meanings
are rejected.

For example, “pick out component 2 counting backwards” yields two separate
substitutions for “keep” and “from the end”. The experiment teaches two
clauses with two paired paths each. All six previously declined requests
produced correct Git review files on the same ten-component target. Four
requests used one new phrase at a time. Two combined new phrases across
clauses. Each program used four to seven path commands. A separate reload
test checks 40 combinations after a single lesson containing three changes.

The effect examples must be trusted. Shared words must appear uniquely
and in order, so repeated context can cause rejection. Adjacent unknown
words stay together. The learner cannot infer their separate meanings
without an intervening match or additional evidence.

### Separating adjacent words by contrasting effects

Run `python -m scripts.research.field_cpu.path_contrasts` to reproduce
[path_contrasts.json](path_contrasts.json). Four lessons pair “trim leading”,
“trim trailing”, “discard initial” and “discard final” with path changes.
The host groups substitutions by their source and target lengths. A tensor
graph compares every pair in each group. It splits off a first or last
word only if exactly that edge changes in both the unfamiliar phrase and
the canonical phrase inferred from the outcome. The host compiles the
resulting substitutions and checks every original demonstration again.

The previous whole-phrase learner declined all six evaluation requests.
The contrast learner produced six correct Git proposals on the same target
with three to six path calls each. A reloaded grammar passed 80 count and
direction checks. Seven invalid requests stopped before tool invocation.
Without contrasting outcomes the original phrases stayed intact.

This experiment assumes trusted demonstrations and consistent meanings
across contexts. It compares equal-length source phrases with equal-length
canonical phrases, though source and canonical lengths may differ. It
cannot identify arbitrary internal word boundaries or distinguish all
coincidental correlations from valid substitutions.

### Learning changes inside a phrase

Run `python -m scripts.research.field_cpu.path_internal` to reproduce
[path_internal.json](path_internal.json). The graph now compares different
lengths and finds shared context at both ends of each pair of phrases.
A change can be a multiword span in the middle. The graph requires a
nonempty change on both sides of the comparison and matching context
positions in the observed wording and inferred effect. The host merges
consistent boundaries, compiles the replacements and replays the lessons.

Four Spanish teaching clauses each supply two paired path changes. For
example, “inicio” and “extremo derecho” occur between “partes del” and
“de la ruta”. The experiment then recombines the learned directions and
surrounding phrases. The whole-phrase baseline declined all four test
requests. The new grammar produced four correct Git proposals using three
or four path calls each, on the same ten-component target. The reloaded
grammar passed 96 combinations of wording, direction and count. An
independent prefix and suffix calculation checked 900 phrase comparisons.
Five unsupported requests stopped before command probes.

This is a controlled vocabulary transfer experiment. It uses two known
path effects and assumes the teaching examples are accurate. The host
still provides tokenization, the command adapters and the Git workflow.
It does not establish general Spanish comprehension.

### Transferring the frontier to ImageMagick

Run `python -m scripts.research.field_cpu.channel_programs` with ImageMagick 7
to reproduce [channel_programs.json](channel_programs.json). The harness
exposes six numbered operations on synthetic raw RGB buffers. Each receives
two 4×4 calibration inputs. The decoder graph identifies a unique input
byte and optional inversion for every output byte. It rejects duplicate or
unmatched sources. The threshold operation fails this test and contributes
no state changes. Rotation, reflection and three color inversions pass.

The planner receives the desired outputs for the same two calibration
inputs from a NumPy reference. It uses the same recurrent breadth-first
frontier as the path experiment with a new action model. The graph composes
the inferred index maps internally. Only calibration, program verification
and final execution invoke ImageMagick.

For each of three shuffles, the harness shifts all tool IDs one position
after discovery and tests four goals. All 12 original plans failed the
whole-program verification check. After one rediscovery each, the new
programs used three to five commands. All 48 independent random buffers
at square sizes 4, 13, 64 and 127 matched the reference byte for byte.
The selected command sequence transfers across sizes. The learned byte
map itself is specific to the calibration size.

The host supplies approved command arguments, goal examples and the retry
loop. The decoder supports signed permutations of at most 128 calibration
bytes. Two probes cannot exclude every nonlinear or size-dependent tool.
The hidden change is scripted and the tools stay stable after that change.

### One byte model for ImageMagick, tr and dd

The [original shared inventory run](byte_programs.json) used ImageMagick 7
and GNU coreutils. Seed 567 shuffles seven approved commands. Each gets the same
264 probes on 48-byte inputs. The tensor decoder uses 256 uniform rows
to learn each output position's byte function, six binary tags to locate
its source, and two mixed rows to check predictions. It rejects the
threshold operation. Neither task labels nor command names enter search.

A host loop starts with a demonstration containing bytes 0 through 47.
It executes each candidate against up to four demonstrations and adds
the first counterexample to the next tensor search. The initial 128-state
budget ran out during development. The recorded run uses 512 slots.

| Goal | Initial calls | Final calls | Held-out exact matches |
| --- | ---: | ---: | ---: |
| Uppercase, shift letters and replace underscores | 0 | 3 | 6/6 |
| Swap byte pairs, uppercase and shift letters | 1 | 3 | 4/4 |
| Half turn and invert red | 3 | 3 | 4/4 |
| Uppercase, shift letters, quarter turn and invert red | 2 | 4 | 4/4 |

Each goal used four new random buffers of 48, 507, 12288 and 48387 bytes.
The text goal also used two ASCII samples. Only the command sequence
transfers to new lengths. The learned tables describe 48-byte buffers.
This costs 1,848 calibration subprocesses for the inventory. The model
assumes one distinct source per output, distinguishable responses to
0 and 255, and stable behavior. Mixed probes can miss dependencies.
The host supplies the commands and reference outputs and handles
counterexamples. These four constructed goals test composition from
examples with one shuffle and do not establish open-ended tool use.

### Counterexample selection and replay in the tensor graph

Run `python -m scripts.research.field_cpu.byte_programs` to reproduce
[the graph replay run](byte_refinement.json). The same four goals produced
the same candidate sequences and 18/18 held-out matches. The graph added
example index 1 for text, binary and mixed tasks. The image candidate
passed immediately.

`compile_refinement` builds one serializable graph per task. Only the first
example is active initially. Inactive bytes stay zero throughout search,
including after operations that change zero. The graph replays a candidate
one command at a time, compares the final bytes, activates the first failed
example and resets the search queue. Every restart adds a constraint, so
there are at most as many candidates as examples. A separate reload test
exercises three consecutive restarts with nonadjacent failures.

The host still supplies examples and calibrated rules, executes individual
commands, logs candidates and handles terminal signals. A failure on an
already active example signals a model contradiction and stops the run.
This version cannot relearn a changed command during replay. The frontier
allocates space for every example from the start.

### Relearning changed tools during replay

Run `python -m scripts.research.field_cpu.byte_recovery` to reproduce
[the live swap](byte_recovery.json) with ImageMagick 7 and GNU tr.
Passing `repairs=4` to `compile_refinement` enables a budget of four
single-tool calibration sweeps. The default of zero retains the earlier
behavior. The example starts with four calibrated tool slots and swaps
the two tr commands after the first live call. The graph receives only
the bytes from each command.

The graph compares each reply with its prediction before issuing another
command. On a mismatch it suspends replay, requests the offending slot's
calibration rows, decodes them into a replacement rule and restarts
search with the same active examples. If search then exhausts the queue,
the graph probes remaining slots in ascending order until a plan exists
or it runs out of slots or budget. A separate search capacity limit still
applies. All scheduling and model updates run in the serializable graph.

The second call exposed the change in slot 1. Relearning slot 1 left
the rotation of ASCII letters unavailable, so the graph refreshed slot 0.
The new sequence `[1, 0, 2, 3]` passed all three demonstrations and four
new buffers at image sizes 4, 13, 64 and 127. Initial calibration cost
1,056 calls. Recovery used another 528 calibration calls plus two calls
on the abandoned program and twelve on the replacement. The recorded
call counts exclude initial calibration and held-out evaluation.

This is a scripted switch between deterministic tools. A separate reload
test replaces a function with an unseen one and requires two applications
to recover the original effect. Changes that preserve observed replies
can go unnoticed. A transient error can trigger a full sweep, and the
tool must stay stable long enough to learn and verify its behavior.

### Recognizing familiar tools after a switch

Run `python -m scripts.research.field_cpu.byte_recovery --recall` to reproduce
[all 24 arrangements](byte_recall.json). Each trial starts with fresh graph
state from the same calibration and changes the four slots after one call.
The task, demonstrations and four held-out buffers are shared across trials.
The identity arrangement serves as a control.

With `recall=True` and a positive repair budget, the graph issues the two
mixed checks first. It compares replies with predictions from all valid
initial rules. A rule for a directly observed mismatch must also explain
the failed call. A peer being searched for a missing operation has only
the two check replies available. The graph accepts a unique match once
per slot. Otherwise it finishes calibration using the same two replies
and the remaining probes. It checks previously untouched peers first.

In the original two-slot swap, recovery fell from 528 probes to 4.
Initial calibration still took 1,056 calls, shared by all trials. Probe
counts exclude candidate replay and held-out execution. They measure
external I/O, not end-to-end speed. The graph keeps an extra copy of
the initial rules and computes predictions even on ordinary search ticks.

Two checks cannot prove equivalence on every input. A new operation may
imitate a cached rule until a later input distinguishes them. A second
repair of the same slot forces full calibration. Tests cover duplicate
matches, conflicting evidence from the failed call and graph reload.

All 96 comparisons passed across the 24 arrangements. The unchanged
control used zero probes. Three arrangements used four, three used six
and seventeen used eight. An earlier scan in slot order needed 536 probes
for the two simultaneous swaps `[1, 0, 3, 2]` because it revisited two
already refreshed slots. Prioritizing untouched peers reduced that to eight.

### Packing multiple byte values into one calibration call

Run `python -m scripts.research.field_cpu.byte_calibration` for the
[paired CPU timings](byte_calibration.json). Each pair runs the same
four-command task with a swap after the first call. The order alternates
between pairs. Both configurations use the same recall and replay logic.
The benchmark checks that initial validity flags, source positions and
every lookup entry are identical between configurations.

With `decoder(48, packed=True)`, each tool gets two uniform rows, six
binary source tags, two six-row sweeps covering all 256 values and two
mixed checks. The second sweep shifts each byte to a different position.
The graph uses the response to zero to identify relative inversions, undoes
the permutation, reconstructs one shared lookup from the first sweep and
checks its predictions against every reply. A failed check requests full
calibration. The host reuses matching probe replies, so a fallback costs
276 calls in total at width 48. The default decoder still learns independent
lookups for every position.

A position-specific exception can pass the packed checks. A regression
test hides an exception for lowercase a at position zero. Replay exposes
it, triggers full calibration and selects a working alternative. Behavior
that differs only on inputs never checked can still escape detection.

| Median of three runs per configuration | Full | Packed |
| --- | ---: | ---: |
| Initial tool calls | 1,056 | 88 |
| Calibration seconds | 6.008 | 0.575 |
| End-to-end seconds | 8.592 | 1.666 |
| Recovery probes | 4 | 4 |
| Held-out buffers correct per run | 4/4 | 4/4 |

The median end-to-end time improved by a factor of 5.16 on this machine.
Timing starts before tool setup and ends after calibration, graph
construction, search, recovery, replay and held-out execution. Python
startup, imports and the comparison of learned models are excluded.
These are repeated measurements of one task on the same four buffers.

### Repeated changes while executing a learned program

Run `python -m scripts.research.field_cpu.byte_execution` for the
[seeded live results](byte_execution.json). After 88 calibration calls,
the planner learned a four-step program from three demonstrations.
The execution graph receives the learned rules, program and fresh input.
It has no reference output or access to the hidden schedule. It commits
a step only when the live reply matches the predicted bytes for that
step. It retains the last accepted buffer on failure and returns no
result when the call budget runs out.

For each response the graph compares all known effects on that buffer.
It remembers compatible effects for the responding slot. A unique match
lowers the priority of other slots for that effect. Failed slots wait
until all alternatives have been tried on the current input. The harness
dispatches a real tr or ImageMagick process on each request and simulates
reply loss after execution. The fixed program, same-slot retries and
rerouting see the same sequence of permutations and drops by call number.
Both feedback strategies have a 32-call budget and use the same verifier.

| Schedule | Fixed correct | Retry correct | Rerouted correct | Mean retry calls | Mean rerouted calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable slots | 16 | 16 | 16 | 4 | 4 |
| Shuffle initially and every 8 calls | 1 | 2 | 16 | 29 | 8 |
| Shuffle every call | 0 | 15 | 16 | 16.38 | 15.94 |
| Shuffle every call, 25% drop probability | 0 | 13 | 16 | 18.75 | 17.94 |
| Shuffle every call, all replies dropped | 0 | 0 | 0 | 32 | 32 |

Each row uses the same 16 held-out 48-byte buffers. All 16 complete
outages stopped without emitting a partial result. The largest observed
benefit of choosing another slot came when assignments persisted for
eight calls. With independent permutations on every call, earlier replies
cannot predict the next assignment. Small differences between retry
policies in those rows may be sampling variation.

The program's intended effects stay fixed. This tests routing through
changing slots and missing replies. It requires retryable pure commands
and a model accurate enough to check their results. The test uses
synthetic schedules and does not cover irreversible actions or arbitrary
external state changes.

### Verifying writes after missing replies and restarts

Run `python -m scripts.research.field_cpu.ledger_programs` for the
[SQLite transfer trials](ledger_programs.json). Each trial shuffles four
transfer commands and moves six units through three bins. Two probes
per slot run against disposable databases. The tensor frontier infers
additive changes, discards inconsistent actions and searches for a plan
within the counter bounds. Every solution here takes twelve transfers.

The serializable execution graph reads a dedicated append-only ledger
from sequence zero. It advances only on a row matching the job, step,
command and complete change vector. An unavailable read prompts another
read. A confirmed absence permits a conditional append. A competing
record causes a conflict. Completion requires checking the end of the
ledger. A restarted controller uses the same job and plan and checks
the existing prefix before continuing.

The ledger row itself is the transfer. SQLite computes balances from
the immutable starting counts and the rows. The host uses a write lock
to check the sequence, action effect and bounds before inserting, with
unique sequence and job/step keys. All participants must use this
protocol. This assumes contiguous immutable rows, a dedicated database
with the expected initial balances and reliable reads when available.

In 32 seeded runs the harness discarded every write acknowledgement,
dropped 133 requests before execution and withheld 307 of 1,392 reads.
Once per trial it closed the connection immediately after a randomly
selected commit and discarded controller state. All 32 fresh controllers
finished with the expected balances and exact event sequences. There
were 517 write attempts and 384 committed rows. Each controller instance
had a 96-call limit. Separate tests cover a competing writer, a changed
action and a prolonged read outage after a commit.

Individual transfers persist on interruption. A stopped job may have
a committed prefix. The experiment does not establish exactly-once
execution for external services without comparable storage guarantees.

### Inferring a write outcome without a receipt

Run `python -m scripts.research.field_cpu.write_outcomes` for the
[seeded SQLite trials](write_outcomes.json). The live database contains
a single stock row and no event history. The prior transfer planner
learns a twelve-step program on isolated probes. Separate disposable
databases supply labeled before/after readings for each possible outcome.
The tensor graph infers additive sensor changes, checks whether every
step has at least one distinguishable success, and chooses the next
sensor by counting pairs of remaining explanations it separates.

For each attempt the harness applies or drops the transfer, optionally
performs a peer edit and never returns a write acknowledgement. During
observation the row is stable. Two scalar readings mix stock progress
with a peer counter using opposite signs. The constant total inventory
is a third option. Sensor and action IDs are shuffled. Only a confirmed
absence of the requested effect permits retry. A missing reading costs
a call and supplies no evidence.

| Scenario | Trials | Attempts | Outcome |
| --- | ---: | ---: | --- |
| Independent peer increments | 32 | 539 | All 384 planned transfers applied in order |
| Peer can produce the same effect | 32 | 32 | All stopped after one ambiguous attempt |
| Only the constant total is visible | 32 | 0 | All stopped before execution |

The independent trials included 253 peer increments and 314 missing
replies in 1,139 sensor calls. The graph skipped the constant sensor.
In the second scenario the calibration set includes distinguishable
outcomes, but the evaluation always presents the same visible change
for an applied request and a dropped request replaced by a peer.
The agent made 23 of these changes and the peer made nine.

The host defines the possible outcomes and labels the calibration cases.
The controller depends on complete hypotheses, fresh reads, additive
effects and no delayed writes. It cannot prove who acted when two causes
look identical. An ambiguous stop can leave a committed change. Restart
from scratch is unsafe without additional evidence.

### Observing a changing peer without a snapshot

Run `python -m scripts.research.field_cpu.moving_observations` for the
[paired SQLite runs](moving_observations.json). A separate process
commits increments through its own connection before selected scalar
reads. The harness waits for that commit before serving the reading.
A missing reply still allows an increment. Each controller gets the
same schedule indexed by write attempt and read within that attempt.
They can consume different prefixes of the schedule.

The optional `peer_sample` supplies one before/after observation for
an isolated peer change. The graph infers its additive effect. For each
initial hypothesis it tracks all still possible counts of subsequent
peer changes. Missing replies preserve every path. Available replies
exclude inconsistent paths. When another read is needed, the graph
selects the sensor with the largest remaining predicted range and
expands the possible counts before consuming that reading. The earlier
fixed controller uses pair separation and assumes a stable row.

| Peer update probability per read | Fixed completions | Moving completions | Moving peer commits | Missing replies |
| --- | ---: | ---: | ---: | ---: |
| 0 | 16/16 | 16/16 | 0 | 126 |
| 0.5 | 0/16 | 16/16 | 312 | 171 |
| 1 | 0/16 | 16/16 | 760 | 189 |

Every completed run matched the twelve planned transfers and final
stock counts. In three intermittent runs the fixed controller's applied
actions diverged from the planned prefix before it reported a conflict.
These experiments use disposable databases. A separate reload test
enumerates 512 short schedules covering writes applied or dropped and
four opportunities for peer changes and missing replies.

The first read must be covered by the initial outcome hypotheses.
Between reads the configured bound defaults to one peer change.
Underestimating this bound can cause an incorrect retry. A regression
uses `max_peer_changes=2` for a case where two increments after success
can look like one increment after a dropped request. It stops at the
budget without a second write. The graph assumes a single learned
additive peer effect, synchronous writes and accurate available reads.

### Learning combinations of readings that ignore peer changes

Run `python -m scripts.research.field_cpu.invariant_readback` for the
[SQLite snapshot results](invariant_readback.json). A single SELECT
returns four sensor values in shuffled order. Each mixes stock with
at least one of two external counters. A separate process changes both
counters. This experiment requires coherent snapshots, unlike the
scalar-read experiment above.

The graph evaluates sums and differences with coefficients in
{-1, 0, 1}, omitting duplicate signs. It keeps combinations constant
across four passive snapshots with no local writes and consistent
across three successful examples of each used command. The examples
also include peer changes. Each planned action needs a nonzero effect
on at least one retained combination before execution can begin.

After an unacknowledged request, a matching projected change advances
the program. A zero projected change permits retry. Other changes
cause a conflict. A missing snapshot leads to another read within the
call budget. The graph gets no peer update count or frequency bound.

All 24 runs completed the expected twelve transfers in order. Across
431 requests, 288 applied. The peer made 1,781 live commits over 583
read requests, including 152 missing replies. Each read was preceded
by one to five commits with signed increments up to 10,000 per counter.
Calibration used increments of magnitude at most six. In 24 additional
controls, a passive observation included the same change as the first
planned action. All 24 stopped before writing.

These are seeded schedules on disposable databases. The controller
supports at most six sensors. It assumes additive effects, settled writes,
accurate atomic snapshots and peer changes that preserve the learned
combinations. Previously unseen interference that mimics or cancels a
transfer can still cause an incorrect decision. A timeout can leave
committed progress and does not authorize restarting from scratch.

### One checkpoint for grounded requests, planning and recovery

Build a **new** directory from a trusted packed field with a retained span.

```sh
python -m scripts.research.field_cpu.unified_agent /path/to/packed.state /tmp/tern-agent
python -m pytest -n0 -q tests/test_unified_agent.py
```

The builder calibrates approved tools in disposable environments. It stores
five instruction demonstrations in the field's schema region, teaches a
new transfer alias and saves one integer graph. Loading requires only
`graph.json`, `constants.npz` and `initial.npz` from that directory.
The live adapters still require SQLite, ImageMagick 7, tr, gzip, xz,
bzip2 and sha256sum. The checkpoint embeds the supplied snapshot, so
treat it as private if the source contains private data.

```python
from scripts.research.field_cpu.unified_agent import Agent, Graph, request

agent = Agent(Graph.load("/tmp/tern-agent"))
result = request(agent, "unpack the archive and transform the image",
                 ["files", "buffers"], payload=bytes(range(48)), codec="xz")
print(result["length"], result["output"].hex())
```

The runtime receives text and a trusted inventory of available interfaces.
One tensor graph grounds demonstrated words, checks available capabilities
and selects a controller. It evaluates every branch each tick and freezes
inactive state. The host services the selected I/O protocol. In the combined
task, archive verification releases the transformation stage. The adapter
passes the restored bytes between stages. The planner's predecessor trace
and repaired lookup tables feed the byte executor directly inside the graph.
Across requests the agent retains language associations, file-tool history,
learned counter transitions and repaired byte rules. Save again to persist
those changes. In-flight operations do not resume from this checkpoint.

The [recorded run](unified_agent.json) loaded one 5,981,933-byte checkpoint
and exercised all eight routes on twelve requests. It retrieved one retained
32-token span by an eight-token prefix, verified three archive formats, explored
hidden transaction state on two counter tasks and delivered three units through
six transfers using four verification protocols. With the same transfer
instruction it prefers receipts, then atomic snapshots, then scalar readings
with a bounded peer or a stationary source. These are trusted adapter
guarantees. No unmodeled changing source should advertise stationary reads.
The two image requests included one archive handoff. The first repaired
two shuffled slots and the second reused the repairs. Four unsupported
or ambiguous requests abstained.

The embedded 4,203,272-byte field was built over 4,194,304 tokens and retains
at most 2,040 selected spans. This is selective recall. The graph is a
composition of specialized controllers with a shared request interface.
It supports a fixed inventory transfer, a demonstrated 48-byte transformation
and a specific archive-to-image dependency. It relies on external calibration,
typed inputs, synthetic fault injection and disposable fixtures. Unigram
grounding can misinterpret unfamiliar language and is unsuitable as
authorization for real writes.

### Running the same agent on the 4M field questions

The [tokenizer-equipped run](unified_recall.json) used one 8,229,079-byte
checkpoint, including the pinned tokenizer and packed field. The question
file was opened after the graph was built, saved and reloaded. All 32
synthetic passkeys matched for the original questions and for shorter
versions of the same questions. An unknown place returned no answer.
The twelve integration tasks ran on that same instance after the questions.

```sh
python -m scripts.research.field_cpu.unified_agent "$packed" /tmp/agent-with-recall \
  --tokenizer "$model/tokenizer.json.gz" --cases "$run/cases.json"
python -m scripts.research.field_cpu.agent_session /tmp/agent-with-recall <<'REQUESTS'
"What is the passkey for Silver Valley?"
{"text":"unpack the archive","codec":"xz","hex":"616263"}
{"text":"set the counter","value":3}
"redistribute"
REQUESTS
```

The host normalizes the two benchmark question forms into the original
fact prefix and tokenizes it. The graph selects a unique retained span.
The host checks the full place name before extracting the number. This
tests exact retained facts with a known question format. It does not
measure arbitrary question answering over every token. The session uses
disposable software fixtures. Its archive input is the payload to compress
for the trial. The 48-byte image pipeline also accepts a hex payload.
Use `--save` with a new directory to retain learning across sessions.
