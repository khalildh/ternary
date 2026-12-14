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
