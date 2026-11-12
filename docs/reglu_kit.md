# ReGLU kit: one interface for looking inside ticks

The recurrent ReGLU toy ([paper](paper/recurrent_reglu.md), "Looking inside ticks") is one clocked circuit of 5,908,241
gates that runs a whole agent. Four tools already look inside it, each built for one study:

- [reglu_lens.md](reglu_lens.md): provenance, patching with exact replay, exact attribution;
- `tfs/reglu_lens2.py`: the leaf mechanism, cross-tick dataflow, number geometry;
- [reglu_gates.md](reglu_gates.md): gate-level run diffs and ddmin repairs;
- [wire_stark.md](wire_stark.md) "Per-tick proofs": per-tick STARK proofs.

The kit, `tfs/reglu_kit/`, puts them behind one interface. It wraps those modules and does not change them:

- one **unit** abstraction, with the same operations on every unit: read, patch, exact replay, effect, attribution;
- a **screen / confirm** search and a **joint** search over whole unit classes;
- **intervention to proof** in one command;
- a **viewer** served on 127.0.0.1.

| file | what | language |
|---|---|---|
| [core.py](../tfs/reglu_kit/core.py) | tasks, traces, units, interventions, effects, attribution, provenance, run diffs, carriers | Python: it drives the ctypes executor and the `.npz` archives |
| [kit.tern](../tfs/reglu_kit/kit.tern) | the decisions: ranking, the confirmation rule, which pairs fit a budget, joint scoring, the proof claim (which state entries two states files differ in) | tern |
| [search.py](../tfs/reglu_kit/search.py) | screen / confirm, joint: measures effects, then calls kit.tern | Python |
| [prove.py](../tfs/reglu_kit/prove.py) | patch → states → commitments → widths check → proofs → verify, with a control | Python: spawns the Rust prover |
| [server.py](../tfs/reglu_kit/server.py), [static/kit.html](../tfs/reglu_kit/static/kit.html) | the viewer | Python, JS |
| [examples.py](../tfs/reglu_kit/examples.py) | the worked examples below, checked against the docs' numbers | Python |
| `wire_stark reglu-commit` | state commitments, and a check that the widths cover a run, without proving | Rust (new subcommand) |

Tests: [tests/test_reglu_kit.py](../tests/test_reglu_kit.py), 9 tests, ~45 s. Evidence: [results/reglu_kit/](results/reglu_kit/). kit.tern is checked interpreted and
compiled on the same inputs, and the circuit tests skip without the archive and the provenance sidecar.

```sh
uv run python -m tfs.reglu_weights                    # the archive
uv run python -m tfs.reglu_lens provenance             # the provenance sidecar (docs/reglu_lens.md section 1)
uv run python -m tfs.reglu_kit reproduce [--quick]     # the worked examples below, checked; ~2.5 min (--quick 40 s)
uv run python -m tfs.reglu_kit serve                   # the viewer: http://127.0.0.1:8765/
```

## Ticks, tasks and units

**Ticks.** Microtick t (1-based) reads state S_{t−1} and writes S_t. Position p's forward takes six ticks:
- 6p+1: begin (the clock writes `t[p]`, the embedding);
- 6p+1+b: block b, for b = 1–4;
- 6p+6: finish (the logits register).

All four blocks run on the same gates, so a block is a tick, not a gate set. `--pos P --phase block2` names a tick, and
so does `--tick T`.

**Tasks.** A task is a conversation plus a readout: the token written at a position.
- `leaf:a,b,book` reads position 7, the label, with budget 8, as the lens's circuit checks do.
- `nested:0,16,0@13` reads the root's operand. Without `@P`, the readout is the root's last label.
- Splits: `leaf-test` (72 held-out leaves), `leaf-train`, `ood-nested` (60), `<kind>-test`, or `T1;T2;...`.

**Units.**

| family | spec | where | provable |
|---|---|---|---|
| gate | `gate:W[,W…]` | wire ids | no |
| gate group | `op:kv.quant.V[/out]` (prefix match), `kind:learned[/attn]`, `node:n603` | by source op / kind / node | no |
| head | `head:H` | attn.mix einsum, 32 values | no |
| FFN code | `ffn:C` (16 code projections, `pp`), `pair:I` (64 pair activations) | | no |
| token memory | `mem:P` | `t[P]` | yes |
| cache entry | `cache:B.P[.H][.K\|.V]` | levels and scales of block B (1–4), slot P | yes |
| register | `reg:NAME` (region.REGS), `state:PORT[i,j]` | any state port | yes |
| several | `U1+U2+…` | a joint intervention | if all are state units |

- **Wire units** are mid-tick. A patch overrides gate outputs during one tick, so the run evaluates a modified program.
- **State units** sit at tick boundaries. A patch edits S_{t−1} before tick t, so the run is the shipped program
  started from another state.

**Operations** are the same for every unit:

| CLI | Python (`from tfs.reglu_kit import Kit`) | what |
|---|---|---|
| `read TASK UNIT --tick T` | `kit.read(task, t, unit)` | wire units: tick t's bank; state units: S_{t−1} |
| `effect TASK UNIT --tick T --mode M [--donor D]` | `kit.effect(...)` | patch, replay exactly to the readout, measure |
| `attribute TASK UNIT --tick T [--by kind\|component\|element] [--stop final.norm]` | `kit.attribute(...)` | `reglu_lens.attribute` per wire. For a state unit, the value tick t writes into it. The parts sum exactly (checked) |
| `describe WIRE [--task --tick]` | `kit.describe(w)` | label, source op, kind, line in `recurrent_actor.py`, and the `.tern` line for clock / controller gates. The `.tern` lines need `reglu_gates`' cached stacks |
| `diff A B --tick T` | `kit.diff(a, b, t)` | gates that differ between two runs, by kind and source op; differing state entries |

**Patch modes.**
- `resample`: the donor run's values at the same tick. The donor is a task, `other-book`, `other-sum` or `next`.
- `zero`, `set --value V`, `add --value V`.

**What an effect reports, all exact integers:**
- the readout token, and whether it is the donor's;
- the logit margin of the unpatched token over the best other token at the readout's finish tick, and its change;
- the top three logits;
- the state values that differ at the readout tick, by port and by cache entry;
- `--footprint`: the gates that differ from the unpatched run at every tick from the patch to the readout, by kind;
- `--to-end`: the whole rest of the run, and the positions whose token changes.

## Worked example 1: the block-4 book path (reglu_lens.md section 6)

The known result: on all 72 held-out leaves, the circuit writes the other book's label when block 4's K/V entries of
`BOOK` (slot 1) and `+` (slot 3) come from the other book before the PUBLISH forward. That is **72/72, with logits
equal to the tensor-level ones**. Through the kit, as one intervention:

```sh
uv run python -m tfs.reglu_kit effect leaf:2,3,0 cache:4.1+cache:4.3 --pos 6 --phase begin --donor other-book
```

```text
"tick": 37, "phase": "6:begin", "donor": "leaf:2,3,1@7", "base_token": "label2", "token": "label23",
"donor_token": "label23", "donor_hit": true, "margin_base": 559698, "margin": -552149, "state_edits": 528,
"top_logits": [["label23", 1176104], ["label2", 623955], ["label17", 607528]], ...
```

Over all 72 leaves (`reproduce`): **72/72** write the other book's label. The same number as the doc.

Without choosing the site. Screen every block × slot cache entry before PUBLISH (24 units). Each unit runs on 36
leaves, then the top 6 are confirmed on the other 36:

```sh
uv run python -m tfs.reglu_kit screen cache --tasks leaf-test --pos 6 --phase begin --donor other-book --metric donor --top 6
```

1,080 runs, 237 s on a loaded machine. Ranked by donor hits on the screen split, then by Σ|Δmargin|:

| rank | unit | screen: other book's label | Σ Δmargin | confirm split | confirmed |
|---:|---|---:|---:|---:|---|
| 1 | `cache:4.1` (block 4, BOOK) | **29/36** | −28,758,478 | **36/36** | yes |
| 2 | `cache:3.1` | 0/36 | −3,138,394 | 0/36 | no |
| 3 | `cache:2.1` | 0/36 | −1,144,235 | 0/36 | no |
| 4 | `cache:3.3` | 0/36 | −207,796 | 0/36 | no |
| 5 | `cache:4.3` (block 4, `+`) | 0/36 | 117,003 | 0/36 | no |
| 6 | `cache:3.4` | 0/36 | −60,139 | 0/36 | no |

All 23 other entries write the other book's label on 0/36 screen leaves. Over both splits `cache:4.1` alone gives
**65/72**, the doc's single-entry result ("block-4 `BOOK` alone 65/72, every other single entry 0/72", measured there at
the tensor level), here on the circuit and without naming the site.

Then the joint search. It ranks pairs by the 6 best singles by |Δmargin|, so units that never flip a token alone still
qualify.

`--residual cache:4.1` keeps only the leaves on which `cache:4.1` alone fails. Those are the cases the best single unit
leaves unexplained: **7 of 72**. The search then measures the 24 singles and the 15 pairs of the 6 best on those 7
leaves (273 runs, 122 s):

```sh
uv run python -m tfs.reglu_kit joint cache --tasks leaf-test --residual cache:4.1 --pos 6 --phase begin --donor other-book --candidates 6 --budget 300
```

| pair | other book's label | singles | only together | interaction Σ Δmargin |
|---|---:|---:|---:|---:|
| `cache:4.1+cache:4.3` | **7/7** | 0 / 0 | **7** | −5,139,922 |
| `cache:4.1+cache:2.1` | 5/7 | 0 / 0 | 5 | −2,508,965 |
| `cache:4.1+cache:3.1` | 4/7 | 0 / 0 | 4 | −1,055,406 |
| `cache:4.1+cache:3.3` | 1/7 | 0 / 0 | 1 | −695,523 |

The top pair is the doc's book path: `BOOK` and `+` at block 4, 65 + 7 = **72/72**, the doc's number. `+` changes no
leaf on its own (0/72), so only a joint search finds it. The two lower pairs (block 2 or 3's `BOOK` entry with block 4's)
are not in the doc. Without `--residual`, on the first 12 leaves, every pair with `cache:4.1` writes 12/12 and no pair
is synergistic, because `cache:4.1` already hits all 12.

## Worked example 2: the 14-gate repair, and the proved transplant

**The 14-gate repair** ([reglu_gates.md](reglu_gates.md) section 2). Take the 14 `kv.quant.V` output gates of tick 33
from the clean run `nested(0 + 12)` and write them into `nested(0 + 16)`. As a gate unit:

```sh
W=$(python3 -c "import json;print(','.join(str(g['wire']) for g in json.load(open('docs/results/reglu_gates/gates.json'))['cuts']['repair_quant_outputs']['gates']))")
uv run python -m tfs.reglu_kit effect nested:0,16,0@13 gate:$W --tick 33 --donor nested:0,12,0@13 --to-end
```

| | doc | kit |
|---|---:|---:|
| root writes | 12 | **12** |
| logit(12) | 924,697 | **924,697** |
| logit(4) | 509,833 | **509,833** |
| rest of the run after the prompt equals the clean run, token for token | yes | **yes** (published `label26`) |

`--footprint` shows how the patch spreads, per tick against the unpatched run:
- tick 33: 13,587 gates differ (0 learned, 1,763 model, 11,824 compiled);
- the next five ticks: 28 compiled gates each;
- once later forwards read the entry, learned gates differ too;
- the forward that writes the readout: 1.16–1.23 M gates per tick (ticks 76–79).

**The cache transplant** (reglu_lens.md section 4): `cache:2.5.V --tick 73 --donor nested:0,12,0@13` gives
logit(12) − logit(4) = **+1,421,854**, the doc's number.

**To proof.** That patch is a state unit, so it is provable. One command does all of it:
- writes S'_72 and the control S_72, each run 2 ticks on the packed program;
- writes the claim (which entries the two start states differ in), computed by kit.tern;
- commits both runs (`wire_stark reglu-commit`);
- checks that the widths cover every value of both runs;
- proves both chains, verifies them, and checks that the patched proofs are rejected from the control's start.

```sh
uv run python -m tfs.reglu_kit prove nested:0,16,0@13 cache:2.5.V --tick 73 --donor nested:0,12,0@13 --ticks 2 \
    --rprog build/reglu_stark_lens/inline.rprog --widths build/reglu_stark_lens/lens.widths --setup build/reglu_stark_lens/lens.setup
```

One proving run (M4 Pro, shared, 4 prover threads, 23 min in all). Evidence:
[proved_transplant_2ticks.json](results/reglu_kit/proved_transplant_2ticks.json).

| | patched S'_72 → S'_74 | control S_72 → S_74 |
|---|---|---|
| start states differ | 108 values: `VT` 104 + `VS` 4, entry 2.5 only (kit.tern's claim) | |
| commitments | `cdbe259312abfc7f → 060f991e06cd2af4` | `6a407fef260b32fa → 7ce3f9381f9e3687` |
| widths cover the run (`reglu-commit --check`) | 0 misfits | 0 misfits |
| prove | 339 s + 331 s | 364 s + 324 s |
| verify (2 proofs, 10,034,136 bytes) | **ACCEPT**, 2.2 s | **ACCEPT**, 2.2 s |
| patched proofs from the control's start | **REJECT**: "tick 0: its input state is not the previous state" | |

The two patched tick proofs are **byte-identical** to ticks 0 and 1 of the 7-tick proof in reglu_lens.md section 9, and
so is the control's tick 0. The prover is deterministic, so the kit's states, program and widths are exactly those of
the earlier proof. The proved state after two ticks (block 1 of position 12) does not yet hold the root's operand. The
7-tick chain, which reaches `t[13]` (`12` patched, `4` unpatched), is the one in reglu_lens.md, and the kit runs it with
`--ticks 7`.

**Run with `--ticks 7 --dry`** (states, commitments and the widths check, no proving), the kit reproduces every number
of the proved transplant in reglu_lens.md section 9:
- the start states differ in **108 values**, in `VT` / `VS` entry 2.5 only;
- patched `cdbe259312abfc7f → 96d38cc44dc1c5be`;
- control `6a407fef260b32fa → 169e4a0772d1b92e`.

Those are the commitments the 7-tick proofs were verified against.

**The refusal.** A mid-tick patch is refused for proving:

```text
$ python -m tfs.reglu_kit prove nested:0,16,0@13 gate:1882830 --tick 33 --donor nested:0,12,0@13
reglu_kit: gate:1882830: a mid-tick wire patch overrides gate outputs during tick 33, so the run evaluates a different
program than the shipped one, and the per-tick STARK proves only the shipped program (program hash H). It cannot be
proved. Patch the state at a tick boundary instead: a state unit (mem:P, cache:B.P[.H][.K|V], reg:NAME,
state:PORT[...]) edits S_{t-1} before tick t, which is a run of the shipped program from another state and is provable.
```

**Widths.** If the calibrated widths don't cover the patched run, the kit stops before proving, because such proofs
would not verify. It prints the recalibration commands. The leaf + chain widths of wire_stark.md do not cover the nested
run (reglu_lens.md section 9), so these examples use the recalibrated `lens.widths`.

## The viewer

`python -m tfs.reglu_kit serve [--port 8765]` serves `tfs/reglu_kit/static/kit.html` on **127.0.0.1 only**. One
executor serves the requests, one at a time. The page has:

- **Two runs.** Pick a preset pair or type two task specs: the token strip of run A by owner, outlined where B differs.
- **Microticks.** A strip of run A's changed wires per tick by kind, and on request the gates that differ between A and
  B over ±60 ticks. A slider or click picks the tick, with its position and phase.
- **Run diff at the tick.** The differing gates by kind and by source op. Click a source op for its differing gates,
  with their values in both runs.
- **A gate.** Its provenance (source op, kind, op, `recurrent_actor.py` line and text, or the net's `.tern` line), its
  values in both runs and its gate inputs. Its exact attribution by kind, by source op and by largest leaves is
  computed on request.
- **The cross-tick carrier graph** of run A, read off the run:
  - attention reads of cache rows per block (≥ 1/64 of the heads' weight);
  - compiled copies, found by exact attribution (`t[src]` with coefficient 1);
  - the argmax of the logits register for learned tokens.

  An edge says where a value is read, not how much it matters. The patch-tested version is `reglu_lens2.dataflow`
  (reglu_lens.md section 7).

JSON routes: `/api/run`, `/api/diff`, `/api/diffgates`, `/api/diffstrip`, `/api/gate`, `/api/carriers`, `/api/presets`
(server.py's docstring).

## What is left

- The screen measures single-site effects on one readout per task. Readouts that span several positions, such as a whole
  answer chain, need `--to-end`, which costs a full replay per run.
- The joint search tries pairs only: no larger sets yet, and no adaptive search beyond the ranked candidates.
- The carrier graph is a read graph. The kit does not yet run the patch-tested carrier graph of reglu_lens2.dataflow
  (22 min per conversation).
- The kit does not wrap the tensor-level sites of reglu_lens2 (`Model.forward`). They name the same things (heads, FFN
  codes, cache entries) about 10× faster, but on the tensor program, not the circuit.
- A proof covers only the patched chain from the patched state. It does not cover the prefix that reached S_{t−1} (as in
  reglu_lens.md section 9), or why the donor's entry has its value.
