# The ReGLU builder in tern

`tfs/tbuild/*.tern` builds the in-circuit learning tick (`tfs/reglu_tick.tick_circuit`,
[reglu_incircuit_learn.md](reglu_incircuit_learn.md)) in tern. The Python lowering (`tfs/flat_reglu.py` `Builder`,
`tfs/reglu_block_ops.py` `Lo`, the parts, `tfs/reglu_tick.py`) stays the reference. The tern build must give **the same
program, hash for hash** (`tfs/packed_reglu.program_digest`), and the same port layouts, spans and retained wires.
This is the relationship ternc has with `compiler.py`.

## Layout

| file | ports | what |
|---|---|---|
| `nd.tern` | numpy's wire arrays | contiguous C-order int arrays with shapes: broadcast, reshape, transpose, moveaxis, strided slices, take, concatenate, stack. The gate order is the C order of the broadcast terms, so these must be numpy's exactly. |
| `big.tern` | Python ints in bounds | exact integers past tern's 40-trit int, as integer-valued rationals (floor division, shifts, bit length, isqrt). An interval check can pass 2^63, e.g. the product of two bounds before it is refused, and the refusal bound 3·2^61 is itself above tern's `INT_MAX`. |
| `builder.tern` | `flat_reglu.Builder` | the gate store, constant cells, constant folding and aliasing in the Python order (new constants allocated in increasing value order, as `np.unique`), DCE and renumbering, and the program arrays saved as `.npy`. |
| `ops.tern` | `reglu_learn.Ops` | gate forms: lin, relu, ge, ubits, restoring division, lowbias32, prng_key |
| `lo.tern` | `reglu_block_ops.Lo` | the interval-tracked ops, with the same `2^62` refusal, `fact`, and `assume`/`dom` |
| `parts.tern`, `consts.tern` | `reglu_block_parts`, `reglu_hybrid_parts` | the training parts the tick uses, and the references' constants (checked against Python) |
| `tick.tern` | `reglu_tick.tick_fn`, `decode_gates`, `LazyCircuit`, `reglu_agent.agent_part` / `import_net` | the whole tick (units S, F, H, B, DW, U, dom, and answer mode's agent control). Its outputs keep Python dict order. |
| `spec.py` | | the Shape and the memory Layout written as text: data only, no gates |
| `harness.py` | | runs a tern build, hashes it, and `build_tick(sh)` returns a `LazyCircuit` |

**Memory model.** Each wire holds one int (its constant's index). Each gate holds three ints (its wire, its first
edge, its left-edge count). Each edge holds one int (wire·2 + sign). No per-gate objects are created. `finish` writes
the program arrays one at a time.

**Order is the contract.** Python evaluates arguments left to right, and every gate and constant gets the next wire
id. A tern port that computes the same values in a different order gives a different program. The one bug found while
porting was of this kind: `inorm` built `onehot(s)` before `udiv_c(ssq, n)` because it hoisted the pick's table.

## Status (hash-equal levels)

| level | cases | interpreted | compiled |
|---|---|---|---|
| ops (`cases.tern`): lin / mul sign cases / relu / ge / select / clip / assume / domain, divisions (both `fdiv_c` paths), variable shifts (both `shr_v` paths), onehot / pick, bitlen, isqrt, the streamed divisions and roots, table, the PRNG, iexp | 6 | equal | equal |
| parts (`pcases.tern`): inorm + inorm_bwd, softmax grad, lin / quant / ternary, codes / pair / cube / codes_bwd, lin_dx (plain and cube), schedule, srm (row scales and fixed point) | 7 | equal (3 run in the test, the interpreter is slow) | equal |
| the whole tick, (V, D, NL, H, F, KVQ, B, T) = (5,8,2,2,2,4,2,3), (5,8,2,2,8,4,2,3), (6,8,3,4,2,1,2,4) kw 3 kc 2 latent 1, and (5,8,2,2,2,4,2,3) kw 2 kc 1 no latent | 4 | see below | equal: program, in/out layouts, spans, size, retained |

At these tiny shapes the Python build takes 10–12 s. The compiled tern build takes 0.25–0.42 s inside the program,
or about 1 s with compiling. The tern build of (5,8,2,2,8,4,2,3), 0.93 M gates, peaks at 186 MB RSS.

The interpreted build of (5,8,2,2,2,4,2,3) with kw 2 and kc 1 is equal too, in 359 s.

**d128, the agent's shape** ((85,128,4,4,8,4,16,40), kw 4, latent 1, as `lockstep_agent.py` builds it): the
program is hash-equal (`4f5fe4d8…`, 7,936,431 gates, 8,251,308 wires, 25,564,518 edges), and the layouts, spans
and retained wires are equal. The largest constant is 2^62.

| d128 build | time | peak RSS |
|---|---|---|
| Python (`tick_circuit`) | 13.8 s | 3.0 GB (the process also loaded the tern arrays to compare) |
| tern, compiled | **2.0 s** | **1.68 GB** (≈ 210 B per gate, the program arrays written out included) |

**Answer mode and the unified program** (`tfs/reglu_agent.py` in the tick, `sh.answer`): the agent's control, with
its compiled nets (control, decision, phase, result, skill) imported gate for gate. `spec.py` writes them as data:
the initial values, the features, the names, and per depth the padded forms. The builder's `gate_rows` takes the
nets' per-row coefficients. Answer mode needs D = 128 (the skill's projection) and T ≥ 40 (the owner blocks).

| answer-mode build | gates | hash | Python | tern |
|---|---|---|---|---|
| (85,128,2,4,2,4,1,40), kw 2 | 6,781,326 | equal (`c90a746a…`), layouts equal | 10.1 s | 1.7 s |
| **the unified program**, `reglu_unified.shape()` | **7,975,998** | **equal (`325340df…`)**, layouts, spans and retained equal | 13.7 s, 3.0 GB | **1.75 s, 1.79 GB** |

| **with the Z units**, `reglu_unified.shape(z=True)` (`Shape.zunit`, `Shape.t0`) | **7,992,703** | **equal (`9e53fe75…`)**, layouts and retained equal | 15.0 s, 2.8 GB | **2.0 s, 1.65 GB** |

So the whole unified program is built by tern. The Z units' two sub-programs (the generator's addresses, and the
labeler with the copy) are written in tern on this builder (`tfs/tbuild/z.tern`, by the in-circuit work).
`tick.tern` splices their saved arrays (`zsplice`) the way `reglu_zunit.splice` does: every constant cell first, in
wire order, then each gate in program order.

Tests: `tests/test_tbuild.py`. The answer-mode cases are heavy: run them with `TBUILD_HEAVY=1`.

## Not yet ported

- **Constants above tern's `INT_MAX`** (2^62.4) but below 2^63. The tern build stops with an error for these, so it
  never builds a wrong program. None occur in the programs above.
