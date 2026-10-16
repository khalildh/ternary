# Algorithms that benefit from ternary

Five small tern programs where three values are the natural fit, rather than an encoding trick.
Each one runs in the interpreter and compiled with identical output (`tests/test_algorithms.py`
checks this on small inputs, plus each program's own correctness checks).

```sh
uv run python -m tern examples/algorithms/golay.tern                 # interpreter, small default sizes
uv run python -m tern.compiler examples/algorithms/golay.tern --run  # native ARM64
examples/algorithms/similarity_search 100000 256 8 bench            # compiled binary, bigger sizes + timings
```

| program | ternary idea | result |
|---|---|---|
| `similarity_search.tern` | ±1/0 embeddings as (p, n) bit planes; dot product = 4 popcounts (`tvec_dot`) | exact vs. int reference; 4x smaller than int8, 16x smaller than float32; fastest native kernel; needs a float re-rank for good recall |
| `wildcard_match.tern` | TCAM rule = trit pattern, `'0'` = don't care; match ⇔ `tvec_matches(rule, key)` ⇔ `tvec_dot(rule, key) == nonzeros(rule)` | same decisions as a per-trit loop, ~12x faster (10k rules × 128 trits) |
| `golay.tern` | balanced trits *are* GF(3): `gf3_add` / `gf3_mul` on trits, words as tvecs (`tvec_gf3_sub`) | perfect [11, 6, 5] code: every ≤ 2-error word decoded, 243 = 3^5 syndromes |
| `quicksort3.tern` | `a <=> b` gives less / equal / greater in one comparison → 3-way partition | 12x fewer comparisons and ~11x faster with 2 distinct keys; slower on all-distinct keys |
| `nulldb.tern` | SQL NULL logic is Kleene logic: `logic` + `&&` `\|\|` `-`, NULL = `None`, `<` on Options | 17 queries (NOT IN with NULLs, joins, GROUP BY, aggregates) agree with SQLite |

Timings below: Apple M4 Pro, compiled, best of 3, on a shared machine (load average 30-180
while measuring: MLX training on the GPU and other agents' jobs), so treat them as rough ratios.

## similarity_search.tern — ternary nearest-neighbour search

Clustered synthetic embeddings (unit length) are stored three ways: float (ground truth), int8
(`round(127 x)`) and ternary (`x > t → +`, `x < -t → -`, else `0`, with t = 0.7 · mean|x|, the
usual ternary-weight threshold). A ternary vector is a `tvec`: bit plane p marks the `+` trits,
n the `-` trits, so the dot product needs no multiplies:

    a · b = pc(ap & bp) + pc(an & bn) − pc(ap & bn) − pc(an & bp)

This example added the `tvec_dot(a, b)` builtin (`tern/tvec.py`, NEON `cnt` in
`tern/rt_tvec.c`). It is bit-exact between the two implementations, and the program checks every
score against an unpacked integer reference and against a `parallel for` version.

Why ternary helps: **memory**. A 256-dim vector is 64 bytes as trits, 256 as int8 and 1024 as
float32. Scanning a database reads all of it, so the kernel is bandwidth-bound. The zero trit is
what makes ternary better than binary (sign-bit) codes here: small components drop out instead
of being forced to ±1.

Native kernels on the same random data (`dot_bench.c`, C + NEON, one thread, 100k × 256, one query;
`clang -O3 -mcpu=apple-m1 examples/algorithms/dot_bench.c`):

| kernel | bytes / vector | ns / vector |
|---|---|---|
| ternary, 4 popcounts per 128 trits | 64 | 1.5 |
| int8, NEON `sdot` | 256 | 2.6 |
| float32, NEON `fma` | 1024 | 13.8 |

In tern (`similarity_search 100000 256 8 bench`) the ternary scan takes 403 µs per query
(4 ns per vector; 104 µs with `parallel for` over the database). The int8 and float scans are
written as plain tern loops (464 and 862 ns per vector), so that comparison mostly shows a native
builtin against interpreted-style scalar code; use the C table for the kernels themselves.

Recall@10 against float search (100k × 256, 1000 clusters, 8 queries): int8 74/80, raw
ternary 35/80, **ternary top-100 shortlist re-ranked with float scores 80/80**. At 20k × 1024:
int8 35/40, ternary 14/40, ternary + re-rank 40/40. Ternary codes alone blur the ordering of
very close neighbours, but they are a cheap, exact first pass: the true top 10 is always within
the top 100 ternary candidates (0.1% of the database), so re-scoring 100 vectors in float gives
float-quality results for about the cost of the ternary scan.

## wildcard_match.tern — TCAM-style packet classification

A TCAM cell holds 0, 1 or "don't care": a trit. Rules here are 128-trit patterns over a header
(protocol, ports, source / destination IP prefixes) with `'0'` for don't care; keys are headers
with every trit `+` or `-`. A key matches iff no cared-about trit disagrees. For a rule with z
nonzero trits, `tvec_dot(rule, key)` = agreements − disagreements, so it matches iff the dot is z:
the whole rule is compared at once, like one TCAM row. The builtin `tvec_matches(rule, key)` makes the
same decision directly from the planes (a mismatch is a bit of `(rule.p & ~key.p) | (rule.n & ~key.n)`,
with an early exit); the sequential classifier uses it, the parallel one the dot test. The (p, n)
planes are exactly the value / mask pair software classifiers use, held as one value. Priority is
first match.

10,000 rules, 1,000 keys (79% hit a rule): the per-trit loop (stops at the first conflicting
trit) takes 238 µs per key, the `tvec_dot` loop 20 µs (~12x; measured before it became `tvec_matches`). Comparing all rules in a
`parallel min` (every core, then the lowest matching index, like a TCAM priority encoder) took
48 µs: it gives up the early exit at the first match, and the cores were busy with other jobs.
All three give the same decision for every key.

## golay.tern — the perfect ternary Golay code

GF(3) is the integers mod 3. Written with digits {0, 1, 2} it needs a mapping to and from signed
values, but 2 ≡ −1 (mod 3), so **the balanced trits {−1, 0, +1} are GF(3) itself** with
symmetric representatives: negation is trit negation, multiplication is the ordinary product
(closed on {−1, 0, 1}; `gf3_mul`), and addition is ordinary addition wrapped back into
{−1, 0, 1} (`gf3_add('+', '+') == '-'`, `gf3_add('-', '-') == '+'`; on ints, tern's balanced `%`
does the same: `(1 + 1) % 3 == -1`). An 11-symbol word is an 11-trit `tvec`, and literally an
11-trit int (`tvec_int`, printed by `tern()`); `tvec_gf3_sub` subtracts whole words with a few
bit-plane operations.

The program builds the cyclic [11, 6, 5] code from g(x) = x⁵ + x⁴ − x³ + x² − 1 (systematic
encoding), checks the weight distribution of all 729 codewords (A0 = 1, A5 = 132, A6 = 132,
A8 = 330, A9 = 110, A11 = 24), and builds the syndrome table: the 1 + 22 + 220 = 243 error
patterns of weight ≤ 2 have 243 distinct syndromes, all 3⁵ of them (the code is perfect). Random
messages with 0, 1 or 2 random errors all decode correctly; with 3 errors decoding always fails,
as it must for a perfect code (every word lies within distance 2 of exactly one codeword).

## quicksort3.tern — 3-way partitioning with `<=>`

Dijkstra's Dutch-national-flag partition is a `match` on `a[i] <=> pivot` with three arms; keys
equal to the pivot are placed once and never revisited. The baseline is a 2-way Hoare partition
(which already handles duplicates far better than Lomuto). Both use a seeded random pivot and an
explicit stack. n = 1,000,000:

| keys | 3-way comparisons / key | 2-way comparisons / key | 3-way time | 2-way time |
|---|---|---|---|---|
| 2 distinct | 1.5 | 18.9 | 7 ms | 81 ms |
| 3 distinct | 2.0 | 19.5 | 9 ms | 81 ms |
| 10 distinct | 3.7 | 20.4 | 19 ms | 85 ms |
| 100 distinct | 7.4 | 20.6 | 45 ms | 91 ms |
| all distinct | 25.4 | 26.5 | 177 ms | 113 ms |

With k distinct keys the 3-way sort does O(n log k) work. On all-distinct keys it makes the same
number of comparisons but more swaps (every smaller key is swapped into place), so it is slower;
Bentley–McIlroy partitioning is the usual fix.

## nulldb.tern — SQL NULLs are Kleene logic

SQL's three-valued logic is Kleene's: a comparison with NULL is UNKNOWN, AND / OR / NOT follow the
min / max / negation tables, and WHERE keeps a row only when its predicate is TRUE. In tern that is
just the `logic` type: the language's `< <= > >=` on `Option` columns return `unknown` when either
side is `None` (`opt_eq` / `opt_ne` are SQL's `=` / `<>`, while `==` on Options is IS NOT DISTINCT
FROM, which GROUP BY uses), predicates combine with `&&` `||` `-`, and the WHERE filter is a
three-armed `match`.
The database is a list of records with `Option` columns and nested functions as predicates; it
has IN / NOT IN, IS NULL, COUNT / SUM (skipping NULLs; SUM of nothing is NULL), GROUP BY (where
NULLs do form one group), inner, left and self joins.

The classic gotchas come out as in SQL: `dept = NULL` selects nothing; `NOT (salary > 95)` and
`salary > 95` together miss the NULL salaries; `id NOT IN (SELECT boss FROM emp)` is empty
because the subquery contains a NULL; an inner join drops rows whose key is NULL. The program
prints its data as SQL INSERTs and each query's SQL text; the test replays them in Python's
`sqlite3` and checks all 17 result sets match.

## Language notes from writing these

- New builtin: `tvec_dot(a, b)` (interpreter, compiler, `parallel` bodies).
- tvecs are padded to 128-trit chunks, so a 64-dim vector still occupies 32 bytes.
- No unit literal `()`: a `match` arm that does nothing is written `false => {}`.
- List literals cannot span lines, so tables of records are built with one `push` per row.
