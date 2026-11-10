# tern language reference

tern is a small, statically checkable, ternary-native language: integers are 40-trit
**balanced ternary**, single digits (`trit`) and three-valued truth (`logic`: true / unknown /
false) are first-class, with strings, files, float math, modules, a C FFI, tasks and channels,
data-parallel loops (CPU cores and Apple GPU), packed trit vectors and ternary-weight model
kernels. Two implementations have the same semantics:

```sh
uv run python -m tern prog.tern [args]                     # tree-walking interpreter (dynamic checks)
uv run python -m tern.compiler prog.tern --run [-- args]   # ARM64 native compiler (static types, Apple Silicon;
                                                           # ternc by default, docs/ternc.md)
uv run python -m tern.check prog.tern [--json]             # parse + type-check only, with fix hints
```

Write programs that run in **both**: the compiler is stricter (static types, whole program,
before anything runs) and the interpreter gives positioned runtime errors. Implementation
notes (encodings, GC, kernels, benchmarks): `tern/README.md`.

This file is executable documentation: every ` ```tern ` block runs in `tests/test_docs.py`, in
the interpreter and compiled; `# expect: ...` comments are the exact output lines, `error`
blocks must fail with the `# error:` text, `interp` / `compiled` tags restrict a block to one
implementation.

Contents: 1 Pitfalls · 2 Quick tour · 3 Lexical syntax · 4 Grammar · 5 Types · 6 Operators ·
7 Statements · 8 match · 9 Functions · 10 Lists · 11 Strings · 12 Numbers · 13 tvec ·
14 Builtins · 15 Modules · 16 C FFI · 17 Tasks and channels · 18 Parallel loops ·
19 Model and training builtins · 20 User-defined types, tuples, patterns · 21 Type annotations ·
22 Maps and sets · 23 Recoverable errors (Result, `?`) · 24 Interpreter vs compiler ·
25 Environment variables · 26 Error messages · 27 Idioms · 30 Standard library in tern ·
31 Tensors · 32 GPU kernels · 33 Tensor logic · 34 Adaptive programs (learn, proofs, rules) · 35 Superposition (sup fn)

---------------------------------------------------------------------------------------------

## 1. Pitfalls — read this first

Most mistakes come from assuming tern behaves like Python, C or Rust. It doesn't, here:

1. **Comments are `#`**, not `//` (`//` is two division operators: "unexpected '/'").
2. **One statement per line; a newline ends it unless the expression is visibly unfinished.**
   Newlines are ignored inside `( )` and `[ ]` (calls, tuples, grouping, list literals, type
   arguments), and after an operator at the **end** of a line (`let x = a +⏎ b`). Trailing
   commas are allowed. An operator at the **start** of a line does *not* continue the previous
   one: `let x = a⏎ + b` is an error ("unexpected '+'"), and `let x = a⏎ - b` is two
   statements (`- b` is a separate negation). Inside `{ }` (blocks, `match`, record literals)
   newlines still separate statements / arms. `;` separates statements on one line. `else`
   must be on the same line as the closing `}`: `} else {`, and a block's `{` on the line of
   its `if` / `while` / `fn` / `for` / `match`.
3. **`if` / `while` need a `logic` value** (`true`/`false`), never an int, trit, list or str.
   No truthiness: write `n != 0`, `len(l) > 0`. A condition that is `unknown` is a runtime
   error; handle it with `match`, or inside a function returning logic with `c?` (§23: `unknown`
   returns from the function, `true` / `false` go on).
4. **`a <=> b` returns a trit** (`'-'`, `'0'`, `'+'`: less / equal / greater), not a number and
   not a truth value. Use it with `match`; for a condition use `<`, `==`, etc. `Lt` / `Eq` / `Gt`
   are reserved words for `'-'` / `'0'` / `'+'`: `match a <=> b { Lt => .., Eq => .., Gt => .. }`
   (lowercase `lt` / `eq` / `gt` are ordinary names, tensor builtins, and would *bind* in a pattern).
5. **Logic operators are `&&` `||` (short-circuit) and `&` `|` `-`** (AND / OR / NOT; Kleene,
   §6). There is no `!`, `not`, `and`, `or`. `&` and `|` **do not short-circuit**: both sides are
   always evaluated, so `i < len(l) & l[i] > 0` fails when `i == len(l)`; write
   `i < len(l) && l[i] > 0`. `&&` / `||` take **logic only** (for trits / ints / tvecs use `&` /
   `|`), skip the right side only when the left one decides (`false && _`, `true || _`:
   `unknown && x` still evaluates x), and bind looser than `&` / `|`.
6. **Integer `/` rounds to nearest** (ties toward zero): `7 / 2 == 3`, `8 / 3 == 3`,
   `-7 / 2 == -3`, `5 / 3 == 2`. **`%` is balanced**: `|a % b| <= |b|/2`, so `8 % 3 == -1`,
   `7 % 4 == -1`. Test divisibility with `a % b == 0`; test odd with `a % 2 != 0`, never
   `== 1` (odd numbers give `1` or `-1`). Floor division / non-negative modulo: §29.
7. **Ints are 40 trits and wrap silently**: range ±6078832729528464400 (`INT_MAX`), a bit
   below i64. `INT_MAX + 1 == -INT_MAX`. A literal larger than `INT_MAX` is an error.
8. **No implicit numeric conversion.** `1 + 1.5`, `1 == 1.0`, `sqrt(4)`, `rational(1, 2) + 1`
   are type errors. Convert: `float(n)`, `int(x)` (rounds to nearest, ties to even),
   `rational(n)`, `decimal(n)`, `tfloat(n)`. Float literals need digits on both sides of the
   dot and **have no exponent**: `1e5` is an error; write `100000.0`.
9. **No `+=`, no C-style `for`.** Write `x = x + 1`. Loops are `while cond { }`,
   `for i in lo..hi { }` (half-open, ints) and `for x in xs { }` (lists, ints, floats, tvec,
   str bytes; the length is taken when the loop starts), with `break` / `continue` (§7). No
   `enumerate`: loop over `0..len(xs)`. `parallel for` is only for independent iterations (§18).
   Element assignment `a[i] = v` on lists / `ints` / `floats` has **reference** semantics (every
   alias sees it); on a **tvec variable** (`v[i] = t`) it has **value** semantics: it rebinds v,
   so `let w = v` or `-v` taken earlier keep the old trits (§13). Slices `a[lo..hi]` are
   half-open (`0 <= lo <= hi <= len`) and always a **new** value.
10. **Strings are UTF-8 bytes.** `len(s)` and `s[i]` count **bytes** (`s[i]` is an int
    0..255); `substr` offsets must fall on character boundaries. Build text with `+`, `str(x)`
    and `format("{} = {}", a, b)`. Escapes: `\n \t \r \\ \"` only.
11. **The compiler cannot `print` (or `str`) a function or `()`**, also not inside a list,
    map or record. Lists, maps and sets print as `[1, 2]`, `{"a": 1}`, `{1, 2}` in both
    implementations; strings inside any value are quoted (`["a", "b"]`).
12. **A function returns only via `return expr`.** The last expression is *not* returned
    (`fn f(x) { x * 2 }` returns `()`); `return` before a newline returns nothing. A function
    with a `return expr` must return on every path ("f() reached the end of its body without
    `return`" at run time).
13. **Define functions before the code that calls them runs** (the interpreter binds a function
    when its `fn` statement executes; the compiler is lenient). Mutual recursion works as long
    as the calls run after both `fn`s.
14. **`match` must be exhaustive**: trits cover `'-' '0' '+'`, logic covers `true false
    unknown`, ints always need `_`, sum types cover every constructor; guarded arms
    (`p if cond =>`) don't count. In patterns an **uppercase name is a constructor** (`None`,
    `Circle(r)`) and a lowercase name binds (`lt => ...` catches everything); `Lt` `Eq` `Gt` are
    the trits `'-'` `'0'` `'+'`, not constructors. No string or float patterns.
15. **Lists are homogeneous** in compiled code (`[1, "a"]` is a type error) and are shared
    references: `let b = a; push(b, 4)` also changes `a`. Maps and sets are builtins
    (`map_new`, `map_set`, `map_get` → Option, §22), with no `{...}` literal and no `m[k]`.
    Records are immutable: no `p.x = v`, write `P { x: v, ..p }` (§20).
16. **Variables are block scoped and keep one type** (compiled): `let` inside `{ }` ends at
    the `}`; `let x = 1` then `x = 1.5` is an error (a new `let x = 1.5` shadowing it is fine).
17. **No anonymous functions**: define a nested `fn` and pass its name. **Compiled code passes
    at most 8 arguments in every call** (top-level, nested and generic functions, closures,
    constructors, `spawn f(...)`; `extern` declarations take at most 8 in both
    implementations): a call with more is a compile error (the interpreter allows it). Group
    arguments in a list or record.
18. **Channel receives return a three-way result**: `try_recv` / `recv_timeout` give `r` with
    `r.ok` ∈ {true, unknown (no message yet), false (closed)}; the compiler requires
    `match r.ok { ... }` and `r.value` only in its `true` arm (§17).
19. **A missing value is `None`** (`Option`, §20), not `unknown` (the logic value) and not
    `0` / `""`.
20. **Runtime errors can't be caught** (no try / catch): an expected failure is a value.
    `parse_int(s)` stops the program on bad input; `try_parse_int(s)` returns a `Result`, and
    `x?` passes an `Err` / `None` up to the caller, inside a function whose returns are the same
    kind (same error type; convert with `map_err(r, f)?`, `ok_or(o, e)?`). §23.
21. **Sorting, list utilities, `Deque`, `Heap` and asserts are prelude functions** (section 24).
    `sort(l)` sorts **in place** and returns `()`; `sorted(l)` returns a sorted copy. `<=>`
    orders numbers, trits and strings only: sort tuples / records with `sort_by(l, cmp)` and
    `cmp_then`. Lists have no `==` (use `list_eq`); `contains` is the *string* builtin (lists:
    `has(l, x)`). Defining your own `sort`, `map`, `range`, ... is fine: your definition wins.

---------------------------------------------------------------------------------------------

## 2. Quick tour

```tern
# a complete program: every top-level statement runs in order
let x = 0t+-0+                    # balanced ternary literal: 27 - 9 + 0 + 1
print("x =", x, tern(x))          # expect: x = 19 0t+-0+

fn describe(a, b) {
    return match a <=> b {
        '-' => "less"
        '0' => "equal"
        '+' => "greater"
    }
}
print(describe(3, 5), describe(5, 5))   # expect: less equal

let total = 0
let i = 1
while i <= 10 {
    if i % 2 == 0 { total = total + i }
    i = i + 1
}
print(format("sum of evens: {}", total))   # expect: sum of evens: 30
print(7 / 2, 8 % 3, true & unknown)        # expect: 3 -1 unknown
let words = split("ternary is balanced", " ")
print(len(words), join(words, "+"), sqrt(2.0))   # expect: 3 ternary+is+balanced 1.4142135623730951
```

## 3. Lexical syntax

- **Comments**: `#` to end of line. **Newlines end statements**; `;` also separates them. A newline is
  ignored (the expression continues) inside `( )` / `[ ]` — `{ }` makes newlines significant
  again, so a `match` inside a call still separates its arms by newlines — and after a line's
  last token when that is one of `+ - * / % & | < > <= >= == != <=> << >> = => ->`. A `(` or `[`
  still open at the end of the file is an error ("unclosed '('").
- **Identifiers**: `[A-Za-z][A-Za-z0-9_]*`, or `_` followed by a letter/digit. A lone `_` is the
  wildcard pattern. Names starting with `_` are private to their module.
- **Keywords**: `let fn return if else while match rot spawn extern true false unknown`, and
  `Lt Eq Gt`: other spellings of the trit literals `'-' '0' '+'` (anywhere a trit literal goes;
  they can't name a variable, function, type or constructor).
  Contextual words, ordinary names elsewhere: `type`, `import`, `from`, `as` (at the start of
  a top-level statement), `parallel gpu for in sum min max all any` (in parallel loops),
  `framework` (after `extern`).
- **Int literals**: decimal `42`, or balanced ternary `0t` + digits `+ - 0`, most significant
  first: `0t+-0+` = 19, `0t-` = -1. No negative literals (`-5` is unary minus), hex or `_`.
- **Float literals**: `digits.digits` only (`3.0`, `0.25`). No exponent, no bare dot.
- **Trit literals**: `'-'`, `'0'`, `'+'` (or `Lt`, `Eq`, `Gt`). **Logic literals**: `true`, `unknown`, `false`.
- **String literals**: `"..."`, escapes `\n \t \r \\ \"` (any other `\x` is "unknown escape").
- **Operators / punctuation**: `<=> => == != <= >= << >> -> .. + - * / % & | < > = ( ) { } [ ] , ; . : _ ?`.
- `for`, `in`, `break`, `continue` are not reserved either: `for` starts a loop only as
  `for NAME in` (or `for (`, `for _`), `break` / `continue` only as a whole statement.
- `learn` starts a block only as `learn NAME {` / `learn NAME by METHOD {`, `theorem` only as `theorem NAME(`,
  `invariant` / `decreases` only as a statement followed by an expression, and `auto` only before `parallel for` /
  `gpu parallel for` (or a reduction after `=`); inside a learn block `knob`, `frozen`, `must`, `on`, `forall`,
  `minimize`, `rounds`, `tries`, `seed` are clause words. Names starting with `_lrn` are used by the
  code these lower to: don't define them.

## 4. Grammar

```text
program    = { statement (NEWLINE | ";") } ;
statement  = "let" NAME [ ":" ty ] "=" expr
           | NAME "=" expr                         (assign an existing variable)
           | postfix "[" expr "]" "=" expr         (element assignment: list / ints / floats)
           | "fn" NAME [ "[" NAME { "," NAME } "]" ] "(" [ param { "," param } ] ")" [ "->" ty ] block
           | "return" [ expr ]
           | if
           | "while" expr block
           | "for" (NAME | "_" | "(" pattern "," pattern { "," pattern } ")") "in" expr [ ".." expr ] block
           | "break" | "continue"                   (inside a while / for body)
           | ["auto"] ["gpu"] "parallel" "for" NAME "in" expr ".." expr block   (auto: §18)
           | learn | theorem                        (§34)
           | ("invariant" | "decreases") expr       (in a loop body: §34)
           | ["let"] NAME "=" "auto" "gpu" reduction (§18)
           | import | extern | typedecl              (top level only)
           | expr ;                                 (e.g. a call)
if         = "if" expr block [ "else" ( if | block ) ] ;    ("else" on the line of "}")
block      = "{" { statement (NEWLINE | ";") } "}" ;
learn      = "learn" NAME [ "by" ("search" | "explore" | "gradient" | "anneal") ] "{" { clause NEWLINE } "}" ;
clause     = "knob" NAME [ "[" INT "]" ] ( "in" expr ".." expr | ":" "trit" ) [ "=" expr ]
           | "frozen" NAME "=" expr
           | "must" expr "on" expr [ ("for" | "forall") NAME "in" expr [ ".." expr ] ]
           | "minimize" expr [ "for" NAME "in" expr [ ".." expr ] ]
           | ("rounds" | "tries" | "seed") expr ;
theorem    = "theorem" NAME "(" [ NAME { "," NAME } ] ")" "{" { ("requires" expr | "ensures" expr "==" expr
             | "decreases" expr) NEWLINE } "}" ;
import     = "import" path [ "as" NAME ]           (top level only)
           | "from" path "import" ( names | "(" names [","] ")" ) ;   (parenthesized: may span lines)
path       = NAME { "." NAME } ;     names = NAME [ "as" NAME ] { "," NAME [ "as" NAME ] } ;
extern     = "extern" [ ["framework"] STRING ] ( xfn | "{" { xfn NEWLINE } "}" ) ;
xfn        = "fn" NAME "(" [ NAME ":" TYPE { "," NAME ":" TYPE } ] ")" [ "->" TYPE ] ;
expr       = oror ;
oror       = andand { "||" andand } ;                 (short-circuit, logic only)
andand     = or { "&&" or } ;                         (short-circuit, logic only)
or         = and { "|" and } ;
and        = cmp { "&" cmp } ;
cmp        = sum [ ("<" | "<=" | ">" | ">=" | "==" | "!=" | "<=>") sum ] ;   (no chaining)
sum        = prod { ("+" | "-") prod } ;
prod       = shift { ("*" | "/" | "%" | "@") shift } ;   (@: tensor matrix product, §31)
shift      = unary { ("<<" | ">>") unary } ;
unary      = ("-" | "rot") unary | "spawn" postfix | postfix ;     (spawn needs a call)
postfix    = primary { "(" [ args ] ")" | "[" expr [ ".." expr ] "]" | "." NAME | "?" } ;
primary    = INT | FLOAT | STRING | TRIT | "true" | "false" | "unknown" | NAME
           | "(" expr ")" | "(" ")" | "[" [ args ] "]" | match | reduction ;    ("()" is unit)
reduction  = ["gpu"] "parallel" ("sum" | "min" | "max" | "all" | "any") NAME "in" expr ".." expr block ;
args       = expr { "," expr } [ "," ] ;            (newlines inside ( ) [ ] are ignored)
match      = "match" expr "{" arm { ("," | NEWLINE) arm } [","] "}" ;
arm        = pattern [ "if" expr ] "=>" ( expr | block | "break" | "continue" ) ;
pattern    = TRIT | "true" | "false" | "unknown" | ["-"] INT | "_" | "(" ")"
           | NAME                                   (lowercase: binds)
           | CTOR [ "(" pattern { "," pattern } ")" ]
           | TYPE "{" [ field_pat { "," field_pat } ] [ ".." ] "}"
           | "(" pattern "," pattern { "," pattern } ")" ;
field_pat  = NAME [ ":" pattern ] ;
typedecl   = "type" TYPE [ "[" NAME { "," NAME } "]" ] "="
             ( "{" NAME ":" ty { "," NAME ":" ty } "}" | [ "|" ] variant { "|" variant } ) ;
variant    = CTOR [ "(" ty { "," ty } ")" ] ;
ty         = NAME [ "." NAME ] [ "[" ty { "," ty } "]" ] | "_"
           | "(" ty "," ty { "," ty } ")" | "(" ")" | "fn" "(" [ ty { "," ty } ] ")" "->" ty ;
param      = NAME [ ":" ty ] ;                     (annotations: §21)

Also: "let" pattern [ ":" ty ] "=" expr (irrefutable), TYPE "{" NAME ":" expr { "," ... } [ ".." expr ] "}"
(record literal), "(" expr "," expr { "," expr } [","] ")" (tuple), postfix "." INT (tuple index).
Trailing commas are allowed in every comma list; `(a,)` is an error (a tuple has two or more items).
TRIT is '-' | '0' | '+' | Lt | Eq | Gt.
```

Precedence, loosest to tightest: `||`, `&&`, `|`, `&`, comparisons, `+ -`, `* / %`, `<< >>`, unary `-` /
`rot` / `spawn`, then call / index / field / `?` (so `-f(x)?` is `-(f(x)?)`). So `a < b & c < d` means `(a < b) & (c < d)`, and
`x & 1 == 0` means `x & (1 == 0)` (a type error): parenthesize. `if` / `while` are statements,
not expressions (`let y = if ...` is an error); `match` and reductions are expressions, and a
`{ }` block used as a match arm or reduction body evaluates to its last statement.

`()` is the unit value: what a function without `return expr` returns, usable as an expression,
a match-arm body, a return value (`return ()` is `return`) and a pattern. `{}` stays an empty
block (its value is also `()`).

```tern
fn report(n: int) -> () {
    match n > 0 {
        true => print("positive", n)
        false => ()
        unknown => ()
    }
    return ()
}
report(3)        # expect: positive 3
report(-1)
let u: () = report(0)
match u {
    () => print("unit")    # expect: unit
}
```

Multi-line calls, lists, tuples and record literals, with trailing commas, and a trailing
operator continuing a line:

```tern
type Point = { x: int, y: int }
let xs = [
    10,
    20,   # comments are fine too
    30,
]
let p = Point {
    x: xs[0],
    y: xs[1],
}
let total = p.x +
    p.y *
    xs[2]
print(
    len(xs),
    total,
    max(
        p.x,
        p.y,
    ),
)                # expect: 3 610 20
let pair: (
    int,
    str,
) = (1, "one",)
print(pair.1)    # expect: one
```

## 5. Types

Types are inferred (compiler) or checked at run time (interpreter). They are written in `type`
and `extern` declarations and in optional annotations (`let x: int = ...`,
`fn f(xs: list[str]) -> int`, §21), which document them and sharpen errors.

| type | literals / constructors | printed as | notes |
|---|---|---|---|
| `int` | `42`, `0t+-0+` | `42` | 40-trit balanced, wraps symmetrically at ±`INT_MAX` |
| `trit` | `'-'` `'0'` `'+'` | `'+'` (with quotes) | a digit or an ordering: `sign`, `<=>`, `v[i]` |
| `logic` | `true` `unknown` `false` | `true` | Kleene truth; comparisons return it, `if`/`while` take it |
| `float` | `1.5` | `1.5`, `1e+20`, `inf` | IEEE f64, printed like Python `repr` |
| `tfloat` `rational` `decimal` | `tfloat(x)`, `rational(a, b)`, `decimal(x)` | `0t0.+ (~0.333333333333)`, `-3/2`, `3.305` | software numbers, §12 |
| `str` | `"text"` | `text` | immutable UTF-8, byte-indexed, §11 |
| `list[T]` | `[1, 2]`, `[]` | `[1, 2]` (interpreter only) | homogeneous, mutable (`push`, `l[i] = v`), reference semantics |
| `map[K, V]`, `set[K]` | `map_new()`, `map_of([(k, v)])`, `set_of([k])` | `{"a": 1}` (interpreter only) | hash tables in insertion order, reference semantics, §22 |
| `fn` | `fn name(...) { }` | `<fn name>` (interpreter only) | first-class closures, generic |
| `tvec` | `tvec([...])`, `tvec_of(n)` | `<tvec 3:+0->` | packed trit vector, a value (`v[i] = t` rebinds v), §13 |
| `ints`, `floats` | `ints_zeros(n)`, `floats_zeros(n)`, kernels | `<ints [0, 0, 7] len 3>` | flat int / f64 vectors: `v[i]`, `v[i] = x`, `len`; `floats` also `+ - * /` elementwise with `floats` or a `float` (either side) |
| `trits` | `load_trits`, `ints_trits` | — | packed trit matrix (model weights), §19 |
| `tensor[dtype, rank]` | `tensor([...], "int8")`, `zeros("float32", [2, 3])`, `load_tensor` | `<tensor int8 [2]: [1, 2]>` | n-d array; dtype and rank static, shape at run time; `+ - * / @`, views, §31 |
| `chan[T]`, `task[T]` | `chan()`, `spawn f(x)` | — | §17 |
| `ptr` | from `extern` functions | — | opaque C pointer, §16 |
| records, sum types, tuples | `type` declarations, `(a, b)`, `Some(x)` / `None`, `Ok` / `Err` | `Point { x: 1, y: 2 }`, `Some(1)`, `(1, "a")` | immutable, structural `==`, §20 |
| builtin records | `load_model`, `quantize`, recv results, ... | — | fields read with `.name` |
| `()` (unit) | `()`, a call of a function with no `return` value | `()` (interpreter only) | annotation `unit` or `()` |

### trit vs logic

They share the -1/0/+1 encoding but are different types. A **trit** is a number-like digit or an
ordering: `sign(-5) == '-'`, `3 <=> 4` is `'-'`. A **logic** is a truth value: `3 < 4` is
`true`. Mixing them in one operator is an error; convert with `logic(t)` (`'+'`→true,
`'0'`→unknown, `'-'`→false) and `trit(l)` (the inverse). `int(t)` gives -1/0/1 for a trit;
`int` is not defined on logic.

```tern
print(sign(-5), 3 <=> 4, 3 < 4)            # expect: '-' '-' true
print(logic('+'), logic('0'), trit(false)) # expect: true unknown '-'
print(int('+'), int(3 <=> 3), -'+')         # expect: 1 0 '-'
let t = 5 <=> 2
if t == '+' { print("greater") }           # expect: greater
```

## 6. Operators

| operator | int | float | trit | logic | str | tfloat / rational / decimal | tvec |
|---|---|---|---|---|---|---|---|
| `+` | wraps to 40 trits | IEEE | error | error | concatenate | correctly rounded (rational exact) | error |
| `- *` | wraps | IEEE | error | error | error | correctly rounded | error |
| `/` | round to nearest, ties toward 0 | IEEE | error | error | error | correctly rounded | error |
| `%` | balanced remainder `a - b*(a/b)` | error | error | error | error | error | error |
| `<< k`, `>> k` | ×3^k (wraps); ÷3^k rounded to nearest | error | error | error | error | error | error |
| unary `-` | negate | negate | negate | NOT | error | negate | negate each |
| `rot` | each trit `-`→`0`→`+`→`-` | error | rotate | error | error | error | each |
| `&` / `\|` | min / max of each of the 40 trits | error | min / max | AND / OR | error | error | each |
| `&&` / `\|\|` | error | error | error | AND / OR, short-circuit | error | error | error |
| `< <= > >=` | logic | logic | logic (`'-' < '0' < '+'`) | **error** | bytewise | logic | error |
| `== !=` | logic | logic | logic | logic (`unknown == unknown` is true) | logic | logic | logic (same length) |
| `<=>` | trit | trit | trit | **error** | trit | trit | error |

Both operands must have the same type (tensors also take a scalar of their element type, and `@`
is the tensor matrix product: §31). Lists can't be compared (`==` on lists is an error).
`floats` vectors support elementwise `+ - * /` with each other or with a `float` scalar on either side. Division by zero is a runtime
error for every type except `float`, which follows IEEE 754 in both implementations:
`1.0 / 0.0` is `inf`, `0.0 / 0.0` is `nan` (`int()` of those is an error). Comparisons with
`nan` are IEEE: all false except `!=` (`nan == nan` is false), and `nan <=> x` is `'0'`
(unordered; test with `x != x`). `int(x)` of a huge float rounds exactly and wraps. Kleene logic: `false < unknown < true`; `&` is min, `|` is max, `-` swaps
true/false.

`a && b` and `a || b` give the same values as `a & b` / `a | b` but evaluate `b` only when it
can matter: `false && b` is false and `true || b` is true without evaluating `b`; otherwise
(`a` true or unknown for `&&`, false or unknown for `||`) `b` is evaluated and the result is
the Kleene min / max. Both operands must be logic (`'+' && '-'`, `1 || 2` are errors: use `&` /
`|`). They bind looser than `&` / `|` and comparisons, `||` loosest: `a || b && c | d` is
`a || (b && (c | d))`.

`< <= > >=` also compare two `Option`s of an ordered type (§23): `Some(x) < Some(y)` is
`x < y`, and any comparison with `None` is `unknown` (SQL's NULL). `==` / `!=` stay structural
on Options (`None == None` is true); `opt_eq` / `opt_ne` are the NULL-propagating versions.

```tern
print(7 / 2, -7 / 2, 8 / 3, 5 / 2, 10 / 4)   # expect: 3 -3 3 2 2
print(7 % 3, 8 % 3, 7 % 4, -7 % 2, 5 % -3)   # expect: 1 -1 -1 -1 -1
print(100 >> 2, 104 >> 2, 1 << 3)            # expect: 11 12 27
print(5 & 3, 5 | 3, rot '-', rot '+')        # expect: -4 12 '0' '-'
print(true & unknown, false | unknown, -unknown, -true)   # expect: unknown unknown unknown false
print(INT_MAX + 1 == -INT_MAX, "ab" + "c", "a" < "b", "b" <=> "a")   # expect: true abc true '+'
print(0.1 + 0.2, 1.0 / 3.0, float(7) / 2.0)  # expect: 0.30000000000000004 0.3333333333333333 3.5
let z = 0.0
print(1.0 / z, -1.0 / z, 0.0 / z)            # expect: inf -inf nan
let n = 0.0 / z
print(n == n, n != n, n < 1.0, n >= 1.0, n <=> 1.0)   # expect: false true false false '0'
let l = [3]
let i = 1
print(i < len(l) && l[i] > 0, i >= len(l) || l[i] > 0)   # expect: false true
print(unknown && false, unknown && true, unknown || true, unknown || false)   # expect: false unknown true unknown
print(true || false && false, (true || false) && false)  # expect: true false
```

```tern error
print(1 && 2)
# error: '&&' is not defined on int
```

## 7. Statements and control flow

- `let name = expr` binds a new variable in the current block (shadowing is allowed).
- `name = expr` assigns to the nearest existing binding (globals included, also from inside
  functions); assigning an undeclared name is "undefined name".
- `a[i] = v` sets an element of a list, `ints` (v an int) or `floats` (v a float),
  bounds-checked like reads (`index 5 out of range for length 3`); `a`, `i`, `v` are evaluated
  in that order. On a tvec variable `v[i] = t` rebinds v instead (value semantics, §13); `str`
  values are immutable. There is no field assignment.
- `if cond { } else if cond { } else { }` — `cond` must be logic `true`/`false`.
- `while cond { }` — `cond` is tested before every iteration.
- `for i in lo..hi { }`, `for x in c { }`, `break`, `continue` — below.
- `return expr` / `return` — only inside a function. A function that has a `return expr` must
  return on every path: reaching the end of its body is a runtime error, reported at the call.
- `parallel for` / reductions: §18. `import`: §15. `extern`: §16. `type`: §20.
- An expression statement (usually a call) is evaluated and its value discarded.

```tern
fn first_negative(l) {
    for i in 0..len(l) {
        if l[i] < 0 { return i }
    }
    return -1
}
print(first_negative([3, 1, -4, 1]), first_negative([1]))   # expect: 2 -1

let n = 27
let steps = 0
while n != 1 {
    if n % 2 == 0 { n = n / 2 } else { n = 3 * n + 1 }
    steps = steps + 1
}
print(steps)   # expect: 111

let grid = [[1, 2], [3, 4]]
let v = ints_zeros(3)
grid[1][0] = 7
v[2] = grid[1][0] * 2
print(grid[1][0], v[2], len(v))   # expect: 7 14 3
```

### for loops, break and continue

- `for i in lo..hi { body }` runs body for i = lo, ..., hi-1 (half-open; empty when `lo >= hi`,
  no backwards ranges). `lo` and `hi` are ints evaluated once, before the first iteration.
- `for x in c { body }` iterates a list, `ints`, `floats`, `tvec` (x is a trit) or `str` (x is
  a byte, an int 0..255). `c` is evaluated once and its **length is taken when the loop
  starts**: elements `push`ed during the loop are not visited; element k is read when
  iteration k starts. Maps and sets: loop over `map_keys(m)` / `map_items(m)` / `set_items(s)`;
  the three trits / logic values: `for t in trit_values()` / `for b in logic_values()` (§8).
- The loop variable is a new binding per iteration (a closure captures that iteration's
  value). `for _ in ...` ignores it; `for (a, b) in pairs` destructures a tuple pattern.
- `break` leaves the innermost `while` / `for`; `continue` goes to its next iteration (for
  `while`, the condition is tested again). They are statements: at any depth of `if`, blocks
  and `match` arms (`_ => break`), where the match is a statement or the whole value of a `let`
  / assignment / `return`, but not inside other expressions. They can't leave a function, and
  are errors directly in a `parallel for` / reduction body.

```tern
for i in 0..4 {
    if i == 1 { continue }
    print(i)
}
# expect: 0
# expect: 2
# expect: 3
let xs = [3, -1, 4]
let total = 0
for x in xs {
    push(xs, 0)           # not visited: the length was taken at loop start
    if x < 0 { break }
    total = total + x
}
print(total, len(xs))   # expect: 3 5
let fs = []
for i in 0..3 {
    fn get() { return i * 10 }   # captures this iteration's i
    push(fs, get)
}
print(fs[0](), fs[2]())   # expect: 0 20
for c in "hi" { print(c) }
# expect: 104
# expect: 105
for k in 0..9 {
    match k <=> 2 {
        '-' => continue
        '0' => print("two")
        '+' => break
    }
}
# expect: two
```

```tern error
fn stop() { break }
# error: 'break' outside a loop
```

## 8. match

`match subject { pattern => value, ... }` is an expression. Arms are separated by `,` or
newlines; an arm body is an expression or a `{ }` block (its value is its last statement).
Patterns: trit literals, logic literals, integer literals (optionally negative), `_`, `()`; and
variables, constructors, tuples, records and guards (§20). Exhaustiveness is checked before the
program runs: trit and logic matches must cover all three values or have `_`; int matches must
have `_`. Patterns of different kinds can't be mixed.

```tern
fn classify(n) {
    return match n <=> 0 {
        '-' => "negative"
        '0' => "zero"
        '+' => "positive"
    }
}
fn name(n) { return match n { 0 => "zero", 1 => "one", -1 => "minus one", _ => "many" } }
fn verdict(x) { return match x { true => "yes", false => "no", unknown => "maybe" } }
print(classify(-2), classify(0), name(-1), name(7), verdict(1 < 2 & unknown))
# expect: negative zero minus one many maybe
let abs3 = match -3 <=> 0 { '-' => { let p = 0 - -3; p }, _ => -3 }
print(abs3)   # expect: 3
```

**Orderings.** `Lt`, `Eq` and `Gt` are reserved words for the trits `'-'`, `'0'` and `'+'`, so a
three-way comparison reads as one: in patterns they are exactly the trit literals (they
cover the same values for exhaustiveness and mix with `'-' '0' '+'`), and in expressions they
are trit values (a comparator can `return Lt`). They are uppercase because a lowercase name in a
pattern binds a variable (`lt => ...` matches everything), and `lt` / `eq` / `gt` are ordinary
names (and the elementwise tensor comparisons, §31). To loop over the three trits or the three
logic values use the prelude's `trit_values()` (`['-', '0', '+']`) and `logic_values()`
(`[false, unknown, true]`).

```tern
fn order(a, b) {
    return match a <=> b { Lt => "less", Eq => "same", Gt => "greater" }
}
print(order(1, 2), order("b", "b"), order(2.5, 1.0))   # expect: less same greater
fn by_len_desc(a, b) { return match len(a) <=> len(b) { Lt => Gt, Eq => a <=> b, Gt => Lt } }
print(sorted_by(["bb", "a", "ccc", "ab"], by_len_desc))   # expect: ["ccc", "ab", "bb", "a"]
print(Lt == '-', Eq, match sign(-4) { Lt => -1, '0' => 0, Gt => 1 })   # expect: true '0' -1
for t in trit_values() { print(t, logic(t), int(t)) }
# expect: '-' false -1
# expect: '0' unknown 0
# expect: '+' true 1
for b in logic_values() { print(b, -b, b | unknown) }
# expect: false true unknown
# expect: unknown unknown unknown
# expect: true false true
```

```tern error
print(match 3 <=> 4 { Lt => "less", Gt => "greater" })
# error: non-exhaustive match: missing '0'
```

```tern error
type Ordering = Lt | Eq | Gt
# error: Lt is a reserved word, the trit '-'
```

## 9. Functions, closures, generics

`fn name(params) { body }` defines a function. Functions are values (pass them, store them in
lists, return them) and close over variables by reference. There are no anonymous functions:
define a nested `fn` and use its name. Calls pass exactly the declared number of arguments (no
defaults or varargs). Compiled code passes at most 8 arguments in every call, to any function
(arguments travel in registers x0..x7): a call with more is a compile error, so group them in a
list or a record.

The compiler infers a type for every function and **generalizes** it (let-polymorphism), so one
function can be used at several types (`fn id(x) { return x }` on ints and strings in one
program); each use is compiled to specialized code. A function *parameter* is monomorphic:
inside `fn f(g) { ... }`, `g` has one type. Nested functions in one block may call each other
in any order (mutual recursion), as long as the calls run after their `fn` statements.
Parameters and results can be annotated (`fn f[a](x: a, n: int) -> list[a]`, §21).

```tern
fn make_counter() {
    let n = 0
    fn next() {
        n = n + 1
        return n
    }
    return next
}
let c = make_counter()
c()
print(c(), c())   # expect: 2 3

fn map(l, f) {
    let out = []
    let i = 0
    while i < len(l) {
        push(out, f(l[i]))
        i = i + 1
    }
    return out
}
fn fold(l, init, f) {
    let acc = init
    let i = 0
    while i < len(l) {
        acc = f(acc, l[i])
        i = i + 1
    }
    return acc
}
fn square(x) { return x * x }
fn add(a, b) { return a + b }
fn is_pos(x) { return x > 0 }
let sq = map([1, 2, 3, 4], square)
print(fold(sq, 0, add), map([1, -2], is_pos)[1], map([1.5], square)[0])   # expect: 30 false 2.25
```

**Builtins are function values too** when they take a fixed number of arguments: `map(words,
len)`, `apply(abs, -3)`, `map(xs, str)`. Each use takes every type the builtin takes (compiled:
a generic wrapper `fn(x) { return len(x) }` per use). Builtins with a variable number of
arguments or several arities (`print`, `format`, `rational`, `join`) can't be values in compiled
code ("print can't be used as a function value in compiled code"): define a `fn` that calls them.

```tern
fn apply(f, x) { return f(x) }
let m = map_of([("a", 1)])
print(map(["ab", "c"], len), map([[1], []], len), apply(len, m), map([-2, 3], abs), map([1, 2], str))   # expect: [2, 1] [1, 0] 1 [2, 3] ["1", "2"]
```

## 10. Lists

- `[a, b, c]` — elements share one type (compiled). `[]` gets its type from later use.
- `l[i]` — `0 <= i < len(l)`; negative or out-of-range indices are a runtime error.
  `l[i] = v` replaces an element. `len(l)`, `push(l, v)` (appends in place, returns `()`),
  `shuffle(l)` (in place), `try_get(l, i)` (an Option). Nested lists work: `m[i][j]`. Iterate with
  `for x in l` or `for i in 0..len(l)`.
- Lists are references: passing a list to a function and `push`ing there changes the caller's
  list (but lists crossing a task boundary are deep-copied, §17).
- Slices `a[lo..hi]`: elements `lo <= i < hi` as a **new** value of the same type, for lists,
  `ints`, `floats`, tvecs and strings. `0 <= lo <= hi <= len(a)` (no negative indices; else
  "slice 2..5 out of range for length 4"); `a[n..n]` is empty. A list slice is a shallow copy:
  changing the slice never changes `a`, but nested lists inside are shared. String slices count
  UTF-8 **bytes** and both ends must fall on character boundaries (like `substr`). Slices can't
  be assigned to (`a[0..2] = ...` is an error) and are not allowed in a `parallel for` body
  (they allocate).

```tern
let l = [10, 20, 30]
l[1] = 99
let s = l[1..3]            # a new list [99, 30]
s[0] = 5
print(s[0], l[1], len(l[3..3]), "héllo"[0..3])   # expect: 5 99 0 hé
```

```tern error
print("héllo"[0..2])
# error: slice 0..2 is not on a UTF-8 character boundary
```

## 11. Strings

Immutable UTF-8; lengths, indices and offsets count **bytes** (`len("é") == 2`). Compiled
strings are NUL-terminated, so they cannot contain NUL bytes. They store no length, but the
runtime remembers the lengths of recently used long strings, so `len(s)`, `s[i]`, `s[a..b]` and
`substr` on one string in a loop cost O(1) (plus the bytes they copy), not a scan of `s` each.

- `a + b` concatenates; `== != < <= > >= <=>` compare bytewise (= code point order).
- `len(s)`; `s[i]` is the byte at i as an int 0..255 (bounds-checked);
  `substr(s, start, end)` is bytes `[start, end)`, both offsets on character boundaries.
- `str(x)` — the text `print` writes, for every printable type (not fns / `()` in compiled
  code). `format(template, args...)` — each `{}` becomes the next argument's `str()`;
  `{{` / `}}` are literal braces; too few / many arguments or a lone brace are errors.
- `split(s, sep)` (Python's `s.split(sep)`; empty sep is an error), `join(list_of_str, sep)`,
  `trim(s)` (ASCII whitespace), `starts_with`, `ends_with`, `contains` (logic),
  `find(s, sub)` (byte offset or -1), `replace(s, old, new)` (all, non-overlapping).
- `parse_int(s)` — optional sign, then decimal or `0t` digits, no spaces; must fit 40 trits.
  `parse_float(s)` — `[+-]digits[.digits][e[+-]digits]`, `inf`, `nan`; correctly rounded.
  Both raise "cannot parse" on bad input.
- `chr(code)` (Unicode scalar 1..0x10FFFF → one-character str), `ord(s)` (one character →
  code point).

```tern
let s = "héllo"
print(len(s), s[0], s[1], substr(s, 0, 3), ord("é"), chr(97))   # expect: 6 104 195 hé 233 a
let parts = split("a,b,,c", ",")
print(len(parts), join(parts, "-"), trim("  x \n") + "|")    # expect: 4 a-b--c x|
print(find("hello", "l"), replace("aaa", "a", "bb"), contains("hello", "ell"))   # expect: 2 bbbbbb true
print(format("{} + {} = {} {{ok}}", 1, 2.5, "x"), str('+') + str(unknown))   # expect: 1 + 2.5 = x {ok} '+'unknown
print(parse_int("-0t+-") + parse_int("40"), parse_float("1.5e3"))   # expect: 38 1500.0
print("q:\" bs:\\", len("\t\n"))   # expect: q:" bs:\ 2
```

## 12. Numbers

**int**: 40-trit balanced ternary (all arithmetic wraps modulo 3^40 into ±`INT_MAX`).
`tern(n)` gives its `0t` text; `sign` gives a trit; `abs`, `min`, `max` work on ints or floats.

**float**: IEEE double: `+ - * /`, comparisons, unary `-`, and the math builtins (§14).
`float(n)` converts an int, `int(x)` rounds to nearest (ties to even: `int(2.5) == 2`) and
wraps. Math domain errors give IEEE results (`sqrt(-1.0)` is nan, `log(0.0)` is -inf).

**tfloat / rational / decimal**: software numbers built only by constructors. Each `+ - * /`
is exact then rounded once (tfloat: 40-trit mantissa; decimal: 28 significant digits,
round-half-even; rational: exact, reduced). `%`, `&`, `|`, shifts are errors. Constructors take
an int, float, any of these types, or a string (`"0t+.-"`, `"-1.25"`, `"3e5"`, `"1/3"`; strings
are the only place exponents are allowed). `rational(a, b)` takes two ints.

```tern
print(int(2.5), int(3.5), int(-2.5), float(3))             # expect: 2 4 -2 3.0
print(rational(1, 3) + rational(1, 6), rational(3, 6))     # expect: 1/2 1/2
print(decimal("0.1") + decimal("0.2") == decimal("0.3"))   # expect: true
print(decimal(1) / decimal(3))                              # expect: 0.3333333333333333333333333333
print(tfloat(1) / tfloat(3), int(rational(7, 2)))          # expect: 0t0.+ (~0.333333333333) 4
print(rational(7, 2) <=> rational(10, 3), float(rational(1, 4)))   # expect: '+' 0.25
print(floor(-1.5), round(2.5), pow(2.0, 10.0), min(0.0, -0.0), abs(-2.5))   # expect: -2.0 2.0 1024.0 0.0 2.5
```

### Digits of ints and tfloats

An int n *is* its 40 balanced digits d0 .. d39 (least significant first, n = Σ di·3^i), and
these builtins read and write them directly, without a `tvec` (they are builtins, not `n[i]`:
indexing is for lists and vectors). Negative numbers need no special case: the digits of -n are
those of n negated.

| builtin | result |
|---|---|
| `trit_at(n, i)` | digit i of n as a trit; `0 <= i < 40`, else an error (`trit_at(): digit 40 out of range 0..39`). Same as `tvec_of(n)[i]` |
| `with_trit(n, i, t)` | n with digit i replaced by trit t: `n + (int(t) - int(trit_at(n, i))) * 3^i`, always in range (no wrap); i as for `trit_at` |
| `trit_weight(n)` | number of nonzero digits (ternary Hamming weight): 0 for 0, 40 for ±`INT_MAX` |
| `trit_len(n)` | number of significant digits: the least k with \|n\| <= (3^k - 1) / 2, i.e. `len(tern(n)) - 2` except `trit_len(0) == 0`; at most 40 |
| `tfloat_parts(x)` | the tuple `(m, e)` of ints with x = m · 3^e exactly, normalized: m is not a multiple of 3 (no trailing zero trits; \|m\| <= `INT_MAX`, the 40-trit mantissa), and zero is `(0, 0)`. Equal tfloats have equal parts |
| `tfloat_from_parts(m, e)` | the tfloat m · 3^e, exactly (every int fits the mantissa), normalized as above; an error if the normalized exponent passes `INT_MAX` |

So `tfloat_from_parts(tfloat_parts(x).0, tfloat_parts(x).1) == x` for every tfloat x, and
`tfloat_parts(tfloat_from_parts(m, e))` is `(m / 3^k, e + k)` for the largest k with 3^k
dividing m. Both take O(1) time in compiled code (one division by a power of 3 per digit access).

```tern
let n = 0t+-0+                     # 19
print(trit_at(n, 0), trit_at(n, 1), trit_at(n, 3), trit_at(-n, 3), trit_at(n, 39))   # expect: '+' '0' '+' '-' '0'
print(with_trit(n, 1, '+'), tern(with_trit(n, 2, '0')), trit_len(with_trit(INT_MAX, 39, '0')), with_trit(-1, 0, '+'))   # expect: 22 0t+00+ 39 1
print(trit_weight(n), trit_len(n), trit_len(0), trit_len(13), trit_len(14), trit_weight(-INT_MAX))   # expect: 3 4 0 3 4 40
print(tfloat_parts(tfloat(18)), tfloat_parts(tfloat(1) / tfloat(3)), tfloat_parts(tfloat(0)))   # expect: (2, 2) (1, -1) (0, 0)
let (m, e) = tfloat_parts(tfloat(1) / tfloat(7))
print(trit_len(m), tfloat_from_parts(m, e) == tfloat(1) / tfloat(7), tfloat_from_parts(-45, -2))   # expect: 40 true 0t-++ (=-5)
```

```tern error
print(trit_at(5, 40))
# error: trit_at(): digit 40 out of range 0..39
```

## 13. Trit vectors (`tvec`)

Fixed-length vectors of trits (NEON-accelerated when compiled). Element 0 is printed first;
more than 64 trits print as the first 64 and `...`. tvecs are **values**, like ints: `v[i] = t`
changes the variable v and nothing else.

| builtin / op | result |
|---|---|
| `tvec([t0, t1, ...])` | from a list of trits |
| `tvec_of(n)` | the 40 balanced digits of int n, least significant first |
| `tvec_zeros(n)` | n `'0'` trits |
| `v[i]`, `tvec_get(v, i)` | trit i (`0 <= i < len`) |
| `len(v)`, `tvec_len(v)` | length |
| `tvec_list(v)` / `tvec_int(v)` | list of trits / int (trit i weighs 3^i) |
| `tvec_count(v, t)` | number of trits equal to t |
| `tvec_all(v)` / `tvec_any(v)` | Kleene AND / OR over all trits, as logic (empty: true / false) |
| `tvec_dot(a, b)` | int: sum of `a[i] * b[i]` (equal lengths), four plane popcounts; usable in `parallel` bodies |
| `tvec_hamming(a, b)` | int: number of positions where a and b differ (equal lengths); `parallel`-safe |
| `tvec_agree(a, b)` | int: number of positions where a and b hold the same nonzero trit (equal lengths); `parallel`-safe |
| `tvec_sum(v)` | int: sum of the trits, `tvec_count(v, '+') - tvec_count(v, '-')`; `parallel`-safe |
| `tvec_find(v, t)` | int: first index of trit t, or -1 (like `find` on strings); `parallel`-safe |
| `tvec_concat(a, b)` | a new tvec: the trits of a, then those of b |
| `tvec_repeat(v, k)` | v k times in a row (`k >= 0`; `k = 0` gives the empty tvec) |
| `tvec_reverse(v)` | trit i is `v[len - 1 - i]` |
| `tvec_rotl(v, k)` / `tvec_rotr(v, k)` | cyclic rotation toward / away from index 0: `tvec_rotl(v, k)[i] == v[(i + k) % len]`; any int k (taken mod len, negative k turns the other way); an empty tvec stays empty |
| `a & b`, `a \| b`, `-v`, `rot v` | trit-wise min / max / negate / rotate (equal lengths) |
| `a == b`, `a != b` | whole-vector equality (equal lengths); no ordering |
| `tvec_gf3_add(a, b)` ... `tvec_accept(a, b)`, `tvec_matches(rule, key)` | GF(3), consensus, accept-anything elementwise; wildcard match (below) |
| `v[lo..hi]` | a new tvec of trits `lo <= i < hi` (`0 <= lo <= hi <= len`; may be empty) |
| `v[i] = t` | rebinds the variable v to v with trit i replaced (`0 <= i < len`) |

```tern
let v = tvec(['+', '0', '-'])
print(v, v[0], len(v), -v, rot v)        # expect: <tvec 3:+0-> '+' 3 <tvec 3:-0+> <tvec 3:-+0>
print(tvec_count(tvec_of(19), '+'), tvec_int(tvec_of(-7)), tvec_any(tvec(['-', '0'])))   # expect: 2 -7 unknown
print(tvec_dot(v, tvec(['+', '+', '+'])), tvec_dot(v, v))   # expect: 0 2
print(v[1..3], v[0..0], tvec_of(19)[0..4])   # expect: <tvec 2:0-> <tvec 0:> <tvec 4:+0-+>
print(tvec_concat(v, tvec(['+'])), tvec_repeat(tvec(['+', '-']), 2), tvec_reverse(v))   # expect: <tvec 4:+0-+> <tvec 4:+-+-> <tvec 3:-0+>
print(tvec_rotl(v, 1), tvec_rotr(v, 1), tvec_rotl(v, 0 - 1), tvec_rotl(v, 7))   # expect: <tvec 3:0-+> <tvec 3:-+0> <tvec 3:-+0> <tvec 3:0-+>
let u = tvec(['+', '-', '0'])
print(tvec_hamming(v, u), tvec_agree(v, u), tvec_sum(u), tvec_find(v, '-'), tvec_find(u, '+'))   # expect: 2 1 0 2 0
```

`tvec_rotl` / `tvec_rotr` and the other builders read their arguments with word-wide shifts of the
bit planes (no per-trit loop); the counts are plane popcounts: `tvec_hamming(a, b)` is the popcount of
`(a.p ^ b.p) | (a.n ^ b.n)`, `tvec_agree(a, b)` that of `(a.p & b.p) | (a.n & b.n)`. Rotation is the
shift of a cyclic code (`tvec_rotr(c, 1)` is the codeword `x * c(x) mod (x^len - 1)`, trit i being the
coefficient of x^i):

```tern
let w = tvec(['+', '0', '0', '-', '0'])
let seen = []
for k in 0..len(w) { push(seen, tvec_find(tvec_rotr(w, k), '-')) }
print(seen, tvec_hamming(w, tvec_rotl(w, 5)), tvec_hamming(w, -w))   # expect: [3, 4, 0, 1, 2] 0 2
```

```tern error
print(tvec_hamming(tvec_zeros(3), tvec_zeros(4)))
# error: tvec_hamming() on tvecs of lengths 3 and 4
```

**Element assignment has value semantics.** `v[i] = t` never changes another variable, a list
element, or a function argument's caller, even when they were copied from v or share its bit
planes (`-v` shares them): it behaves exactly like `v = <v with trit i replaced>`. Only a plain
variable can be assigned (`xs[0][1] = '+'` on a list of tvecs is an error: take it out, assign,
store it back), and not inside a `parallel for` body. `for t in v` iterates v as it was when
the loop started. Compiled code makes this cheap with copy-on-write: the first write after v
was shared copies the planes once, later writes to the same variable are in place, so a loop
filling a tvec trit by trit is linear.

```tern
let v = tvec(['+', '0', '-'])
let w = v
let n = -v
v[0] = '-'
print(v, w, n)    # expect: <tvec 3:-0-> <tvec 3:+0-> <tvec 3:-0+>
fn fill(len_, t) {
    let r = tvec_zeros(len_)
    for i in 0..len_ { r[i] = t }
    return r
}
print(fill(4, '+'), tvec_count(fill(1000, '-'), '-'))   # expect: <tvec 4:++++> 1000
```

```tern error
let xs = [tvec_zeros(3)]
xs[0][1] = '+'
# error: tvec element assignment needs a variable
```

### GF(3) and the trit algebra

Balanced trits are the field **GF(3)**: `'-'` is -1 ≡ 2 (mod 3), so add and subtract wrap
(`'+' + '+'` is `'-'`), multiplication is the ordinary product, and every nonzero element is its
own inverse. Two more operations come from ternary logic: **consensus** keeps a trit where both
sides agree and gives `'0'` otherwise, and **accept-anything** lets `'0'` ("no opinion") yield to
the other side, keeps agreeing trits and cancels opposite ones to `'0'` (it is the saturating sum,
`max(-1, min(1, a + b))`). On trits (inline in compiled code; usable in `parallel` bodies):

| a, b → | `gf3_add` | `gf3_sub` | `gf3_mul` | `consensus` | `accept` |
|---|---|---|---|---|---|
| `-` `-` | `+` | `0` | `+` | `-` | `-` |
| `-` `0` | `-` | `-` | `0` | `0` | `-` |
| `-` `+` | `0` | `+` | `-` | `0` | `0` |
| `0` `-` | `-` | `+` | `0` | `0` | `-` |
| `0` `0` | `0` | `0` | `0` | `0` | `0` |
| `0` `+` | `+` | `-` | `0` | `0` | `+` |
| `+` `-` | `0` | `-` | `-` | `0` | `0` |
| `+` `0` | `+` | `+` | `0` | `0` | `+` |
| `+` `+` | `-` | `0` | `+` | `+` | `+` |

The tvec versions apply them elementwise to equal-length vectors (`tvec_gf3_add`, `tvec_gf3_sub`,
`tvec_gf3_mul`, `tvec_consensus`, `tvec_accept`), and `tvec_matches(rule, key)` is a TCAM row:
`true` iff `key[i] == rule[i]` wherever `rule[i]` is not `'0'` (`'0'` in the rule = don't care), else
`false`. Each is a handful of whole-plane bit operations, no per-trit loop (tern/tvec.py lists the
formulas; `tvec_matches` doesn't allocate and is allowed in `parallel` bodies). Arguments must be
trits (not ints or logic: `sign(n)`, `trit(l)` convert); different tvec lengths are an error.

```tern
print(gf3_add('+', '+'), gf3_sub('-', '+'), gf3_mul('-', '-'), consensus('+', '-'), accept('0', '-'))   # expect: '-' '+' '+' '0' '-'
let a = tvec(['+', '+', '-', '0', '-'])
let b = tvec(['+', '-', '-', '+', '0'])
print(tvec_gf3_add(a, b), tvec_gf3_mul(a, b), tvec_gf3_sub(tvec_gf3_add(a, b), b) == a)   # expect: <tvec 5:-0++-> <tvec 5:+-+00> true
print(tvec_consensus(a, b), tvec_accept(a, b))   # expect: <tvec 5:+0-00> <tvec 5:+0-+->
let rule = tvec(['+', '0', '-', '0'])            # '+' at 0, '-' at 2, the rest don't care
print(tvec_matches(rule, tvec(['+', '-', '-', '+'])), tvec_matches(rule, tvec(['+', '-', '0', '+'])))   # expect: true false
```

```tern error
print(tvec_gf3_add(tvec_zeros(3), tvec_zeros(4)))
# error: tvec_gf3_add() on tvecs of lengths 3 and 4
```

No ordering: `<`, `<=`, `<=>` on tvecs are errors. Trit 0 is the *least* significant digit
(`tvec_int`), so a lexicographic order from index 0 would disagree with the numeric one, and
neither is the obvious meaning; compare `tvec_int(a) <=> tvec_int(b)` (≤ 40 trits) or write
the loop you mean.

## 14. Builtins

All builtins work in both implementations unless noted. Constants `INT_MAX`, `PI`, `E` can be
shadowed. Model / training builtins are in §19.

**Core**

| builtin | semantics |
|---|---|
| `print(a, ...)` | values joined by one space, newline; inside a list / map / set / record / tuple / variant, strings are quoted (`["a"]`, `{"k": 1}`, `P { s: "x" }`). Compiled: no fns / `()`; one `print` is one whole line even across tasks. Into a file or a pipe, stdout is block-buffered but a print still reaches it while the program runs: one after 50 ms without a flush goes out at once, the end of a burst within ~0.1 s (a terminal gets every line at once). `TERN_LINE_BUFFERED=1` flushes at every newline, `TERN_STDOUT_BUFFERED=1` keeps plain block buffering (output when the buffer fills, or at exit); both implementations |
| `tern(n)` | int → balanced-ternary str, `tern(19) == "0t+-0+"` |
| `sign(n)` | int → trit |
| `trit_at(n, i)`, `with_trit(n, i, t)`, `trit_weight(n)`, `trit_len(n)` | digit i (0..39) of an int as a trit / the int with it replaced / number of nonzero digits / of significant digits (§12) |
| `tfloat_parts(x)`, `tfloat_from_parts(m, e)` | tfloat ↔ its exact normalized `(mantissa, exponent)`, x = m · 3^e (§12) |
| `abs(x)`, `min(a, b)`, `max(a, b)` | int or float, same type out (`min`/`max` return b only if strictly smaller / larger) |
| `int(x)` | trit → -1/0/1; float / tfloat / rational / decimal → nearest int (ties even), wrapped |
| `float(x)` | int / tfloat / rational / decimal → nearest double |
| `logic(t)`, `trit(l)` | trit ↔ logic (`'+'`↔true, `'0'`↔unknown, `'-'`↔false) |
| `gf3_add(a, b)`, `gf3_sub(a, b)`, `gf3_mul(a, b)`, `consensus(a, b)`, `accept(a, b)` | the trit algebra (GF(3), consensus, accept-anything) on two trits; elementwise `tvec_*` versions: §13 |
| `tfloat(x)`, `decimal(x)`, `rational(x)`, `rational(a, b)` | §12 |
| `len(x)` | list / str (bytes) / tvec / ints / floats → int |
| `push(l, v)` | append to a list in place |
| `ints_zeros(n)`, `floats_zeros(n)` | int / float vector of n zeros |
| `bit_and(a, b)`, `bit_or(a, b)`, `bit_xor(a, b)` | binary AND / OR / XOR of the ints' 64-bit two's complement values, result wrapped into the 40-trit range like `+` |
| `bit_shl(a, k)`, `bit_shr(a, k)` | 64-bit shift left (bits past bit 63 dropped, result wrapped like `+`) / arithmetic shift right (floor(a / 2^k)); k in 0..63, else an error. All five are allowed in parallel and GPU bodies |
| `str(x)`, `format(t, ...)`, string functions | §11 |
| `tvec*` | §13 |
| `map_*`, `set_*` | maps and sets, §22 |
| `unwrap(x)`, `expect(x, msg)` | the `Some` / `Ok` value of an Option / Result, else a runtime error (§23) |
| `panic(msg)` | runtime error with message `msg`; has any type (fits a `match` arm) |
| `try_get(l, i)` | `Some(l[i])` or `None` (never fails) |
| `try_parse_int(s)`, `try_parse_float(s)`, `try_read_file(p)`, `try_read_lines(p)`, `try_read_bytes(p)` | `Ok(value)` / `Err(message)` instead of a runtime error |
| `try_find(s, sub)`, `get_env(name)` | `Option` instead of -1 / `""` |
| Option / Result helpers | `unwrap_or`, `is_some`, `is_none`, `map_option`, `and_then`, `ok_or`, `is_ok`, `is_err`, `result_or`, `map_result`, `map_err`, `and_then_result`, `ok`, `opt_eq`, `opt_ne` (prelude, §20, §23) |

**Program arguments, environment, exit**

| builtin | semantics |
|---|---|
| `args()` | list of str: the arguments after the program (`python -m tern prog.tern a b`, `./prog a b`, `--run -- a b`) |
| `env(name)`, `get_env(name)` | the variable's value, `""` if unset; `get_env` gives an `Option[str]` (`None` if unset); `has_env(name)` is logic |
| `exit(code)` | flush stdout, end the program with status `code` (mod 256) |
| `on_error(f)` | `f: fn(str) -> unit` is called with the message (no position) of the program's first runtime error, after the error is reported and before the program exits with status 1 (runtime errors still can't be caught): to save a report or state for a post-mortem. The last call wins; an error inside `f` is reported too, then the program exits. Run by `python -m tern` and compiled programs |

```tern error
let done = [0]
fn post_mortem(msg: str) { print(format("stopped after {} items: {}", done[0], msg)) }
on_error(post_mortem)
for x in [3, 2, 0, 1] {
    print(12 / x)
    done[0] = done[0] + 1
}
# error: division by zero
```

**Files** (paths are str; text is checked to be UTF-8 without NUL; errors name the path)

| builtin | semantics |
|---|---|
| `read_file(p)` | whole file as str |
| `write_file(p, s)`, `append_file(p, s)` | create / truncate, or create / append |
| `read_lines(p)` | list of lines without `\n` (and a trailing `\r`); a final `\n` adds no empty line; empty file → `[]` |
| `file_exists(p)` | logic (true for directories too) |
| `read_bytes(p)`, `write_bytes(p, v)` | binary: bytes as an `ints` of 0..255 (other values are an error) |

**Float math** (float → float): `sqrt exp log sin cos tan floor ceil round` (`round`: ties to
even, returns a float), `atan2(y, x)`, `pow(x, y)`, constants `PI`, `E`. Compiled code uses the
same libm as the interpreter on macOS, so results are bit-identical.

**Random** (xoshiro256**, as in Julia and Zig): `rand_seed(n)`, `rand_int(lo, hi)` uniform in
`[lo, hi]` inclusive (`lo > hi` is an error), `rand_float()` in [0, 1), `shuffle(list)` in place.
Like most languages, an unseeded program gets **different numbers on every run**: the first draw
seeds the generator from the OS. For a reproducible run, call `rand_seed(n)` (the same `n` gives
the same sequence in the interpreter and compiled code), or set the environment variable
`TERN_SEED=n`, which makes the default seed `rand_seed(n)` without changing the code
(`TERN_SEED=5 ./prog`; an explicit `rand_seed` in the program still wins).

**Each task has its own generator**, so a seeded program with tasks is reproducible too, with
the same numbers interpreted and compiled, however the tasks are scheduled (and compiled tasks,
which are threads, never race on a generator). `spawn` derives the new task's generator from
the spawning task's *current* state and how many tasks it has spawned so far, without drawing
from it: the spawner's own numbers don't change, and the k-th task spawned after the same draws
always gets the same stream. A spawner that hasn't drawn yet counts as holding its default seed
(`TERN_SEED` or the OS). `rand_seed(n)` in a task reseeds only that task's generator; tasks
already spawned keep theirs. A program without tasks draws exactly as before.

```tern
fn roll(n) {
    let s = 0
    for i in 0..n { s = s * 7 + rand_int(1, 6) }
    return s
}
rand_seed(3)
let t1 = spawn roll(5)
let t2 = spawn roll(5)
let mine = rand_int(1, 6)              # main's stream: unchanged by the spawns
let (a, b) = (join(t1), join(t2))
rand_seed(3)
print(mine == rand_int(1, 6), a != b)  # expect: true true
```

**Secure random** (the OS's cryptographic generator, `arc4random` / Python's `secrets`; never
seedable, so runs always differ): `secure_int(lo, hi)` uniform in `[lo, hi]` inclusive, without
modulo bias (`lo > hi` is an error); `secure_bytes(n)` → `ints` of n bytes 0..255, like
`read_bytes`. Use these for tokens, keys and salts, and `rand_*` for simulations and tests.

**Time**: `clock_ns()` (monotonic ns, for timing), `now_unix()` (seconds since 1970),
`sleep_ms(n)`.

**Standard input and the network**

| builtin | semantics |
|---|---|
| `read_line()` | `Option[str]`: the next line of stdin without its `\n` (and a `\r` before it), `None` at the end of the input. Flushes stdout first, so a prompt or a reply is out before the program waits. Text is checked like files' (UTF-8, no NUL) |
| `tcp_connect(host, port, timeout_ms)` | `Result[int, str]`: a connection handle to host:port (the first of the host's addresses that connects); `timeout_ms > 0` bounds the connect and every later send / recv of it (0: wait forever) |
| `tcp_send(h, bytes)` | `Result[int, str]`: sends all of `bytes` (an `ints` of 0..255, e.g. `str_bytes(s)`); `Ok(count)` |
| `tcp_recv(h, max)` | `Result[ints, str]`: the next 1 to `max` bytes that arrive; no bytes (`len == 0`) at the end of the stream |
| `tcp_close(h)` | closes the connection (an unknown or closed handle is ignored) |

A failure is `Err(message)` with the OS's words, the same in both implementations: `"[Errno 111]
Connection refused"` (the errno and its text: Linux numbers here, macOS has its own), `"[Errno -2]
Name or service not known"` (the resolver's), `"timed out"`. `import http` (`tern/std/http.tern`) is
an HTTP/1.1 client on them (plain `http://`, one request per connection): `http.get(url)`,
`http.post_json(url, json_text)` and `http.request(method, url, body, headers, timeout_ms)` give a
`Result[Response, str]` (`r.status`, `r.reason`, `r.headers`, `r.body`; every status is `Ok`), and
`http.open(...)` with `http.read_line(s)` / `http.read_body(s)` / `http.close(s)` reads a body as it
arrives (server-sent events); `http.urlencode([(k, v)])` and `http.quote_plus(s)` build query strings
as Python's `urllib.parse` does. `lens/tern/mcp_server.tern` is a JSON-RPC server on stdin / stdout
and an HTTP client of the chat server.
`import sha256` (`tern/std/sha256.tern`) gives `sha256.hex(s)` (of a string's UTF-8 bytes) and
`sha256.hex_bytes(b)` (of `ints` 0..255): the SHA-256 digest as 64 lowercase hex digits, e.g. to check a
download against a published hash (`examples/crowd_worker.tern`).

```tern
import sha256
print(sha256.hex("abc"))   # expect: ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
```

```tern
import http
print(tcp_send(-1, str_bytes("hi")), tcp_recv(-1, 16))   # expect: Err("[Errno 9] Bad file descriptor") Err("[Errno 9] Bad file descriptor")
let u = unwrap(http.parse_url("http://127.0.0.1:8000/api/"))
print(u.host, u.port, u.path, http.urlencode([("text", "a b&c"), ("pos", "3")]))   # expect: 127.0.0.1 8000 /api text=a+b%26c&pos=3
print(http.get("ftp://example.com"))   # expect: Err("http: not an http:// URL: ftp://example.com")
```

```text
fn serve() {                                  # a line protocol on stdin / stdout
    while true {
        match read_line() {
            Some(line) => { print(handle(line)) }
            None => { return () }             # stdin closed
        }
    }
}
```

**Concurrency**: `chan send recv try_recv recv_timeout close join` (§17). `join` dispatches on
its arity: `join(task)` waits for a task, `join(list, sep)` joins strings.

**FFI pointers**: `ptr_null()`, `ptr_is_null(p)`, `ptr_str(p)` (§16).

```tern
rand_seed(7)
let a = rand_int(1, 6)
rand_seed(7)
print(a == rand_int(1, 6), rand_float() < 1.0, len(args()), has_env("TERN_SURELY_UNSET"))   # expect: true true 0 false
let key = secure_bytes(16)
let die = secure_int(1, 6)
print(len(key), die >= 1 & die <= 6)   # expect: 16 true
extern fn remove(path: str) -> int32
let path = format("/tmp/tern_doc_{}.txt", clock_ns())
write_file(path, "one\ntwo\r\n")
append_file(path, "three\n")
let lines = read_lines(path)
print(len(lines), lines[1], file_exists(path), len(read_bytes(path)))   # expect: 3 two true 15
print(remove(path), file_exists(path))   # expect: 0 false
```

## 15. Modules and imports

```text
import geometry                  # geometry.tern; members as geometry.area(3), geometry.scale
import shapes.circle             # shapes/circle.tern, bound to the last component: circle.r()
import shapes.circle as c        # alias: c.r()
from geometry import area, scale as k
from geometry import (
    area,
    setscale,
)
```

- **Files.** `import a.b.c` loads `a/b/c.tern`, looked up next to the importing file, then
  next to the main file, then in each directory of `TERN_PATH` (`:`-separated). Both CLIs
  resolve imports this way; a program given as a string (no path) looks in the current
  directory.
- **Top level only**: an import inside a block is an error. Imports are not re-exported:
  `import a` does not give access to what `a` imports.
- **Members** are a module's top-level `let` and `fn` (and `extern`) definitions. Names
  starting with `_` are private (`m._helper` is "'_helper' is private to module 'm'"). A
  module global can be assigned only inside its module (its functions may change it, and
  importers see the new value); `from m import x; x = 1` is an error.
- **Initialization**: each module's top-level statements run exactly once, depth first in
  import order, every module after the ones it imports, all before the main file's first
  statement (wherever its imports are). `main` importing `a` then `b`, both importing `c`:
  `c`, `a`, `b`, `main`. Same order in both implementations.
- **Cycles** are an error at the import that closes them: `import cycle: a.tern -> b.tern ->
  a.tern`. A name can't be both imported and defined at top level in one file ("'f' is
  already imported in this file"); locals shadow imports.
- Errors inside a module are reported as `path/to/mod.tern:line:col: message`.
- Not yet: `import *`, relative imports (`..`), re-exports.

## 16. C FFI: `extern` (unsafe)

```tern
extern fn labs(x: int) -> int                       # libSystem (libc + libm) by default
extern "m" fn hypot(x: float, y: float) -> float    # a library name (-lm) or an absolute .dylib path
extern {
    fn strlen(s: str) -> int
    fn getenv(name: str) -> ptr
    fn isalpha(c: int32) -> int32                   # (nonzero for a letter: 1 on macOS, 1024 in glibc)
}
print(labs(-5), hypot(3.0, 4.0), strlen("héllo"), isalpha(65) != 0)   # expect: 5 5.0 6 true
let home = getenv("HOME")
print(ptr_is_null(home), ptr_is_null(getenv("TERN_SURELY_UNSET")), len(ptr_str(home)) > 0)   # expect: false true true
```

`extern framework "CoreFoundation" fn ...` links a framework. Every parameter and the result
need a type (no `->`: returns `()`). Compiled code calls the C function directly (AAPCS64
registers); the interpreter calls it through ctypes with the same conversions and checks.

| FFI type | tern type | C type | at the boundary |
|---|---|---|---|
| `int`, `int64` | int | int64_t | a result outside the 40-trit range is an error (not wrapped) |
| `int32`, `uint8` | int | int32_t, uint8_t | an argument out of range is an error |
| `float`, `double` / `float32` | float | double / float | float32 rounds on the way in |
| `bool`, `logic` | logic | bool | `unknown` as an argument is an error |
| `str`, `cstr` | str | const char * | in: valid only during the call; out: copied, NULL is an error |
| `ptr` | ptr | void * | opaque: only `ptr_null()`, `ptr_is_null(p)`, `ptr_str(p)`; can't be printed (compiled) or compared |

**Safety**: nothing is checked against the C prototype; a wrong declaration, a varargs function
(`printf`), or C keeping a passed string is undefined behaviour in both implementations.
Declarations are top-level, may shadow builtins, take at most 8 arguments, and can be called
but not used as values. Not supported: structs by value, callbacks, writable buffers. A missing
library or symbol is an error at the declaration before the program runs, whether or not the
function is ever called, in both implementations (and in `tern.check`): both look the symbol up
with dlsym in the named library, framework, or libSystem when none is named.

```tern error
extern fn no_such_c_function(x: int) -> int
print(1)
# error: cannot find C function 'no_such_c_function'
```

## 17. Tasks and channels

```tern
fn partial(lo, hi, out) {
    let s = 0
    let i = lo
    while i < hi {
        s = s + i
        i = i + 1
    }
    send(out, s)
    return hi - lo
}
let results = chan()                       # chan[int], inferred from the send
let t1 = spawn partial(0, 50, results)     # task[int]
let t2 = spawn partial(50, 100, results)
print(recv(results) + recv(results), join(t1) + join(t2))   # expect: 4950 100
let r = try_recv(results)                  # nothing queued: r.ok is unknown
print(match r.ok { true => r.value, unknown => -1, false => -2 })   # expect: -1
close(results)
let r2 = recv_timeout(results, 50)
print(match r2.ok { true => r2.value, unknown => -1, false => -2 })   # expect: -2
```

| | |
|---|---|
| `spawn f(args)` | run `f(args)` as a new task → `task[T]`. `f` must be named by a `fn` statement; the arguments are evaluated by the spawner |
| `join(t)` | wait for the task and return its result (again on every later join) |
| `chan()` | a new unbounded FIFO `chan[T]` (T inferred) |
| `send(c, v)` | append; never blocks; error on a closed channel |
| `recv(c)` | wait for the next message; error on a closed, drained channel |
| `try_recv(c)`, `recv_timeout(c, ms)` | result `r` with `r.ok`: `true` (message in `r.value`), `unknown` (none yet), `false` (closed and drained). `try_recv` never waits |
| `close(c)` | no more sends (closing twice is an error); queued messages can still be received |

- **`.ok` must be matched.** The compiler allows `r.ok` only as a `match` subject covering
  `true`, `unknown`, `false` (or `_`), and `r.value` only inside the `true` arm, for a variable
  `r` the arm does not reassign. `if r.ok`, `let ok = r.ok` are compile errors; the
  interpreter has no static types and only fails when it reaches an unknown or missing value.
- **Race rule: tasks share nothing mutable.** Values cross a task boundary only as spawn
  arguments, messages and join results; lists among them are deep-copied. The compiler rejects
  a spawned function that (directly or through functions it calls) reads a captured variable
  that is ever assigned, or that holds a list or function; function values in arguments /
  messages / results; and spawning a function value. Read-only captured scalars, strings,
  channels and task handles are fine.
- Messages from one sender arrive in order; different senders interleave arbitrarily.
- The interpreter runs tasks as deterministic green threads (virtual time: `recv_timeout`
  times out only when nothing else can run) and reports "deadlock: every task is blocked".
  Compiled tasks are real threads; a deadlock hangs, and the process exits when the main
  program ends, whatever tasks are still running.

## 18. Data-parallel loops and reductions

`parallel for i in lo..hi { body }` (statement) and `parallel OP i in lo..hi { body }`
(expression; OP is `sum min max all any`) **mean exactly the sequential loop** over
lo <= i < hi (half-open, ends evaluated once); the interpreter runs them that way. Compiled,
they run on all CPU cores; with a `gpu` prefix on the Apple GPU (Metal), falling back to the
CPU without a device.

Body rules (checked statically, the same in both implementations):

- Read any outside variable; declare and assign scalar locals (int, float, trit, logic).
- Write outside state only as `a[i] = v` with `a` an outside list / ints / floats and the index
  exactly the loop variable; such an array may only be read as `a[i]`. Using the same array
  under two names is a run-time error.
- Not allowed: assigning outside variables, `print`, `push`, building lists, `return`, defining
  functions, nested `parallel for`, calling closures / function values, values that allocate
  (strings, software numbers, tvec operations).
- Calls: pure builtins (`abs min max sign int float logic trit len tvec_get tvec_len tvec_count
  tvec_all tvec_any tvec_dot tvec_hamming tvec_agree tvec_sum tvec_find tvec_matches gf3_add gf3_sub gf3_mul consensus
  accept`) and *parallel-safe* top-level functions — ones using only their parameters and locals (no outside variables except `INT_MAX`), writing nothing outside,
  not printing / allocating, and calling only parallel-safe functions. Recursion: CPU only.
- A reduction's body writes no arrays and ends with an expression, the iteration's value.
  Reductions may be nested in a parallel body (they run sequentially there).
- `gpu`: ints, trits, logic, `ints` / int-trit-logic lists / tvec (read); **no floats**
  (Metal has no f64) and only the builtins above minus `tvec_count` / `tvec_all` / `tvec_any` /
  `tvec_dot` / `tvec_hamming` / `tvec_agree` / `tvec_sum` / `tvec_find` / `tvec_matches` and the trit algebra (`gf3_*`, `consensus`, `accept`; the bit builtins below work). The compiler rejects these at compile time; the interpreter before the program runs
  (float literals, unsupported builtins) or when the loop starts (outside float values), with the
  same message. Results are bit-identical to the CPU, wrap included.
- Kernels that need threadgroup memory, barriers, simdgroup reductions or the matrix units are
  `gpu kernel`s (§32).
- The bit builtins (`bit_and` `bit_or` `bit_xor` `bit_shl` `bit_shr`, §14) work in bodies, so
  32-bit hashes (counter-based PRNGs) are plain tern with the same bits everywhere
  (`examples/int_gpu.tern`: lowbias32; the example below).

| op | values | result | empty range |
|---|---|---|---|
| `sum` | int or trit | int, wrapped like `+` (wrapping `+` is associative, so any grouping = sequential) | 0 |
| `min` / `max` | int or trit | same type | error "parallel min over an empty range (lo..hi)" |
| `all` / `any` | logic | Kleene AND / OR; every iteration is evaluated | true / false |

**`auto parallel for i in lo..hi { body }`** (and `auto gpu parallel for`) leaves the choice of backend to
measurement. The loop is lowered (tern/autofor.py) to a sequential `for`, a `parallel for` and, with `gpu`, a
`gpu parallel for` over the same body. The body must satisfy the rules of the parallel form, which make all of
them compute the same result. The std module `backend` times each one per loop and size class (n's power of 3),
twice each, then runs the fastest, re-timing the runner-up every 64 runs. `TERN_BACKEND=seq` / `cpu` / `gpu`
forces one, and `import backend` then `backend.report()` shows the measurements and choices. Results never
depend on the choice; only the time does. A reduction chooses between the CPU cores and the GPU (both combine the
same values exactly, see the table below), as a statement: `let s = auto gpu parallel sum i in lo..hi { ... }` or
`s = auto gpu parallel max ...` (also min, all, any; `auto parallel sum` without `gpu` has nothing to choose
from: an error).

```tern
let sq = ints_zeros(6)
auto parallel for i in 0..6 { sq[i] = i * i }
let total = auto gpu parallel sum i in 0..6 { sq[i] }
print(sq[5], total)   # expect: 25 55
```

Floats can't be reduced (float `+` is not associative): sum scaled ints or use `while`. If an
iteration fails, the program stops with that error (the interpreter and GPU report the lowest
failing i). `parallel`, `gpu`, `for`, `in` and the op names stay ordinary names elsewhere.
`TERN_PARALLEL=seq` / `cpu` force sequential / CPU execution. Full rules and implementation:
`tern/README.md` "Data-parallel loops".

```tern
fn dot(w, x, r) { return parallel sum j in 0..len(x) { w[r * len(x) + j] * x[j] } }
let w = [1, 0, -1, 2, 2, 2]
let x = [3, 4, 5]
let y = ints_zeros(2)
parallel for i in 0..2 { y[i] = dot(w, x, i) }
print(y[0], y[1])                                          # expect: -2 24
let sq = parallel sum i in 0..2 {
    let d = y[i] - 10
    d * d
}
print(sq, parallel max i in 0..3 { x[i] }, parallel all i in 0..3 { x[i] > 2 })   # expect: 340 5 true
print(parallel sum i in 0..2 { INT_MAX }, parallel sum i in 0..3 { '+' })        # expect: -1 3
let out = [0, 0, 0, 0]
gpu parallel for i in 0..4 { out[i] = (x[i / 2] * 7) >> 1 }   # i / 2 rounds: 0 0 1 1
let f = floats_zeros(3)
parallel for i in 0..3 { f[i] = float(i) * 0.5 }
print(out[0], out[3], f[1])                                # expect: 7 9 0.5
```

```tern
# lowbias32 (a 32-bit hash) on the GPU: products stay below 2^48 by multiplying 16-bit halves
fn mul32(x, c) { return bit_and(bit_and(x, 65535) * c + bit_shl(bit_and(bit_shr(x, 16) * c, 65535), 16), 4294967295) }
fn lowbias32(x) {
    let y = mul32(bit_xor(x, bit_shr(x, 16)), 2146121005)
    y = mul32(bit_xor(y, bit_shr(y, 15)), 2221713035)
    return bit_xor(y, bit_shr(y, 16))
}
let h = ints_zeros(3)
gpu parallel for i in 0..3 { h[i] = lowbias32(i) }
print(h[0], h[1], h[2], bit_shr(-5, 1), bit_shl(1, 62))   # expect: 0 1753845952 3507691905 -3 4611686018427387904
```

```tern error
let k = 2
fn f(x) { return x + k }
print(parallel sum i in 0..3 { f(i) })
# error: f() reads 'k' from outside it
```

```tern error
let a = ints_zeros(4)
parallel for i in 0..3 { a[i] = a[i + 1] }
# error: also read at another index
```

## 19. Model, integer and training builtins

Ternary-weight LLM kernels, bit-exact between the interpreter (numpy references) and compiled
code (C / NEON / Metal). Value types: `trits` (packed −1/0/+1 matrix), `ints`, `floats`, and
records with fields. Grouped; the linked docs give signatures, formats and error bounds.

| group | builtins | docs |
|---|---|---|
| packed weights | `load_trits(path)` (`.npy` or `.t5`, `"f.t5#name"`), `save_trits(path, W[, scale])`, `load_ints`, `save_ints(path, ints or list[int])`, `ints_trits(v, cols)` (−1/0/1 ints → trits), `trits_ints(W)` | `tern/README.md` |
| BitLinear products | `matvec(W, x)` (multiplication-free), `matmul(W, X)` / `matmul_t(W, E)` for T vectors back to back; `matmul_cpu`, `matmul_gpu`, `matmul_t_cpu`, `matmul_t_gpu` force a device | `tern/README.md` "Batched products" |
| float forward | `load_model` (`.embed .norm .n_heads .layers`, layer `.q .k ...` as `{w, scale}`), `row`, `fmatvec`, `rmsnorm`, `quantize` (→ `{ints, scale}`), `rescale`, `rope`, `attend`, `silu`, `argmax`, `save_floats`; `floats` support elementwise `+ - * /` | `examples/forward.tern` |
| integer decode | `load_imodel`, `iembed`, `inorm`, `irescale`, `irope`, `iattend`, `isilu`, `imul`, `iadd`, `ihead`, `iargmax`, `save_int_rows` | `docs/integer_spec.md` |
| GPU primitives on tensors (the trainer) | `tgpu_bitlinear(L, q, a)` (int16), `tgpu_bitlinear_res(L, q, a, x)` (int32), `tgpu_bitlinear_glu(Lg, Lu, q, a, table, s)` → `{gate, up, g}`, `tgpu_bitlinear_bwd(L, dy, q, a, seed, ctr, dw, prev)` → `{dx, dw, sat}`, `tgpu_attend(q, k, v, T, H)` → `{out, mx, sum}`, `tgpu_attn_bwd(q, k, v, dO, T, H)` → `{dq, dk, dv, sat}`, `tgpu_head_loss(E, ES, q, a, tgt)` → `{loss, lmx, lsum, dlogits}`, `tgpu_head_bwd(E, ES, q, a, dl)` → `{dh, de, sat}`; only inside a GPU batch: `tgpu_norm(x, g)` → `{q, a, rms, q64}`, `tgpu_norm_bwd(x, g, dy)` → `{dx, dg}`, `tgpu_rope(x, tab, T, H)`, `tgpu_rope_bwd(dy, tab, T, H)`, `tgpu_addc(a, b)`, `tgpu_glu_bwd(gate, up, dy, silu, dsilu, fa, fb)` → `{dgate, dup}`, `tgpu_idot(dst, k, a, b, s)` / `tgpu_idot16` (`dst[k]`; 1 when queued), `tgpu_sat32(x)`, `tgpu_trit_update(W, acc, G, P, D, k)` (examples/trit_update.tern `queue`): the trainer's Metal kernels on tensors (q: int8 values as int64); the result, or **not done** (its first tensor has 0 rows: on the CPU, below the size where the GPU wins, shapes or values the kernels don't take; interpreted: unless `TERN_DEVICE=gpu`), then the caller computes it with tensor ops | `examples/int_tensor.tern`, `docs/gpu_training.md` |
| BitLinear backward kernels | `matvec_batch`, `transpose_trits`, `matvec_t`, `outer_acc`, `outer_acc8`, `train_bench`; the trit update is tern code: `examples/trit_update.tern` (`state`, `update`, `update_fused`, `acc_ints`, `stats` on ptrit weights) | `docs/integer_update.md` |
| GPU batches | `gpu_batch_begin()`, `gpu_batch_end()`: the `tgpu_*` calls (and `matvec_t`, `outer_acc8`, gpu kernel `launch`es) between them are queued into shared GPU command buffers (below); `isat_count()`: the saturations their kernels counted | `docs/gpu_training.md` "Batches" |
| non-ternary parameters | `pstate`, `param_update` (integer optimizer state and update for embeddings, gains, scales) | `docs/integer_params.md` |
| data-parallel gradients | `bitlinear_grad_dp(W, E, s, X, workers)` → `{dx, g}` (W ptrit, E trit, s int64, X int8 tensors; dX = E W and G = Eᵀ (s X) as int64, from `workers` threads, the same bits for any worker count; then `U.update(W, st, r.g, eta, gamma)`), `bitlinear_grad_dp_gpu` (GPU as one more worker) | `docs/data_parallel.md` |

- **Devices.** `matmul` / `matmul_t` (and `matvec`) follow `TERN_DEVICE`: `cpu` (default),
  `gpu`, or `auto` (GPU when rows × cols × T ≥ 2²⁵). All variants return the same integers.
- **Threads.** The integer / training kernels split work across `TERN_THREADS` CPU threads
  (default: performance cores; `1` = single-threaded) with results bit-identical for every
  thread count; small calls (< `TERN_PAR_MIN` ns of estimated work) stay single-threaded.
- Model kernels are not thread-safe: don't call them from several tasks at once.

```tern
let wv = ints_zeros(6)
wv[0] = 1
wv[2] = -1
wv[3] = 1
wv[4] = 1
wv[5] = 1
let W = ints_trits(wv, 3)                # rows [1, 0, -1] and [1, 1, 1]
let x = ints_zeros(3)
x[0] = 3
x[1] = 4
x[2] = 5
let y = matvec(W, x)
print(y[0], y[1], len(matmul(W, x)), matvec_t(W, y)[2])   # expect: -2 12 2 14
```

Float-free trainer (`docs/integer_trainer.md`, `examples/int_tensor_trainer.tern`): `load_u16(path, start, count)`, `u16_len(path)`, `idot`, `iupd_embed`, `iupd_gain`, `iupd_scale`, `save_imodel(path, M)`, `iembed_get`, `iembed_put`, `iset_scale`, `save_ragged(path, rows)`; integer non-ternary parameter rule: `pstate`, `param_update` (`docs/integer_params.md`). With `TERN_DEVICE=gpu` (or `auto`: only products large enough to win) `matvec_t` and `outer_acc8` run their products on the GPU, bit-identical (`docs/gpu_training.md`); the trainer's forward and backward are tensor ops (`examples/int_tensor.tern`) with the `tgpu_*` entry points above.

**GPU batches.** With `TERN_DEVICE=gpu` or `auto`, `gpu_batch_begin()` … `gpu_batch_end()` queues
the `tgpu_*` calls (the tensor trainer's step, `examples/int_tensor.tern`; also
`matvec_t`, `outer_acc8` and `launch` of gpu kernels, §32) into shared GPU command buffers and returns their results at once; the
GPU runs them while the program goes on, and the program waits only when a value is needed: at
`gpu_batch_end`, in a tensor op that reads elements queued work writes or that writes elements (a
correct but slow way out of the batch; other tensor ops run on the CPU meanwhile), in another builtin
(`isat_count`, `idot`, …), or at an error. Results are the same
integers as without a batch; with `TERN_DEVICE=cpu`, in the interpreter and on other threads the pair
does nothing (and the batch-only entries are "not done"). Inside a batch, **don't index a queued
result or the ints a queued call writes until `gpu_batch_end`**: compiled element access reads memory
directly and would see it before the GPU wrote it (`len`, `shape` and passing results on are fine).
Saturations counted by queued kernels are added to `isat_count()`. A value a queued kernel cannot
take (a rescale multiplier beyond 2^44, ...) is a runtime error at the next wait, at its call's
position; output printed in between stays printed. Batches nest (the outermost `gpu_batch_end` waits).
A queued `launch` counts every tensor it was given as written (a tensor op on any of them waits), and runs
after the queued work before it (a buffer barrier between dispatches): a forward pass written as many small
kernels costs one GPU round trip instead of one per launch (`examples/attn_model.tern`).

```tern
let a = cast(tensor([[2147483000, 5], [7, -3]], "int64"), "int32")
let b = cast(tensor([[1000, 6], [0, 0]], "int64"), "int32")
let d = ints_zeros(1)
gpu_batch_begin()
let c = tgpu_addc(a, b)                # queued with TERN_DEVICE=gpu / auto, else "not done" (0 rows)
let done = tgpu_idot(d, 0, a, b, 0)    # d[0], when queued
gpu_batch_end()                        # c and d are written now
if len(c) == 0 { c = cast(clamp(cast(a, "int64") + cast(b, "int64"), -2147483647, 2147483647), "int32") }
print(c[0][0], c[0][1], len(c), done == 1 | d[0] == 0)   # expect: 2147483647 11 2 true
```

## 20. User-defined types, tuples and pattern matching

`type` declares a record (named fields, annotated types) or a sum type (constructors with
positional fields), optionally generic. Declarations are top-level and may refer to each other
in any order. Constructors with fields are functions; constructors without fields are values.
Records are immutable; `T { f: v, ..r }` is a copy of `r` with `f` replaced.

```tern
type Point = { x: int, y: int }
type Shape = Circle(float) | Rect(float, float) | Empty
type Tree[a] = Leaf | Node(Tree[a], a, Tree[a])

let p = Point { x: 1, y: 2 }
let q = Point { y: 5, ..p }
print(p, q.y, p == Point { x: 1, y: 2 })     # expect: Point { x: 1, y: 2 } 5 true

fn area(s) {
    return match s {
        Circle(r) => 3.0 * r * r
        Rect(w, h) => w * h
        Empty => 0.0
    }
}
print(area(Circle(1.0)), area(Rect(2.0, 3.0)), Rect(2.0, 3.0))   # expect: 3.0 6.0 Rect(2.0, 3.0)

fn insert(t, v) {
    return match t {
        Leaf => Node(Leaf, v, Leaf)
        Node(l, x, r) if v < x => Node(insert(l, v), x, r)
        Node(l, x, r) => Node(l, x, insert(r, v))
    }
}
fn total(t) { return match t { Leaf => 0, Node(l, x, r) => total(l) + x + total(r) } }
print(total(insert(insert(insert(Leaf, 5), 2), 8)))   # expect: 15
```

Tuples are `(a, b, ...)` (two or more items), read with `t.0`, `t.1` or a pattern. `let` takes
any pattern that cannot fail:

```tern
fn divmod(a, b) { return (a / b, a % b) }
let (q, r) = divmod(17, 5)
let t = ("x", '+', 2.5)
print(q, r, t.0, t)   # expect: 3 2 x ("x", '+', 2.5)
fn where(p) {
    return match p {
        (0, 0) => "origin"
        (x, 0) if x > 0 => "east"
        (_, 0) => "west"
        _ => "off axis"
    }
}
print(where((0, 0)), where((-2, 0)), where((1, 1)))   # expect: origin west off axis
```

The prelude (available everywhere; your own definition of a name wins) has
`type Option[a] = Some(a) | None` and `type Result[a, e] = Ok(a) | Err(e)` with `unwrap_or`,
`is_some`, `is_none`, `map_option`, `and_then`, `ok_or`, `is_ok`, `is_err`, `result_or`,
`map_result`, `map_err`, `and_then_result`, `ok`, `opt_eq`, `opt_ne` (§23) and `get_env(name)` (an
`Option[str]`).

```tern
fn find(xs, x) {
    let i = 0
    while i < len(xs) {
        if xs[i] == x { return Some(i) }
        i = i + 1
    }
    return None
}
fn safe_div(a, b) { if b == 0 { return Err("division by zero") }; return Ok(a / b) }
print(find([4, 5, 6], 5), find([4], 9), unwrap_or(find([4], 9), -1))   # expect: Some(1) None -1
print(safe_div(7, 2), safe_div(1, 0), result_or(safe_div(1, 0), 0))   # expect: Ok(3) Err("division by zero") 0
```

Patterns: literals, `_`, a lowercase name (binds), `Ctor(p, ...)`, `(p, q)`,
`Type { field: p, other, .. }` (`other` alone binds that field; without `..` every field must
be listed), nested freely; `p if cond =>` adds a guard (a logic condition, like `if`).
Exhaustiveness is checked statically in both implementations, with an example of a missing
value; guarded arms don't count:

```tern error
print(match Some(Some(1)) { Some(Some(x)) => x, None => 0 })
# error: non-exhaustive match: missing Some(None)
```

```tern error
let Some(x) = Some(1)
# error: refutable pattern in let: missing None
```

§23 covers `?`, `unwrap` / `expect` and the `try_` builtins.

`==` / `!=` compare records, sum values and tuples structurally (not when a component is a list
or function); `<` and `<=>` are not defined on them (except `< <= > >=` on an `Option`, §23). `print` writes them as in source, with
strings inside quoted. Types defined in a module are imported like functions
(`from shapes import Shape, Circle`); see tern/README.md "User-defined types" for the
representation in compiled code.

## 21. Type annotations

Annotations are optional: they document a type and turn a confusing inference error far away
into a clear one where the annotation is. Inference still does the work, and an annotation is
just a constraint unified with the inferred type, so a program means the same with or without
its annotations.

```tern
fn mean(xs: list[float]) -> float {
    let total: float = 0.0
    let i = 0
    while i < len(xs) {
        total = total + xs[i]
        i = i + 1
    }
    return total / float(len(xs))
}
fn apply_twice(f: fn(int) -> int, x: int) -> int { return f(f(x)) }
fn inc(n) { return n + 1 }
let pair: (str, float) = ("mean", mean([1.0, 2.0, 4.5]))
let empty: list[str] = []          # the annotation alone gives [] its element type
print(pair.0, pair.1, apply_twice(inc, 5), len(empty))   # expect: mean 2.5 7 0
```

Type syntax: `int` `trit` `logic` `float` `tfloat` `rational` `decimal` `str` `unit` (or `()`) `tvec`
`trits` `ints` `floats`, `tensor[int8, 2]` (a dtype and a rank, §31), `list[T]`, `map[K, V]`, `set[T]`, `chan[T]`, `task[T]`, tuples `(A, B)`, functions
`fn(A, B) -> R`, user types `Point`, `Option[int]`, `Result[int, str]`, a type of an imported
module `geometry.Point` (or `Point` after `from geometry import Point`), and `_` for "infer
this part" (`list[_]`). Any parameter, the result, and any `let` (also a pattern
`let (a, b): (int, str) = ...`) may be annotated; unannotated parts stay inferred. The C types
of `extern` declarations (`int32`, `float32`, `ptr`, ...) are only valid there.

**Generic functions** declare their type parameters in brackets, like `type Pair[a, b]`:
`fn first[a](xs: list[a], default: a) -> a`. The parameters are in scope in the body (and in
nested functions), and they are *rigid*: the function must work for every type, so a body
that treats an `a` as an int, or returns a `b` where an `a` is promised, is an error. Operators
on a type parameter (`x + y` with `x: a`) are checked at each use, as for unannotated generic
functions.

```tern
fn first[a](xs: list[a], default: a) -> a {
    if len(xs) > 0 { return xs[0] }
    return default
}
fn swap[a, b](p: (a, b)) -> (b, a) {
    let (x, y) = p
    return (y, x)
}
fn wrap_all[a](xs: list[a]) -> list[Option[a]] {
    let out: list[Option[a]] = []
    let i = 0
    while i < len(xs) {
        push(out, Some(xs[i]))
        i = i + 1
    }
    return out
}
print(first([3, 4], 0), first([], "none"), swap((1, "x")).0, wrap_all([7])[0])   # expect: 3 none x Some(7)
```

Mismatches name the annotation and the inferred type: "x is annotated int but its value is
str" (at the annotation), "f(): parameter n is annotated int but the argument is float" (at the
argument), "f is annotated to return a but returns int" (at the returned value). `tern.check`
reports them with hints.

```tern error
let n: int = "five"
# error: n is annotated int but its value is str
```

```tern error compiled
fn id[a](x: a) -> a { return 0 }
# error: id is annotated to return a but returns int
```

The checker (compiler, `tern.check`) verifies annotations completely, before anything runs.
The interpreter checks the cheap part when a `let` binds, a function is called and when it
returns: the outermost shape of the value (an `int` is an int, a `list[int]` is a list, a
tuple's items, a user type's name), not list elements, function signatures or type
parameters. So `let xs: list[int] = ["a"]` is a checker error but runs in the interpreter;
use `tern.check` to see every annotation error.

## 22. Maps and sets

`map[k, v]` (keys to values) and `set[k]` are hash tables with inferred, generic element types.
There is no literal syntax: build them with builtins. Like lists they are **mutable references**:
`let b = a` shares the map, and a function that calls `map_set` on its argument changes the
caller's map.

| builtin | result |
|---|---|
| `map_new()`, `set_new()` | an empty map / set |
| `map_of([(k, v), ...])`, `set_of([k, ...])` | from a list (a repeated key keeps its first position, the last value) |
| `map_set(m, k, v)` | `()`: insert, or replace the value of an existing key (which keeps its position) |
| `map_get(m, k)` | `Some(v)` or `None` (the prelude `Option`) |
| `map_get_or(m, k, default)` | the value, or `default` |
| `map_has(m, k)`, `set_has(s, k)` | logic |
| `map_remove(m, k)`, `set_remove(s, k)` | logic: `true` if the key was there |
| `set_add(s, k)` | `()` (adding an element already there changes nothing) |
| `map_keys(m)`, `map_values(m)`, `map_items(m)`, `set_items(s)` | new lists: keys, values, `(k, v)` tuples, elements |
| `len(m)`, `len(s)` | number of entries |

- **Order is insertion order**, in both implementations: `map_keys` / `map_values` /
  `map_items` / `set_items` list entries in the order their keys were first added. Replacing a
  value keeps the key's place; removing a key and adding it again moves it to the end. The order
  never depends on hash values, so it is the same on every run and in compiled code.
- **Keys** (and set elements) must be **hashable**: `int`, `trit`, `logic`, `str`, and tuples,
  records and sum values whose components are all hashable (`(int, str)`, `Option[int]`, a
  `Point`, a `Tree[str]`). Equal keys are `==`-equal (structural). Not hashable: `float` (a
  classic trap: `0.1 + 0.2` is not `0.3`; use a scaled int or `str(x)`), `tfloat` / `rational` /
  `decimal`, lists, maps, sets, functions and vectors. The compiler rejects other key types
  statically; the interpreter when such a key is used. Values can be anything.
- There is no `m[k]` indexing and no `==` on maps or sets. `print` / `str` / `format` show
  them in insertion order as `{"a": 1, "b": [2]}` / `{1, 2}` (`{}` when empty; strings inside
  quoted), nested in lists, records and other maps too, in both implementations.
- Tasks (§17): a map or set crosses a task boundary (`spawn`
  argument, `send`, a task's result) as a **copy**, like a list, wherever it sits (inside a list,
  tuple or record too); its values are copied as deeply as messages are (a map of lists arrives
  with its own lists). A spawned task may not capture a map or set (it would share mutable state).

```tern
fn word_counts(words) {
    let m = map_new()
    let i = 0
    while i < len(words) {
        map_set(m, words[i], map_get_or(m, words[i], 0) + 1)
        i = i + 1
    }
    return m
}
let wc = word_counts(split("the cat and the hat and the bat", " "))
print(len(wc), map_get(wc, "the"), map_get(wc, "dog"), map_has(wc, "cat"))   # expect: 5 Some(3) None true
let items = map_items(wc)
let i = 0
while i < len(items) {
    let (w, n) = items[i]
    print(w, n)
    i = i + 1
}
# expect: the 3
# expect: cat 1
# expect: and 2
# expect: hat 1
# expect: bat 1
print(map_remove(wc, "cat"), map_remove(wc, "cat"), map_keys(wc)[1])   # expect: true false and

type Point = { x: int, y: int }
let seen = set_new()
set_add(seen, Point { x: 1, y: 2 })
set_add(seen, Point { x: 1, y: 2 })
set_add(seen, Point { x: 0, y: 0 })
print(len(seen), set_has(seen, Point { x: 0, y: 0 }), set_items(seen)[0])   # expect: 2 true Point { x: 1, y: 2 }
let grid = map_of([((0, 0), '+'), ((0, 1), '-')])
print(map_get_or(grid, (0, 1), '0'), map_get_or(grid, (5, 5), '0'))   # expect: '-' '0'
```

```tern error
let prices = map_new()
map_set(prices, 1.5, "a")
# error: map key: float is not hashable
```

```tern
type Inv = { owner: str, items: map[str, list[int]] }
let m = map_of([("a", [1, 2]), ("b", [])])
let tags = set_of(["x", "y"])
print(m, tags, set_new(), str(map_new()))   # expect: {"a": [1, 2], "b": []} {"x", "y"} {} {}
print([tags], Inv { owner: "me", items: m }, format("<{}>", Some(tags)))   # expect: [{"x", "y"}] Inv { owner: "me", items: {"a": [1, 2], "b": []} } <Some({"x", "y"})>
```

## 23. Recoverable errors: Result, Option and `?`

A runtime error (a bad index, `parse_int("x")`, a missing file) stops the program: it cannot be
caught. A failure the program should handle is a **value** instead: a `Result[a, e]` (`Ok(value)`
or `Err(error)`) or an `Option[a]` (`Some(value)` or `None`), both from the prelude (§20).
The standard library has a non-failing `try_` variant wherever failure is an expected outcome;
its `Err` carries exactly the message the failing builtin would report:

| failing / sentinel | non-failing |
|---|---|
| `parse_int(s)`, `parse_float(s)` | `try_parse_int(s)`, `try_parse_float(s)` → `Result[int / float, str]` |
| `read_file(p)`, `read_lines(p)`, `read_bytes(p)` | `try_read_file(p)`, `try_read_lines(p)`, `try_read_bytes(p)` → `Result[str / list[str] / ints, str]` |
| `l[i]` (error when out of range) | `try_get(l, i)` → `Option[T]` |
| `find(s, sub)` (-1 when absent) | `try_find(s, sub)` → `Option[int]` |
| `env(name)` (`""` when unset) | `get_env(name)` → `Option[str]` |

**`x?`** (postfix, binds like a call) is the value inside `Ok(v)` / `Some(v)`; on `Err(e)` /
`None` it **returns that value from the enclosing function** at once, out of any loop or `match`.
In a nested function it returns from that function only:

```tern
fn sum_all(strs) {
    let total = 0
    let i = 0
    while i < len(strs) {
        total = total + try_parse_int(strs[i])?
        i = i + 1
    }
    return Ok(total)
}
print(sum_all(["1", "2", "0t+-"]), sum_all(["1", "x"]))   # expect: Ok(5) Err("parse_int(): cannot parse 'x'")

fn first_even(l) {
    let i = 0
    while true {
        let v = try_get(l, i)?
        if v % 2 == 0 { return Some(v) }
        i = i + 1
    }
    return None
}
print(first_even([1, 3, 4]), first_even([1, 3]))   # expect: Some(4) None

fn half(n) { if n % 2 != 0 { return Err(n) }; return Ok(n / 2) }
fn quarter(n) { return Ok(half(half(n)?)?) }
print(quarter(8), quarter(6))   # expect: Ok(2) Err(3)
```

Rules (checked statically by the compiler and `tern.check`):

- `?` is only allowed inside a function, not at the top level or directly in a `parallel` body
  (both implementations report these before running), and a function that uses it must
  `return` its value (`return Ok(...)`): falling off the end is an error.
- On a `Result[a, e]`, every `return` of the function must give a `Result[_, e]` with the
  **same** error type `e`; on an `Option`, an `Option`. There is no automatic conversion
  between error types or between Option and Result: convert explicitly with `map_err(r, f)?`,
  `ok_or(o, err)?` (Option → Result) or `ok(r)?` (Result → Option).
- The interpreter checks only that `x` is an Option or a Result (when the `?` runs); a mismatch
  with the function's other returns is a compile error but runs in the interpreter.

```tern
fn tag(e) { return "line 1: " + e }
fn port(s) {
    let n = map_err(try_parse_int(s), tag)?
    if n < 1 | n > 65535 { return Err("line 1: port out of range") }
    return Ok(n)
}
print(port("8080"), port("http"))   # expect: Ok(8080) Err("line 1: parse_int(): cannot parse 'http'")
```

```tern error
let n = try_parse_int("1")?
# error: '?' outside a function
```

```tern error compiled
fn f(s) {
    let n = try_parse_int(s)?
    return n
}
print(f("1"))
# error: this function returns Result[?, str] because it uses '?', but this return gives int
```

```tern error compiled
fn f(s) {
    if s == "" { return Err(0) }
    return Ok(try_parse_int(s)?)
}
print(f("1"))
# error: '?' on Result[int, str] returns Err(str), so the function must return Result[_, str], not Result[?, int]
```

**`?` on logic** propagates `unknown` the same way: `c?` is `c` when it is `true` or `false`, and
on `unknown` it **returns `unknown` from the enclosing function** at once. The function must
return logic (every `return` gives a logic value; the compiler checks it, with the same placement
rules as above). It turns a three-valued question into a two-valued one where `if` / `while`
need it (they stop the program on `unknown`): "if any input is unknown, the answer is unknown".
That is the rule for `==` / `<`-style tests and for `&` with a `true` side, but not for every
Kleene operator: `false & unknown` is `false`, while a function that stops at the `unknown`
answers `unknown`. Test the deciding values first, or use `&` / `|` directly, where that matters.

```tern
fn known_positive(x) { if x == 0 { return unknown }; return x > 0 }   # 0 stands for "no reading"
fn all_above(xs, lo) {          # unknown if any reading is missing
    for x in xs {
        if -known_positive(x - lo)? { return false }
    }
    return true
}
print(all_above([5, 7], 3), all_above([5, 1], 3), all_above([5, 3, 9], 3))   # expect: true false unknown
fn implies(a, b) {
    if a? { return b }
    return true
}
print(implies(true, false), implies(false, unknown), implies(unknown, true))   # expect: false true unknown
```

```tern error compiled
fn f(c) {
    if c? { return 1 }
    return 0
}
print(f(true))
# error: '?' on logic returns unknown, so the function must return logic, not int
```

```tern error compiled
fn f(n) {
    let x = (n + 1)?
    return x
}
print(f(3))
# error: '?' needs an Option, a Result or logic, got int
```

**Unwrapping.** `unwrap(x)` and `expect(x, msg)` take an Option or a Result and give the inner
value, or stop the program: `unwrap` with `unwrap() on None` / `unwrap() on Err(<error>)` (the
error printed as `print` writes it, so in compiled code its type must be printable), `expect`
with `msg`. `panic(msg)` stops the program with `msg`; it has any type, so it fits in a
`match` arm. Use them where a failure is a bug, and `match`, `unwrap_or` / `result_or` or `?`
where it is an outcome.

```tern
let r = try_parse_float("2.5")
print(unwrap(r) * 2.0, expect(try_find("key=value", "="), "no '='"))   # expect: 5.0 3
fn pick(o) { return match o { Some(x) => x, None => panic("pick: empty") } }
print(pick(Some("ok")), unwrap_or(try_get([1, 2], 5), 0))   # expect: ok 0
```

```tern error
print(unwrap(try_parse_int("12a")))
# error: unwrap() on Err("parse_int(): cannot parse '12a'")
```

**Comparing Options: `None` as an unknown value.** `< <= > >=` on two `Option[T]` (T a
number, trit, str, or again an Option of one) compare the contents, and give `unknown` when
either side is `None`, so a missing value propagates through Kleene logic like SQL's NULL: a
filter that keeps rows whose condition is `true` drops it. `==` / `!=` are unchanged: they compare
structurally, so `None == None` is true (SQL's `IS NOT DISTINCT FROM`, what grouping needs);
the prelude's `opt_eq(a, b)` / `opt_ne(a, b)` are the lifted ones (`unknown` if either is
`None`, else `x == y` / `x != y`). `<=>` is not defined on Options (a trit has no unknown).
examples/algorithms/nulldb.tern builds SQL's NULL semantics on these.

```tern
let price = Some(120)
let missing: Option[int] = None
print(price > Some(100), missing > Some(100), Some("a") < Some("b"))   # expect: true unknown true
print(missing == None, opt_eq(missing, None), opt_ne(price, Some(5)))   # expect: true unknown true
fn keep(o) { return match o > Some(100) && o < Some(200) { true => "keep", false => "drop", unknown => "drop (NULL)" } }
print(keep(price), keep(Some(50)), keep(missing))   # expect: keep drop drop (NULL)
```

```tern error
print(Some(true) < Some(false))
# error: '<'
```

The failing builtins remain for programs where any error should simply stop with a message
(scripts, tests). Runtime errors in compiled code exit with status 1 and print `error: message`
on stderr, as every runtime error does.

## 24. Prelude library: sorting, list utilities, Deque, Heap

Written in tern (`tern/std/prelude.tern`) and available in every program, generic over the
element type (compiled code gets one specialized copy per type). The compiler includes only
what a program uses; a program's own top-level definition of a name replaces the prelude's.

**Sorting** is a stable bottom-up merge sort (O(n log n) comparisons, O(n) extra space), the
same algorithm in both implementations: equal elements keep their order, and a comparator is
called on the same pairs in the same order, so even an inconsistent comparator gives the same
result interpreted and compiled. "By `<=>`" means ints, floats, trits, strings (bytewise),
tfloat / rational / decimal; tuples, records, sum values and lists have no `<=>`: use a
comparator. A comparator `cmp(a, b)` returns a trit: `'-'` if `a` goes first, `'0'` if equal,
`'+'` if `b` goes first (`a <=> b` sorts ascending, `b <=> a` descending).

| function | result |
|---|---|
| `sort(l)`, `sort_by(l, cmp)` | sort `l` in place by `<=>` / by `cmp`; return `()` |
| `sort_key(l, key)` | sort in place by `key(x) <=> key(y)` (key called once per item) |
| `sorted(l)`, `sorted_by(l, cmp)` | a sorted copy (`l` unchanged) |
| `is_sorted(l)` | logic: no item `<=>`-greater than the next |
| `cmp_then(c1, c2)` | `c1` unless it is `'0'`, then `c2`: lexicographic comparators |
| `reverse(l)` / `reversed(l)` | reverse in place / a reversed copy |
| `binary_search(l, x)` | `Some(i)` of the first `x` in sorted `l`, or `None` |
| `binary_search_by(l, x, cmp)` | the same with `cmp(item, x)` (for `l` sorted by `cmp`) |
| `lower_bound(l, x)` | the first index whose item is not `<` x (`len(l)` if none) |

```tern
let l = [5, 3, 9, 1, 3]
sort(l)
print(l[0], l[1], l[4], is_sorted(l))                 # expect: 1 3 9 true
fn desc(a, b) { return b <=> a }
let d = sorted_by(["fig", "apple", "pear"], desc)
print(d[0], d[2])                                     # expect: pear apple
fn by_len(w) { return len(w) }
let ws = ["ccc", "a", "bb", "dd", "e"]
sort_key(ws, by_len)
print(ws[0], ws[1], ws[2], ws[3], ws[4])              # expect: a e bb dd ccc
fn by_name_then_age(p, q) { return cmp_then(p.0 <=> q.0, q.1 <=> p.1) }
let people = [("bo", 30), ("al", 25), ("bo", 41)]
sort_by(people, by_name_then_age)
print(people[0], people[1], people[2])                # expect: ("al", 25) ("bo", 41) ("bo", 30)
print(binary_search(l, 3), binary_search(l, 4), lower_bound(l, 4))   # expect: Some(1) None 3
```

**List utilities** (all return new lists unless noted):

| function | result |
|---|---|
| `copy(l)`, `slice(l, lo, hi)` | a copy of `l` / of `l[lo..hi)` (`0 <= lo <= hi <= len(l)`, else an error) |
| `concat(a, b)`, `extend(a, b)` | `a` then `b` / push `b`'s items onto `a` (in place) |
| `index_of(l, x)`, `has(l, x)` | `Some` first index of an `==` item, or `None` / logic |
| `list_eq(a, b)` | logic: same length and `==` items (lists have no `==`) |
| `min_of(l)`, `max_of(l)` | `Some` first smallest / largest by `<=>`, `None` if empty |
| `sum(l)` | sum of a list of ints (0 if empty) |
| `range(n)` | `[0, 1, ..., n-1]` (`[]` if n <= 0) |
| `trit_values()`, `logic_values()` | `['-', '0', '+']` / `[false, unknown, true]` (a new list each call) |
| `zip(a, b)` | `[(a[0], b[0]), ...]`, as long as the shorter |
| `map(l, f)`, `filter(l, keep)`, `fold(l, init, f)` | as usual; `f(acc, x)` for fold |
| `pop(l)` (builtin) | remove and return the last item |

```tern
fn odd(x) { return x % 2 != 0 }
fn sq(x) { return x * x }
fn add(a, b) { return a + b }
print(sum(map(filter(range(6), odd), sq)), fold(["a", "b"], "", add))   # expect: 35 ab
print(min_of([3, -1, 2]), max_of(range(0)), index_of([4, 5], 5), has([1], 2))   # expect: Some(-1) None Some(1) false
let z = zip([1, 2, 3], ["x", "y"])
let c = concat([1, 2], [3])
print(len(z), z[1], len(c), pop(c), len(c), list_eq(c, slice([0, 1, 2], 1, 3)))   # expect: 2 (2, "y") 3 3 2 true
```

**Deque** (`Deque[a]`): a double-ended queue, a growable ring buffer; every operation is O(1)
(amortized for pushes). Pops and peeks return an `Option`.

| function | result |
|---|---|
| `deque_new()` | an empty deque |
| `deque_push_back(d, v)`, `deque_push_front(d, v)` | add at either end |
| `deque_pop_back(d)`, `deque_pop_front(d)` | `Some(item)` removed from that end, or `None` |
| `deque_back(d)`, `deque_front(d)` | `Some(item)` without removing it, or `None` |
| `deque_len(d)`, `deque_get(d, i)`, `deque_set(d, i, v)` | length; item `i` from the front (bounds-checked) |
| `deque_list(d)` | the items front to back, as a list |

**Heap** (`Heap[a]`): a binary heap (priority queue); push and pop are O(log n). `heap_new()`
is a min-heap by `<=>`; `heap_by(cmp)` pops first the item that compares `'-'` against the
others (so `heap_by(desc)` is a max-heap). Ties come out in an order fixed by the algorithm
(the same in both implementations); add a sequence number to the item to make it FIFO.

| function | result |
|---|---|
| `heap_new()`, `heap_by(cmp)` | an empty heap |
| `heap_push(h, v)` | add an item |
| `heap_pop(h)`, `heap_peek(h)` | `Some(first item)` removed / not removed, or `None` |
| `heap_len(h)`, `heap_list(h)` | size; the items in heap order (a copy) |

```tern
let q = deque_new()
deque_push_back(q, 1)
deque_push_back(q, 2)
deque_push_front(q, 0)
print(deque_pop_front(q), deque_pop_back(q), deque_len(q), deque_get(q, 0))   # expect: Some(0) Some(2) 1 1
let h = heap_new()
heap_push(h, 5)
heap_push(h, 1)
heap_push(h, 3)
print(heap_pop(h), heap_pop(h), heap_peek(h), heap_len(h))   # expect: Some(1) Some(3) Some(5) 1
fn later_first(a, b) { return cmp_then(b.0 <=> a.0, a.1 <=> b.1) }
let tasks = heap_by(later_first)
heap_push(tasks, (2, "write"))
heap_push(tasks, (9, "fix"))
heap_push(tasks, (2, "read"))
print(heap_pop(tasks), heap_pop(tasks), heap_pop(tasks), heap_pop(tasks))   # expect: Some((9, "fix")) Some((2, "read")) Some((2, "write")) None
```

## 25. Assertions and tests (`tern.test`)

`assert(cond, msg)`, `assert_eq(a, b)`, `assert_ne(a, b)`, `assert_list_eq(a, b)` (prelude)
and `panic(msg)` (builtin) stop the program with a runtime error that names the call's
`line:col` (compiled too) and, for the `_eq` forms, both values. `cond` must be logic: an
`unknown` condition fails ("the condition is unknown"). `assert_eq` needs values with `==` that
can be printed (numbers, trits, logic, strings, records, sum values, tuples); lists use
`assert_list_eq`.

```tern error
let xs = sorted([3, 1, 2])
assert_eq(xs[0], 1)
assert(len(xs) == 3, "three items")
assert_eq(max_of(xs), Some(2))
# error: 4:10: assert_eq failed: Some(3) != Some(2)
```

A test file has top-level `fn test_<name>()` functions without parameters. Run them with
`uv run python -m tern.test FILES_OR_DIRS` (interpreter; `--compiled` builds each file
natively; `-k text` selects tests by name; `-v` shows passing tests' output; `python -m tern
test ...` is the same). A directory means every `test_*.tern` / `*_test.tern` in it,
recursively. The file's top-level statements run first, then each test in file order; each
test is reported `PASS` or `FAIL` with its error (`file:line:col: ...`) and its output. A
failing test ends only itself: the runner restarts the program (top-level statements run
again) with the tests after it. The exit status is 1 if anything failed or no test was found.

```text
# math_test.tern
fn test_sorting() {
    assert_list_eq(sorted([3, 1, 2]), [1, 2, 3])
    assert_eq(binary_search(range(10), 7), Some(7))
}
fn test_heap() {
    let h = heap_new()
    heap_push(h, 2)
    assert_eq(heap_pop(h), Some(2))
    assert(heap_len(h) == 0, "empty after one pop")
}

$ uv run python -m tern.test math_test.tern
math_test.tern (interpreter)
  PASS test_sorting
  PASS test_heap
== 2 passed, 0 failed in 1 file (interpreter) ==
```

## 26. Interpreter vs compiler

Same semantics and output for valid programs (checked differentially by the test suite), and
runtime errors at the same position. Differences (`docs/debugging.md` covers lldb on compiled
programs):

| | interpreter | compiler |
|---|---|---|
| type errors | at run time, when reached | at compile time, whole program, before anything runs |
| print / `str` / `format` a fn or `()` (also inside a list, map, ...) | yes (`<fn f>`, `()`) | compile error "print is not defined on fn(int) -> int" |
| mixed-type lists, re-typing a variable | allowed | type error |
| calling a top-level fn before its `fn` line | "undefined name" | allowed |
| `print` / `format` / `rational` / `join` as a function value (`apply(print, x)`) | allowed | compile error (other builtins are values in both) |
| runtime error report | `file:line:col: error: message`, source line, caret, hint | the same with `--run`; the bare executable prints `error: line:col: message` (exit 1) |
| any call with more than 8 arguments | allowed | compile error |
| recursion depth | ~75000 nested calls of a small function (Python frames; the limit is raised while running) | ~85000 (8 MB stack), twice that in a spawned task (16 MB), a few thousand in a CPU `parallel` body (512 KB worker stacks); both then stop with "stack overflow (recursion too deep)" (no position, exit 1), in a task too |
| `if r.ok`, `let ok = r.ok` on a recv result | runs (fails only if unknown) | compile error |
| spawn sharing a mutable variable / list | runs (deterministic scheduler) | compile error |
| `floats * float` in a function whose parameter types are unknown | allowed | type error (annotate `v: floats, k: float`) |
| tasks | deterministic green threads, deadlock detected | OS threads, a deadlock hangs |
| record field annotations (`type P = { x: int }`) | not checked | checked |
| `let` / `fn` annotations (§21) | outermost shape, when reached | fully, before running |
| `?` in a function whose returns don't fit (`return 0`, another error type) | runs | compile error |
| map keys that aren't hashable | error when used | compile error |

Rule of thumb: develop with `tern.check` (catches type errors everywhere at once), run with
the interpreter for positioned runtime errors, and confirm with the compiler. `tern.check`
runs the type checker and code generation (without assembling), so it reports every compile
error: more than 8 arguments, floats in a `gpu` loop, missing `extern` symbols.

Behaving the same (checked by `tests/test_mismatches.py`): `floats op float` and `float op
floats` (+ - * /) in both; `s[i] = v` on a string is "strings are immutable" in both; floats in
a `gpu parallel` loop are rejected by both with the compiler's message (the interpreter checks
before running or at loop start); a missing `extern` symbol is an error at its declaration.

```tern
let v = floats_zeros(2)
v[0] = 1.5
let w = 2.0 * v - 1.0
print(w[0], w[1], (v / 2.0)[0])   # expect: 2.0 -1.0 0.75
```

```tern error
let s = "abc"
s[0] = 65
# error: strings are immutable
```

```tern error
let v = floats_zeros(4)
gpu parallel for i in 0..4 { v[i] = 1.5 }
# error: float values are not supported on the GPU
```

```tern interp
fn f(x) { return x }
print([1, 2], ['+'], str([3]), f, [f])   # expect: [1, 2] ['+'] [3] <fn f> [<fn f>]
```

```tern error compiled
fn f(x) { return x + 1 }
print([f])
# error: print is not defined on fn(int) -> int
```

## 27. Environment variables

| variable | effect |
|---|---|
| `TERN_PATH` | extra module directories, `:`-separated |
| `TERN_THREADS` | worker threads for integer / training kernels (default: performance cores) |
| `TERN_PAR_MIN` | ns of estimated work below which a kernel stays single-threaded (default 50000) |
| `TERN_DEVICE` | `cpu` / `gpu` / `auto` for `matmul`, `matmul_t`, `matvec`, the trainer builtins, tensor `@` and fused tensor expressions |
| `TERN_PARALLEL` | `seq`: parallel loops run sequentially; `cpu`: `gpu` loops run on the CPU |
| `TERN_GPU_FUSED_MIN`, `TERN_GPU_FUSED_AUTO` | fused tensor expressions on the GPU: minimum elements under `gpu` (4096); minimum elements × cost under `auto` (2^23; cost: 1 per op, 3 per multiply, 8 per `iexp`, + 2 for narrow dtypes) |
| `TERN_TGPU_SKIP` | tests: every k-th `tgpu_*` call the GPU would take is "not done" (the tensor-op fallbacks mid-run) |
| `TERN_GPU_SPIN_US` | µs a thread polls a GPU command before blocking (20000; 0 blocks at once) |
| `TERN_GPU_COPY`, `TERN_GPU_LOG`, `TERN_METAL_LOG` | GPU loops: force copy-in/out; logging |
| `TERN_GPU_KERNELS` | `metal`: the runtime's hand-written Metal kernels instead of the ones written in tern (§32; same bits); `tern`: the tern ones everywhere (by default the head's stay hand-written) |
| `TERN_GPU_MSL_DUMP`, `TERN_GPU_MSL_LOAD`, `TERN_GPU_MSL_VARIANT` | compiled `gpu kernel`s (§32): write the program's generated Metal to a file; compile a (hand-edited) file instead, same kernels and bindings; `0`: back to the generated Metal (read at every launch, so a benchmark can alternate the two; docs/gpu_training.md "What the generated Metal costs") |
| `TERN_GC_STRESS`, `TERN_GC_STATS` | compiled GC: collect on every allocation; print statistics |
| `TERN_GC_GROWTH`, `TERN_GC_HUGEPAGES` | compiled GC: heap headroom per scanned live byte (default 4; 2 = collect at 2 × live); Linux: transparent huge pages for the heap |
| `TERN_GC_MAX_MB` | compiled GC: collect when the heap in use reaches this many MB (but at least live + 8 MB), however large the live set; default none natively, three quarters of the heap block in WebAssembly |
| `TERN_BACKEND` | `seq` / `cpu` / `gpu`: the backend of every `auto` loop and reduction (§18) |
| `TERN_RULES`, `TERN_RULES_REPORT` | compiler: rewrite int arithmetic with a proved rule database (`default`: `tern/std/default.rules`, or a file written by `sym.save_rules`); `TERN_RULES_REPORT=1` prints each rewrite with its proof (§34) |
| `TERN_RULES_MEASURE`, `TERN_RULES_CACHE` | `TERN_RULES_MEASURE=1`: keep a rewrite only when a native benchmark measures it faster (at most 97% of the time); timings cached in `TERN_RULES_CACHE` (default `~/.cache/tern/rules-measure.json`) (§34) |
| `TERN_RUNTIME_CACHE`, `TERN_BINARY_CACHE`, `TERN_NO_BINARY_CACHE` | compiler: where compiled runtime objects / linked executables are cached; `TERN_NO_BINARY_CACHE=1` always links (tern/README.md "Build caches") |

## 28. Error messages

Errors are `line:col: message` (interpreter, compiler and `tern.check`; a compiled program
prints `error: line:col: message`). `tern.check` adds the source line, a caret and a hint;
`--json` gives `[{"file", "line", "col", "message", "hint", "severity"}]`.

| message (excerpt) | meaning / fix |
|---|---|
| `condition must be logic, got int` | no truthiness: `n != 0`; for a trit compare or `match` |
| `condition is unknown; use match` | `match c { true => .., false => .., unknown => .. }` |
| `type mismatch: int vs float`, `'+' between int and float` | convert: `float(n)`, `int(x)` |
| `unexpected '/'` | comments are `#` |
| `unexpected '+'` (at a line start), `unclosed '('` | continue a line with a trailing operator or inside ( ) / [ ]; close every bracket |
| `expected ',', got 'e3'` | no float exponents |
| `unexpected '='` | no `+=`: `x = x + 1` |
| `comparisons don't chain` | `a < b & b < c` |
| `index 3 out of range for length 3` | `&` doesn't short-circuit; use `&&` (or nest `if`s) |
| `non-exhaustive match: missing '0'` / `on integers: add a _ arm` | add the arm or `_` |
| `Lt is a reserved word, the trit '-'` | `Lt` / `Eq` / `Gt` are trit literals (§8): name the constructor or variable otherwise |
| `'?' on logic returns unknown, so the function must return logic` | `c?` returns `unknown` (§23); to branch without returning, `match` on it |
| `undefined name 'x'` | typo (hint suggests), block scope, or fn used before its `fn` ran |
| `print is not defined on fn(int) -> int` / `on unit` | show something else (compiled code can't print functions); add `return` |
| `print can't be used as a function value in compiled code` | builtins with a variable number of arguments aren't values: pass a `fn` that calls it (§9) |
| `stack overflow (recursion too deep)` | recursion tens of thousands deep: use a loop or an explicit stack (a list) |
| `the compiler passes at most 8 arguments` | every compiled call passes at most 8: group arguments in a list or record |
| `unknown escape '\q' in string` | only `\n \t \r \\ \"` |
| `a recv result's .ok may be unknown` | `match r.ok { true => r.value, unknown => .., false => .. }` |
| `the task would share the mutable variable 'n'` | pass it as a spawn argument or send it |
| `parallel for: cannot assign to 's'` / `also read at another index` | use a reduction / write only `a[i]` |
| `f() reads 'k' from outside it` | pass `k` as a parameter |
| `is private to module`, `import cycle`, `cannot assign to imported name` | §15 |
| `extern f(): parameter 'x' needs a type` | `x: int` |
| `f() reached the end of its body without` ... `return` | return on every path |
| `integer literal ... is out of range` | literals must fit 40 trits (±`INT_MAX`) |
| `'break' outside a loop` | break / continue only in a while / for body of the same function |
| `n is annotated int but its value is str` | fix the value or the annotation (§21) |
| `map key: float is not hashable` | use an int, str or tuple key (§22) |
| `'?' outside a function`, `this function returns Result[?, str] because it uses '?'` | §23 |

```tern error
let n = 3
if n { print("yes") }
# error: condition must be logic, got int
```

```tern error
if 1 <=> 2 { print("ordering is a trit") }
# error: condition must be logic, got trit
```

```tern error
let x = unknown
if x { print("?") }
# error: condition is unknown; use match to handle it
```

```tern error
fn describe(n) {
    if n > 0 { return "positive" }
}
print(describe(-1))
# error: describe() reached the end of its body without `return`
```

```tern error
print(9999999999999999999)
# error: integer literal 9999999999999999999 is out of range
```

```tern error
print(1 + 1.5)
# error: 1:9:
```

```tern error
let s = 3
print(s // 2)
# error: unexpected '/'
```

```tern error
print(1.5e3)
# error: expected ',', got 'e3'
```

```tern error
let total = 1
    + 2
# error: unexpected '+'
```

```tern error
print(1, 2
let x = 3
# error: unclosed '('
```

```tern error
print(1 < 2 < 3)
# error: comparisons don't chain
```

```tern error
let i = 3
let l = [1, 2, 3]
print(i < len(l) & l[i] > 0)
# error: index 3 out of range for length 3
```

```tern error
print(match 2 <=> 1 { '-' => "lt", '+' => "gt" })
# error: non-exhaustive match: missing '0'
```

```tern error
print(match 2 { 1 => "one" })
# error: non-exhaustive match on integers: add a _ arm
```

```tern error
print(lenght([1]))
# error: undefined name 'lenght'
```

```tern error
print("a\qb")
# error: unknown escape
```

```tern error compiled
let c = chan()
send(c, 1)
let r = try_recv(c)
if r.ok { print(r.value) }
# error: a recv result's .ok may be unknown
```

```tern error compiled
let n = 0
fn report(c) { send(c, n) }
n = 1
let c = chan()
let t = spawn report(c)
# error: the task would share the mutable variable 'n'
```

```tern error
let s = 0
parallel for i in 0..3 { s = s + i }
# error: cannot assign to 's', which is declared outside the loop
```

## 29. Idioms

Floor division and non-negative modulo (Python-style `//` and `%`):

```tern
fn floordiv(a, b) {
    let q = a / b
    if q * b > a & b > 0 { q = q - 1 }
    if q * b < a & b < 0 { q = q - 1 }
    return q
}
fn mod(a, b) { return a - b * floordiv(a, b) }
print(floordiv(7, 2), floordiv(-7, 2), mod(-7, 3), mod(8, 3), mod(7, 4))   # expect: 3 -4 2 2 3
```

Parity, digits and prime test:

```tern
fn is_even(n) { return n % 2 == 0 }
fn digit_sum(n) {
    let s = 0
    let m = abs(n)
    while m > 0 {
        let d = m % 10
        if d < 0 { d = d + 10 }
        s = s + d
        m = (m - d) / 10
    }
    return s
}
fn is_prime(n) {
    if n < 2 { return false }
    let d = 2
    while d * d <= n {
        if n % d == 0 { return false }
        d = d + 1
    }
    return true
}
print(is_even(-3), is_even(10), digit_sum(1987), is_prime(97), is_prime(91))
# expect: false true 25 true false
```

Logic → int, and the same count as a parallel reduction:

```tern
fn to_int(b) { return match b { true => 1, false => 0, unknown => 0 } }
fn count_pos(l) {
    let c = 0
    let i = 0
    while i < len(l) {
        c = c + to_int(l[i] > 0)
        i = i + 1
    }
    return c
}
let l = [3, -1, 0, 8]
print(count_pos(l), parallel sum i in 0..len(l) { match l[i] > 0 { true => 1, _ => 0 } })   # expect: 2 2
```

Sorting in place (insertion sort with element assignment) and showing a list as a string,
which also works in compiled code:

```tern
fn sort(l) {
    let i = 1
    while i < len(l) {
        let v = l[i]
        let j = i - 1
        let moving = true
        while moving {
            if j < 0 {
                moving = false
            } else if l[j] > v {
                l[j + 1] = l[j]
                j = j - 1
            } else {
                moving = false
            }
        }
        l[j + 1] = v
        i = i + 1
    }
}
fn show(l) {
    let out = ""
    let i = 0
    while i < len(l) {
        if i > 0 { out = out + ", " }
        out = out + str(l[i])
        i = i + 1
    }
    return "[" + out + "]"
}
let xs = [5, -2, 9, 0]
sort(xs)
print(show(xs))   # expect: [-2, 0, 5, 9]
```

Word counting with a map, and reading numbers without stopping on bad input:

```tern
let counts = map_new()
for w in split("the cat and the hat and the bat", " ") {
    map_set(counts, w, map_get_or(counts, w, 0) + 1)
}
for (w, n) in map_items(counts) {
    if n > 1 { print(format("{}: {}", w, n)) }
}
# expect: the: 3
# expect: and: 2
fn total(fields) {
    let sum = 0
    for f in fields { sum = sum + try_parse_int(trim(f))? }
    return Ok(sum)
}
print(total(split("1, 2, 39", ",")), total(["4", "x"]))   # expect: Ok(42) Err("parse_int(): cannot parse 'x'")
```

Command-line arguments with a default (`./prog 5` or `python -m tern prog.tern 5`):

```tern
let a = args()
let n = 10
if len(a) > 0 { n = parse_int(a[0]) }
print(format("n = {}", n))   # expect: n = 10
```

Worker pool: workers drain a closed job channel and send results back:

```tern
fn square_worker(jobs, results) {
    let going = true
    let done = 0
    while going {
        let r = try_recv(jobs)
        let got = match r.ok {
            true => {
                send(results, r.value * r.value)
                1
            }
            unknown => 0
            false => 0
        }
        if got == 0 { going = false } else { done = done + 1 }
    }
    return done
}
let jobs = chan()
let results = chan()
let k = 1
while k <= 5 {
    send(jobs, k)
    k = k + 1
}
close(jobs)
let w1 = spawn square_worker(jobs, results)
let w2 = spawn square_worker(jobs, results)
let handled = join(w1) + join(w2)
let total = 0
let n = 0
while n < handled {
    total = total + recv(results)
    n = n + 1
}
print(handled, total)   # expect: 5 55
```

Newton iteration on floats (there is a `sqrt` builtin; this shows a float loop) and an integer
square root:

```tern
fn newton_sqrt(x) {
    let g = x
    if g < 1.0 { g = 1.0 }
    let i = 0
    while i < 60 {
        g = (g + x / g) / 2.0
        i = i + 1
    }
    return g
}
fn isqrt(n) {
    let r = 0
    while (r + 1) * (r + 1) <= n { r = r + 1 }
    return r
}
print(newton_sqrt(2.0), isqrt(99), int(sqrt(float(10000))))   # expect: 1.414213562373095 9 100
```

Balanced-ternary digits of a number:

```tern
fn trits_of(n) {
    let out = []
    let m = n
    while m != 0 {
        let d = m % 3
        push(out, sign(d))
        m = (m - d) / 3
    }
    return out
}
let ds = trits_of(19)
print(len(ds), ds[0], ds[1], ds[2], ds[3], tern(19))   # expect: 4 '+' '0' '-' '+' 0t+-0+
```

## 30. Standard library written in tern

Some builtins are implemented in tern itself, once, and shared by the interpreter and the
compiler: maps and sets (`map_*`, `set_*`, `len` of a map) in `tern/std/map.tern`, and the string
functions `split`, `join`, `replace`, `trim`, `starts_with`, `ends_with`, `contains`, `find`,
`try_find` in `tern/std/strings.tern` (the prelude library of section 24 is
`tern/std/prelude.tern`). Nothing changes for programs: the names, types, results and error
messages are those of the builtins, and a program's own function of the same name still shadows
the builtin without affecting the std code (std names are internally `std.<module>.<name>`).
The std modules are written on a few low-level primitives (`prim.hash`, `prim.byte`,
`prim.str_slice`, `prim.str_concat`, ...) that only std code can call; tern/README.md
"Standard library written in tern" lists them and explains how to add a std function.

```tern
fn split(s, sep) { return [s] }   # a program's own split shadows the builtin ...
let m = map_new()
map_set(m, "a b", 1)              # ... and the std map code doesn't use it
print(split("a b", " ")[0], map_get_or(m, "a b", 0), contains("a b", " "))   # expect: a b 1 true
```

## 31. Tensors

`tensor[dtype, rank]` is an n-dimensional array of one element type, for model code written with
a few general operations instead of special builtins (`examples/forward_int_tensor.tern` is the
integer forward pass of `examples/forward_int.tern` this way, bit for bit). The **dtype and the
rank are static** (part of the type, checked by the compiler); the **shape is checked at run time**.
Both implementations give identical bits for every operation (`tern/tensor.py` is the reference,
`tern/rt_tensor.c` the compiled runtime).

**dtypes** and what happens on overflow (integers are computed exactly, then brought back):

| dtype | elements | overflow | `t[i]` gives |
|---|---|---|---|
| `trit` | -1 / 0 / +1 (one byte each) | saturates to [-1, 1]; `& \| rot` as on trits | trit |
| `ptrit` | the same trits **packed** in the matmul kernels' layout (rank 1 or 2; below) | read as `trit` | trit |
| `int8` `int16` `int32` | signed integers | **saturate** to the dtype's range | int |
| `int64` | signed 64-bit | **wraps** (two's complement) | int (wrapped to 40 trits) |
| `int128` | signed 128-bit, for exact wide sums (below) | **wraps** | int (wrapped to 40 trits) |
| `q1` .. `q31` | fixed point: int32 raw, value = raw / 2^N | saturate; `a * b` = rshr(a·b, N), `a / b` = round(a·2^N / b) | int (raw) |
| `float32` `float64` | IEEE 754 in that precision (no fused multiply-add) | inf / nan | float |

**Construction, conversion, files.** Dtypes, shapes and ranks are literals (they are part of the type).

| builtin | result |
|---|---|
| `tensor(xs, "int8")` | from a list (rank 1), a list of lists (rank 2), ... of int / float / trit |
| `zeros("float32", [rows, cols])` | zeros; the shape list literal's length is the rank |
| `tensor_of(v)` / `to_ints(t)`, `to_floats(t)`, `to_trits(t)` | from / to `ints` (int64, rank 1), `floats` (float64), `trits` (trit, rank 2), `tvec` (trit, rank 1); `to_ints` / `to_floats` flatten row-major; `to_trits` of a trit or ptrit tensor gives `trits` for rank 2, a `tvec` for rank 1 |
| `cast(t, "int16")` | convert: floats round half to even, then every conversion **saturates**; qN ↔ int / qM shifts (rounding half up); nan is an error |
| `cast_sr(t, "int8", seed, ctr)` | float → integer dtype with **stochastic rounding**: up with probability frac, from the counter-based PRNG (`rnd32(i, key(seed, ctr))`, i the row-major index): reproducible, independent of threads |
| `load_tensor(path, "int8", 2)` | `.npy`, `"f.npz#name"`, `.t5` / `"f.t5#name"`; integer data must fit the dtype; a 0-d array loads as shape [1] |
| `save_tensor(path, t)` | `.npy` (trit as int8, qN as its raw int32) |

A `tvec` and a rank-1 trit tensor are the same trits in two representations (bit planes for the tvec ops,
one byte per trit for tensor arithmetic), so a ternary vector moves between them without element loops.
Ternarizing is `cast` and the comparisons: `cast(x, "trit")` rounds (floats, half to even) and saturates,
`gt(x, c) - lt(x, -c)` is the threshold quantizer (+1 above c, -1 below -c, else 0; one fused pass).

```tern
let v = tvec(['+', '0', '-', '+'])
let t = tensor_of(v)                                # tensor[trit, 1]
print(t, to_trits(t * tensor([1, 1, 1, 0], "trit")) == tvec(['+', '0', '-', '0']))
# expect: <tensor trit [4]: [1, 0, -1, 1]> true
let x = tensor([0.4, -0.6, 2.5, -0.2], "float32")
print(cast(x, "trit"), gt(x, 0.3) - lt(x, -0.3), to_trits(cast(tensor([7, -7, 0], "int32"), "ptrit")))
# expect: <tensor trit [4]: [0, -1, 1, 0]> <tensor trit [4]: [1, -1, 1, 0]> <tvec 3:+-0>
```

**Shape and views.** Indexing, slices, `transpose` and `reshape` of contiguous data are **views**
that share storage (writes through one are seen by the other); every other operation returns a
new tensor. `t[i]` of a rank-1 tensor is an element, of a higher rank a view of one fewer
dimension; `t[lo..hi]` slices the first axis; `t[i] = v` assigns an element (rank 1) or a whole
row (a tensor, broadcast to the row's shape).

| builtin | result |
|---|---|
| `shape(t)` (list of int), `len(t)` (first dimension) | |
| `reshape(t, [a, -1])` | same elements, new shape (one -1 is inferred); a view when t is contiguous, else a copy |
| `transpose(t)` / `transpose(t, [1, 0, 2])` | reversed / permuted axes (a view) |
| `contiguous(t)` | a dense copy |
| `assign(dst, src)` | writes src (a tensor of dst's dtype, broadcast to dst's shape, or a scalar of the element type) into dst **in place**; dst may be a view (unit) |
| `take(table, idx)` | gather rows: shape `shape(idx) + shape(table)[1..]` (lookup tables, embeddings) |

**Packed trits: `ptrit`.** A `tensor[ptrit, 2]` holds a trit matrix in the layout the BitLinear kernels
read (compiled: 3 trits per byte, rows interleaved in blocks of 64; the same storage as a `trits` value), so a
model's weights can be tensors that `@` multiplies **without repacking**: `x @ transpose(w)` and `w @ x`
(x int8 or trit) run the table-lookup NEON kernel, `e @ w` and `transpose(w) @ e` the transposed walk, and
with `TERN_DEVICE=gpu` / `auto` the Metal BitLinear kernels, all on the packed bytes as they are. Make one
with `cast(t, "ptrit")` (rank 1 or 2; values saturate to trits), `zeros` / `tensor` / `load_tensor` with
dtype `"ptrit"`, or `packed(w)`, the ptrit tensor that **shares** the storage of `w: trits` (a `load_imodel`
weight matrix: writes through either are seen by both); `to_trits(p)` of a whole ptrit matrix is likewise its
own storage. Indexing, slices and `transpose` are views; `p[i][j] = v`, row assignment and `assign` write
in place. Every other operation reads a ptrit operand as a `trit` tensor and gives trit
results (`p + p` is `tensor[trit, 2]`: `cast` back to pack); ptrit and trit mix freely in them. Compiled, a fused
elementwise chain or `fused` block (below) reads a ptrit operand's digits straight from the packed bytes (no
decoded copy) and an `assign` into a ptrit view in it writes them back in place; a single operation outside a
chain decodes a copy. `examples/trit_update.tern` (the integer trit update on ptrit weights: one pass over the
weights per step) and `examples/imodel_tensor.tern`
(the integer model as tensors, loaded and saved in tern) use it.

```tern
let w = cast(tensor([[1, 0, -1, 1], [0, 1, 1, -1], [-1, -1, 0, 0]], "trit"), "ptrit")
let x = tensor([3, 4, 5, 6], "int8")
print(w @ x, transpose(w) @ tensor([1, 2, 3], "int8"), w[1], w[2][0])
# expect: <tensor int64 [3]: [4, 3, -7]> <tensor int64 [4]: [-2, -1, 1, -1]> <tensor ptrit [4]: [0, 1, 1, -1]> '-'
let t = transpose(w)            # views: writes show through
t[3][2] = '+'
assign(w[0], tensor([0, 1, 0, 1], "trit"))
print(w, w + w)
# expect: <tensor ptrit [3, 4]: [[0, 1, 0, 1], [0, 1, 1, -1], [-1, -1, 0, 1]]> <tensor trit [3, 4]: [[0, 1, 0, 1], [0, 1, 1, -1], [-1, -1, 0, 1]]>
```

```tern error
let z = zeros("ptrit", [2, 3, 4])
# error: a ptrit tensor has rank 1 or 2
```

**Elementwise** (shapes **broadcast** from the last axis, numpy rules; a scalar of the element
type broadcasts and is first cast to the dtype): `+ - * /` (integer `/` rounds to nearest, ties
toward zero, like ints), unary `-`, `& | rot` (trit), `abs`, `sign`, `min(a, b)`, `max(a, b)`,
`clamp(t, lo, hi)`, `floordiv(a, b)` (integers, floor), `rshr(t, s)` (integers: (v + 2^(s-1)) >> s,
round half up; s an int or an integer tensor; s ≥ 64 gives 0), `shl(t, s)` (×2^s, saturating /
wrapping), `rshr_sr(t, s, seed, ctr)` (stochastic: (v + random s-bit) >> s), `isqrt(t)` (integers:
floor square root, exact; a negative element is an error), `bitlen(t)` (integers: the bits of |v|,
0 for 0), `iexp(t)` (integers t <= 0: exp(t / 2^16) in Q30, the integer exponential of
docs/integer_spec.md, for integer softmax; a positive element is an error). `a == b`, `a != b`
compare whole tensors (same shape and elements) and give logic.

**Comparisons and `where`** (elementwise, broadcasting, fusable): `lt(a, b)`, `le`, `gt`, `ge`, `eq`,
`ne` give a **trit mask**: 1 where the comparison holds, 0 elsewhere (`tsum(m)` counts, `cast(m,
"int64")` makes numbers). Values are compared exactly: a scalar operand is *not* saturated into the
dtype (`lt(x8, 1000)` is all 1s), floats compare as IEEE (a nan is unequal to everything).
`where(mask, a, b)` takes a from where the integer mask is nonzero, else b; one of a, b may be a
scalar of the element type.

**Gather / scatter, random.** `take(table, idx)` gathers rows (above); `scatter_add(t, idx, src)` is
its adjoint: a copy of t with each row `src[i]` added to row `t[idx[i]]` (repeated indices add up;
`shape(src) = shape(idx) + shape(t)[1..]`). Integer sums are exact in int64 and saturated to the dtype
once at the end; float rows are added in index order. `rand32([shape], seed, ctr)` is an int64 tensor
of uniform 32-bit integers from the counter-based PRNG (element i, row-major, is
`lowbias32((i + key) mod 2^32)` with `key = prng_key(seed, ctr)`, the stream of `cast_sr` and of the
integer trainer's stochastic rounding): reproducible and independent of threads. `rand32_at(idx, seed, ctr)` is
the same stream at given flat indices: an int64 tensor of idx's shape (any integer dtype, not int128) with element i
`lowbias32((idx[i] + key) mod 2^32)`, so `rand32_at(idx, s, c) == take(rand32([n], s, c), idx)` without making the
n draws (the integer trainer's gathered head draws element `row V + token` of a (N, V) stream this way).

```tern
let a = tensor([[1, -2, 3], [127, -128, 0]], "int8")
print(gt(a, 0), tsum(cast(lt(a, 0), "int64")), where(lt(a, 0), 0, a))
# expect: <tensor trit [2, 3]: [[1, 0, 1], [1, 0, 0]]> <tensor int64 [2]: [1, 1]> <tensor int8 [2, 3]: [[1, 0, 3], [127, 0, 0]]>
let n = tensor([0, 15, 16, 4611686018427387904], "int64")
print(isqrt(n), bitlen(n), bitlen(tensor([-128, 127], "int8")), iexp(tensor([0, -45426, -2000000], "int64")))
# expect: <tensor int64 [4]: [0, 3, 4, 2147483648]> <tensor int64 [4]: [0, 4, 5, 63]> <tensor int8 [2]: [8, 7]> <tensor int64 [3]: [1073682383, 536841192, 0]>
let dE = scatter_add(zeros("int64", [4, 2]), tensor([1, 3, 1], "int64"), tensor([[1, 2], [3, 4], [10, 20]], "int64"))
print(dE, rand32([3], 7, 1) == rand32([3], 7, 1), rand32([3], 7, 1) == rand32([3], 7, 2))
# expect: <tensor int64 [4, 2]: [[0, 0], [11, 22], [0, 0], [3, 4]]> true false
print(rand32_at(tensor([2, 0], "int64"), 7, 1) == take(rand32([3], 7, 1), tensor([2, 0], "int64")))   # expect: true
```

**Weighted gather / scatter** (the sparse read and write of a triadic memory,
`examples/triadic_memory.tern`): `take_wsum(table, idx, w)` is `out[b] = Σ_k w[b, k] · table[idx[b, k]]`,
an int64 (B, n) tensor (exact, wrapping): `take` and a weighted sum without the gathered copy, the table read
in its own dtype in place. `scatter_wadd(t, idx, w, src)` is a copy of t with `w[b, k] · src[b]` added to
row `idx[b, k]` for every (b, k) (repeats add up; sums exact in int64, saturated to t's dtype once at the
end, like `scatter_add`). table / t: (R, n); idx, w: (B, K); src: (B, n); all rank-2 integer tensors. With
`TERN_DEVICE=gpu` (`auto`: from 2^22 multiply-adds) both run on the GPU (tern/metal/twsum.metal), bit-identical.

```tern
let C = tensor([[1, 2, 3], [10, 20, 30], [100, 120, -127]], "int8")
let idx = tensor([[0, 2], [1, 1], [2, 0]], "int64")
let w = tensor([[1, -1], [2, 3], [0, 5]], "int64")
print(take_wsum(C, idx, w))   # expect: <tensor int64 [3, 3]: [[-99, -118, 130], [50, 100, 150], [5, 10, 15]]>
print(scatter_wadd(C, idx, w, tensor([[1, 1, 1], [-1, 0, 1], [2, 2, 2]], "int64")))   # expect: <tensor int8 [3, 3]: [[12, 13, 14], [5, 20, 35], [99, 119, -128]]>
```

`topk(t, k)` gives the indices (int64, shape `shape(t)[..-1] + [k]`) of the k largest elements of every
last-axis row, largest first, equal values in index order; integer tensors, `0 <= k <=` the last dimension.
The top-p code of a read is `topk(abs(r), p)`.

```tern
let a = tensor([[3, -7, 3, 9, 0], [1, 1, 1, 1, 1]], "int8")
print(topk(a, 3), topk(abs(a), 2))   # expect: <tensor int64 [2, 3]: [[3, 0, 2], [0, 1, 2]]> <tensor int64 [2, 2]: [[3, 1], [0, 1]]>
```

**Reductions** over the last axis (rank r → rank r-1; a rank-1 tensor gives a scalar): `tsum`
(integer dtypes sum into int64, wrapping), `tmax`, `tmin`, `targmax` (the first maximum, int64).
The order is **fixed**, so results never depend on `TERN_THREADS`: a float sum is the left fold
((x0 + x1) + x2) + ... rounded to the dtype at every step; max / min keep the first of equal
values and replace only on a strict > / < (a nan is skipped unless it is first).

**Wide integers (`int128`).** Sums that do not fit 64 bits, e.g. of squares of int32 values, are
exact in `int128`: `tsum(cast(x, "int128"))` sums every row of an integer tensor exactly (compiled, a
`tsum` of a `cast` to int128 is one pass with a 128-bit accumulator per row: no int128 copy of x, and
an elementwise chain inside the cast fuses into it). The arithmetic on the sums is exact too:
`+ - *` (wrapping mod 2^128), `/`, `floordiv`, `shl` / `rshr` (amounts ≥ 128 give 0), `isqrt`, `bitlen`,
`abs`, `sign`, `min`, `max`, `clamp`, comparisons, `where`, `tsum` / `tmax` / `tmin` / `targmax`,
`==`, views and element assignment; `cast` converts to and from the other integer dtypes (into
them it saturates). Not: `@`, `& | rot`, `iexp`, floats and qN, `to_ints`, files, `scatter_add` and
int128 indices. int128 ops run one by one on the CPU (never fused, never on the GPU): use them for
per-row and per-tensor scalars, not for whole tensors. An element read as an int wraps to 40 trits
like int64's, so keep wide values in tensors (compare, shift, divide, `isqrt`) until they fit.
`examples/int_params.tern` computes the integer parameter rule's normalizers this way.

```tern
let g = tensor([[2147483647, -2147483647, 2147483647], [1, 2, 3]], "int32")
let s = tsum(cast(cast(g, "int64") * cast(g, "int64"), "int128"))   # exact sums of squares per row
print(s, tsum(cast(g, "int64") * cast(g, "int64")))
# expect: <tensor int128 [2]: [13835058042397261827, 14]> <tensor int64 [2]: [-4611686031312289789, 14]>
let msq = floordiv(shl(s, 8), 3)                    # Q8 mean square: 2^70 range
print(msq, cast(isqrt(shl(msq, 32)), "int64"), gt(msq, 4611686018427387904))
# expect: <tensor int128 [2]: [1180591619617899675904, 1194]> <tensor int64 [2]: [2251799812636672, 2264550]> <tensor trit [2]: [1, 0]>
```

**Matrix product `@`** (precedence of `*`): `(m, k) @ (k, n)`, `(m, k) @ (k)` → `(m)`, `(k) @ (k, n)`,
`(k) @ (k)` → a scalar, and batched `(..., m, k) @ (..., k, n)` with broadcast batch axes. Integer
dtypes (trit, int8 ... int64) give **int64** (exact, wrapping); float operands need the same dtype
and give it, summed over k as a left fold; qN: cast first. It dispatches on dtypes and layout to
the existing kernels, with identical results: `trit @ int8` runs the table-lookup NEON BitLinear
kernel (a transposed trit view: the transposed kernel), `int8 @ int8` (and trit) products whose
summed axis is contiguous in both operands (e.g. `x @ transpose(w)`, rows of both) use SDOT, other
integer products split both operands into int8 limbs (SDOT again) or, where every partial sum of a row
stays below 2^53, sum in doubles (exact), reading any dtype and layout in place; floats a threaded loop
(every output computed by one thread in the fixed order). With `TERN_DEVICE=gpu` every integer
product, and with `auto` the large ones, run on the GPU instead, bit-identical: a 2-D trit matrix with
an int8 one on the Metal BitLinear kernels, all others (int8, trit, int64; batched, broadcast, any
strides) on an exact kernel of the float matrix units.

`cast(a @ b, d)` with an integer product and d one of `trit int8 int16 int32` is the exact int64
product saturated to d, as written; compiled, it is one call that stores d directly, so the (m, n)
int64 result is never made (use it when the products provably fit, e.g. int8 dot products in int32).

**Narrow dtypes.** int8 ... int32 saturate at every operation, so an expression on narrow tensors
gives other numbers than the same expression on int64 ones. To keep a tensor narrow and compute as
in int64, write the arithmetic on `cast(t, "int64")` and cast the result back: in one expression the
casts fuse into the single pass (the int64 values exist only in registers), so only the narrow values
are read and written (`examples/int_tensor.tern` stores every tensor of the training step this way).

```tern
let a = tensor([[100, -100], [127, 127]], "int8")
print(cast(a @ a, "int16"), cast(a @ a, "int8"))
# expect: <tensor int16 [2, 2]: [[-2700, -22700], [28829, 3429]]> <tensor int8 [2, 2]: [[-128, -128], [127, 127]]>
let x = tensor([30000, -30000], "int16")
print(x * 2, cast(rshr(cast(x, "int64") * 3, 1), "int32"))   # expect: <tensor int16 [2]: [32767, -32768]> <tensor int32 [2]: [45000, -45000]>
```

```tern
let w = tensor([[1, 0, -1], [1, 1, 1]], "trit")
let x = tensor([3, 4, 5], "int8")
print(w @ x, shape(w)[1], len(w))      # expect: <tensor int64 [2]: [-2, 12]> 3 2
let a = tensor([[1, 2, 3], [4, 5, 6]], "int32")
print(a + tensor([10, 20, 30], "int32"), a * 2 - 1)   # expect: <tensor int32 [2, 3]: [[11, 22, 33], [14, 25, 36]]> <tensor int32 [2, 3]: [[1, 3, 5], [7, 9, 11]]>
print(tensor([100, -100], "int8") * 2, tensor([9], "int64") / 2, floordiv(tensor([-7], "int64"), 2))   # expect: <tensor int8 [2]: [127, -128]> <tensor int64 [1]: [4]> <tensor int64 [1]: [-4]>
print(tsum(a), tmax(a[1]), targmax(tensor([2, 7, 7], "int16")))   # expect: <tensor int64 [2]: [6, 15]> 6 1
let t = transpose(a)                   # a view: writes show through
t[0][1] = 40
print(a[1], reshape(a, [3, 2])[2])     # expect: <tensor int32 [3]: [40, 5, 6]> <tensor int32 [2]: [5, 6]>
let f = cast(tensor([0.5, 1.5, -2.5], "float64"), "int8")
print(f, rshr(tensor([5, -5], "int64"), 1), cast(tensor([0.75], "float32"), "q8"))   # expect: <tensor int8 [3]: [0, 2, -2]> <tensor int64 [2]: [3, -2]> <tensor q8 [1]: [192]>
let s = tensor([0.1, 0.2, 0.3], "float32")
print(tsum(s), s @ s)                  # expect: 0.6000000238418579 0.14000001549720764
```

Type annotations write the dtype and the rank (`_` for either leaves the whole type inferred).
Operations whose result depends on an argument's dtype or rank are checked once the argument's
type is known, so generic functions work on tensors too:

```tern
fn sat(t: tensor[int64, _], bits: int) -> tensor[int64, _] {   # clamp to the signed bits-bit range
    let m = 1
    let i = 1
    while i < bits { m = m * 2; i = i + 1 }
    return clamp(t, -m, m - 1)
}
fn scale(t, k) { return t * k }      # one definition, used at two types below
let v: tensor[int64, 1] = tensor([300, -300, 5], "int64")
print(sat(v, 8), scale(v, 2)[0], scale(3, 4))   # expect: <tensor int64 [3]: [127, -128, 5]> 600 12
```

```tern error
let a = tensor([1, 2], "int8") + tensor([1.0, 2.0], "float32")
# error: dtypes differ
```

```tern error compiled
let d = "int8"
let y = zeros(d, [2])
# error: the dtype must be a string literal
```

**Fusion and devices** (compiled code; no change in results). An expression of several
elementwise operations, e.g. `clamp(rshr(a * b + c, 16), lo, hi)`, compiles to **one pass** over
the data with no intermediate tensors (`TERN_FUSE=0` at compile time turns this off, to compare).
With `TERN_DEVICE=gpu` a fused integer expression of at least `TERN_GPU_FUSED_MIN` elements
(default 4096) runs as one Metal kernel, `auto` picks the GPU where it is measured to win: at least
2^18 elements and elements × cost ≥ `TERN_GPU_FUSED_AUTO` (default 2^23), the cost counting 1 per
op, 3 per multiply, 8 per `iexp` and 2 more for int8 / int16 / int32 / trit data (the CPU's work
grows with these; the GPU's is mostly memory traffic); integer results are identical on every
device, float ones always run on the CPU. Errors (a zero divisor, shapes
that do not broadcast) are reported at the operator that fails, as without fusion.

Comparisons, `where`, `isqrt`, `bitlen` and `iexp` fuse too (`where(gt(x, 0), x, 0)` is one pass; on
the GPU except `isqrt`). A `tsum` / `tmax` / `tmin` of an elementwise expression folds each row as
the fused pass computes it, so the elementwise result is never stored: `tsum(iexp(l - m))`,
`tmax(abs(v))`, `tsum(gt(abs(v), c))` (a count) cost one read of their inputs. The fold order is the
unfused one (float sums: one thread per row, in index order; integer sums, max and min are exact in any
order), so the bits are the same. Values that provably fit 32 bits (from the dtypes, the scalars and each op's
range) are computed in 32-bit lanes, twice as many per instruction, with the same results: keep tensors in
the narrowest dtype that holds them. Fused expressions do
not cross function calls or `let`s: write a chain you want fused as one expression, or several in a `fused`
block (below).

`rand32(...)` fuses as an input that is never stored: each element is computed from its index as the pass
runs (`rshr(rand32([r, c], seed, t), 16) + x` reads only x), with the same bits as the tensor it would have made,
on the CPU and the GPU.

On the CPU an integer fused program made of `+ - *`, `min` / `max` / `clamp`, comparisons, `where`, `abs`, `sign`,
`rot`, `rshr` / `shl`, `floordiv` by a constant power of two and integer casts is also compiled to **native code**
(a C loop over 4 lanes, built with the program: `tern/fzk.py`): every op of an element in registers, inputs read
where they are, outputs written where they go, reductions folded in the loop: several times faster than the
generic pass for long programs, the same results (`TERN_FZK=0` at run time uses the generic pass, to compare).
Ranges are tracked per value, so write constants as literals (`clamp(x, -4, 4)`, `floordiv(r, 65536)`): a literal
bound or shift lets the values after it be computed in 32 bits. **ptrit** operands are read and written in place
inside fused passes and blocks: a leaf decodes each trit from its byte as the pass runs, and `assign(p, ...)` to
a ptrit view re-encodes the trits into the packed bytes (three per byte; a pass that stores into a ptrit matrix
gives each work item whole rows, so no two threads touch one byte, and is single-threaded per byte for views whose
iteration rows are matrix columns: a transposed view's store runs op by op).

**Several results from one pass: `fused { ... }`.** A `fused` block is an expression made of `let`s,
`assign(dst, value)` calls and a final value (a tuple for several results). It means exactly what the same
statements mean in order in a block of their own (the interpreter runs them so; the names are local to it);
compiled, all of its elementwise tensor work is **one pass** over the elements, however many lets share
intermediate values (each computed once), with these results:

- an elementwise expression in the final value (or a `let` name): a new tensor;
- `assign(dst, value)`: the value written into `dst` in place (any view, e.g. `transpose(y)`), as the pass
  computes it;
- `tsum` / `tmax` / `tmin` of an elementwise expression in the final value: a reduction over the last axis
  computed on the side, as above (`tsum(cast(x, "int128"))` too); an outer reduction (`tsum(tsum(..))`) runs
  after the pass on the small result.

The results must have one shape (a reduction: its argument's), else, and on any error, the block runs op by op
with errors at their operator. Reductions are exact and fixed in order whatever `TERN_THREADS`: integer sums,
max and min are combined from fixed pieces of the rows, float sums keep the left fold of each row. Anything else
in the block (a call, `@`, `shape(u)`) is computed before the pass from the values it needs; an `assign` into
what the block reads is in the pass only when it is the same view, read before the assign. With
`TERN_DEVICE=gpu` / `auto` a block of integer results (and integer reductions) is one Metal kernel. The trit update
writes its accumulators and trits and counts the flips this way:

```tern
let acc = tensor([[3, -2, 0], [1, 4, -4]], "int8")
let w = tensor([[1, 0, -1], [0, 1, 1]], "trit")
let g = tensor([[90000, -5000, 200000], [-150000, 30000, 0]], "int64")
let (nacc, flips, sumsq) = fused {
    let u = cast(acc, "int64") * 32768 + g             # shared: computed once per element
    let nt = w - (gt(u, 131072) - lt(u, -131072))
    let moved = ne(nt, w)                               # the old trits: read before the assign
    assign(w, nt)                                       # in place (w is read above as the same view)
    (cast(clamp(rshr(where(moved, 0, u), 16), -4, 4), "int8"), tsum(tsum(cast(moved, "int64"))),
     tsum(cast(g * g, "int128")))
}
print(nacc, flips, sumsq)
# expect: <tensor int8 [2, 3]: [[0, -1, 3], [-2, 0, -2]]> 2 <tensor int128 [2]: [48125000000, 23400000000]>
print(w)
# expect: <tensor trit [2, 3]: [[0, 0, -1], [0, 0, 1]]>
let (r, m) = fused { let x = rand32([4], 7, 1); (rshr(x, 28), tmax(x)) }
print(r, m == tmax(rand32([4], 7, 1)))
# expect: <tensor int64 [4]: [2, 14, 5, 9]> true
```

```tern error
let r = fused { print(1)
    2 }
# error: a fused block holds
```

**Tensor logic helpers** (what the tensor equations of §33 lower to; usable on their own; never fused, run on
the CPU). `texp` `tlog` `tsqrt` `ttanh` `sigmoid` `tsin` `tcos` (float tensors, elementwise: computed in double with the
platform libm, IEEE results for every input, `sigmoid(x)` = 1 / (1 + exp(-x)), rounded to the dtype);
`relu(t)` = max(t, 0) in t's dtype; `step(t)` = `gt(t, 0)`, a 0 / 1 trit mask; `widen(t)`: an integer tensor as
int64, a float tensor as it is (the same tensor); `tmean(t)`: the mean over the last axis, `tsum(t) / n` with
tensor `/` (integers: int64, rounded to nearest, ties toward zero; rank 1 gives a scalar). Index functions:
`shift(t, axis, k)` (same shape: `out[.., v, ..] = t[.., v + k, ..]`, 0 where v + k is outside the axis),
`unfold(t, axis, k)` (a new axis of length k after `axis`: `out[.., v, w, ..] = t[.., v + w, ..]`, 0 past the
end: the windows of a convolution), `tconcat(a, b, axis)` (a and b joined along axis: same dtype and rank, the
other dimensions equal). For gradients and sparse joins: `zeros_like(t)`, `ones_like(t)` (t's dtype and shape),
`bcast(t, like)` (t broadcast to like's shape), `sum_like(t, like)` (t summed down to like's shape: the adjoint of
broadcasting; integers exact, floats added in row-major order), `tfold(t, axis)` (the adjoint of `unfold`: axes
axis and axis + 1, (n, k), become one of length n, `out[v] = sum over w of t[v - w, w]`), `trange(n)` (int64
0 .. n - 1) and `tzeros(t, [dims])` (zeros of t's dtype in a shape). Diagonals: `tdiag(t, a, b)` (axes a < b of
one length: axis b removed, `out[.., i, ..] = t[.., i, .., i, ..]`) and its adjoint `tdiag_embed(t, a, b)` (a new
axis at b, a < b <= rank, of axis a's length: t on the diagonal, 0 elsewhere). `tpad(t, [dims])` (zeros past t's
end, t at the origin) and its adjoint `tcrop(t, [dims])` (the leading part); `sjoin(ka, kb)` (the equi-join of two
integer key vectors: the int64 (m, 2) pairs (i, j) with `ka[i] == kb[j]`, by i then j).

```tern
print(tpad(tensor([[1, 2]], "int8"), [2, 3]), tcrop(tensor([[1, 2, 3], [4, 5, 6]], "int8"), [2, 1]))
# expect: <tensor int8 [2, 3]: [[1, 2, 0], [0, 0, 0]]> <tensor int8 [2, 1]: [[1], [4]]>
print(sjoin(tensor([3, 1, 3], "int64"), tensor([1, 3, 3], "int64")))
# expect: <tensor int64 [5, 2]: [[0, 1], [0, 2], [1, 0], [2, 1], [2, 2]]>
```

```tern
let u = unfold(tensor([1, 2, 3, 4], "int64"), 0, 2)
print(tfold(u, 0), sum_like(u, tensor([0, 0], "int64")), bcast(tensor([7], "int8"), u), trange(3))
# expect: <tensor int64 [4]: [1, 4, 6, 8]> <tensor int64 [2]: [10, 9]> <tensor int8 [4, 2]: [[7, 7], [7, 7], [7, 7], [7, 7]]> <tensor int64 [3]: [0, 1, 2]>
```

```tern
let f = tensor([[0.0, 1.0], [-2.0, 0.5]], "float32")
print(sigmoid(f)[0], texp(f)[1], tmean(f), relu(f)[1])
# expect: <tensor float32 [2]: [0.5, 0.7310585975646973]> <tensor float32 [2]: [0.1353352814912796, 1.6487212181091309]> <tensor float32 [2]: [0.5, -0.75]> <tensor float32 [2]: [0.0, 0.5]>
let a = tensor([[1, -2, 3], [-4, 5, -6]], "int8")
print(step(a), widen(a)[0], tmean(a[1]))
# expect: <tensor trit [2, 3]: [[1, 0, 1], [0, 1, 0]]> <tensor int64 [3]: [1, -2, 3]> -2
print(shift(a, 1, 1), unfold(tensor([1, 2, 3], "int64"), 0, 2))
# expect: <tensor int8 [2, 3]: [[-2, 3, 0], [5, -6, 0]]> <tensor int64 [3, 2]: [[1, 2], [2, 3], [3, 0]]>
print(tconcat(a, a[0..1], 0), shape(tconcat(a, a, 1)))
# expect: <tensor int8 [3, 3]: [[1, -2, 3], [-4, 5, -6], [1, -2, 3]]> [2, 6]
```

Limits (for now): ranks 1 to 6 (ptrit: 1 and 2); no tensors in `parallel for` bodies or across tasks.

## 32. GPU kernels (`gpu kernel`, `gpu fn`)

`gpu parallel for` (§18) runs independent per-element work. For the kernels that need more —
threadgroup (shared) memory, barriers, per-row reductions across a simdgroup, Apple's 8 × 8
simdgroup matrix units, and exact control of where float partial sums become integers — tern has
**gpu kernels**: typed GPU code launched over a grid of threadgroups. The trainer's batch kernels
(`tern/gpu/iops.tern`) and the BitLinear forward on the matrix units (`tern/gpu/imma.tern`) are
written this way.

```
gpu fn NAME(p: T, ...) -> R { body }                 # a device function (called from gpu code only)
gpu kernel NAME(p: T, ...) group N { body }          # group N, [x, y] or [x, y, z]: threads per threadgroup
launch(NAME, groups, arg, ...)                       # host: groups = an int or a list of 1-3 ints
```

**Semantics.** A launch runs the body once per thread of `groups` threadgroups of the declared
size, then returns (the GPU has finished; tensors passed as buffers are written in place; inside a GPU
batch, §19, it is queued instead and the batch's next wait runs it). The
interpreter is the reference: it runs every thread of the launch in lockstep, statement by
statement (each value is an array over the threads, control flow is masks), and stops with an
error wherever a GPU's result could depend on the schedule or be undefined (below). Compiled, the
kernel is Metal code (`tern/gpuk_msl.py`) and gives the **same bits** — every operation below is
defined exactly, and the GPU does no bounds or race checks (test kernels in the interpreter).

**Types.** Fixed width, no implicit conversions (unlike the rest of tern, integers here are binary
two's complement and **wrap**):

| type | |
|---|---|
| `int64 uint64 int32 uint32` | integers: `+ - *` and unary `-` wrap; comparisons; the builtins below |
| `float32` | IEEE single precision, every operation rounded (no fused multiply-add) |
| `int16 uint16 int8 uint8 float16` | storage only: buffer elements and locals, no arithmetic (convert first) |
| `logic` | `true` / `false` only (`unknown` is not a value), from comparisons; `& | -` |
| `buf[T]` | a kernel parameter: a device buffer (T a type above, or `atomic_uint32` / `atomic_int32`) |
| `shared[T]`, `local[T]` | arrays: `let s = shared("int64", 256)` (threadgroup memory, at the top of a kernel's body; also of `atomic_uint32` / `atomic_int32`), `let l = local("uint32", 32)` (per thread, zeroed); gpu fns take them as parameters |
| `mat[float16]`, `mat[float32]`, `mats[T]` | an 8 × 8 simdgroup matrix; `let c = mats("float32", 16)` an array of them (zeroed) |

Kernel scalar parameters are `int64 uint64 int32 uint32 float32`. An int literal takes the type of
the other operand and must fit it (`x + 1`, `i < n`); alone it is `int64` (`let k: uint32 = 0` picks
another type), a float literal is `float32`. `let` and `=` keep a variable's type; parameters are
read-only. Statements: `let`, `=`, `a[i] = v`, `if` / `else`, `while`, `for i in lo..hi` (the bounds'
type), `break`, `continue`, `return` (in a kernel it ends the thread). Integer `/` and `%` are errors
(tern's round and balance): use the builtins.

| builtins (gpu code) | |
|---|---|
| `global_id(a)` `local_id(a)` `group_id(a)` `grid_groups(a)` `group_size(a)` (axis `a` = 0 default, 1, 2) `local_index()` `lane_id()` `simd_id()` | thread position (uint32); a simdgroup is 32 consecutive `local_index()`es |
| `int64(x)` `uint32(x)` ... `float32(x)` `float16(x)` | conversions: integer → integer wraps (keeps the low bits); float → integer truncates toward zero and **must be in range** (an error otherwise); integer / float → float rounds to nearest even, so an integer converts exactly when \|x\| ≤ 2^24 (float32) / 2048 (float16) |
| `abs min max clamp(x, lo, hi) select(c, a, b)` | (`select` evaluates both values; `abs` of the minimum wraps) |
| `floordiv floormod quot rem` | floor / truncating (C) division and remainder; a zero divisor gives 0, MIN / -1 wraps |
| `bit_and bit_or bit_xor bit_not bit_shl(x, k) bit_shr(x, k) clz(x)` | shift amounts modulo the width (as arm64); `bit_shr` is arithmetic on signed types |
| `mulhi(a, b)` | int32 / uint32: the high 32 bits of the 64-bit product (with the plain `*`, a widening multiply) |
| `sqrt(f)` | float32, correctly rounded |
| `barrier()` | every thread of the threadgroup waits; threadgroup memory written before it is visible after it |
| `simdgroup_barrier()` | the same for the threads of one simdgroup (e.g. a matrix `mat_store`d to threadgroup memory, then read by its lanes) |
| `simd_sum simd_max simd_min simd_or simd_and simd_xor` | over the active lanes of the simdgroup (integers; `simd_or` / `simd_and` also logic), every lane gets the result; 64-bit ones need the whole simdgroup active |
| `simd_shuffle_xor(v, m)` `simd_shuffle(v, lane)` `simd_broadcast_first(v)` `simd_is_first()` `simd_any(c)` `simd_all(c)` | lane exchange (reading an inactive lane is an error) |
| `atomic_add atomic_or atomic_and atomic_min atomic_max(a, i, v)` `atomic_store(a, i, v)` `atomic_load(a, i)` | on atomic arrays (`buf[atomic_uint32]`, `shared("atomic_int32", n)`, ...). The read-modify-writes are order-free, so deterministic; concurrent `atomic_store`s must store one value, and `atomic_load` must not race with an atomic update (threadgroup atomics start undefined: `atomic_store`, then `barrier()`) |
| `gpu_fail(code)` | a broken precondition (`code` a uint32): the launch is an error (below); the thread goes on |

**Broken preconditions: `gpu_fail`.** A gpu fn that computes an exact result only under a precondition (a
float estimate corrected by a bounded loop, a quotient that must fit 32 bits, `d <= 0` for an exponential)
must not return some other number when an input breaks it: it calls `gpu_fail(code)`. The launch is then an
error, `gpu kernel NAME: gpu_fail(CODE) (a broken precondition: no exact result)`, with CODE the largest code
any thread passed. The interpreter raises it when the launch ends; compiled, the threads set status words
(bit 31 of word 0, the code in word 3, at buffer index 30 of every kernel that can reach a `gpu_fail`, which so
takes at most 30 buffers and scalar runs), and the host raises it when it next waits for the GPU: after the
launch, or in a GPU batch (§19) at the batch's end (or its first earlier wait), at the failing launch's position,
before the program goes on. On CUDA (docs/cuda.md) the kernel traps, so the launch fails. Nothing else changes:
a kernel's results on valid inputs are the same bits, and a never-taken `gpu_fail` costs a compare. The integer
model's kernels (examples/hybrid_int_kernels.tern, tern/gpu/*.tern) report every helper's broken precondition
this way: no silent fallbacks in exact arithmetic (docs/integer_hybrid.md).

```tern error
gpu fn half_of(a: int64) -> int64 {              # a >> 1 is a / 2 only for a >= 0
    if a < 0 { gpu_fail(7) }
    return bit_shr(a, 1)
}
gpu kernel halve(x: buf[int64], n: uint32) group 64 {
    let i = global_id()
    if i < n { x[i] = half_of(x[i]) }
}
let x = tensor([4, -6, 8], "int64")
launch(halve, 1, x, 3)
print("not reached")
# error: gpu kernel halve: gpu_fail(7) (a broken precondition: no exact result)
```

**Simdgroup matrices and the exactness rule.** `mat_load(a, off, stride)` loads the 8 × 8 matrix
with element (i, j) = `a[off + i stride + j]` from a `buf` / `shared` array of float16 or float32
(`mat_load_t`: the transpose, (i, j) = `a[off + j stride + i]`); `mat_mma(a, b, c)` is a · b + c
into float32; `mat_store(c, a, off, stride)` stores; `mat_zeros()`. These are done by the whole
simdgroup together (not in lane-dependent control flow; offsets and indices the same in every lane).
Lane l holds the elements in row `mat_row()` and columns `mat_col()`, `mat_col() + 1`, read as
`mat_elem(c, 0)` and `mat_elem(c, 1)` (Apple's layout). The matrix units multiply half or float
inputs and add into float32 accumulators **in an unspecified order**; that is exact only on
integers whose partial sums stay within 2^24. So matrices hold integers (loads check it) and
`mat_mma` requires Σ_k |a_ik b_kj| + |c_ij| ≤ 2^24 for every element — the interpreter checks it
and stops otherwise. A kernel that sums more terms **flushes**: adds each accumulator's elements
into integers (`int32(mat_elem(c, 0))`) and restarts from `mat_zeros()` before the bound can be
passed (for int8 × ternary products: every 2^24 / 128 = 131072 terms).

**Errors** (the interpreter; on the GPU these are undefined): an index out of range; a **race** — a
thread reading or writing a threadgroup-memory location another thread wrote, or writing one another
thread read, since the last `barrier()`, or any two threads of the launch touching a device location
one of them writes (atomics excepted); a `barrier()` not reached by every thread of its threadgroup
(divergent, or after some returned); reading threadgroup memory nobody wrote; a 64-bit simdgroup
operation or a shuffle over inactive lanes; a matrix operation in divergent control flow or with
lane-dependent offsets; a float → integer conversion out of range; a matrix accumulator that could
leave the exact range. Static rules (types, a kernel's simdgroup operations need a threadgroup size
that is a multiple of 32, no recursion) are checked before
anything runs, in both implementations.

**Launching.** Buffers take tensors (contiguous, of the same element width: `buf[int64]` an int64
tensor, `buf[int32]` / `buf[uint32]` / atomics int32, `buf[float16]` an int16 tensor holding the
bits, `buf[int8]` / `buf[uint8]` int8 or trit, `buf[float32]` float32); scalars take ints (which
must fit) and floats. Kernels are host names (`launch(k, ...)`, importable from modules); gpu fns
are visible to gpu code only. A compiled launch needs a Metal device.

**Launches in a GPU batch.** A launch waits for the GPU (~0.2-0.4 ms per launch). Between
`gpu_batch_begin()` and `gpu_batch_end()` (§19; with `TERN_DEVICE=gpu` or `auto`) a compiled launch is
**queued** instead: encoded after a buffer barrier (it sees every earlier queued kernel's writes), its
tensors bound in place and kept alive, and the program waits once, at `gpu_batch_end` (or at the first
CPU tensor op that touches a buffer a queued launch was given). The results are the same bits. As for
the `tgpu_*` entries, don't index a buffer a queued launch writes before the batch ends (compiled
element access reads memory directly); tensor ops are safe. The interpreter runs every launch at once.
A training step of many small kernels is one batch: `examples/hybrid_train.tern` (~150 launches per
step, 2x faster batched) and `examples/attn_model.tern` (a forward pass).

```tern
gpu kernel axpy(x: buf[float32], y: buf[float32], a: float32, n: uint32) group 64 {
    let i = global_id()
    if i < n { y[i] = y[i] + a * x[i] }
}
let x = tensor([1.0, 2.0, 3.0], "float32")
let y = zeros("float32", [3])
gpu_batch_begin()
launch(axpy, 1, x, y, 2.0, 3)            # queued (compiled, TERN_DEVICE=gpu / auto)
launch(axpy, 1, y, y, 0.5, 3)            # sees the first launch's writes
gpu_batch_end()                          # written now
print(y)                                 # expect: <tensor float32 [3]: [3.0, 6.0, 9.0]>
```

```tern
gpu fn rshr(v: int64, s: int64) -> int64 {          # round half up: (v + 2^(s-1)) >> s
    if s > 0 { return bit_shr(v + bit_shl(int64(1), s - 1), s) }
    return v
}

# one threadgroup per row: each thread folds a strided part, the simdgroups combine by shuffles,
# then two partial maxima meet in threadgroup memory
gpu kernel row_max(x: buf[int64], out: buf[int64], n: uint32) group 64 {
    let part = shared("int64", 2)
    let t = local_index()
    let m = int64(-4611686018427387904)
    let i = t
    while i < n {
        m = max(m, rshr(x[group_id() * n + i], 1))
        i = i + 64
    }
    let v = simd_max(m)
    if simd_is_first() { part[simd_id()] = v }
    barrier()
    if t == 0 { out[group_id()] = max(part[0], part[1]) }
}

let x = zeros("int64", [3, 100])
for r in 0..3 { for c in 0..100 { x[r][c] = (r + 1) * (c * 37 % 101) } }
let m = zeros("int64", [3])
launch(row_max, 3, x, m, 100)
print(m, rshr(tmax(x), 1) == m)   # expect: <tensor int64 [3]: [25, 50, 75]> true
```

```tern
# an 8 x 8 integer product on the matrix units: exact, because every partial sum is below 2^24
gpu kernel to_half(x: buf[int64], h: buf[float16], n: uint32) group 64 {
    let i = global_id()
    if i < n { h[i] = float16(x[i]) }
}
gpu kernel mm8(a: buf[float16], b: buf[float16], c: buf[int64]) group 32 {
    let acc = mat_mma(mat_load(a, 0, 8), mat_load_t(b, 0, 8), mat_zeros())   # a b^T
    let r = mat_row()
    let k = mat_col()
    c[r * 8 + k] = int64(int32(mat_elem(acc, 0)))
    c[r * 8 + k + 1] = int64(int32(mat_elem(acc, 1)))
}
let A = zeros("int64", [8, 8])
let B = zeros("int64", [8, 8])
for i in 0..8 {
    for j in 0..8 {
        A[i][j] = i * 8 + j - 32
        B[i][j] = (i * j) % 3
    }
}
let ah = zeros("int16", [64])
let bh = zeros("int16", [64])
launch(to_half, 1, A, ah, 64)
launch(to_half, 1, B, bh, 64)
let C = zeros("int64", [8, 8])
launch(mm8, 1, ah, bh, C)
print(C == A @ transpose(B), C[7][1])   # expect: true 29
```

```tern error interp
gpu kernel bad(x: buf[int64]) group 64 {
    let s = shared("int64", 64)
    let t = local_index()
    s[t] = x[t]
    if t < 32 { x[t] = s[t] + s[t + 32] }          # no barrier() between the write and the read
}
let x = zeros("int64", [64])
launch(bad, 1, x)
# error: race: reads s[32], written by thread 32 since the last barrier
```

```tern error
gpu kernel half_of(x: buf[int64], n: uint32) group 32 {
    let i = global_id()
    if i < n { x[i] = x[i] / 2 }
}
# error: integer / is not defined in a gpu kernel
```

**Ahead of time.** `uv run python -m tern.gpuk_msl kernels.tern -o kernels.metal` compiles a file
of gpu kernels / fns to Metal for a C host: a kernel is `kernel void NAME(...)`, its buffer
parameters get buffer indices in order, and each run of consecutive scalar parameters is one
`constant` struct (C layout, fields in order) at the index of its first scalar — so a hand-written
kernel's `struct params { ulong n; uint op, pad; long s1, s2; }` is `n: uint64, op: uint32,
pad: uint32, s1: int64, s2: int64`. The runtime's GPU kernels (`tern/gpu/*.tern`: the trainer's batch
ops, matrix-unit products, head, attention, tensor `@`) are built this way (`TERN_GPU_KERNELS=metal`
selects the hand-written originals instead; same bits).

## 33. Tensor logic (`equations { ... }`)

A block of **tensor equations** is a tensor logic program (Domingos, *Tensor Logic: The Language of AI*): one
construct for logic rules, neural layers and their mixtures, with Datalog / Prolog syntax for facts, rules and
queries, sparse relations, forward and backward chaining, and gradients. Each equation names its result's
indices on the left; the right side is Einstein notation, a sum of products of tensor references (juxtaposition
or `*`):

```tern
# people: 0 Alice, 1 Bob, 2 Chris, 3 Dan, 4 Eve; Parent[x, y]: x is a parent of y
let Parent = zeros("trit", [5, 5])
Parent[0][1] = '+'
Parent[1][2] = '+'
Parent[1][3] = '+'
let Sister = zeros("trit", [5, 5])
Sister[4][1] = '+'
equations {
    Aunt[x, z] = step(Sister[x, y] Parent[y, z])     # Aunt(x, z) :- Sister(x, y), Parent(y, z)
    Anc[x, y] max= Parent[x, y]                       # Anc(x, y) :- Parent(x, y)
    Anc[x, z] max= Anc[x, y] Parent[y, z]             # Anc(x, z) :- Anc(x, y), Parent(y, z)
    Kids[x] = Parent[x, y]
}
print(Aunt[4], Anc[0], Kids)
# expect: <tensor trit [5]: [0, 0, 1, 1, 0]> <tensor int64 [5]: [0, 1, 1, 1, 0]> <tensor int64 [5]: [1, 2, 0, 0, 0]>
```

**Meaning.** A relation is a dense 0 / 1 tensor (or a sparse list of tuples, below); an element nobody computes
is 0.

- An index that is not on the left is **aggregated**: summed by `=` (or `+=`), or reduced by `max=` / `min=` /
  `avg=` (the mean). Where: at the innermost **product** that holds all of its occurrences (a join and a
  projection: `Sister[x, y] Parent[y, z]` contracts y); else at the innermost **function application** that holds
  them, before the function is applied (`exp(-(X[i, j] - X[i', j])^2)` sums j after squaring); else over the whole
  right side (`Y[i] = A[i, j] + B[i]` is the sum over j of `A + B`). Elementwise operations never aggregate, so
  `step(W[i] X[i] + C)` adds C once to the dot product. Under `max=` / `min=` / `avg=` a product is joined over
  all of its factors' indices first and aggregated once (max does not distribute over products as sums do).
- Several equations for one tensor are **combined** by the same aggregation (`=`: added; `max=` / `min=`:
  the elementwise max / min). With `max=` a product is the and of 0 / 1 relations and the max their or: the
  Boolean semiring of Datalog; `step(...)` makes any count a 0 / 1 truth value.
- The tensors on the left become **variables** of the enclosing block (a later `let` may shadow them); the
  other names are the program's tensors and scalars. A bare lowercase name that is an index of the equation is
  that index **as a value** (the int64 tensor 0, 1, ..); any other bare name is a scalar.
- **Forward chaining**: the equations run in dependency order (a tensor's equations after those of the tensors
  it reads). A **recursive** group (a tensor that reads itself, or a cycle of them) is run to its fixpoint: a
  first round in which a tensor of the cycle that has no value yet reads as empty (terms that use it contribute
  nothing; the base case `Anc[x, y] max= Parent[x, y]` gives the start), then rounds until no tensor of the cycle
  changes (`==` on the tensors; floats must converge exactly, else the loop never ends).

**Right-hand side.** Terms `+` / `-`; products by juxtaposition or `*`; `/` divides (by a scalar or a tensor,
elementwise); `^` an int literal power; unary `-`; parentheses; number literals and bare names as scalars. A
function application `f(e, args...)` applies f elementwise to the value of e (only e may hold tensor references;
the other arguments are tern expressions); `exp log sqrt tanh sig` (or `sigmoid`) `sin cos step relu abs` apply
the tensor builtins (`texp` ... `relu`, §31), any other name is called as is (procedural attachment:
`clamp(e, -1, 1)`, `rshr(e, 8)`, `cast(e, "float64")`, a function of the program). A call without tensor references
is an ordinary tern call (`sqrt(Dk)`). `softmax(e)` and `norm(e)` (layer norm: (x - mean) / sqrt(var + 0.00001))
normalize over the index marked with a `.` on the left (else the last index on the left). `concat(e)` flattens the
indices of e that are not on the left (in order of appearance) into the one index on the left that the right side
does not use (merging heads: `Merge[p, dm] = concat(Attn[h, p, dv])`). Integer operands of elementwise arithmetic
are widened to int64 (exact); contractions are `@` (integer products: exact int64; floats keep their dtype).

**Indices.** Index names are lowercase identifiers, optionally with primes (`p'`, only here). Capitalized names
in index positions are **objects** (below). Inside a tensor's brackets:

| index | meaning |
|---|---|
| `i` | an index (aggregated if not on the left) |
| `3`, `(k)`, `Alice` | a constant: that element along the axis (an int literal, a parenthesized tern expression, an object) |
| `t + 1`, `t - k` | a shifted index (k a tern int): `X[t + 1]` reads `X[t + 1]`, 0 past the end |
| `x + dx` | two indices (dx used alone elsewhere, which gives its length): convolution windows, 0 past the end |
| `x / 2` (left only) | pooling: groups of 2 consecutive x aggregated (the length must be a multiple) |
| `t + 1` (left) | the same as `t` on the left with every `t` on the right shifted by `- 1` |
| `p.` (left only) | the index softmax / norm normalize over |
| `p: n` (left only) | p's length, declared (for an index used only as a value) |
| `0`, `(k)`, `Alice` (left) | a constant on the left: the result is placed at that position along a new axis (0 before it); equations for one tensor are padded with zeros to one shape before they combine, so `S[i, 0] = Init[i]` is a recurrence's base case next to `S[i, t + 1] = ...` (a tensor of the cycle that is still shorter than its indices' lengths elsewhere reads as zeros past its end) |
| `A[i, i]`, `B[i, i] = ...` | a repeated index is a **diagonal**: on the right it reads `A[i, i]` (the trace is `Tr = A[i, i]`; `R(x, x)` in a rule or query, a sparse relation's tuples with equal arguments); on the left each repeat is a new axis with the values on its diagonal, 0 elsewhere (`tdiag` / `tdiag_embed`, §31) |

```tern
let A = tensor([[1, 2, 3], [4, 5, 6]], "int64")
let B = tensor([10, 20], "int64")
let F = tensor([[0.0, 0.0], [3.0, 4.0]], "float64")
equations {
    Y[i] = A[i, j] + B[i]                       # sum over j of (A + B): B counted 3 times
    Dist[i, i'] = sqrt((F[i, j] - F[i', j])^2)   # j summed after squaring, inside sqrt
    Pos[p: 3, d] = p * 10 + d + 0 * A[0, d]      # indices as values; p's length declared
}
print(Y, Dist[0], Pos[2])
# expect: <tensor int64 [2]: [36, 75]> <tensor float64 [2]: [0.0, 5.0]> <tensor int64 [3]: [20, 21, 22]>
let M = tensor([[1, 2], [3, 4]], "int64")
equations {
    Tr = M[i, i]
    D[i, i] = M[i, j]                           # row sums on the diagonal
}
print(Tr, D)
# expect: 5 <tensor int64 [2, 2]: [[3, 0], [0, 7]]>
```

Neural networks are short programs (an attention head, a convolution, max pooling, a recurrence over time):

```tern
let X = tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], "float64")   # [position, model dim]
let WQ = tensor([[1.0, 0.0], [0.0, 1.0]], "float64")
let WK = tensor([[1.0, 1.0], [0.0, 1.0]], "float64")
let WV = tensor([[2.0, 0.0], [0.0, 3.0]], "float64")
let Dk = 2.0
equations {
    Query[p, dk] = WQ[dk, d] X[p, d]
    Key[p, dk] = WK[dk, d] X[p, d]
    Val[p, dv] = WV[dv, d] X[p, d]
    Comp[p, p'.] = softmax(Query[p, dk] Key[p', dk] / sqrt(Dk))
    Attn[p, dv] = Comp[p, p'] Val[p', dv]
}
print(tsum(Comp), Attn[0])
# expect: <tensor float64 [3]: [1.0, 1.0, 0.9999999999999999]> <tensor float64 [2]: [1.5034898434845538, 2.255234765226831]>
let Image = tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], "int64")
let Filter = tensor([[1, 0], [0, -1]], "int64")
let U = tensor([[1, 0, 0, 0], [0, 0, 0, 0]], "int64")      # [unit, time]
let W = tensor([[0, 1], [1, 0]], "int64")
equations {
    Edge[x, y] = Filter[dx, dy] Image[x + dx, y + dy]     # a convolution (0 past the edge)
    Pool[x / 2, y / 2] max= Image[x, y]                    # max pooling
    H[i, t + 1] = W[i, j] H[j, t] + U[i, t + 1]            # a recurrence over time: a fixpoint
}
print(Edge[0], Pool, H)
# expect: <tensor int64 [4]: [-5, -5, -5, 4]> <tensor int64 [2, 2]: [[6, 8], [14, 16]]> <tensor int64 [2, 4]: [[1, 0, 1, 0], [0, 1, 0, 1]]>
let w = tensor([0.2, 1.9, -0.7, 3.0], "float64")
let x = tensor([0.0, 1.0, 1.0, 0.0], "float64")
let A = tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "int64")   # [head, position, dim]
equations {
    Fire = step(w[i] x[i] - 1.0)          # a perceptron: no indices on the left gives a scalar
    Merge[p, dm] = concat(A[h, p, dv])
    Mean[p] avg= A[h, p, dv]
    Row = A[1, 1, 1]
}
print(Fire, Merge, Mean, Row)
# expect: '+' <tensor int64 [2, 4]: [[1, 2, 5, 6], [3, 4, 7, 8]]> <tensor int64 [2]: [3, 5]> 8
```

**Facts, rules and queries** (Datalog / Prolog syntax). `Parent(Alice, Bob)` is a fact: Capitalized arguments
are **objects**, numbered in order of first appearance in the block (an optional first line `objects Alice, Bob`
fixes the order), and each becomes an int variable of the enclosing block (`Alice` is 0). A relation with facts is
a 0 / 1 trit tensor over the objects. `Head(x, ...) :- Atom, ...` is a rule: the step of the product of its atoms
(variables only in the body are aggregated), combined with the relation's other rules and facts by max (or);
`not R(x)` is negation (its variables must occur in a positive atom, and a relation may not depend on its own
negation: stratified Datalog). An object in a rule's head works too (`Likes(x, Pizza) :- ...`). Capitalized
relations may be used in tensor equations (`R(x, y)` is `R[x, y]`), and a lowercase name followed by `(` is a
function. A line ending in `?` is a **query**, answered after the block's work: a relation with variables prints
the objects (tuples) for which it holds, a ground one `true` / `false`, a tensor `T?` or `T[i, 2]?` its value.

```tern
equations {
    Parent(Alice, Bob)
    Parent(Bob, Chris)
    Parent(Bob, Dan)
    Female(Alice)
    Ancestor(x, y) :- Parent(x, y)
    Ancestor(x, z) :- Ancestor(x, y), Parent(y, z)
    Mother(x, y) :- Parent(x, y), Female(x)
    Root(x) :- Parent(x, y), not Child(x)
    Child(y) :- Parent(x, y)
    Ancestor(Alice, Chris)?
    Ancestor(Alice, x)?
    Mother(x, y)?
    Root(x)?
}
print(Bob, shape(Ancestor), Ancestor[Alice])
# expect: true
# expect: {Bob, Chris, Dan}
# expect: {(Alice, Bob)}
# expect: {Alice}
# expect: 1 [4, 4] <tensor int64 [4]: [0, 1, 1, 1]>
```

**Backward chaining**: `equations backward { ... }` computes only what its queries and gradients need, and pushes
a query's constant arguments into the rules that define the relation, recursively (a specialized copy of each
rule with the constant substituted). `Ancestor(Bob, x)?` with the left-recursive rule computes Bob's row only, by a
fixpoint over vectors (an argument the recursion moves, like the second one here, needs the whole relation).

```tern
equations backward {
    Parent(Alice, Bob)
    Parent(Bob, Chris)
    Parent(Chris, Dan)
    Ancestor(x, y) :- Parent(x, y)
    Ancestor(x, z) :- Ancestor(x, y), Parent(y, z)
    Ancestor(Bob, x)?
}
# expect: {Chris, Dan}
```

**Sparse relations.** `sparse R(n1, n2, ...) [= tuples [, weights]]` declares R as a sparse relation: an integer
tensor with one tuple per row (bound to a tern expression, or the variable R), and the lengths of its arguments'
domains; with weights (a rank-1 tensor, one value per tuple) it is a weighted sparse tensor: each tuple counts its
weight instead of 1 (the triadic memory's signed pair rows, HTM's synapses: `examples/triadic_htm_equations.tern`,
bit-identical to `take_wsum` / `scatter_wadd` / `scatter_add`; gradients reach weights given as a variable). In
a product, the other factors are gathered along R's tuples (`take`), multiplied per tuple, and added back
(`scatter_add`) to the kept indices: O(#tuples) work, no dense relation (a graph neural network's aggregation, an
embedded database built from its facts). Several sparse relations in one product are first **joined** on their
shared indices (`sjoin` of their tuples: a relation of tuple pairs, weights multiplied; no shared index: every
pair), so `Grand[x, z] = P(x, y) P(y, z)` never makes a dense relation. Arguments are index names.

```tern
let Edges = tensor([[0, 1], [1, 2], [2, 0], [2, 1]], "int64")   # Neig(n, m): one tuple per row
let N = 3
let Z = tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], "float64")
equations {
    sparse Neig(N, N) = Edges
    Agg[n, d] = Neig(n, m) Z[m, d]
    Degree[n] = Neig(n, m)
}
print(Agg, Degree)
# expect: <tensor float64 [3, 2]: [[2.0, 20.0], [3.0, 30.0], [3.0, 30.0]]> <tensor int64 [3]: [1, 1, 2]>
let W = tensor([2.0, -1.0, 3.0, 0.5], "float64")                 # a weight per tuple
equations {
    sparse Syn(N, N) = Edges, W
    WAgg[n, d] = Syn(n, m) Z[m, d]
}
print(WAgg)
# expect: <tensor float64 [3, 2]: [[4.0, 40.0], [-3.0, -30.0], [4.0, 40.0]]>
let Parent = tensor([[0, 1], [1, 2], [1, 3]], "int64")      # Parent(x, y) tuples
let Sister = tensor([[4, 1]], "int64")
let M = 5
equations {
    sparse P(M, M) = Parent
    sparse S(M, M) = Sister
    Grand[x, z] = P(x, y) P(y, z)                 # a join of two sparse relations
    Aunt[x, z] = S(x, y) P(y, z)
}
print(Grand[0], Aunt[4])
# expect: <tensor int64 [5]: [0, 0, 1, 1, 0]> <tensor int64 [5]: [0, 0, 1, 1, 0]>
```

**Gradients**: `grad Loss wrt W, V` defines `dW`, `dV`, the gradients of Loss (a tensor of the block; a tensor
loss is summed) with respect to tensors of the program or the block: reverse-mode differentiation of the
operations the block lowers to (backpropagation through its structure: products, sums, `^`, divisions, the
functions above, softmax, norm, the aggregations, pooling, index functions, concat, sparse relations; `max=` sends
the gradient to every maximal element). Integer tensors get int64 gradients. Through a recursive group (a
fixpoint) the gradient is backpropagation through its iterations as they ran: the forward loop keeps each
iteration's inputs, and the backward pass recomputes and differentiates the iterations last to first (an RNN's
backpropagation through time). A tensor of the block without indices (`C = W[i] X[i]`) is a scalar outside the
block and a [1]-shaped tensor inside it, so gradients flow through it too (`grad L wrt C` gives a scalar dC),
recursive or not. Not through functions the block does not know (procedural attachment). Learning
is a loop that updates the learnable tensors (`examples/tensor_logic/learn.tern`):

```tern
let X = tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], "float64")
let Y = tensor([1.0, 2.0, 3.0], "float64")
let W = tensor([0.5, -0.5], "float64")
equations {
    Pred[n] = W[i] X[n, i]
    Loss = (Pred[n] - Y[n])^2
    grad Loss wrt W
}
print(Loss, dW, dW == transpose(X) @ ((X @ W - Y) * 2.0))
# expect: 20.75 <tensor float64 [2]: [-53.0, -68.0]> true
let Init = tensor([1.0, 0.0], "float64")
let Wr = tensor([[0.0, 1.0], [1.0, 0.0]], "float64")
let U = tensor([[0.0, 0.5, 0.0, 0.5], [0.0, 0.0, 0.5, 0.0]], "float64")
equations {
    S[i, 0] = Init[i]                            # a constant on the left: the state at t = 0
    S[i, t + 1] = Wr[i, j] S[j, t] + U[i, t + 1]
    L = S[i, t] S[i, t]
    grad L wrt Wr, Init                          # backpropagation through the fixpoint's iterations
}
print(S[0], dWr, dInit)
# expect: <tensor float64 [4]: [1.0, 0.5, 1.0, 1.5]> <tensor float64 [2, 2]: [[11.0, 7.0], [10.5, 7.0]]> <tensor float64 [2]: [8.0, 6.0]>
```

**Library** (`import tlogic`, `tern/std/tlogic.tern`, written in tern): Tucker decompositions, `tucker2(T, r1, r2,
iters)` and `tucker3(T, r1, r2, r3, iters, sweeps)` (HOSVD + orthogonal iteration: core and factors) with
`reconstruct2` / `reconstruct3` / `rel_error`, `orth`, `top_subspace`, `left_vectors`; embedded relations with random
trit embeddings: `trit_embedding(d, n, nz, seed)`, `embed_relation(R, E)` (the Tucker core
`EmbR[i, j] = R(x, y) E[i, x] E[j, y]`), `decode_relation(EmbR, E, scale)`, `sq_norms`, `mean_sq_norm`.

```tern
import tlogic
let T = tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], "float64")   # rank 1
let (g, u1, u2) = tlogic.tucker2(T, 1, 1, 20)
print(shape(g), tlogic.rel_error(T, tlogic.reconstruct2(g, u1, u2)) < 0.000000001)
# expect: [1, 1] true
```

**Lowering.** The block is rewritten at parse time into ordinary statements over the tensor builtins
(`transpose`, `reshape`, `@`, `tsum` / `tmax` / `tmin` / `tmean`, `widen`, `shift`, `unfold`, `take`, `scatter_add`,
`step` ..., and for gradients `bcast`, `sum_like`, `tfold`, `zeros_like` ...: hidden temporaries named `_tlN_k`), so
the interpreter and compiled code run the same operations with the same results; every product is a batched `@`
(the BitLinear / SDOT kernels for trit and int8 operands). Products under `max=` / `min=` / `avg=` are computed
elementwise over all their indices before the reduction (memory: the size of the join). Each index's length is
checked at run time against every axis it names.
`examples/tensor_logic/`: Datalog (Boolean and three-valued), embedded relations, the slides' programs
(`slides.tern`: perceptron, RNN, convnet, GNN, transformer, kernel machine, Bayesian network, embedded database),
learning (`learn.tern`); `docs/tensor_logic.md`.

```tern error
let A = zeros("int8", [2, 2])
let C = zeros("int8", [3, 3])
equations {
    B[i, k] = A[i, j] C[j, k]
}
# error: tensor equation for B: index j has length 2 in A (axis 1) and 3 in C (axis 0)
```

```tern error
let A = zeros("int8", [2, 2])
equations {
    B[i, j] = B[i, k] A[k, j]
}
# error: B has no starting value
```

```tern error
let A = zeros("int8", [2, 2])
equations {
    B[i, k] = A[i, j]
}
# error: index k on the left of the equation for B does not appear on the right
```

```tern error
equations {
    E(A, B)
    Win(x) :- E(x, y), not Win(y)
}
# error: negation inside a recursive cycle
```

## 34. Adaptive programs (`learn { ... }`, `import adapt`, `import sym`)

The `adapt` std module (`tern/std/adapt.tern`, written in tern: the same in both implementations) lets a program
say **what must hold**, **what may change** and **what is better**, and learn the rest (docs/adapt.md; the idea
comes from the Ink language's checked contracts, trainable state and programmable objectives):

- **Specs**, possibly loosened. On an int: `Exact(x)`, `OneOf(xs)`, `Within(lo, hi)`, `Near(x, tol)`, `Sign(t)`
  (only the direction matters), `AnyInt`. On a list of ints: `Equal(xs)`, `Unordered(xs)` (the same items in any
  order), `Ascending`, `Descending`, `Each(spec)`, `Length(spec)`, `Every([specs])`. `miss(s, v)` /
  `seq_miss(s, xs)` is 0 when the spec holds, else how far off the value is (so an invalid program still has a
  direction to improve in); `holds` / `seq_holds` are logic; `misses(specs, values)` sums a test suite.
- **Knobs**: named ints in `[lo, hi]`, each free or frozen. `knobs()`, `knob(k, name, init, lo, hi)` (free;
  returns its index into `k.vals`), `trit_knob(k, name)` (-1..1), `fixed(k, name, v)` (frozen: must stay the
  same), `freeze(k, i)`, `thaw(k, i, lo, hi)`, `freeze_all(k)`, `n_free(k)`, `index(k, name)`, `value(k, name)`,
  `show(k)` (`"a=3 b=2*"`, `*` = frozen).
- **Objective**: any function of the knob values, lower is better; `weighted(terms, weights)` builds a weighted
  sum of terms whose weights the program can change; `no_objective` asks only for validity.
- **Learning**: `learn(k, miss_fn, score_fn, rounds)` changes the free knobs (never the frozen ones) to lower
  `miss_fn(vals)` first and `score_fn(vals)` second, and writes the result back to `k.vals`. It never trades
  validity for the objective: once the miss is 0 it stays 0. Coordinate search over the free knobs, then pairs of
  knobs when single changes stall (`learn_with(k, m, s, rounds, pair_limit)` sets how many free knobs still allow
  pairs; `learn` uses 24). `explore(k, m, s, rounds, tries, kick, seed)` adds iterated local search (kick `kick`
  random free knobs, learn again, keep what is better) for programs several changes away;
  `anneal(k, m, s, rounds, tries, temp, seed)` is simulated annealing (Metropolis moves of one knob, uphill
  with probability exp(-Δ / T) where Δ is the change in miss, or in the objective when the miss stays, T falling
  linearly from `temp` to 0 over each of `tries` runs of rounds × (free knobs) moves; `temp` ≤ 0 picks T from the
  landscape), each run's best polished by `learn`. All deterministic (integer arithmetic and an internal PRNG):
  the same knobs interpreted and compiled. The result is a record
  `Learned { vals, miss, score, evals, moves, rounds }`.

```tern
import adapt
print(adapt.miss(adapt.Exact(5), 7), adapt.miss(adapt.OneOf([1, 9]), 7), adapt.miss(adapt.Within(0, 3), -2))   # expect: 2 2 2
print(adapt.holds(adapt.Near(10, 2), 11), adapt.holds(adapt.Sign('-'), 0), adapt.miss(adapt.AnyInt, 99))   # expect: true false 0
print(adapt.seq_miss(adapt.Unordered([3, 1, 2]), [2, 3, 1]), adapt.seq_miss(adapt.Ascending, [1, 3, 2, 0]))   # expect: 0 2
print(adapt.seq_holds(adapt.Every([adapt.Ascending, adapt.Length(adapt.Within(1, 3))]), [1, 2, 2]))   # expect: true
```

A learned program: `a * x + b` must be within 1 of `3x + 2` on a few inputs, `b` is frozen at 1, and the
objective prefers small coefficients:

```tern
import adapt
let k = adapt.knobs()
let a = adapt.knob(k, "a", 0, -9, 9)
let b = adapt.fixed(k, "b", 1)
fn miss(v) {
    let d = 0
    for x in [-2, 0, 3] {
        d = d + adapt.miss(adapt.Near(3 * x + 2, 1), v[a] * x + v[b])
    }
    return d
}
fn size(v) { return abs(v[a]) + abs(v[b]) }
let r = adapt.learn(k, miss, size, 20)
print(r.miss, r.score, adapt.show(k))   # expect: 0 4 a=3 b=1*
adapt.thaw(k, b, -9, 9)
fn exact(v) {
    let d = 0
    for x in [-2, 0, 3] {
        d = d + adapt.miss(adapt.Exact(3 * x + 2), v[a] * x + v[b])
    }
    return d
}
print(adapt.learn(k, exact, size, 20).miss, adapt.show(k))   # expect: 0 a=3 b=2
```

`examples/adapt_demo.tern` learns straight-line programs from an instruction set (shorter as the spec is
loosened, around a frozen instruction, and again after the program changes its own instruction prices) and a
4-input sorting network whose comparators are trit knobs (`'+'` sort up, `'-'` down, `'0'` absent).

### `learn` blocks

`learn NAME [by search | by explore | by gradient | by anneal | by blocks] { ... }` is the same machinery as syntax. The block declares
knobs, specs and an objective, and runs the learner where it stands. After it, `NAME` is the outcome (an
`adapt.Fit`) and every knob is a variable holding its learned value (a knob vector: a list). The block is
lowered at parse time to calls of `adapt` and `sym` (tern/learn.py; no import needed), so both implementations
run the same code.

| line | meaning |
|---|---|
| `knob a in lo..hi [= init]` | a free int knob, `lo <= a < hi` (half-open like `for`); init defaults to 0 clamped into the range |
| `knob t: trit [= init]` | a free knob in -1..1 |
| `knob w[N] in lo..hi` / `knob w[N]: trit` | N knobs (N a literal); `w` is a list, `w[i]` in expressions; `... from xs` starts element i at xs[i] |
| `frozen b = expr` | a knob that must stay the same (evaluated once) |
| `must SPEC on EXPR` | the spec (`Exact(...)`, `Near(...)`, `Ascending`, ...; no `adapt.` prefix) must hold for EXPR |
| `must SPEC on EXPR for x in xs` | ... for every case x of xs (a list, or `lo..hi`); `for (a, b)` patterns are not supported |
| `must SPEC on EXPR forall x in xs` | ... for **every int** x: learned on the cases xs, then proved (below) |
| `must SPEC on EXPR forall (a, b) in ps` | ... for every pair (or triple, ...) of ints: learned on the tuples ps |
| `... forall ... requires COND` | ... for every value that satisfies COND (bounds such as `-K <= a & a <= K`) |
| `minimize EXPR [for x in xs]` | the objective, lower is better; several lines are added |
| `rounds N`, `tries N`, `seed N`, `temp N` | learner settings (defaults 30, 8, 1, 0; tries and seed are for `by explore` and `by anneal`, temp for `by anneal`: 0 picks it) |
| `block N`, `beam N` | for `by blocks`: knobs in consecutive blocks of N (default 6), beam width (default 1) |

`NAME.valid` is whether every `must` holds on its cases. `NAME.proved` is logic: true when every spec is
established over what it quantifies (`for`: all of its cases were checked; `forall`: proved for every 40-trit
int), false when one fails, unknown when a `forall` claim could be neither proved nor refuted. Also available:
`NAME.proofs` (one line per `forall` clause), `NAME.miss`, `NAME.score`, `NAME.evals` and `NAME.added` (the
number of counterexamples added).

**Knobs are read-only after the block.** Assigning one (`a = 1`, `w[0] = 1`, `push(w, x)`) is a parse error,
inside nested functions too, until the name is declared again. Frozen knobs must stay the same, and free ones
change only by learning:

```tern
learn fit {
    knob a in -9..10
    frozen b = 1
    must Near(3 * x + 2, 1) on a * x + b for x in [-2, 0, 3]
    minimize abs(a)
}
print(fit.valid, fit.proved, a, b)   # expect: true true 3 1
```

```tern error
learn fit {
    knob a in 0..5
    frozen b = 2
    minimize a
}
b = 3
# error: 'b' is a frozen knob of learn fit: it must stay the same (it can't be assigned)
```

**Proofs (`forall`).** `sym` translates a `forall` clause into a claim about every int x, with the learned
knob values filled in. When the expression after `on` and the spec's arguments are built from `+ - *`, `<< k`
and unary `-` over x, plus anything that does not use x, the claim is a polynomial one, proved by normal forms
(see `import sym` below). If it fails, the counterexample is added to the cases and the block learns again,
counterexample-guided, up to 8 times. A clause `sym` cannot express is tested at the probe points by the
program's own code, so it is either refuted or left open (`proved` unknown):

```tern
learn line {
    knob a in -9..10
    knob b in -9..10
    must Exact(2 * x + 4) on a * x + b forall x in [0]
    minimize abs(a) + abs(b)
}
print(a, b, line.added, line.proved)   # expect: 2 4 1 true
print(line.proofs[0])                  # expect: proved: 2 * x + 4 - (2 * x + 4) normalizes to 0
learn odd {
    knob m in -9..10
    must Exact(6 * x) on abs(x) * m forall x in 0..3
}
print(odd.valid, odd.proved, odd.proofs[0])   # expect: false false refuted at x = -1
```

**Proofs through code: relu, max, `if`, calls.** A clause that uses `max`, `min`, `abs`, `sign`, `<=>` or calls
of the file's top-level functions becomes a piecewise claim (`sym.Holds`): every branch is a case, and the claim
holds when no input reaches a case where the spec fails. The calls go through *twins*: for each function the
clause calls with values that depend on x, the parser makes a copy (at the end of the file, so the functions may
come in any order) that runs the same code on symbolic values. What doesn't depend on x (the knobs, loop
counters, list indexing by them) runs as it is; an `if` on x is allowed in the form `if c { return a } ...
return b` (relu written with `if` works). A twin of a function that is defined more than once, recursive, or uses
x in a loop bound, an index, a `match` or a call for effect gives up, and the claim is tested instead. So does
any call in a `learn` block inside a function (a local could shadow the name). Every proof or refutation of such a
claim is also checked against the clause's own code at `sym.check_points()`, and the code wins where they differ.

Comparisons are about tern's wrapped values, so a case is ruled out by linear facts only where nothing wraps:
`requires` gives the bounds. Without them the max claim below is false, because b - a wraps at a = 1,
b = -INT_MAX:

```tern
fn relu(x) {
    if x > 0 { return x }
    return 0
}
fn layer(w, x) { return w[0] * relu(w[1] * x) + w[2] * relu(w[3] * x) }
learn ab {
    knob w[4]: trit
    must Exact(abs(x)) on layer(w, x) forall x in -3..4
    minimize abs(w[0]) + abs(w[1]) + abs(w[2]) + abs(w[3])
}
print(ab.proved, w, ab.proofs[0])   # expect: true [1, -1, 1, 1] proved: no input reaches any of the 6 cases where it fails
let K = 1000000000000000000
learn mx {
    knob e in -5..6
    must Exact(max(a, b)) on a + relu(b - a) + e forall (a, b) in [(0, 0), (2, 1)] requires -K <= a & a <= K & -K <= b & b <= K
}
print(mx.proved, e)   # expect: true 0
learn wraps {
    knob f in -5..6
    must Exact(max(a, b)) on a + relu(b - a) + f forall (a, b) in [(0, 0), (2, 1)]
}
print(wraps.proved, wraps.proofs[0])   # expect: false refuted at a = 1, b = -6078832729528464400
```

All of this runs when the block runs, in tern (std `sym` and `adapt`), so interpreted and compiled programs prove
the same things. Only the twins are made at parse time, as source.

**Gradients (`by gradient`).** The block's expressions are differentiated at parse time (reverse mode, written
out as code). This covers `+ - *`, `<<` by a knob-free amount, unary `-`, `abs`, `min` and `max` over knobs and
knob-vector elements, with knob-free subexpressions treated as constants. In this mode the miss is the sum of *squared* misses (still 0
exactly when every spec holds). A `must` line contributes miss × `adapt.slope` (the slope of its spec's miss: -1,
0 or +1) times the derivative of its expression, so the gradients are exact integers that say how far each case
is off. The learner (`adapt.descend`) keeps a fixed-point latent value per knob (the knob is the latent rounded,
and the gradient is taken at the rounded knobs: a straight-through estimate, as in ternary training). It moves
the latents by iRprop⁻, where each knob has its own step, growing while its gradient keeps its sign and halving
when it flips. The result is the best rounded point seen by (miss, score), finished by ±1 changes of one or two
knobs, and searched from there by `learn` if it still misses. On the example below it needs 127 evaluations
against 2394 for `by search`; on a 6-knob version, 161 against 14898 (search stalls) and 152886 (`by explore`).
Where rounding dominates, as with features of very different scales (x against x³), the gradient can stall
like the search: `valid` says whether it got there. Specs on lists have no slope (error). A spec argument may not
depend on knobs (error: put the knob-dependent part after `on`).

```tern
# y = w . f for ternary features f (made with w = [7, -3, 12, 5])
let rows = [([1, 0, 1, 0], 19), ([1, 1, 1, 1], 21), ([-1, 0, -1, 1], -14), ([-1, -1, -1, 0], -16), ([0, -1, 0, 1], 8), ([-1, 1, -1, -1], -27), ([1, -1, 0, 0], 10), ([-1, 0, -1, -1], -24)]
learn fitw by gradient {
    knob w[4] in -20..21
    must Exact(r.1) on w[0] * r.0[0] + w[1] * r.0[1] + w[2] * r.0[2] + w[3] * r.0[3] for r in rows
}
print(fitw.valid, w)   # expect: true [7, -3, 12, 5]
```

Through any other code a knob reaches (calls of functions with loops and branches, indexing by computed
values), the gradient is the discrete central difference (f(k + 1) - f(k - 1)) / 2 of that subexpression for each
knob it uses (one-sided at the ends of the knob's range): two more evaluations per knob, so keep such
subexpressions pure.

```tern
fn clip(x) {
    if x > 100 { return 100 }
    return x
}
fn bump(x) {
    if x > 3 { return x * x }
    return 3 * x
}
learn g by gradient {
    knob a in -30..31
    must Exact(64) on clip(bump(a))
}
print(g.valid, a)   # expect: true 8
```

**Annealing (`by anneal`).** Simulated annealing over the knobs (`adapt.anneal`): random one-knob moves, a worse
one taken with probability exp(-Δ / T) as T falls to 0, so it can cross ridges that stop the coordinate search
(several knobs must change together). `temp N` sets the start temperature in the units of the miss and the
objective; without it (0) the learner picks one from the uphill steps it sees at the start. `tries` runs start
from the best program so far, and each run's best is polished by the search, so the result is never worse than
`by search`'s. Integer arithmetic and an internal seeded PRNG: the same knobs interpreted and compiled.

```tern
learn line by anneal {
    knob a in -9..10
    knob b in -9..10
    must Exact(2 * x + 4) on a * x + b for x in [0, 1, 5]
    minimize abs(a) + abs(b)
    tries 2
    seed 3
}
print(line.valid, a, b, line.evals)   # expect: true 2 4 456
```

**Blocks (`by blocks`).** Some knobs only help together: a ReGLU unit l(x) · relu(g(x)) needs both its left and
its gate trits before either one lowers the miss, so single and paired changes stall. `by blocks` re-solves one
block of knobs at a time (every combination of the block's values, at most 6561; the knobs taken in declaration
order, `block N` at a time) and makes the best such move each round, then polishes with the search. `beam N`
keeps the N best points each round instead of one, including points worse than where they came from, for blocks
that only help together (`adapt.learn_blocks`, `adapt.learn_beam`):

```tern
# a lock: 0 only when all three trits are 1; every partial step looks worse
fn lock(w) {
    if w[0] == 1 & w[1] == 1 & w[2] == 1 { return 0 }
    return 10 + abs(w[0]) + abs(w[1]) + abs(w[2])
}
learn s1 {
    knob w[3]: trit
    must Exact(0) on lock(w)
}
learn s2 by blocks {
    knob v[3]: trit
    must Exact(0) on lock(v)
    block 3
}
print(s1.valid, w, s2.valid, v)   # expect: false [0, 0, 0] true [1, 1, 1]
```

### Theorems and loop invariants

`theorem NAME(x, ...) { requires COND ... ensures A == B ... }` (top level) states that every `ensures` equation
holds for **every** 40-trit value of the variables that satisfies the `requires` conditions. It is proved when
the file is parsed, by the interpreter, the compiler and `tern.check` alike: a file with a false or unproved
theorem does not load. The error gives a counterexample, or the reason it could not be decided. Theorems have no
run-time effect.

The prover (written in tern: tern/std/prove.tern, run when the file is parsed) runs the functions an `ensures` calls
**symbolically**. Values are polynomials over
Z/3^40 with tern's wrapping, so equal normal forms mean equal results for every input, overflow included. It
supports:
- int literals and variables, `+ - *`, `<<` by a literal, unary `-`;
- `let`, assignment, `if` / `else` (each side a path), `return`;
- calls of the file's top-level functions (inlined);
- recursion (by induction, below);
- `for` and `while` loops;
- lists of known length: literals, `len`, indexing by a value the prover knows, `push` / `a[i] = v` on a list
  no other variable shares, and `for x in xs`. A `for` loop with constant bounds and no invariants is unrolled.

**Loops** are proved by induction. `invariant COND` at the top of a loop body is checked at run time like an
assert (on every iteration, in both implementations).
- **The state.** What the body assigns becomes unknowns at the top of an iteration. An equation
  `invariant c * v == E` (c not a multiple of 3, so invertible mod 3^40) defines v from them and from the loop
  variable, and every invariant (inequalities included) is a fact there.
- **The proof.** The invariants must hold on entry and again after the body. A `while` loop also needs
  `decreases m` in its body: m is >= 0 at the top of an iteration and smaller after the body, so the loop ends
  (at run time, `decreases` checks m >= 0).
- **After the loop.** It's the same description: at v = hi for `for i in lo..hi` (or the entry state if lo >= hi),
  and with the condition false for `while`.

**Recursion** is proved by induction too. A theorem with `decreases m` (an expression of its variables) may be
about a recursive function f that it calls with exactly its variables, as in `ensures c * f(n) == ...`. Inside
f's body, a recursive call f(a) is replaced by what the theorem says about f(a). That requires the theorem's
`requires` to hold at a, and m at a to be >= 0 and smaller than at the theorem's own variables.

**Reasoning about conditions.** Path conditions and invariants are facts; `&` and `|` combine comparisons
(`requires c == 0 | c == 1` gives two paths). Comparisons of a variable with a constant give intervals: `!=`
tightens an end, an empty interval drops the path, a one-point interval (or one the linear facts close, as
`b <= 0` with `-b <= 0`) substitutes the constant, and a finite one is checked point by point. Linear facts are
decided by Fourier-Motzkin over the integers, and comparisons of two variables give equalities (`a != b` where the
facts force `a == b` drops the path). A comparison is about wrapped values, so a side like `i + 1` counts as the integer i + 1 only
once the facts show it can't wrap (`i < n` gives `i + 1 <= n` because n <= INT_MAX). That's why a loop counter
usually needs `invariant 0 <= i` as well. What can't be shown leaves the path possible, which can make a true
theorem unprovable, never a false one proved.

```tern
fn sum_to(n) {
    let s = 0
    for i in 0..n {
        invariant 2 * s == i * i - i
        s = s + i
    }
    return s
}
fn absdiff(a, b) {
    if a >= b {
        return a - b
    }
    return b - a
}
theorem gauss(n) {
    requires n >= 0
    ensures 2 * sum_to(n) == n * n - n
}
theorem symmetric(a, b) {
    ensures absdiff(a, b) == absdiff(b, a)
}
print(sum_to(100))   # expect: 4950
```

```tern
fn count_up(n) {
    let s = 0
    let i = 0
    while i < n {
        invariant 2 * s == i * i - i
        invariant 0 <= i & i <= n
        decreases n - i
        s = s + i
        i = i + 1
    }
    return s
}
fn tri(n) {
    if n <= 0 {
        return 0
    }
    return n + tri(n - 1)
}
fn total(xs) {
    let s = 0
    for x in xs {
        s = s + x
    }
    return s
}
theorem while_gauss(n) {
    requires n >= 0
    ensures 2 * count_up(n) == n * n - n
}
theorem triangle(n) {
    requires n >= 0
    decreases n
    ensures 2 * tri(n) == n * n + n
}
theorem three(a, b, c) {
    ensures total([a, b, c]) == a + b + c
}
print(count_up(10), tri(10), total([1, 2, 3]))   # expect: 45 55 6
```

```tern error
fn sum_to(n) {
    let s = 0
    for i in 0..n {
        invariant 2 * s == i * i - i
        s = s + i
    }
    return s
}
theorem off_by_one(n) {
    requires n >= 0
    ensures 2 * sum_to(n) == n * n + n
}
# error: theorem off_by_one is false: at n = 1: 2 * sum_to(n) is 0, n * n + n is 2
```

### The compiler and the rule database

With `TERN_RULES=default` (or the path of a file written by `sym.save_rules`), the compiler rewrites int
arithmetic with the rule database between type checking and code generation (tern/std/rulepass.tern, on `sym`;
tern/rules.py finds the int expressions):

- **Nothing is trusted.** Every rule is proved again on loading, and every rewritten expression is proved equal
  to the original (normal forms) before it is used.
- **Cost model.** It is the compiled code's: `*` and `<<` 3, `+ - unary-` 1. So `a * b + a * c` becomes
  `a * (b + c)` and `x * 2` becomes `x + x`, while the balanced-ternary rule x * 3 => x << 1, which `sym`
  prefers, changes nothing here.
- **Effects are kept.** Pattern variables only stand for pure subexpressions (literals, variables, arithmetic),
  so `g(a) * 0` keeps its call.
- **Only int code.** An expression is rewritten only when it is int in every instance of its function (a
  function also used on floats is left alone).

`TERN_RULES_REPORT=1` prints each rewrite. Output is identical by construction.

**Measured, not trusted.** With `TERN_RULES_MEASURE=1` the cost model only proposes. Each rewrite is timed
against its original by a generated native benchmark (`rules.bench_source`: both evaluated on the same varying
inputs, alternating, best of 5). It is kept only when it takes at most 97% of the original's time. Timings are
cached per machine. Where native code can't be built, measured rewrites are not applied.

### Choosing how a whole program runs (`tern.tune`, `tern.run`)

```sh
uv run python -m tern.tune prog.tern [--runs 3] [-- args]   # measure every configuration, write prog.tune.json
uv run python -m tern.run prog.tern [-- args]               # run it the way prog.tune.json chose
```

`tern.tune` runs the program on the given arguments in every configuration available on the machine:
- the interpreter, and native code (clang on Apple Silicon);
- natively, without the rewrite pass, with it (`default`), or with measured rewrites;
- for a program with `auto` loops, each forced backend (`seq` / `cpu` / `gpu`) besides the per-loop choice.

The interpreter's output is the reference, and a configuration whose output differs is rejected. The fastest
accepted one is chosen. `prog.tune.json` records the evidence: the source's sha256, the arguments, the machine,
each configuration's times and verdict, and the choice. `tern.run` replays the choice without measuring, and
runs the interpreter (with a note) when there is no record, the source changed, or native code can't be built.

### Symbolic expressions, proofs and a rule database (`import sym`)

`sym` (`tern/std/sym.tern`) represents integer programs as data: `type Expr = V(int) | C(int) | Add(Expr, Expr)
| Sub(Expr, Expr) | Mul(Expr, Expr) | Neg(Expr) | Shl(Expr, int)`. `V(i)` is variable i (shown x, y, z, v3,
...) and `Shl(e, k)` is `e << k`, which is e·3^k.

- **Normal forms.** tern's `+ - * <<` wrap to 40 trits: they are the ring operations of Z/3^40. So an Expr is a
  polynomial over Z/3^40, and `nf(e)` (a `Poly`, `show_poly`) is its canonical form, computed with the same
  wrapping. Equal normal forms mean equal results for every input, overflow included. Other functions:
  `eval(e, env)`, `compile(e)` (a function of `[x, y, ...]`), `show`, `cost`, `size`, `fold` (constant
  folding), `simplify` and `equiv(a, b)` (logic).
- **Claims and proofs.** The claims are `Equal(a, b)`, `Close(a, b, tol)`, `Between(e, lo, hi)`,
  `SignIs(e, t)` and `Holds(req, c)` (piecewise, below). `prove(claim, nvars)` returns `Proved(why)`,
  `Refuted(env)` (a counterexample, searched at `probe_points(nvars)`, made of `probes()`: small ints, powers of 3
  and the wrap boundary) or `Unproved(why)`, and `verdict(p)` turns that into logic.
- **Rule database.** `rules_new()`, `default_rules()`. `add_rule(db, name, lhs, rhs)` admits a rule (V(i) are
  pattern variables) only if it is proved, i.e. lhs and rhs have the same normal form, and records refusals in
  `db.rejected`. `optimize(db, e)` rewrites with cost-lowering rules, innermost first, then **proves the result
  equal to the input end to end**, so the rules are not trusted; it returns an `Optimized { expr, before, after,
  applied, proof }`. `optimize_with(db, e, cost_fn)` uses another cost model (any `fn(Expr) -> int`, lower is
  better; examples/wire/wire_opt.tern counts the layers and trit weights of the net wire builds). `discover(db, nvars, consts, ops)` enumerates small expressions, groups them by normal form
  and adds the proved rules that make them cheaper. `save_rules(db, path)` / `load_rules(db, path)` persist the
  database, and loading proves every rule again.
- **Piecewise claims.** `type Pw = Lin(Expr) | PAdd | PSub | PMul | PNeg | PShl | PIf(Cond, Pw, Pw) | PBad(str)`
  and `type Cond = Cmp(op, Pw, Pw, k) | CAnd | COr | CNot` (Cmp: a - b op k as integers, of the values tern
  computes). Helpers `pvar(i)`, `lift(c)`, `pmax`, `pmin`, `pabs`, `prelu`, `psign`, `pcmp3`, `cmp(op, a, b)` and
  the specs' conditions `c_exact`, `c_near`, `c_within`, `c_sign`, `c_one_of`. `holds(req, c)` is the claim
  `Holds(req, c)` simplified: c wherever req. `prove` splits it into cases (paths through the PIf and the
  comparisons) and rules out every case where req holds and c fails: by constants, by == / != of normal forms,
  and by linear facts over the integers (Fourier-Motzkin over rationals) from comparisons whose sides are linear
  and can't wrap, given the bounds the case puts on each variable. What can't be shown leaves the case open, never
  proved; then counterexamples are searched at `probe_points(n)` (for two or three variables these include the
  wrap values ±INT_MAX).
- **Derivatives.** `diff(e, i)` and `gradient(e, nvars)` are exact and symbolic.

```tern
import sym
let x = sym.V(0)
let e = sym.Add(sym.Mul(sym.Add(x, sym.C(0)), sym.C(3)), sym.C(2))
let o = sym.optimize(sym.default_rules(), e)
print(sym.show(o.expr), o.before, o.after, sym.verdict(o.proof))   # expect: (x << 1) + 2 6 2 true
let o2 = sym.optimize_with(sym.default_rules(), e, sym.size)   # cost: the number of operators
print(sym.show(o2.expr), o2.before, o2.after, sym.verdict(o2.proof))   # expect: x * 3 + 2 3 2 true
print(sym.show_poly(sym.nf(sym.Mul(sym.Add(x, sym.C(1)), sym.Sub(x, sym.C(1))))))   # expect: x^2 - 1
print(sym.prove(sym.Equal(sym.Mul(x, sym.C(2)), sym.Shl(x, 1)), 1))   # expect: Refuted([1])
let db = sym.rules_new()
print(sym.add_rule(db, "bogus", sym.Mul(x, sym.C(2)), sym.Shl(x, 1)), len(db.rules))   # expect: Err("rule bogus: x * 2 != x << 1 at x = 1") 0
print(sym.show(sym.diff(sym.Mul(sym.Mul(x, x), x), 0)))   # expect: 3 * x * x
```


## 35. Superposition (`sup fn`, `sup f(...)`)

A **superposition** `&{a, b, c}` is several values at once. A function applied to it runs once for all of them, as
an Interaction Calculus net (docs/ic.md): the work the branches share is done once, and duplicating a value or a
function copies it lazily, node by node. A `sup fn` is an ordinary function that can also be called superposed:

```tern
sup fn collatz(n) {
    if n == 1 { return 0 }
    if n % 2 == 0 { return 1 + collatz(n / 2) }
    return 1 + collatz(3 * n + 1)
}
print(collatz(27))                       # expect: 111
print(sup collatz(&{6, 7, 27}))          # expect: [8, 16, 111]
print(sup collatz(&{1..6}))              # expect: [0, 1, 7, 2, 5]
```

`sup f(args)` is a `list[int]`: the result for every combination of the arguments' values (`&{a, b, ...}`, a range
`&{lo..hi}` (half-open), or one value), the last argument fastest. A superposition inside a function's body is a
choice the function makes: the list then holds every branch, left to right. Each `&{...}` in a body is one choice
however often it runs (every recursive call takes the same branch); different `&{...}` choose independently:

```tern
sup fn pick(a, b) { return &{a + b, a - b, a * b} }
print(sup pick(&{1, 2}, 10))             # expect: [11, -9, 10, 12, -8, 20]

sup fn twice(x) { return &{1, 2} * 10 + &{1, 2} + x }
print(sup twice(100))                    # expect: [111, 112, 121, 122]

# one &{...} is one choice: the three calls of step take the same branch (+ + +, - - -, * * *)
sup fn step(x, k) { return &{x + k, x - k, x * k} }
sup fn same(x) { return step(step(step(x, 3), 5), 2) }
print(sup same(2))                       # expect: [12, -8, 60]
```

For independent choices, superpose arguments. A search over the 27 ways to put + - * between 2, 3, 5 and 2 (op
code 0, 1, 2 per step), in one reduction, row-major: the first is + + + (12), the last * * * (60), and r[19] is
`* + -` (2 * 3 + 5 - 2 = 9):

```tern
sup fn op(c, x, k) {
    if c == 0 { return x + k }
    if c == 1 { return x - k }
    return x * k
}
sup fn prog(a, b, c) { return op(c, op(b, op(a, 2, 3), 5), 2) }
let r = sup prog(&{0..3}, &{0..3}, &{0..3})
print(len(r), r[0], r[26], r[19])         # expect: 27 12 60 9
```

`sup find f(args)` is the search form: a `list[list[int]]` of the argument values for which `f` gives something
other than 0, row-major. The leaves that are 0 are dropped inside the reducer, so a search pays for its misses only
in interactions:

```tern
sup fn op(c, x, k) {
    if c == 0 { return x + k }
    if c == 1 { return x - k }
    return x * k
}
sup fn makes64(a, b, c, d) { return op(d, op(c, op(b, op(a, 2, 3), 5), 2), 4) == 64 }
print(sup find makes64(&{0..3}, &{0..3}, &{0..3}, &{0..3}))   # expect: [[2, 2, 2, 0]]
```

`sup gpu f(...)` (and `sup gpu find`) reduces on the GPU (`tern/std/ic_gpu.tern`; the interpreter simulates its
kernels); the results are the same. On the CPU there are two ways a call runs, with the same results:
- **Lanes,** for a sup fn that is not recursive, holds no `&{...}` and divides only by nonzero literals (the same holds
  for every sup fn it calls). Its lanes version, generated at parse time, is ordinary compiled tern over lane values:
  one int per combination of the superposed arguments the value depends on. Work shared by many combinations is done
  once, and the operations run fused in C (`ic_lane_run`: a program of lane nodes evaluated when a value is
  needed, if / else chains in one pass). An `if` whose condition differs between lanes computes both
  arms and picks per lane.
  Above 4 million combinations (or with `sup.force_mode(1)` after `import sup`, or `TERN_SUP_MDD=1`) the lanes run
  on decision diagrams instead (`ic_mdd_run`): equal intermediate values share one node, so a search whose states are
  bounded costs about its depth times its distinct states, not its number of combinations. `sup find` then visits
  only the paths to hits (docs/ic.md "Sharing by value").
- **The net,** for everything else: the Interaction Calculus reducer in C (`ic_reduce_native`).

`sup net f(...)` forces the net. A sup fn is also an ordinary function, called as usual, unless it (or a sup fn it calls) holds a
`&{...}`: that has no single value, and calling it without `sup` is an error that says so:

```tern error
sup fn coin() { return &{0, 1} }
print(coin())
# error: coin() superposes (&{...} in its body or a callee's): call it as sup coin(...)
```

**Enums and functions.** A sup fn may also take and return enums (a `type` whose constructors have no fields) and
functions, with `match` on enums, nested `fn`s (closures) and calls of function values. Annotate the parameters and
the result that aren't ints. A superposed argument can then be a set of constructors or of sup fns; a superposed
call's result is a list of enum values; `sup find` returns, for an enum or function argument, its position in its
`&{...}`. These calls run as Interaction Calculus nets, where duplicating a function shares its work: iterating a
permutation 2^n times costs interactions linear in n (docs/ic.md "Enums and functions"):

```tern
type T3 = A | B | C
sup fn turn(t: T3) -> T3 { return match t { A => B, B => C, C => A } }
sup fn swap(t: T3) -> T3 { return match t { A => B, B => A, C => C } }
sup fn double(f: fn(T3) -> T3) -> fn(T3) -> T3 {
    fn g(x: T3) -> T3 { return f(f(x)) }
    return g
}
sup fn pow2(f: fn(T3) -> T3, n) -> fn(T3) -> T3 {
    if n == 0 { return f }
    return pow2(double(f), n - 1)
}
sup fn iterate(f: fn(T3) -> T3, n, x: T3) -> T3 {   # f applied 2^n times to x
    let h = pow2(f, n)
    return h(x)
}
print(sup turn(&{A, B, C}))                       # expect: [B, C, A]
print(sup iterate(&{turn, swap}, 64, &{A, C}))    # expect: [B, A, A, C]
```

`sup find` needs an int result: for an enum, write the test as a predicate.

**Tables.** A sup fn can read a top-level `list[int]` by index, `T[i]`: a lookup table filled at run time (from a
memory's reads, a graph, a transition function). Such calls run as lanes only (no recursion, no `&{...}`, no enums or
function values, divisions by nonzero literals; not `sup gpu` or `sup net`). The table is read when the call starts,
and each read is one gather: on decision diagrams a lookup per distinct index, so a chain of reads keeps one node per
distinct entity reached. Every lane's index must be in range, the arm an `if` doesn't take included (lanes compute
both arms): `if i < len` doesn't guard a read. Searching the relation paths of a graph (docs/ic.md "Tables"):

```tern
let NEXT = [1, 2, 0, 2, 0, 1, 0, 1, 2]          # NEXT[e * 3 + r]: entity e's neighbour by relation r
sup fn hop(e, r) { return NEXT[e * 3 + r] }
sup fn hit(a, b, c) { return hop(hop(hop(0, a), b), c) == 2 }
print(hop(1, 2))                                # expect: 1
let paths = sup find hit(&{0..3}, &{0..3}, &{0..3})
print(len(paths), paths[0])                     # expect: 9 [0, 0, 2]
```

**The superposable subset.** A sup fn takes ints and returns an int (or enums and functions, above). Its body may use `let`, assignment, `if` /
`else` (any nesting, every path ending in `return`), int literals, `true` / `false` (1 / 0), `+ - * / %`
(tern's rounding), comparisons (1 / 0), `&& || & |` (lazily: `n != 0 && 10 / n > 1` never divides by 0), unary
`-`, calls of the same file's sup fns (recursion included) and `&{...}`; with enums and functions also `match` (by
constructors and `_`, one expression per arm), constructors, nested `fn`s and calls of function values. No loops
(write recursion), lists, strings or other calls:

```tern error
sup fn total(n) {
    let s = 0
    while n > 0 { s = s + n; n = n - 1 }
    return s
}
# error: sup fn total: only let, assignment, if / else, nested fn and return are allowed here (loops: write recursion)
```

```tern error
print(&{1, 2})
# error: a superposition &{...} is only allowed in a sup fn's body or a sup call's arguments (sup f(&{1, 2}))
```

**Lowering.** Everything is rewritten at parse time (tern/sup.py), so the interpreter and the compilers run the
same code. A sup fn becomes Interaction Calculus definitions: parameters and lets are lambdas, a variable used
twice is duplicated, `if` / `else` (and `&&` / `||`) is a switch whose branches are lifted into definitions of
their own and referenced lazily, so the branch not taken is erased before it expands. `sup f(...)` becomes a call
of the std module sup with the file's definitions as a string. A runtime error in the net (a division by zero, no
normal form within 10^8 interactions) stops the program (`sup f: ...`). On the GPU, numbers must stay in tern's
int range (`gpu_fail(1)` / `gpu_fail(2)` instead of wrapping) and a division by zero is `gpu_fail(4)`.
