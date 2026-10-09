# tern language reference

tern is a small, statically checkable, ternary-native language: integers are 40-trit
**balanced ternary**, single digits (`trit`) and three-valued truth (`logic`: true / unknown /
false) are first-class, and there are packed trit vectors and ternary-weight model kernels.
There are two implementations with the same semantics:

```sh
uv run python -m tern prog.tern                     # tree-walking interpreter (dynamic checks)
uv run python -m tern.compiler prog.tern --run      # ARM64 native compiler (static types, Apple Silicon)
uv run python -m tern.check prog.tern               # parse + type-check only, with fix hints
uv run python -m tern.check prog.tern --json        # same, as JSON for tools / agents
```

Write programs that run in **both**: the compiler is stricter (static types) and the interpreter
gives better runtime error positions. `tern.check` runs the compiler's type checker without
building anything and prints each error with the source line, a caret and a fix hint.

This file is executable documentation: every ` ```tern ` block is run by `tests/test_docs.py`
in the interpreter and compiled, and `# expect: ...` comments are the exact output lines.

---------------------------------------------------------------------------------------------

## 1. Pitfalls — read this first

Most mistakes come from assuming tern behaves like Python, C or Rust. It doesn't, here:

1. **Comments are `#`**, not `//` (`//` is two division operators: "unexpected '/'").
2. **One statement per line, and no line continuation.** An expression, argument list or list
   literal cannot span lines: `f(1,⏎ 2)` and `let x = 1 +⏎ 2` are errors ("unexpected
   'newline'"). Only `{ }` blocks, `match` arms, record literals / patterns and `type`
   declarations span lines. `;` separates statements on one
   line. `else` must be on the same line as the closing `}`: `} else {`.
3. **`if` / `while` need a `logic` value** (`true`/`false`), never an int, trit, list or str.
   No truthiness: write `n != 0`, `len(l) > 0`. A condition that is `unknown` is a runtime
   error; handle it with `match`.
4. **`a <=> b` returns a trit** (`'-'`, `'0'`, `'+'`: less / equal / greater), not a number and
   not a truth value. Use it with `match`; for a condition use `<`, `==`, etc.
5. **Logic operators are `&` `|` `-`** (AND / OR / NOT). There is no `&&`, `||`, `!`, `not`,
   `and`, `or`. `&` and `|` **do not short-circuit**: both sides are always evaluated, so
   `i < len(l) & l[i] > 0` fails when `i == len(l)`. Nest `if`s instead.
6. **Integer `/` rounds to nearest** (ties toward zero), not toward zero or down: `7 / 2 == 3`,
   `8 / 3 == 3`, `-7 / 2 == -3`, `5 / 3 == 2`. **`%` is balanced**: the remainder can be
   negative, `|a % b| <= |b|/2`: `8 % 3 == -1`, `5 % 2 == 1`, `7 % 4 == -1`. Test divisibility
   with `a % b == 0` (always correct); never test `a % 2 == 1` (odd numbers give `1` or `-1`;
   write `a % 2 != 0`). See the idioms for floor division / non-negative modulo.
7. **Ints are 40 trits and wrap silently**: range ±6078832729528464400 (`INT_MAX`), about
   ±6.08e18 (a bit below i64). `INT_MAX + 1 == -INT_MAX`. Factorials overflow at 21!.
   A literal larger than `INT_MAX` is an error ("integer literal ... is out of range").
8. **No implicit numeric conversion.** `1 + 1.5`, `1 == 1.0`, `rational(1, 2) + 1` are type
   errors. Convert explicitly: `float(n)`, `int(x)` (rounds to nearest, ties to even),
   `rational(n)`, `decimal(n)`, `tfloat(n)`. Float literals need digits on both sides of the
   dot (`1.0`, `0.5`, not `1.` or `.5`) and **have no exponent**: `1e5` / `1.5e-3` are errors;
   write `100000.0` or `1.5 / 1000.0`.
9. **No `+=`.** `x += 1` doesn't exist; write `x = x + 1`. Element assignment `a[i] = v` works
   on lists, `ints` and `floats` vectors (bounds-checked like reads), not on tvecs or strings.
10. **Strings are bytes.** `+` concatenates and `==` / `<` compare, but `len(s)` and `s[i]` count
    UTF-8 **bytes** (`s[i]` is an int 0..255), and `substr` offsets must fall on character
    boundaries. Escapes are `\n \t \r \\ \"`. `str(x)` gives the text `print` would write;
    `format("{} = {}", a, b)` formats. See tern/README.md "Standard library".
11. **The compiler cannot `print` a list** (or a function, or `()`): loop and print elements.
    `print(len(l), l[0])` is fine.
12. **No lambdas or string/float `match` patterns.** Use nested `fn` for closures. Loops:
    `while`, `for i in lo..hi` (half-open, ints only), `for x in xs` (lists, ints, floats,
    tvec, str bytes; `for (a, b) in pairs` destructures), with `break` / `continue` (§7).
    There is no `enumerate`: loop over `0..len(xs)` and index. Records, sum types and tuples
    exist (section 17); records are immutable: no `p.x = v`, write `P { x: v, ..p }`.
13. **A function returns only via `return expr`.** The last expression is *not* returned
    (`fn f(x) { x * 2 }` returns `()`), and `return` followed by a newline returns nothing.
    A function with `return expr` must not reach the end of its body (a runtime error at the
    call: "f() reached the end of its body without `return`...").
14. **Define top-level functions before the code that calls them runs** (the interpreter binds
    a function when its `fn` statement executes; the compiler is more lenient). Functions may
    call functions defined later in the file as long as the call happens after both `fn`s ran.
15. **`match` must be exhaustive**: on trits cover `'-' '0' '+'`, on logic cover `true false
    unknown`, on ints always add `_`, on sum types cover every constructor. Arms with a guard
    (`p if cond =>`) don't count toward coverage. In patterns an **uppercase name is a
    constructor** (`None`, `Circle(r)`) and a lowercase name binds a variable.
16. **Lists are homogeneous** in compiled code (`[1, "a"]` is a type error) and are shared
    references: `let b = a; push(b, 4)` also changes `a`.
17. **Variables are block scoped**: a `let` inside `{ }` is gone after the `}`. Declare before
    the `if` / `while` and assign inside.
18. **Every variable has one type** in compiled code (`let x = 1` then `x = 1.5` is an error;
    a new `let x = 1.5` shadowing it is fine).
19. **A missing value is `None`** (`Option`, section 17), not `unknown` (that is the logic
    value) and not `0` / `""`. **Maps and sets are builtins** (`map_new`, `map_set`, `map_get` →
    Option, section 19), with no `{...}` literal and no `m[k]`. Float math (`sqrt exp log sin cos pow floor ...`), strings, files,
    args, random numbers and time are in the standard library (tern/README.md).
20. **Runtime errors can't be caught.** There is no try / catch: an expected failure is a value.
    `parse_int(s)` stops the program on bad input; `try_parse_int(s)` returns a `Result`
    (`Ok(n)` / `Err(message)`), and `x?` passes an `Err` / `None` up to the caller. `?` works only
    inside a function whose `return`s give the same kind (a `Result` with the **same error
    type**, or an `Option`); there is no automatic error conversion: write `map_err(r, f)?`, and
    `ok_or(o, err)?` to use an Option in a Result function. Section 19.
21. **Sorting, list utilities, `Deque`, `Heap` and asserts are prelude functions** (section 21).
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
print("sum of evens:", total)     # expect: sum of evens: 30
print(7 / 2, 8 % 3, true & unknown)   # expect: 3 -1 unknown
```

## 3. Lexical syntax

- **Comments**: `#` to end of line.
- **Newlines end statements**; `;` also separates statements. Blank lines are fine.
- **Identifiers**: `[A-Za-z][A-Za-z0-9_]*`, or `_` followed by a letter/digit. A lone `_` is the
  wildcard pattern.
- **Keywords**: `let fn return if else while match rot true false unknown`. `type` (at the
  start of a top-level statement) declares a type but is otherwise an ordinary name.
- **Int literals**: decimal digits `42`, or balanced ternary `0t` followed by `+ - 0`, most
  significant first: `0t+-0+` = 19, `0t-` = -1, `0t0` = 0. There are no negative literals; `-5`
  is unary minus applied to `5`. No hex, no `_` separators.
- **Float literals**: `digits.digits` only (`3.0`, `0.25`). No exponent, no leading/trailing dot.
- **Trit literals**: `'-'`, `'0'`, `'+'` (single quotes, exactly one of these characters).
- **Logic literals**: `true`, `unknown`, `false`.
- **String literals**: `"..."` with no escapes; cannot contain `"`.
- **Operators**: `<=> => == != <= >= << >> + - * / % & | < > = ( ) { } [ ] , ; . _ ?`.

## 4. Grammar

```text
program    = { statement (NEWLINE | ";") } ;
statement  = "let" NAME [ ":" ty ] "=" expr
           | NAME "=" expr                      (assign an existing variable)
           | "fn" NAME [ "[" NAME { "," NAME } "]" ] "(" [ param { "," param } ] ")" [ "->" ty ] block
           | "return" [ expr ]
           | if
           | "while" expr block
           | "for" (NAME | "_" | "(" pattern "," pattern { "," pattern } ")") "in" expr [ ".." expr ] block
           | "break" | "continue"                (inside a while / for body)
           | ["gpu"] "parallel" "for" NAME "in" expr ".." expr block
           | expr ;                              (e.g. a call)
if         = "if" expr block [ "else" ( if | block ) ] ;    ("else" on the line of "}")
block      = "{" { statement (NEWLINE | ";") } "}" ;
expr       = or ;
or         = and { "|" and } ;
and        = cmp { "&" cmp } ;
cmp        = sum [ ("<" | "<=" | ">" | ">=" | "==" | "!=" | "<=>") sum ] ;   (no chaining)
sum        = prod { ("+" | "-") prod } ;
prod       = shift { ("*" | "/" | "%") shift } ;
shift      = unary { ("<<" | ">>") unary } ;
unary      = ("-" | "rot") unary | postfix ;
postfix    = primary { "(" [ args ] ")" | "[" expr "]" | "." NAME | "?" } ;
primary    = INT | FLOAT | STRING | TRIT | "true" | "false" | "unknown" | NAME
           | "(" expr ")" | "[" [ args ] "]" | match | reduction ;
reduction  = ["gpu"] "parallel" ("sum" | "min" | "max" | "all" | "any") NAME "in" expr ".." expr block ;
args       = expr { "," expr } ;                (all on one line)
match      = "match" expr "{" arm { ("," | NEWLINE) arm } [","] "}" ;
arm        = pattern [ "if" expr ] "=>" ( expr | block | "break" | "continue" ) ;
pattern    = TRIT | "true" | "false" | "unknown" | ["-"] INT | "_"
           | NAME                                (lowercase: binds)
           | CTOR [ "(" pattern { "," pattern } ")" ]
           | TYPE "{" [ field_pat { "," field_pat } ] [ ".." ] "}"
           | "(" pattern "," pattern { "," pattern } ")" ;
field_pat  = NAME [ ":" pattern ] ;
typedecl   = "type" TYPE [ "[" NAME { "," NAME } "]" ] "="
             ( "{" NAME ":" ty { "," NAME ":" ty } "}" | [ "|" ] variant { "|" variant } ) ;
variant    = CTOR [ "(" ty { "," ty } ")" ] ;
ty         = NAME [ "." NAME ] [ "[" ty { "," ty } "]" ] | "_"
           | "(" ty "," ty { "," ty } ")" | "fn" "(" [ ty { "," ty } ] ")" "->" ty ;
param      = NAME [ ":" ty ] ;                  (annotations: section 18)

Also: "let" pattern [ ":" ty ] "=" expr (irrefutable), TYPE "{" NAME ":" expr { "," ... } [ ".." expr ] "}"
(record literal), "(" expr "," expr { "," expr } ")" (tuple), postfix "." INT (tuple index).
```

Precedence, loosest to tightest: `|`, `&`, comparisons, `+ -`, `* / %`, `<< >>`, unary `-` /
`rot`, then call / index / field / `?` (so `-f(x)?` is `-(f(x)?)`). So `a < b & c < d` means `(a < b) & (c < d)`, and
`x & 1 == 0` means `x & (1 == 0)` (a type error): parenthesize.

`if` / `while` are statements, not expressions (`let y = if ...` is an error); `match` is an
expression and a `{ }` block used as a match arm evaluates to its last statement.

## 5. Types

| type | literals / constructors | printed as | notes |
|---|---|---|---|
| `int` | `42`, `0t+-0+` | `42` | 40-trit balanced, wraps symmetrically at ±`INT_MAX` |
| `trit` | `'-'` `'0'` `'+'` | `'+'` (with quotes) | a balanced digit or an ordering; from `sign`, `<=>`, `v[i]` |
| `logic` | `true` `unknown` `false` | `true` | Kleene truth; comparisons return it, `if`/`while` take it |
| `float` | `1.5` | `1.5`, `1e+20` | IEEE f64, printed like Python `repr` |
| `tfloat` | `tfloat(x)` | `0t0.+ (~0.333333333333)` | 40-trit ternary mantissa × 3^e |
| `rational` | `rational(a, b)`, `rational(x)` | `-3/2` | exact, always reduced |
| `decimal` | `decimal(x)` | `3.305` | 28 significant digits, round-half-even |
| `str` | `"text"` | `text` | opaque: print / paths only |
| `list[T]` | `[1, 2]`, `[]` | `[1, 2]` (interpreter only) | homogeneous, mutable by `push`, reference semantics |
| `map[K, V]`, `set[K]` | `map_new()`, `map_of([(k, v)])`, `set_of([k])` | `{"a": 1}` (interpreter only) | hash tables in insertion order, reference semantics (§18) |
| `fn` | `fn name(...) { }` | — | first-class closures, generic |
| `tvec` | `tvec([...])`, `tvec_of(n)` | `<tvec 3:+0->` | packed immutable trit vector |
| `trits`, `ints`, `floats` | from model builtins | — | packed trit matrix, int vector, float vector |
| records | `load_model`, `quantize`, ... | — | fields with `.name`; only builtins create them |
| `()` (unit) | a call to a function with no `return` value | `()` | can't be printed in compiled code |

Types are inferred (compiler) or checked at run time (interpreter); optional annotations
(`let x: int = ...`, `fn f(xs: list[str]) -> int`) document them and sharpen errors (section 18).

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

| operator | int | float | trit | logic | tfloat / rational / decimal | tvec |
|---|---|---|---|---|---|---|
| `+ - *` | wrap to 40 trits | IEEE | error | error | correctly rounded (rational exact) | error |
| `/` | round to nearest, ties toward 0 | IEEE | error | error | correctly rounded | error |
| `%` | balanced remainder `a - b*(a/b)` | error | error | error | error | error |
| `<< k`, `>> k` | ×3^k (wraps); ÷3^k rounded to nearest | error | error | error | error | error |
| unary `-` | negate | negate | negate | NOT | negate | negate each |
| `rot` | each trit `-`→`0`→`+`→`-` | error | rotate | error | error | each |
| `&` / `\|` | min / max of each of the 40 trits | error | min / max | AND / OR | error | each |
| `< <= > >=` | logic | logic | logic (`'-' < '0' < '+'`) | **error** | logic | error |
| `== !=` | logic | logic | logic | logic (`unknown == unknown` is true) | logic | logic (same length) |
| `<=>` | trit | trit | trit | **error** | trit | error |

Both operands must have the same type (no int/float mixing). Division by zero is a runtime
error for every type except `float`, which follows IEEE 754: `1.0 / 0.0` is `inf`, `-1.0 / 0.0`
is `-inf`, `0.0 / 0.0` is `nan` (`int()` of those is an error).

```tern
let z = 0.0
print(1.0 / z, -1.0 / z, 0.0 / z)   # expect: inf -inf nan
```
Kleene logic: `false < unknown < true`; `&` is min, `|` is max, `-` swaps true/false.

```tern
print(7 / 2, -7 / 2, 8 / 3, 5 / 2, 10 / 4)   # expect: 3 -3 3 2 2
print(7 % 3, 8 % 3, 7 % 4, -7 % 2, 5 % -3)   # expect: 1 -1 -1 -1 -1
print(100 >> 2, 104 >> 2, 1 << 3)            # expect: 11 12 27
print(5 & 3, 5 | 3, rot '-', rot '+')        # expect: -4 12 '0' '-'
print(true & unknown, false | unknown, -unknown, -true)   # expect: unknown unknown unknown false
print(INT_MAX + 1 == -INT_MAX)               # expect: true
print(0.1 + 0.2, 1.0 / 3.0, float(7) / 2.0)  # expect: 0.30000000000000004 0.3333333333333333 3.5
```

## 7. Statements and control flow

- `let name = expr` binds a new variable in the current block (shadowing is allowed).
- `name = expr` assigns to the nearest existing binding (globals included, also from inside
  functions); assigning an undeclared name is "undefined name".
- `if cond { } else if cond { } else { }` — `cond` must be logic `true`/`false`.
- `while cond { }` — `cond` is tested before every iteration.
- `for i in lo..hi { }`, `for x in collection { }`, `break`, `continue`: see below.
- `return expr` / `return` — only inside a function. A function that has a `return expr` must
  return on every path: reaching the end of its body is a runtime error, reported at the call.
- An expression statement (usually a call) is evaluated and discarded.

```tern
fn first_negative(l) {
    let i = 0
    while i < len(l) {
        if l[i] < 0 { return i }
        i = i + 1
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
```

### for loops, break and continue

- `for i in lo..hi { body }` runs body for i = lo, lo+1, ..., hi-1 (half-open; empty when
  `lo >= hi`, there are no backwards ranges). `lo` and `hi` must be ints and are evaluated
  once, before the first iteration (`lo` first): changing a variable used in `hi` inside the
  body does not change the number of iterations.
- `for x in c { body }` iterates a list, `ints`, `floats` (x is a float), `tvec` (x is a
  trit) or `str` (x is a byte, an int 0..255, as `s[i]`). `c` is evaluated once and its
  **length is taken when the loop starts**: elements `push`ed during the loop are not visited.
  Element k is read when iteration k starts, so `xs[j] = v` on a later element is seen.
- The loop variable is a new binding in every iteration (like a `let` in the body): a closure
  created in the body captures that iteration's value, and assigning the variable changes
  only the current iteration (the next one still gets the next element). `for _ in ...`
  ignores the value.
- `for (a, b) in pairs { }` destructures each element with a tuple pattern (section 17), as
  `let (a, b) = element` at the top of the body.
- `break` leaves the innermost enclosing `while` / `for`; `continue` goes to its next
  iteration (for `while`, the condition is tested again). They are statements: they may sit
  at any depth of `if`, blocks and `match` arms (`_ => break` is short for
  `_ => { break }`) inside the loop body, where the match is a statement or the whole value of
  a `let` / assignment / `return`, but not inside other expressions (`f(match ... { _ => {
  break } })` is an error). They cannot leave a function (a `break` in a nested `fn` does not
  reach a loop around its call), and they are errors directly in a `parallel for` / reduction
  body (a sequential loop inside one may use them).
- `for`, `in`, `break` and `continue` are not reserved words: `for` starts a loop only in the
  form `for NAME in`, and `break` / `continue` only as a whole statement, so existing variables
  with these names keep working (better avoided).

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

### Data-parallel loops and reductions

`parallel for i in lo..hi { body }` (statement) and `parallel OP i in lo..hi { body }` with OP
one of `sum min max all any` (expression) mean exactly the sequential loop over lo <= i < hi;
compiled code runs them on all CPU cores, and with a `gpu` prefix on the Apple GPU. The body
may read outside variables, declare scalar locals, write outside arrays only as `a[i] = v` (not
in a reduction), and call pure builtins and *parallel-safe* top-level functions: ones that use
only their parameters and locals, write nothing outside, don't print / push / build lists, and
call only such functions (recursion: CPU only). A reduction's body ends with the iteration's
value; a reduction may be nested inside a parallel body (it runs sequentially there).

- `sum`: ints or trits → int, wrapping like `+` (exact in any order, so parallel = sequential).
  Empty range: 0. `min` / `max`: ints or trits; empty range is an error. `all` / `any`: logic,
  Kleene and / or of every iteration (no short circuit); empty: true / false. No floats.
- `parallel`, `gpu`, `for`, `in` and the op names stay ordinary names elsewhere.
  Full rules: `tern/README.md` ("Data-parallel loops"), `tern/parallel.py`.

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
print(parallel sum i in 0..2 { INT_MAX })                  # expect: -1
```

```tern error
let k = 2
fn f(x) { return x + k }
print(parallel sum i in 0..3 { f(i) })
# error: f() reads 'k' from outside it
```

## 8. match

`match subject { pattern => value, ... }` is an expression. Arms are separated by `,` or
newlines; an arm body is an expression or a `{ }` block (its value is its last statement).
Patterns: trit literals, logic literals, integer literals (optionally negative), `_`; and
variables, constructors, tuples, records and guards (section 17).
Exhaustiveness is checked before the program runs: trit and logic matches must cover all three values or
have `_`; int matches must have `_`. Patterns of different kinds can't be mixed.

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

## 9. Functions, closures, generics

`fn name(params) { body }` defines a function. Functions are values (pass them, store them in
lists, return them) and close over variables by reference. There are no anonymous functions:
define a nested `fn` and use its name. Calls must pass exactly the declared number of arguments
(the compiler allows at most 8 for nested functions and function values).

The compiler infers a type for every function and **generalizes** it, so one function can be
used at several types (`fn id(x) { return x }` works on ints and strings in one program); each
use is compiled to specialized code. A function parameter itself is monomorphic: inside
`fn f(g) { ... }`, `g` has one type.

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

Recursion and mutual recursion work (`fn is_even(n)` calling `is_odd` defined after it), as
long as the calls run after both `fn` statements. Parameters and results can be annotated
(`fn f[a](x: a, n: int) -> list[a]`, section 18); inference does the work either way.

## 10. Lists and strings

- `[a, b, c]` — elements must share one type (compiled). `[]` gets its type from later use.
- `l[i]` — `0 <= i < len(l)`; negative or out-of-range indices are a runtime error.
- `len(l)`, `push(l, v)` (appends in place, returns `()`), `pop(l)` (removes and returns the
  last item; an error on an empty list) are builtins; sorting, `slice`, `concat`, `map`,
  `filter`, ... are prelude functions (section 21).
- Lists are references: passing a list to a function and `push`ing there changes the caller's
  list. Nested lists work: `m[i][j]`.
- Strings: literals only; `print` them, or pass them as file paths. `len` of a string works only
  in the interpreter.

```tern
let grid = [[1, 2], [3, 4]]
let l = [10, 20, 30]
l[1] = 99                  # element assignment (lists, ints, floats; bounds-checked)
grid[1][0] = 7
print(l[0], l[1], l[2], grid[1][0], len(grid))   # expect: 10 99 30 7 2
```

## 11. Numbers

**int**: 40-trit balanced ternary (all arithmetic wraps modulo 3^40 into ±`INT_MAX`).
`tern(n)` gives its `0t` text; `sign` works on ints; `abs`, `min`, `max` on ints or floats.

**float**: IEEE double. Only `+ - * /`, comparisons, unary `-`. `float(n)` converts an int,
`int(x)` rounds to nearest (ties to even: `int(2.5) == 2`, `int(3.5) == 4`) and wraps. No math
library: write Newton iterations etc. yourself.

**tfloat / rational / decimal**: software numbers built only by constructors. Each `+ - * /`
is exact then rounded once. `%`, `&`, `|`, shifts are errors. Constructors accept an int,
float, any of these types, or a string (`"0t+.-"`, `"-1.25"`, `"3e5"`, `"1/3"`; strings are
the only place exponents are allowed). `rational(a, b)` takes two ints. `int(x)` rounds
(ties to even), `float(x)` is the nearest double.

```tern
print(int(2.5), int(3.5), int(-2.5), float(3))             # expect: 2 4 -2 3.0
print(rational(1, 3) + rational(1, 6), rational(3, 6))     # expect: 1/2 1/2
print(decimal("0.1") + decimal("0.2") == decimal("0.3"))   # expect: true
print(decimal(1) / decimal(3))                              # expect: 0.3333333333333333333333333333
print(tfloat(1) / tfloat(3), int(rational(7, 2)))          # expect: 0t0.+ (~0.333333333333) 4
print(rational(7, 2) <=> rational(10, 3), float(rational(1, 4)))   # expect: '+' 0.25
```

## 12. Trit vectors (`tvec`)

Fixed-length, immutable vectors of trits in the (p, n) bit-plane encoding (NEON-accelerated
when compiled). Element 0 is printed first.

| builtin / op | result |
|---|---|
| `tvec([t0, t1, ...])` | from a list of trits |
| `tvec_of(n)` | the 40 balanced digits of int n, least significant first |
| `tvec_zeros(n)` | n `'0'` trits |
| `v[i]`, `tvec_get(v, i)` | trit i (`0 <= i < len`) |
| `len(v)`, `tvec_len(v)` | length |
| `tvec_list(v)` / `tvec_int(v)` | list of trits / int (trit i weighs 3^i) |
| `tvec_count(v, t)` | number of trits equal to t |
| `tvec_all(v)` / `tvec_any(v)` | Kleene AND / OR over all trits, as logic |
| `tvec_dot(a, b)` | int: sum of `a[i] * b[i]` (equal lengths), four plane popcounts; usable in `parallel` bodies |
| `a & b`, `a \| b`, `-v`, `rot v` | trit-wise min / max / negate / rotate (equal lengths) |
| `a == b`, `a != b` | whole-vector equality (equal lengths); no ordering |

```tern
let v = tvec(['+', '0', '-'])
print(v, v[0], len(v), -v, rot v)        # expect: <tvec 3:+0-> '+' 3 <tvec 3:-0+> <tvec 3:-+0>
print(tvec_count(tvec_of(19), '+'), tvec_int(tvec_of(-7)), tvec_any(tvec(['-', '0'])))   # expect: 2 -7 unknown
print(tvec_dot(v, tvec(['+', '+', '+'])), tvec_dot(v, v))   # expect: 0 2
```

## 13. Builtins

Core (interpreter and compiler):

| builtin | signature | semantics |
|---|---|---|
| `print(a, ...)` | any printable → `()` | values joined by one space, newline. Compiled: no lists / fns / `()` |
| `tern(n)` | int → str | balanced-ternary text, `tern(19) == "0t+-0+"` (as text) |
| `sign(n)` | int → trit | `'-'`, `'0'` or `'+'` |
| `abs(n)`, `min(a, b)`, `max(a, b)` | int or float | same type in, same type out |
| `int(x)` | trit / float / tfloat / rational / decimal → int | trit → -1/0/1; others round to nearest (ties even), wrap |
| `float(x)` | int / float / tfloat / rational / decimal → float | nearest double |
| `logic(t)` | trit → logic | `'+'`→true, `'0'`→unknown, `'-'`→false |
| `trit(l)` | logic → trit | inverse of `logic` |
| `tfloat(x)`, `decimal(x)`, `rational(x)` | number or str → that type | see §11 |
| `rational(a, b)` | int, int → rational | a/b reduced; b = 0 is an error |
| `len(x)` | list / map / set / tvec / ints / floats → int | (str too, interpreter only) |
| `push(l, v)` | list[T], T → `()` | append in place |
| `pop(l)` | list[T] → T | remove and return the last item; empty list: error |
| `str(x)`, `format(t, ...)` | printable → str | records, sum values and tuples too (as `print` writes them) |
| `map_*`, `set_*` | | maps and sets, see §18 |
| `INT_MAX` | int constant | 6078832729528464400 = (3^40 − 1)/2 |
| `clock_ns()` | → int | monotonic nanoseconds (for timing) |
| `unwrap(x)`, `expect(x, msg)` | Option[a] / Result[a, e] → a | the `Some` / `Ok` value; else a runtime error (section 20) |
| `panic(msg)` | str → any type | runtime error with message `msg` |
| `try_get(l, i)` | list[T], int → Option[T] | `Some(l[i])` or `None` (never fails) |
| `try_parse_int(s)`, `try_parse_float(s)` | str → Result[int / float, str] | `Err(message)` instead of a runtime error |
| `try_read_file`, `try_read_lines`, `try_read_bytes` | str → Result[str / list[str] / ints, str] | likewise for the file readers |
| `try_find(s, sub)` | str, str → Option[int] | `find` without the -1 |
| `tvec*` | | see §12 |

Model / tensor builtins (ternary-weight LLM kernels; see `tern/README.md` and
`docs/integer_spec.md` for details): `load_trits(path)` → trits, `save_trits(path, W[, scale])`,
`load_ints(path)` → ints, `save_ints(path, ints or list[int])`, `matvec(W, x)` → ints (no
multiplies), `load_model(path)` → model record (`.embed .norm .n_heads .layers`, layers with
`.q .k .v .o .gate .up .down` bitlinear records `{w, scale}` and norm vectors), `row(m, i)`,
`fmatvec`, `rmsnorm`, `quantize(x)` → `{ints, scale}`, `rescale(ints, scale)`, `rope`,
`attend`, `silu`, `argmax`, `save_floats`; float vectors support elementwise `+ - * /`.
Integer-only forward pass: `load_imodel`, `iembed`, `inorm`, `irescale`, `irope`, `iattend`,
`isilu`, `imul`, `iadd`, `ihead`, `iargmax`, `save_int_rows`. Training kernels:
`matvec_batch`, `transpose_trits`, `matvec_t`, `outer_acc`, `outer_acc8`, `train_state`,
`trit_update`, `trit_update_fused`, `acc_ints`, `trits_ints`, `train_stats`; `ints_trits(v, cols)` (inverse of
`trits_ints`); data-parallel step `bitlinear_backward_dp(W, S, E, s, X, eta, gamma, workers)` →
dX and its `_gpu` variant (bit-identical for any worker count, `docs/data_parallel.md`).

## 14. Interpreter vs compiler

Same semantics and output for valid programs (the test suite checks this differentially).
Differences:

| | interpreter | compiler |
|---|---|---|
| type errors | at run time, when reached | at compile time, whole program, before anything runs |
| print a list / map / set / fn / `()` | yes (`[1, 2]`, `()`) | compile error "print is not defined on list[int]" |
| `len("str")` | yes | error |
| mixed-type lists, re-typing a variable | allowed | type error |
| calling a top-level fn before its `fn` line | "undefined name" | allowed |
| runtime error report | `file:line:col: error: message`, source line, caret, hint | the same with `--run`; the bare executable prints `error: line:col: message` (exit 1) |
| nested fn / fn-value calls | any arity | at most 8 arguments |
| record field annotations (`type P = { x: int }`) | not checked | checked |
| `?` in a function whose returns don't fit (`return 0`, another error type) | runs | compile error |
| `let` / `fn` annotations (section 18) | outermost shape, when reached | fully, before running |

Runtime errors have the same position in both (an imported module's errors name its file);
`docs/debugging.md` covers lldb on compiled programs (`-g`). Rule of thumb: develop with
`tern.check` (catches type errors everywhere at once), run with the interpreter, and confirm
with the compiler.

```tern interp
print([1, 2], ['+'], len("abc"))   # expect: [1, 2] ['+'] 3
```

```tern error compiled
print([1, 2])
# error: print is not defined on list[int]
```

## 15. Error messages

Errors are `line:col: message`. Common ones and what they mean:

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
let total = 1 +
    2
# error: unexpected 'newline'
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

`uv run python -m tern.check prog.tern` prints the same errors with the source line, a caret
and a hint (e.g. "did you mean 'len'?"); `--json` gives
`[{"line", "col", "message", "hint", "severity"}]`.

## 16. Idioms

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

Logic → int, and three-way branching on a comparison:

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
print(count_pos([3, -1, 0, 8]))   # expect: 2
```

Sorting by hand (insertion sort that builds a new list; the prelude's `sort` / `sorted`,
section 21, are O(n log n) — a program's own `sort` replaces the prelude's) and printing a list
in compiled code:

```tern
fn insert_sorted(l, v) {
    let out = []
    let i = 0
    let placed = false
    while i < len(l) {
        if placed == false {
            if v < l[i] {
                push(out, v)
                placed = true
            }
        }
        push(out, l[i])
        i = i + 1
    }
    if placed == false { push(out, v) }
    return out
}
fn sort(l) {
    let out = []
    let i = 0
    while i < len(l) {
        out = insert_sorted(out, l[i])
        i = i + 1
    }
    return out
}
fn print_list(l) {
    let i = 0
    while i < len(l) {
        print(l[i])
        i = i + 1
    }
}
print_list(sort([5, -2, 9, 0]))
# expect: -2
# expect: 0
# expect: 5
# expect: 9
```

Square root by Newton's method (floats), and an integer square root:

```tern
fn sqrt(x) {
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
print(sqrt(2.0), isqrt(99), int(sqrt(float(10000))))   # expect: 1.414213562373095 9 100
```

FizzBuzz-style output (strings compare with `==`, so a label function would also work; this
version branches on an int code):

```tern
fn kind(n) {
    if n % 15 == 0 { return 3 }
    if n % 3 == 0 { return 1 }
    if n % 5 == 0 { return 2 }
    return 0
}
for i in 9..12 {
    let k = kind(i)
    if k == 0 { print(i) } else if k == 1 { print("Fizz") } else if k == 2 { print("Buzz") } else { print("FizzBuzz") }
}
# expect: Fizz
# expect: Buzz
# expect: 11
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

## 17. User-defined types, tuples and pattern matching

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
`map_result`, `map_err`, `and_then_result`, `ok` and `get_env(name)` (an `Option[str]`).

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

Section 19 covers `?`, `unwrap` / `expect` and the standard library's `try_` builtins.

`==` / `!=` compare records, sum values and tuples structurally (not when a component is a list
or function); `<` and `<=>` are not defined on them. `print` writes them as in source, with
strings inside quoted. Types defined in a module are imported like functions
(`from shapes import Shape, Circle`); see tern/README.md "User-defined types" for the
representation in compiled code.

## 18. Type annotations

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

Type syntax: `int` `trit` `logic` `float` `tfloat` `rational` `decimal` `str` `unit` `tvec`
`trits` `ints` `floats`, `list[T]`, `chan[T]`, `task[T]`, tuples `(A, B)`, functions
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

## 19. Maps and sets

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
- There is no `m[k]` indexing, no `==` on maps or sets, and compiled code can't `print` them
  (loop over `map_items`); the interpreter prints `{"a": 1}` / `{1, 2}`.
- Tasks (tern/README.md "Tasks and channels"): a map or set crosses a task boundary (`spawn`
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

## 20. Recoverable errors: Result, Option and `?`

A runtime error (a bad index, `parse_int("x")`, a missing file) stops the program: it cannot be
caught. A failure the program should handle is a **value** instead: a `Result[a, e]` (`Ok(value)`
or `Err(error)`) or an `Option[a]` (`Some(value)` or `None`), both from the prelude (section 17).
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

The failing builtins remain for programs where any error should simply stop with a message
(scripts, tests). Runtime errors in compiled code exit with status 1 and print `error: message`
on stderr, as every runtime error does.

## 21. Prelude library: sorting, list utilities, Deque, Heap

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

## 22. Assertions and tests (`tern.test`)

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

## 23. Standard library written in tern

Some builtins are implemented in tern itself, once, and shared by the interpreter and the
compiler: maps and sets (`map_*`, `set_*`, `len` of a map) in `tern/std/map.tern`, and the string
functions `split`, `join`, `replace`, `trim`, `starts_with`, `ends_with`, `contains`, `find`,
`try_find` in `tern/std/strings.tern` (the prelude library of section 21 is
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
