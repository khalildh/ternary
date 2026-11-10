"""Turn TernErrors into actionable diagnostics: source line, caret, and a fix hint.

A TernError's text is "line:col: message" (or just "message" for errors without a position,
e.g. compiled-program runtime errors). `diagnose(error, src)` returns a Diagnostic with a hint
picked from a table of known messages, plus hints from the offending source line itself (C /
Python habits such as `//` comments, `+=`, `a[i] = v`). Undefined names get near-miss
suggestions from the names in the program and the builtins.

`lint(src)` adds warnings for valid code that probably doesn't do what was meant (balanced `%`
compared with 1, non-short-circuit `&` guarding an index: `&&` short-circuits).

Only reads compiler / interpreter tables; it never changes them.
"""

import difflib
import re
from pathlib import Path
from dataclasses import asdict, dataclass

from .runtime import TernError

POS = re.compile(r"^(\d+):(\d+): (.*)$", re.S)


@dataclass
class Diagnostic:
    line: int | None
    col: int | None
    message: str
    hint: str | None = None
    severity: str = "error"  # "error" or "warning"
    file: str | None = None  # set when the error is in an imported module, not the checked file

    def to_json(self):
        return asdict(self)


def split_message(err):
    """(line, col, message) from a TernError or its text."""
    text = str(err)
    file = getattr(err, "file", None)
    if file and text.startswith(f"{file}:"):  # "file:line:col: msg" from an imported module
        text = text[len(file) + 1:]
    m = POS.match(text)
    if m:
        return int(m.group(1)), int(m.group(2)), m.group(3)
    return None, None, text


# ------------------------------------------------------------------ hints

NUM_TYPES = ("int", "float", "tfloat", "rational", "decimal")

CONVERT = {
    frozenset({"int", "float"}): "ints and floats never mix: convert one side, `float(n)` (int -> float) or "
                                 "`int(x)` (float -> int, rounds to nearest); write float literals as `2.0`, not `2`.",
    frozenset({"trit", "logic"}): "trit and logic are different types: `logic(t)` turns a trit into logic, "
                                  "`trit(b)` the reverse; comparisons (`<`, `==`) give logic, `<=>` and `sign` give trits.",
    frozenset({"int", "trit"}): "int and trit are different types: `int(t)` gives -1/0/1, `sign(n)` gives a trit; "
                                "trit literals are '-', '0', '+'.",
    frozenset({"int", "logic"}): "logic is not a number: use `match b { true => 1, false => 0, unknown => 0 }`; "
                                 "there is no truthiness, write `n != 0` for a condition.",
    frozenset({"int", "str"}): "strings and numbers don't mix: convert with `str(n)` (`\"n = \" + str(n)`), use "
                               "`format(\"n = {}\", n)`, or `parse_int(s)` the other way; `s[i]` is a byte (an int).",
    frozenset({"int", "unit"}): "a function without `return expr` returns () — the last expression is not returned; "
                                "add `return`.",
}


def _mismatch_hint(a, b):
    key = frozenset({a, b})
    if key in CONVERT:
        return CONVERT[key]
    if a in NUM_TYPES and b in NUM_TYPES:
        target = next(t for t in (a, b) if t != "int" and t != "float") if {a, b} - {"int", "float"} else "float"
        return (f"numeric types never mix implicitly: convert with `{target}(x)` "
                f"(constructors: float(), int(), tfloat(), rational(), decimal()).")
    if key == frozenset({"floats", "float"}):
        return ("`floats op float` (+ - * /) works where both operand types are already known; in a function "
                "whose parameters aren't, annotate them (`fn scale(v: floats, k: float)`).")
    if key == frozenset({"ints", "int"}):
        return "int vectors have no arithmetic with a scalar (nor with each other): loop over the elements."
    if "unit" in (a, b):
        return "a function without `return expr` returns (); add `return value` on every path."
    if a.startswith("list") or b.startswith("list"):
        return ("lists are homogeneous (one element type) and a variable keeps one type; "
                "check list element types and what the function returns.")
    if a.startswith("fn") or b.startswith("fn"):
        return "a function is used with the wrong number or types of arguments, or a function parameter is used at two types."
    return "each variable, list and function parameter has one type in compiled code; convert explicitly or use a new `let`."


# (regex on the message, hint or function(match, src, line, col) -> hint)
def _condition(m, *_):
    got = m.group(1)
    if got == "trit":
        return ("`if`/`while` need logic, but this is a trit (e.g. from `a <=> b` or `sign(n)`). Compare instead: "
                "`a < b`, `a == b`, `t == '+'`, or branch three ways with "
                "`match a <=> b { '-' => ..., '0' => ..., '+' => ... }`; `logic(t)` converts a trit.")
    if got == "int":
        return "no truthiness: write a comparison such as `n != 0` or `n > 0`."
    if got.startswith("list"):
        return "no truthiness: write `len(l) > 0`."
    if got == "unit":
        return "the condition calls a function that returns nothing; add `return true` / `return false`."
    return f"`if`/`while` need a logic value (true/false), got {got}; write a comparison."


TYPE_PARAM = re.compile(r"^[a-z]\w*$")
KNOWN_TYPES = {"int", "trit", "logic", "float", "tfloat", "rational", "decimal", "str", "unit", "tvec", "trits",
               "ints", "floats", "fmatrix"}


def _annotation_hint(want, got, tail):
    params = [t for t in (want, got) if TYPE_PARAM.match(t) and t not in KNOWN_TYPES]
    if params:
        return (f"{params[0]} is a type parameter: it stands for whatever type the caller passes, so the function "
                f"can only pass such values on, not treat them as a particular type. {tail}")
    return f"{_mismatch_hint(want, got)} {tail}"


def _type_mismatch(m, *_):
    return _mismatch_hint(m.group(1).strip(), m.group(2).strip())


def _between(m, *_):
    op, a, b = m.group(1), m.group(2), m.group(3)
    if a == b == "str":
        return _not_defined_str(op)
    if a != b:
        return _mismatch_hint(a, b)
    return None


def _not_defined_str(op):
    return (f"'{op}' is not defined on strings: they support `+` (concatenation) and comparisons; use "
            "str(x), format(), substr(), split(), replace() and friends (docs/LANGUAGE.md §11).")


def _not_defined(m, *_):
    what, typ = m.group(1), m.group(2)
    if typ == "str" and what.startswith("'"):
        return _not_defined_str(what.strip("'"))
    if what in ("print", "str()", "format()", "unwrap() (it prints the error value)"):
        if typ.startswith("fn"):
            return ("compiled code can't show a function value (the interpreter prints <fn f>), also inside a "
                    "list / map / record: show something else, e.g. its result or a name.")
        if typ.startswith("unit"):
            return "this value is () — the function has no `return value` (the last expression is not returned)."
        return f"{what.split(' ')[0]} can't show {typ} in compiled code."
    if what == "len()":
        return "len() takes a str (its bytes), list, map, set, ints, floats or tvec."
    if typ == "ptr":
        return "a ptr is opaque: only pass it back to C, or use ptr_is_null(p) / ptr_str(p)."
    if typ == "logic" and what in ("'<'", "'<='", "'>'", "'>='", "'<=>'"):
        return "logic values have no order; use `==` / `!=` or match on true/false/unknown."
    if typ == "logic" and what == "int()":
        return "int() is not defined on logic: `match b { true => 1, false => 0, unknown => 0 }` or `int(trit(b))`."
    if typ == "trit" and what in ("'+'", "'-'", "'*'", "'/'", "'%'"):
        return "arithmetic isn't defined on trits: convert with `int(t)` (-1/0/1)."
    if typ == "float" and what in ("'%'", "'&'", "'|'", "'<<'", "'>>'"):
        return "float supports + - * / and comparisons (plus sqrt, floor, pow, ...); convert with int(x) first."
    if typ.startswith(("map[", "set[")) and what in ("'=='", "'!='"):
        return "maps and sets can't be compared with ==; compare len() and look up each key."
    if typ.startswith("list") and what in ("'=='", "'!='"):
        return "lists can't be compared with ==; compare lengths and elements in a loop."
    return None


def _undefined(m, src, *_):
    name = m.group(1)
    special = {
        "not": "there is no `not`: logic NOT is unary `-` (`-b`), or compare `b == false`.",
        "and": "there is no `and`: logic AND is `&&` (short-circuit) or `&` (evaluates both sides).",
        "or": "there is no `or`: logic OR is `||` (short-circuit) or `|` (evaluates both sides).",
        "for": "a for loop is `for i in lo..hi { ... }` or `for x in xs { ... }` (no parentheses, no C-style "
               "`for (;;)`).",
        "in": "`in` only appears in a loop header: `for x in xs { ... }`.",
        "break": "`break` is a statement on its own (no value, no label), inside a while / for body.",
        "continue": "`continue` is a statement on its own (no label), inside a while / for body.",
        "null": "there is no null: a missing value is `None` of `Option` (`Some(x)` / `None`, then `match`).",
        "nil": "there is no nil: a missing value is `None` of `Option` (`Some(x)` / `None`, then `match`).",
        "True": "logic literals are lowercase: `true`, `false`, `unknown`.",
        "False": "logic literals are lowercase: `true`, `false`, `unknown`.",
        "append": "lists grow with `push(l, v)`.",
        "range": "there is no range(): loop with `for i in lo..hi { ... }` (half-open).",
        "enumerate": "there is no enumerate: `for i in 0..len(xs) { let x = xs[i] ... }`.",
        "dict": "maps are builtins: `let m = map_new()`, `map_set(m, k, v)`, `map_get(m, k)` (docs/LANGUAGE.md).",
        "map": "there is no builtin map(): write a for loop; maps (dicts) are `map_new()`, `map_set`, `map_get`.",
        "printf": "use print(a, b) or print(format(\"{} {}\", a, b)).",
        "to_string": "use str(x).",
        "length": "use len(x).",
        "strlen": "use len(s) (bytes).",
        "atoi": "use parse_int(s).",
        "lambda": "there are no anonymous functions: define a nested `fn name(...) { ... }` and use its name.",
        "fn": "there are no anonymous functions: define a nested `fn name(...) { ... }` and use its name.",
    }
    if name in special:
        return special[name]
    pool = sorted(set(names_in(src)) | builtin_names())
    close = [c for c in difflib.get_close_matches(name, pool, n=3, cutoff=0.6) if c != name]
    if close:
        return f"did you mean {' or '.join(repr(c) for c in close)}?"
    return ("variables are block scoped (a `let` inside { } ends at the `}`), and in the interpreter "
            "a function exists only after its `fn` statement has run.")


HINTS = [
    (r"superposes \(&\{\.\.\.\} in its body", "a superposition is a set of values at once: only `sup f(...)` "
                                              "returns them (a list[int], every branch); LANGUAGE.md §35."),
    (r"is not a sup fn of this file", "mark the function `sup fn` (its body must be in the superposable subset: "
                                      "ints, let, if / else, return, calls of sup fns); LANGUAGE.md §35."),
    (r"a sup fn calls only sup fns", "a sup fn is translated into an interaction net: it can call only other sup fns "
                                     "of the same file (builtins and ordinary functions have no net); write the helper "
                                     "as a sup fn too."),
    (r"sup find .*: find keeps the results that aren't 0", "sup find keeps the combinations where the result isn't 0: "
                                                         "for an enum result, return an int test (1 / 0) instead."),
    (r"is not a constructor of an enum", "a sup fn matches enums: a type whose constructors have no fields (type T = A "
                                          "| B | C); LANGUAGE.md §35 \"Enums and functions\"."),
    (r"is a function: a sup fn's name", "pass a sup fn by name (or &{f, g} of them): ordinary functions have no "
                                        "Interaction Calculus definition."),
    (r"sup fn .*: only let, assignment, if / else, nested fn and return", "write the loop as recursion: sup fn f(i, acc) { if i "
                                                               "== 0 { return acc }; return f(i - 1, acc + i) }."),
    (r"a superposition &\{\.\.\.\} is only allowed", "superpose a sup fn's argument instead: sup f(&{1, 2, 3}), or "
                                                     "&{...} inside a sup fn's body."),
    (r"reads a table \(.*\), (which runs only as lanes|so it must run as lanes)", "a sup fn that reads a table T[i] "
                                                 "runs as lanes only: call it as sup f(...) or sup find f(...), and keep "
                                                 "it (and its callees) free of recursion and &{...}; LANGUAGE.md §35 "
                                                 "\"Tables\"."),
    (r"an index x\[i\] reads a table", "inside a sup fn, x[i] reads a top-level list[int] by its name (let T = [...] "
                                       "at the top of the file); pass ints, not lists, as parameters."),
    (r"sup fn .*: every path must end in return", "a sup fn's value is the value of a return: give every if / else "
                                                  "branch (or the code after it) a return."),
    (r"parallel (sum|min|max).*(float|not defined on)", "parallel reductions combine ints or trits (all / any: "
                                                        "logic); float + is not associative, so float sums are "
                                                        "rejected: sum scaled ints (fixed point), or use a while loop."),
    (r"reads '(.+?)' from outside it", lambda m, *_: f"functions called in a parallel body may use only their "
                                                     f"parameters and locals: add a parameter and pass {m.group(1)}."),
    (r"cannot call (.+?)\(\) in the body: ", "a function called in a parallel body must not print, allocate (lists), "
                                            "write arrays or outside variables, define functions or call closures, "
                                            "transitively; the chain shows where. Compute values and write a[i] in "
                                            "the body itself."),
    (r"is recursive; the GPU cannot", "rewrite the recursion as a while loop, or use `parallel` (CPU) instead of "
                                      "`gpu parallel`."),
    (r"over an empty range", "parallel min / max have no value for an empty range; check hi > lo first (sum gives "
                             "0, all true, any false)."),
    (r"must end with an expression", "a reduction's body is a block whose last line is the iteration's value, "
                                     "e.g. `let d = x[i] - m` on one line, then `d * d` on the last."),
    (r"a reduction body cannot write arrays", "reductions only compute values; write arrays in a separate "
                                              "`parallel for` before or after."),
    (r"'(break|continue)' outside a loop \(it cannot leave", "a nested function cannot break the loop that calls "
                                                           "it: return a value (e.g. a logic flag) and test it "
                                                           "in the loop: `if done(x) { break }`."),
    (r"'(break|continue)' outside a loop", "break / continue only work inside a while / for body; at the top level "
                                           "of a function use `return`."),
    (r"'(break|continue)' cannot be used in a parallel body", "every iteration of a parallel loop runs: skip an "
                                                             "iteration's work with `if`, or use a sequential "
                                                             "`for` if the loop must stop early."),
    (r"'(break|continue)' must be a statement", "move the match out of the expression: `let v = match x { ... }` "
                                                "(a match that is the whole value of a let may break), then use v."),
    (r"for: cannot iterate over", "for iterates lists, ints, floats, tvec and str (bytes), or an int range "
                                  "`lo..hi`; for a count n write `for i in 0..n`."),
    (r"for: range (start|end) must be an int", "ranges are ints only: convert with int(x), or loop with while "
                                               "for float steps."),
    (r"cannot hold a function \(", "values crossing a task boundary (spawn arguments, messages, task results) "
     "may not contain functions, also inside records, sum values or tuples: send data (e.g. a sum type naming "
     "the operation) and call the function in the receiving task"),
    (r"the task would share the (list|mutable vector|function value) '(.+?)'",
     lambda m, *_: f"pass {m.group(2)} to the spawned function as an argument (it is deep-copied, including lists "
     "and int / float vectors inside records, sum values and tuples), or send it on a channel"),
    (r"condition must be logic, got (.+)", _condition),
    (r"condition is unknown", "the condition evaluated to `unknown`; handle all three cases with "
                              "`match c { true => ..., false => ..., unknown => ... }`."),
    (r"'[!=]=' (between list|is not defined on list)", "lists have no `==`: compare them with `list_eq(a, b)` "
                                                       "(in tests `assert_list_eq(a, b)`)."),
    (r"'(<=>|<|<=|>|>=)' (between (tuple|list)|is not defined on (\(|list|[A-Z]))",
     "only numbers, trits and strings are ordered (and `< <= > >=` on an Option of them); sort other values with `sort_by(l, cmp)` / `sort_key(l, key)` "
     "and build a comparator from field comparisons with `cmp_then(a.0 <=> b.0, a.1 <=> b.1)`."),
    (r"comparator must return a trit", "a sort_by / heap_by / binary_search_by comparator returns a trit: "
                                       "'-' if a comes first, '0' if equal, '+' if b comes first (like `a <=> b`)."),
    (r"pop from an empty list", "check `len(l) > 0` before `pop(l)`; deque_pop_* and heap_pop return None instead."),
    (r"slice\((-?\d+), (-?\d+)\) out of range", "slice(l, lo, hi) copies l[lo..hi) and needs 0 <= lo <= hi <= len(l)."),
    (r"(rand_int|secure_int)\((-?\d+), (-?\d+)\): empty range", lambda m, *_: (
        f"{m.group(1)}(lo, hi) is inclusive and needs lo <= hi; here lo = {m.group(2)} > hi = {m.group(3)}. "
        "Swap the arguments, or check the range first.")),
    (r"secure_bytes\((-?\d+)\): negative length", "secure_bytes(n) returns n random bytes and needs n >= 0."),
    (r"read_line\(\): (not valid UTF-8|contains a NUL byte)", "read_line() reads text: stdin must be UTF-8 without "
                                                              "NUL bytes (binary input: read_bytes(\"/dev/stdin\"))."),
    (r"tcp_connect\(\): port (-?\d+) out of range", "a TCP port is 0..65535 (tcp_connect(host, port, timeout_ms))."),
    (r"tcp_recv\(\): max (-?\d+) must be at least 1", "tcp_recv(h, max) returns 1 to max bytes (none at the end of "
                                                      "the stream): pass max >= 1, e.g. 65536."),
    (r"tcp_send\(\): value (-?\d+) at (\d+) is not a byte", "tcp_send(h, bytes) sends an ints of 0..255: "
                                                            "str_bytes(s) for text."),
    (r"TERN_SEED=(.+?) is not an integer seed", "the TERN_SEED environment variable fixes the default random "
                                                "seed and must be a decimal int (e.g. TERN_SEED=5); unset it for "
                                                "an OS-seeded generator."),
    (r"assert(ion|_eq|_ne|_list_eq) failed", "an assertion in the program failed; the message names the values / "
                                             "condition (run the tests with `python -m tern.test file.tern`)."),
    # recoverable errors: `?`, unwrap / expect (docs/LANGUAGE.md section 20)
    (r"'\?' on logic returns unknown|returns logic because it uses '\?'",
     "`c?` on logic returns `unknown` from the enclosing function, so all its "
     "returns must be logic. To branch on an unknown without returning, use "
     "`match c { true => .., false => .., unknown => .. }`."),
    (r"'\?' on (Option|Result)|because it uses '\?'",
     "`x?` returns the Err / None it meets from the enclosing function, so every `return` there must give the "
     "same kind with the same error type. Convert first: `map_err(r, f)?` changes the error, `ok_or(o, err)?` "
     "turns an Option into a Result, `ok(r)?` a Result into an Option."),
    (r"'\?' outside a function", "`?` returns from the enclosing function; at the top level use `match`, "
                                 "`unwrap_or(x, default)`, `expect(x, msg)`, or move the code into a function."),
    (r"'\?' inside a parallel body", "a parallel body is not a function: compute the Option / Result values "
                                     "before the loop, or handle them with `match` / `unwrap_or` inside it."),
    (r"(?:'\?'|unwrap\(\)|expect\(\)) needs an Option(?: or Result|, a Result or logic)",
     "`?`, unwrap and expect take an Option (Some / None) or a Result (Ok / Err), and `?` also logic (it returns "
     "unknown, passes true / false); a plain value needs none of them."),
    (r"uses '\?' but never returns a value", "a function that uses `?` returns an Option / Result (or logic): give "
                                             "it a final `return Ok(value)` (or `return Some(value)`, or a logic "
                                             "value)."),
    (r"unwrap\(\) on (None|Err)", "unwrap fails on None / Err: handle the value with `match`, `unwrap_or(o, "
                                  "default)` / `result_or(r, default)`, propagate it with `?`, or use `expect(x, "
                                  "\"what was missing\")` for a clearer message."),
    (r"unwrap\(\) \(it prints the error value\)", "compiled code can't print this Err value: use `expect(r, msg)` "
                                                  "or `map_err(r, f)` to a printable error first."),
    # type annotations (docs/LANGUAGE.md "Type annotations")
    (r"type parameter (\w+) stands for any type", lambda m, *_: (
        f"a function declared generic in {m.group(1)} must work for every type: it can only pass {m.group(1)} "
        f"values around (and use operators every caller's type supports). Drop [{m.group(1)}] and annotate the "
        "concrete type, or remove the annotation and let inference decide.")),
    (r"is not generic: the body ties it", "the function stores or reads a value of the type parameter through an "
                                          "outer variable, which has one type; pass the value as a parameter "
                                          "instead, or annotate the concrete type."),
    (r"is annotated (.+?) but (?:its value|the argument) is (.+)", lambda m, *_: _annotation_hint(
        m.group(1), m.group(2), "The annotation is checked against the inferred type: fix the value, or the "
        "annotation if it is the one that is wrong.")),
    (r"is annotated to return (.+?) but returns (.+)", lambda m, *_: _annotation_hint(
        m.group(1), m.group(2), "Every `return` must give the annotated type.")),
    (r"is annotated to return .* has no `return value`", "a function returns only through `return expr` (the "
                                                         "last expression is not returned); add `return`, or "
                                                         "remove the `-> type` annotation."),
    (r"is a C type, only valid in extern", "int32 / uint8 / float32 / ptr ... describe C values at an extern "
                                           "boundary; in tern code write int, float, logic or str."),
    (r"unknown type '([a-z]\w*)' \(declare", lambda m, *_: (
        f"type names: int trit logic float tfloat rational decimal str unit tvec trits ints floats, list[T] "
        f"map[K, V] set[T] chan[T] task[T], (A, B), fn(A) -> B, user types; a lowercase name is a type parameter only if "
        f"declared: fn f[{m.group(1)}](x: {m.group(1)}).")),
    (r"type mismatch: (.+?) vs (.+)", _type_mismatch),
    (r"'(.+?)' between (\S+) and (\S+)", _between),
    (r"(.+?) is not defined on (.+)", _not_defined),
    (r"^(\w+)\(\) got (int|float)\b", lambda m, *_: f"{m.group(1)}() got the wrong number type and nothing converts "
                                                    f"implicitly: `float(n)` / `int(x)` (math builtins such as sqrt "
                                                    f"take floats: `sqrt(4.0)`)."),
    (r"tvec_repeat\(\) got a negative count", "tvec_repeat(v, k) needs k >= 0 (k = 0 gives the empty tvec)."),
    (r"tvec_repeat\(\) result is too long", "the result would have more than INT_MAX trits; repeat fewer times."),
    (r"^tvec_\w+\(\) needs an? (tvec|trit|int)", "check the argument order and types in the tvec table, "
                                                  "docs/LANGUAGE.md §13 (`tvec_find(v, t)` takes a trit like '+', "
                                                  "`tvec_rotl(v, k)` an int)."),
    (r"^(\w+)\(\) got ", "this builtin doesn't take that type; see its line in docs/LANGUAGE.md §14."),
    (r"logic\(\) needs a trit, got (\S+)", "logic() converts a trit; for a number compare instead (`n > 0`) "
                                          "or use `logic(sign(n))`."),
    (r"trit\(\) needs a logic value", "trit() converts logic; for an int use `sign(n)`."),
    (r"undefined name '(.+?)'", _undefined),
    (r"non-exhaustive match on integers", "integer matches need a `_ => ...` arm."),
    (r"non-exhaustive match: missing (.+)", lambda m, *_: f"add arms for {m.group(1)}, or a `_ => ...` arm."),
    (r"match patterns mix", "a match's patterns must all have the subject's type (trits, logic, ints, one "
                            "sum type, tuples of one length); convert a trit / logic subject with `logic(t)` / "
                            "`trit(b)` / `int(t)`."),
    (r"match pattern must be", "patterns are literals (trit, true/false/unknown, integer), `_`, names, "
                               "constructors `Some(x)`, tuples `(a, b)` and records `P { x, .. }`; no strings, "
                               "floats or ranges."),
    (r"refutable pattern in let", "`let` only takes patterns that always match (names, tuples, records); "
                                  "use `match` for constructors and literals."),
    (r"is a constructor and cannot be bound", "uppercase constructor names are reserved; use a lowercase name."),
    (r"is bound twice in one pattern", "use different names, and compare them in a guard: `(a, b) if a == b =>`."),
    (r"unknown constructor '(.+?)'", "declare it with `type T = ... | Name(...)`, or import it from its module."),
    (r"record pattern .* is missing", "name every field, or end the pattern with `..` to ignore the rest."),
    (r"literal is missing", "give every field, or copy the rest from another value: `T { f: v, ..other }`."),
    (r"type declarations are only allowed at top level", "move the `type` declaration to the top level of the file."),
    (r"comparisons don't chain", "write `a < b && b < c`."),
    (r"index (-?\d+) out of range", "indices run from 0 to len-1 (no negative indexing). `&` / `|` don't "
                                    "short-circuit: a guard like `i < len(l) & l[i] > 0` still evaluates l[i]; "
                                    "write `i < len(l) && l[i] > 0`."),
    (r"'(&&|\|\|)' is not defined on", "`&&` / `||` are short-circuit Kleene AND / OR on logic values only; "
                                       "for trits, ints and tvecs use `&` / `|` (min / max, both sides evaluated)."),
    (r"slice (-?\d+)\.\.(-?\d+) out of range", "a[lo..hi] is half-open and needs 0 <= lo <= hi <= len(a) "
                                               "(no negative indices); a[n..n] is the empty slice."),
    (r"slice .* is not on a UTF-8 character boundary", "string slices count bytes; both ends must start a "
                                                       "character (non-ASCII characters are 2-4 bytes)."),
    (r"tvec element assignment needs a variable", "tvecs are values: `v[i] = t` rebinds the variable v. Copy "
                                                  "the element out, change it, store it back: `let v = xs[0]; "
                                                  "v[1] = '+'; xs[0] = v`."),
    (r"tvec_(dot|hamming|agree)\(\) on tvecs of lengths", "tvec_dot / tvec_hamming / tvec_agree compare position by position: "
                                          "both tvecs need the same length (`len(v)`); cut one with `v[lo..hi]` or "
                                          "pad it with `tvec_concat(v, tvec_zeros(n))`."),
    (r"(gf3_add|gf3_sub|gf3_mul|consensus|accept)\(\) needs trits", "gf3_add / gf3_sub / gf3_mul / consensus / "
                                                                    "accept take two trits ('-' '0' '+'; `sign(n)` "
                                                                    "makes one from an int); on tvecs use the "
                                                                    "elementwise tvec_gf3_add, ..., tvec_accept."),
    (r"on tvecs of lengths", "trit-wise tvec operations and comparisons need equal lengths: slice the longer "
                             "one (`v[0..n]`) first, or pad it with `tvec_concat(v, tvec_zeros(n))`."),
    (r"cannot assign to a slice", "assign elements one at a time (`a[i] = v` in a while loop), or build a new "
                                  "value and rebind the variable."),
    (r"division by zero", "check the divisor first (`if d != 0 { ... }`)."),
    (r"bit_sh[lr]: shift -?\d+ out of range 0\.\.63", "binary shifts take 0..63 bits; `bit_shr(a, 64)` would be 0 or -1: "
                                                       "clamp k first (`min(k, 63)`)."),
    (r"(trit_at|with_trit)\(\): digit -?\d+ out of range 0\.\.39", "ints have 40 balanced digits, 0 (weight 1) to 39 "
                                                                   "(weight 3^39); `trit_len(n)` is how many are "
                                                                   "significant, so loop `for i in 0..trit_len(n)`."),
    (r"tfloat_from_parts\(\): exponent .* out of the int range", "the exponent after moving the mantissa's trailing "
                                                                 "zero trits into it must stay within ±INT_MAX."),
    (r"tfloat_parts\(\): exponent .* does not fit an int", "this tfloat's exponent exceeds INT_MAX (only reachable by "
                                                           "astronomically large or small values); its parts can't be ints."),
    (r"GPU batch: command failed", "the GPU rejected the queued work (out of memory, or a GPU fault); retry with "
                                   "TERN_GPU_BATCH=0 / TERN_DEVICE=cpu, and TERN_METAL_LOG=1 to see the batch sizes."),
    (r"reached the end of its body without `return`", "every path through a function that returns a value must "
                                                       "end in `return expr`: add a final `return` after the last if / while."),
    (r"non-finite float to int", "int() of inf or nan (float division by zero gives inf / nan): check with "
                                 "`x == x` (false for nan) and a bound before converting."),
    (r"integer literal .* out of range", "ints are 40-trit: |n| <= INT_MAX = 6078832729528464400; use a float, "
                                         "tfloat or decimal (`decimal(\"123...\")`) for larger numbers."),
    (r"(\S+)\(\) takes (\d+) arguments?, got (\d+)", "pass exactly the declared number of arguments; there are no "
                                                     "default or variadic parameters."),
    (r"cannot infer the type", "the compiler couldn't infer a type, often an empty list `[]` that is never "
                               "pushed to or an unused parameter; give it a use or start the list with an element."),
    (r"return outside a function", "`return` is only allowed inside `fn`; at the top level just stop."),
    (r"is already defined", "`print` and `INT_MAX` can't be redefined, and top-level function names must be unique."),
    (r"is not callable", "only functions can be called; check that the name isn't shadowed by a variable."),
    (r"stack overflow", "recursion too deep (tens of thousands of nested calls): rewrite it as a while loop, "
                        "keeping pending work in a list used as a stack."),
    (r"can't be used as a function value", "builtins with a fixed number of arguments (len, abs, str, ...) "
                                           "are values; for this one define a fn that calls it, e.g. "
                                           "`fn show(x) { print(x) }`, and pass `show`."),
    (r"at most 8 arguments", "compiled calls pass at most 8 arguments (extern functions too): group them in a list."),
    (r"unterminated string", "strings end at the next unescaped `\"`; write a quote inside a string as `\\\"`."),
    (r"unknown escape", "string escapes are \\n \\t \\r \\\\ and \\\" only; for other characters use chr(code)."),
    (r"(Lt|Eq|Gt) is a reserved word, the trit", "Lt / Eq / Gt are the trits '-' / '0' / '+' (for readable "
                                                  "`match a <=> b { Lt => .., Eq => .., Gt => .. }`); pick another "
                                                  "name, e.g. Less / Equal / Greater."),
    (r"trit literal must be", "trit literals are exactly '-', '0' or '+'; strings use double quotes."),
    (r"balanced literal needs digits", "`0t` literals use the digits + - 0, most significant first: 0t+-0+ is 19."),
    (r"recursive type", "a value is used as if it contained itself (e.g. pushing a list into itself)."),
    (r"has no field", "check the field name: a record has only the fields its builtin (or definition) gives it."),
    (r"negative shift", "shift counts must be >= 0."),
    (r"is not hashable", "map keys and set elements must be int, trit, logic, str, or tuples / records / sum "
                         "values of those; for a float key use a scaled int (`int(x * 1000.0)`) or `str(x)`."),
    (r"cannot index (map|set)\b","maps and sets are not indexed: map_get(m, k) (an Option), "
                                  "map_get_or(m, k, default), map_set(m, k, v), set_has(s, k)."),
    (r"cannot index", "only lists, strings (bytes), tvecs and int/float vectors can be indexed; strings are "
                      "immutable (no `s[i] = v`)."),
    (r"strings are immutable", "build a new string instead: `substr` / `+` / `replace`, or edit a list of "
                               "bytes / pieces and `join` it."),
    (r"recv result's \.ok may be unknown", "`r.ok` is true / unknown (no message yet) / false (closed): use it only "
                                          "as `match r.ok { true => r.value, unknown => ..., false => ... }`."),
    (r"\.value of a recv result", "read `r.value` only inside the `true` arm of `match r.ok { ... }`, with r a "
                                 "variable that the arm doesn't reassign."),
    (r"recv result has no value", "match on `r.ok` first; `r.value` exists only when `r.ok` is true."),
    (r"the task would share", "tasks share nothing mutable: pass the value as a spawn argument (lists are copied) or "
                              "send it on a channel; only never-assigned scalars, strings, channels and tasks can be "
                              "captured."),
    (r"spawn needs a function named", "spawn a function defined with `fn name(...)`, not a function value: "
                                      "`spawn worker(args)`."),
    (r"deadlock: every task is blocked", "every task waits in recv / join with nothing left to wake it: send before "
                                         "receiving, close finished channels, or use recv_timeout / try_recv."),
    (r"(send|recv) on a closed channel|close of a closed channel", "a closed channel takes no sends and closes "
                                                                   "once; try_recv / recv_timeout report a closed "
                                                                   "channel as `r.ok == false` without an error."),
    (r"join\(\) needs a task", "join(t) waits for a task; to join strings pass a separator: `join(list, sep)`."),
    (r"join\(\) needs a list of str", "join(list, sep) needs a list of str: convert elements with str(x) first."),
    (r"extern function .* can only be called", "extern functions can't be stored or passed: wrap the call in a "
                                               "`fn` and pass that."),
    (r"needs a type \(p: int\)", "extern declarations type every parameter and the result: "
                                "`extern fn f(x: int, s: str) -> float` (int int64 int32 uint8 float double float32 "
                                "bool logic str cstr ptr)."),
    (r"cannot find C function", "the symbol isn't in libSystem or the named library: check the spelling, or name the "
                                "library: `extern \"m\" fn ...`, `extern \"/path/libx.dylib\" { ... }`."),
    (r"out of range for (int32|uint8)", "the value doesn't fit the declared C type; check the extern declaration."),
    (r"is private to module", "names starting with `_` are private to their module: rename it, or call a public "
                              "function of the module that uses it."),
    (r"import cycle", "modules can't import each other in a cycle: move the shared definitions into a third module."),
    (r"cannot assign to imported name", "a module's globals can only be assigned inside that module: call a "
                                        "function of the module that sets it."),
    (r"is already imported in this file", "a file can't import a name and also define it: rename one, or use "
                                          "`import m` and `m.name`."),
    (r"is only allowed at the top level", "imports go at the top level of a file, not inside blocks or functions."),
    (r"also read at another index", "an array written as a[i] in a parallel body may only be read as a[i] (other "
                                    "iterations write the other elements): read from a separate array, or use a "
                                    "while loop."),
    (r"declared outside the loop", "parallel iterations can't update a shared variable: accumulate with a "
                                   "reduction, `let s = parallel sum i in a..b { ... }`, or write `a[i]`."),
    (r"may only be written at the loop index", "each iteration may write only its own element `a[i]` (i the loop "
                                               "variable)."),
    (r"cannot print in the body", "store values in an array (`out[i] = v`) and print after the loop."),
    (r"are the same array", "the array written in the body is also used under another name: copy it first or use "
                            "one name."),
    (r"float values are not supported on the GPU", "Metal has no f64: use `parallel for` (CPU) for float bodies, or "
                                                   "scaled ints on the GPU."),
    (r"\w+\(\) is not supported on the GPU", "a gpu loop can call only abs, min, max, sign, int, logic, trit, len, bit_*, "
                                            "tvec_get, tvec_len and parallel-safe top-level functions; drop `gpu` "
                                            "to run the loop on the CPU."),
    (r"not on a UTF-8 character boundary", "substr offsets are bytes and must not split a multi-byte character; "
                                           "get offsets from find() or skip bytes >= 128 together."),
    (r"format\(\): ", "format() needs exactly one argument per `{}`; write literal braces as {{ and }}."),
    (r"cannot parse", "parse_int / parse_float accept only a number (no spaces): trim(s) first, or check the input."),
    (r"unexpected character '([!@$^~`?:\\])'", lambda m, *_: {
        "!": "there is no `!`: logic NOT is unary `-` (`-b`), and not-equal is `!=`.",
        ":": "`:` only appears in type annotations (`let x: int = 1`, `fn f(n: int) -> int`), record types and literals; blocks use { }.",
        "?": "there is no ternary `?:`; use `match` (an expression) or if/else.",
    }.get(m.group(1), "this character is not part of tern's syntax.")),
    (r"unexpected 'newline'", "an expression continues on the next line only inside ( ) / [ ] or after an "
                              "operator at the end of the line (`a +` then `b`); otherwise a newline ends the "
                              "statement."),
    (r"unclosed '[(\[]'", "every ( and [ needs its closing ) / ]; newlines inside them are ignored, so the "
                          "error only shows at the end of the file: look for the missing bracket after this position."),
    (r"unexpected 'eof'", "the file ends in the middle of an expression: a trailing operator (`a +`) continues "
                          "onto the next line, so something is missing after it."),
    (r"expected '\{', got 'newline'", "the `{` of a block must be on the same line as its `if` / `while` / "
                                      "`for` / `fn` / `match` header."),
    (r"a tuple needs at least two items", "write `(a, b)` for a tuple, `(a)` or `a` for a plain value, "
                                          "`()` for unit."),
    (r"unexpected '(\+|\*|%|<<|>>|<=>|==|!=|<=|>=|<|>|=>)'", "a line can't start with an infix operator: a "
        "leading operator does not continue the previous line. Put the operator at the end of the previous "
        "line (`a +` newline `b`), or wrap the expression in ( )."),
    (r"expected ',', got 'e-?\d*'", "float literals have no exponent: write 100000.0 or 1.5 / 1000.0."),
    (r"expected end of statement, got '='", "only a variable or an element `a[i]` can be assigned; there is "
                                            "no `+=` or field assignment: write `x = x + 1`."),
    (r"unexpected 'else'", "`else` must be on the same line as the closing `}`: `} else {`."),
    (r"unexpected 'if'", "`if` is a statement, not an expression: use `match` for a value, "
                         "e.g. `let y = match c { true => 1, _ => 2 }`."),
    (r"unexpected 'fn'", "there are no anonymous functions: define `fn name(...) { ... }` first and use `name`."),
    (r"unexpected '/'", "comments start with `#`, not `//`."),
    (r"unexpected '(&&?|\|\|?)'", "`&` / `|` (and `&&` / `||`) are infix: `a && b`; a line can't start with one "
                                  "(put it at the end of the previous line)."),
    (r"unexpected '='", "there are no compound assignments: write `x = x + 1`, not `x += 1`."),
    # tensors (docs/LANGUAGE.md "Tensors")
    (r"dtypes differ \(convert with cast\)|'@' between tensor", "tensor operands need one dtype: convert one side "
        "with `cast(t, \"int64\")` (integer `@` gives int64 for any integer dtypes; qN tensors: cast first)."),
    (r"a scalar operand must be", "a scalar next to a tensor must have the element type: int for integer / qN "
                                  "dtypes, float for float32 / float64, trit for trit; convert with float(n) / int(x)."),
    (r"the dtype must be a string literal", "dtypes are static: write the literal, e.g. `zeros(\"int8\", [n])`, "
                                            "`cast(t, \"float32\")`."),
    (r"the shape must be a list literal", "the rank is static: write the shape as a list literal, e.g. "
                                          "`reshape(t, [rows, -1])` (one -1 is inferred)."),
    (r"tensor dtype must be|tensor rank must be", "annotate tensors as `tensor[int8, 2]`: a dtype (trit, ptrit, int8, int16, "
                                                  "int32, int64, q1..q31, float32, float64) and a rank 1..6."),
    (r"do not broadcast", "shapes broadcast from the last axis: each pair of dimensions is equal or one of them "
                          "is 1; `reshape(t, [n, 1])` adds an axis."),
    (r"where\(\): the mask must be", "a mask is an integer tensor (nonzero = take the first value): build it with "
                                     "`lt` / `le` / `gt` / `ge` / `eq` / `ne`, or `cast(t, \"int8\")` a float tensor first."),
    (r"one of the two values must be a tensor", "where() takes its dtype from a tensor value; for a 0 / 1 number "
                                                "tensor from a mask write `cast(mask, \"int64\")`."),
    (r"isqrt: negative argument", "isqrt() is the floor square root of non-negative integers: take `abs(t)` or "
                                  "`max(t, 0)` first."),
    (r"a ptrit tensor has rank 1 or 2", "ptrit (packed trits) holds a matrix (rank 2) or a row of one (rank 1): pack "
                                        "each matrix of a higher-rank trit tensor separately (`cast(t[i], \"ptrit\")`) "
                                        "or keep it as dtype trit."),
    (r"(assign\(\)|row assignment): shape .* does not fit", "the source must broadcast to the destination's shape "
                                                            "(its dimensions, from the last, equal or 1): slice or "
                                                            "reshape it first, or assign into a view (`assign(t[i], row)`)."),
    (r"trit_update(_fused)?: gradient must fit int32", "the trit update takes gradients in [-2^31, 2^31): shift them "
                                                      "down (`rshr(g, k)`) before the update."),
    (r"bitlinear_grad_dp(_gpu)?: the weights must be a whole ptrit matrix",
     "pass the weight matrix itself (a tensor[ptrit, 2] from cast / load_tensor / packed), not a slice or transpose: "
     "the workers read its packed storage."),
    (r"bitlinear_grad_dp(_gpu)?: (errors have|activations of shape|\d+ scales for)",
     "bitlinear_grad_dp(W, E, s, X, workers): W out x in (ptrit), E T x out (trit), s T scales (int64), X T x in "
     "(int8), one row of E and X per token."),
    (r"scatter_add\(\): src", "scatter_add(t, idx, src) adds src's rows at t's rows idx: shape(src) must be "
                              "shape(idx) + shape(t)[1..] (one row of t per index)."),
    # learn blocks (tern/learn.py, LANGUAGE.md §34)
    (r"is a frozen knob of learn \w+", "a frozen knob is part of the program that must stay the same; to change "
     "it, make it a `knob` (or declare a new variable with `let`)."),
    (r"is a knob( vector)? of learn \w+: only learning changes it", "knobs change only by learning: compute with a "
     "copy (`let a2 = a`, `let w2 = w[0..len(w)]`), or run the learn block again with a different spec."),
    (r"learn \w+ by gradient: the spec of a must line can't depend on knobs", "write the knob-dependent part after "
     "`on`: must Exact(0) on a * x - y instead of must Exact(a * x) on y."),
    (r"learn \w+ by gradient: \w+ is a spec on lists", "specs on lists (Ascending, Unordered, ...) count offending "
     "items and have no slope; learn them `by search` or `by explore`."),
    (r"learn \w+: (declare at least one knob|say what to learn)", "learn NAME { knob a in lo..hi; must SPEC on EXPR "
     "[for x in xs]; minimize EXPR } (LANGUAGE.md §34)."),
    (r"knob \w+: give its range", "knob a in lo..hi (lo <= a < hi, like for loops) or knob t: trit (-1..1); "
     "optionally `= init`."),
    (r"must: expected `must SPEC on EXPR`", "a must line names a spec and the value it constrains: must Near(10, 2) "
     "on a * b, must Ascending on f(xs) for xs in cases."),
    (r"forall \(a, b, \.\.\.\): two or more different names", "forall x in xs for one variable; forall (a, b) in ps for "
     "several, with ps a list of tuples: must Exact(max(a, b)) on f(a, b) forall (a, b) in [(0, 1), (2, 1)]."),
    (r"forall \(.*\) in \.\.\.: give a list of tuples", "a range covers one variable; for several, list the cases as "
     "tuples (`let ps: list[(int, int)] = []`, push((a, b)) in nested loops)."),
    (r"knob \w+\[\d+\] from a list of another length", "`knob w[N] ... from xs` starts w[i] at xs[i]: xs needs exactly "
     "N items."),
    # theorems and invariants (tern/prove.py, LANGUAGE.md §34)
    (r"theorem \w+ is false: at ", "the counterexample is a real input where the two sides differ: fix the function, "
     "the equation, or add the `requires` condition that excludes it."),
    (r"theorem \w+: can't prove it: the loop assigns", "proofs of loops are by induction: at the top of the loop body, "
     "write `invariant c * v == expression of the loop variable` for every variable the loop assigns (c not a "
     "multiple of 3), e.g. `invariant 2 * s == i * i - i` for s = 0 + 1 + ... + (i - 1)."),
    (r"does not preserve the invariant|does not hold on entry", "an invariant must hold at the top of the first "
     "iteration (lo) and again after the body runs once more (i + 1): check it by hand at i = lo and i = lo + 1."),
    (r"theorem \w+: can't prove it: .*outside the prover", "the prover handles int + - * << (by a literal), unary -, "
     "let / assignment / if / return, calls of this file's functions and for loops with invariants; move other "
     "code (division, lists, while) out of the functions the theorem is about."),
    (r"theorem \w+: could not prove it: where", "the prover found no counterexample but the two sides are different "
     "polynomials on that path: add a `requires` that excludes the path (comparisons of a variable with a constant "
     "or another variable), or restate the equation."),
    (r"a while loop needs `decreases EXPR`", "add a measure to the loop body, e.g. `decreases n - i`, and the "
     "invariants that keep it from wrapping (`invariant 0 <= i & i <= n`)."),
    (r"can't show the measure .* is >= 0", "the measure must be provably non-negative: bound the variables it uses "
     "with invariants (or `requires`); a difference like n - i can wrap unless both are bounded."),
    (r"is recursive: add `decreases EXPR` to theorem", "recursion is proved by induction on a measure: add "
     "`decreases n` (an expression of the theorem's variables that is >= 0 and smaller at each recursive call)."),
    (r"may not satisfy the theorem's requires", "the induction applies the theorem to the recursive call: its "
     "arguments must satisfy `requires` on that path (e.g. requires n >= 0 with a call f(n - 1) under n > 0)."),
    (r"must determine \w+\(\.\.\.\) for the induction", "write the theorem so it says what the function returns: "
     "`ensures c * f(n) == expression` (c not a multiple of 3)."),
    (r"is shared with another variable or list \(aliasing\)", "the prover changes a list only through its one "
     "variable: give the other name its own list (`let m = [l[0], l[1]]`), or change the list before sharing it."),
    (r"an index that is not a constant", "the prover knows list items at known positions: index with a value it "
     "can compute, or loop over the list with `for x in xs`."),
    (r"auto parallel reductions choose between", "a reduction runs on the CPU cores or the GPU: `let s = auto gpu "
     "parallel sum i in 0..n { ... }`."),
    # tensor equations (tern/equations.py, LANGUAGE.md §33) and their builtins
    (r"tensor equation for \w+: index \S+ has length", "every use of an index names axes of one length: check the "
     "tensors' shapes, or use different index names for different axes (`A[i, j] C[j, k]` contracts A's axis 1 with "
     "C's axis 0)."),
    (r"has no starting value: every equation for it reads", "a recursive tensor needs a base case: an equation that "
     "does not read its own cycle, e.g. `Anc[x, y] max= Parent[x, y]` before `Anc[x, z] max= Anc[x, y] Parent[y, z]`."),
    (r"on the left of the equation for \w+ does not appear on the right", "every index on the left must be an "
     "index of some tensor on the right (it gives the result's length); an index only on the right is aggregated."),
    (r"is an index name \(a name with '\)", "names with primes (p') are index names of tensor equations; elsewhere "
     "use an ordinary name (p2)."),
    (r"expected '=', '\+=', 'max=', 'min=' or 'avg=' in a tensor equation", "an equation is `T[i, ...] = rhs`; "
     "`max=` / `min=` / `avg=` aggregate with max / min / mean instead of the sum (`+=` is `=`)."),
    (r"an index with an offset or a window appears twice|a diagonal index can't be", "a repeated index is a "
     "diagonal (A[i, i], B[i, i] = ...): plain indices only; name the offset or pooled index differently."),
    (r"the equations for \w+ use different aggregations|avg= takes one equation", "the equations for one tensor are "
     "combined with their aggregation, so they must all use the same one (`=`, `max=`, `min=`; `avg=` alone)."),
    (r"an equations block holds at least one equation|expected a tensor equation", "equations { T[i, ...] = rhs ... }: "
     "one equation per line (LANGUAGE.md §33)."),
    (r"only the first argument may hold tensor references", "f(e, args...) applies f to e's value elementwise: write "
     "the other tensor in its own equation first."),
    (r"not a multiple of the pooling size", "X[x / S] pools S consecutive elements: the length of x must be a "
     "multiple of S (pad or slice the input)."),
    (r"(texp|tlog|tsqrt|ttanh|sigmoid)\(\): needs a float tensor", "the float functions take float32 / float64 "
     "tensors: `cast(t, \"float64\")` first (integer models: iexp, rshr)."),
    (r"(shift|unfold|tconcat|tfold)\(\): axis \S+ out of range", "axes count from 0 to rank - 1."),
    (r"negation inside a recursive cycle", "a relation may not depend on its own negation: compute the negated "
     "relation from tensors outside the cycle (stratified Datalog)."),
    (r"in a negated atom must appear in a positive atom", "not R(x) holds for the x the rule's positive atoms "
     "produce: add an atom that binds x (e.g. Person(x))."),
    (r"has \d+ arguments elsewhere, \d+ here", "a relation has one arity: every fact, rule head and use of it takes "
     "the same number of arguments."),
    (r"a fact holds objects", "facts are ground: Parent(Alice, Bob). A statement about every x is a rule: "
     "R(x) :- S(x)."),
    (r"a rule's head is a relation", "rules use parentheses: Head(x, y) :- Body(x, z), ...; brackets are for "
     "tensor equations (T[i, j] = ...)."),
    (r"grad: .* is not a tensor computed by this block", "grad Loss wrt W: Loss must be the left side of an equation "
     "in the same block."),
    (r"grad: no derivative for", "gradients flow through the arithmetic and exp log sqrt tanh sig sin cos relu abs step "
     "softmax norm; write the function with these, or compute it outside the block."),
    (r"(a sparse relation takes index names|sparse relation aggregate with =|is declared with \d+ arguments)",
     "sparse R(n, m) = tuples: R(x, y) with index names, in products aggregated with = (sums)."),
    (r"(tpad|tcrop)\(\): (cannot|the shape)", "tpad / tcrop take one length per axis: tpad's at least, tcrop's at most "
     "the tensor's."),
    (r"sjoin\(\): the keys", "sjoin(ka, kb) joins two rank-1 integer tensors (keys)."),
    (r"(bcast|sum_like)\(\): cannot", "bcast(t, like) / sum_like(t, like) follow numpy broadcasting: from the last "
     "axis, each of t's dimensions equals like's or is 1."),
    (r"(trange|tzeros)\(\): (length|bad shape)", "lengths are >= 0."),
    (r"expected end of statement, got '\^'", "^ (a power with an int literal exponent) exists only in tensor "
     "equations; elsewhere use x * x, or pow(x, y) for floats."),
    (r"index \S+ has no length", "an index used only as a value needs a length: declare it on the left "
     "(T[p: n, ...]) or use it alone in a tensor reference."),
    (r"tconcat\(\)(: shapes| between)", "tconcat(a, b, axis) joins tensors of one dtype and rank whose other "
     "dimensions are equal."),
    (r"rand32_at\(\): indices must be an integer tensor", "rand32_at(idx, seed, ctr) draws rand32's stream at flat "
     "indices: give an integer tensor of indices (cast a float one, or an int128 one, to int64 first)."),
    (r"topk\(\): k = ", "topk(t, k) picks k elements of every last-axis row: k must be in 0..shape(t)[-1]."),
    (r"topk\(\): needs an integer tensor", "topk() ranks integers: cast a float tensor first (`cast(t, \"int64\")`, "
     "after scaling), or use a narrower integer dtype than int128."),
    (r"(take_wsum|scatter_wadd)\(\): (table|t|indices|weights|src) must be a rank-2|differ in shape|"
     r"rows of idx, columns of t",
     "take_wsum(table, idx, w) and scatter_wadd(t, idx, w, src) take rank-2 integer tensors: table / t (R, n), "
     "idx and w (B, K) of one shape, src (B, n); reshape a single query to [1, K] (§31 \"Weighted gather / scatter\")."),
    (r"int128 converts only|not defined on int128|on tensor\[int128|\(not int128\)",
     "int128 tensors hold exact wide sums (`tsum(cast(x, \"int128\"))`) and the integer arithmetic on them; bring "
     "a result back with `cast(t, \"int64\")` (saturating) once it fits, before @, floats, files or to_ints."),
    (r"a fused block holds", "a `fused { ... }` block is one pass over tensors: only `let name = value`, "
                             "`assign(dst, value)` and a final value (a tuple for several results); compute other "
                             "things before or after the block."),
]
HINTS += [  # gpu kernels (docs/LANGUAGE.md §32, tern/gpuk.py)
    (r"integer / is not defined in a gpu kernel", "kernel integers are fixed-width: floordiv(a, b) floors, quot(a, b) "
                                                  "truncates like C; both give 0 for a zero divisor."),
    (r"% is not defined in a gpu kernel", "floormod(a, b) has the divisor's sign, rem(a, b) the dividend's (C's %); "
                                          "both give 0 for a zero divisor."),
    (r"is a ternary shift in tern: in a gpu kernel", "<< / >> multiply / divide by powers of 3; bit_shl(x, k) and "
                                                     "bit_shr(x, k) shift the binary digits (k modulo the width; bit_shr "
                                                     "is arithmetic on signed types)."),
    (r"operand types differ \(|argument types differ \(|cannot (assign|store) a .* convert explicitly",
     "gpu kernels have no implicit conversions: convert one side (int64(i), uint32(n), float32(x)); a literal takes "
     "the type of the other operand."),
    (r"the literal -?\d+ does not fit", "a literal takes the other operand's type and must fit it: convert the "
                                        "other side to a wider type, or write a value in range."),
    (r"an int literal where (float32|float16) is expected", "float literals have a decimal point: 2.0, not 2."),
    (r"a float literal where", "convert explicitly: float32(x) makes a float, int64(f) truncates one."),
    (r"race: ", "threads may not touch a location another thread wrote (or read, for a write) without a barrier() "
                "between, in threadgroup memory; in device memory not at all within one launch (atomics excepted): "
                "add the barrier, or split the work into two launches."),
    (r"barrier (in divergent control flow|after some threads)", "every thread of the threadgroup must reach the same "
                                                               "barrier(): move it out of the if / loop only some "
                                                               "threads take, and return only after the last one."),
    (r"needs every lane of the simdgroup active|a shuffle reads an inactive lane",
     "64-bit simdgroup reductions and shuffles read every lane: call them where the whole simdgroup is active "
     "(outside an `if` on lane_id), or reduce 32-bit values."),
    (r"in divergent control flow \(every lane of a simdgroup", "simdgroup matrix operations are done by the whole "
                                                              "simdgroup together: keep them out of control flow that "
                                                              "depends on the lane."),
    (r"must be the same in every lane of a simdgroup", "a matrix's offset, stride and array index are one value for "
                                                       "the whole simdgroup: compute them from simd_id(), group_id() "
                                                       "and loop counters, not lane_id()."),
    (r"the float accumulator could leave the exact range", "flush the float accumulators into integers before they "
                                                           "can pass 2^24: add int32(mat_elem(c, 0)) and "
                                                           "int32(mat_elem(c, 1)) to integer sums and set c = "
                                                           "mat_zeros() every 2^24 / max|a b| / 8 multiply-adds."),
    (r"simdgroup matrices hold integers", "the matrix units are used exactly, on integers: convert integer data "
                                          "with float16(x) / float32(x)."),
    (r"is out of range \(a float converts to an integer", "clamp the float into the integer type's range before "
                                                         "converting (clamp(f, -2147483648.0, 2147483647.0))."),
    (r"before any thread stored it \(atomic_store first", "threadgroup atomics start undefined: one thread "
                                                         "atomic_stores the initial value, then barrier(), then the "
                                                         "updates."),
    (r"simdgroup_barrier in divergent control flow", "every lane of the simdgroup must reach the same "
                                                     "simdgroup_barrier(): move it out of lane-dependent control flow."),
    (r"before any thread wrote it|before every element was written", "threadgroup memory starts undefined: write "
                                                                     "every element that is read, then barrier()."),
    (r"simdgroup operations need threadgroups of whole simdgroups", "use a threadgroup size that is a multiple of 32 "
                                                                    "(group 64, group [32, 4])."),
    (r"is a gpu kernel: run it with launch", "launch(k, groups, args...) runs a kernel: groups threadgroups (an int "
                                             "or a list of up to 3), then its arguments: tensors for buffers, ints and "
                                             "floats for scalars."),
    (r"is a gpu fn: only gpu code can call it", "gpu fns are called from gpu kernels and gpu fns; on the host, write "
                                                "an ordinary fn."),
    (r"which takes a tensor of dtype", "buffers take tensors of the same width: buf[int64] an int64 tensor, "
                                       "buf[int32] / buf[uint32] / buf[atomic_uint32] int32, buf[float16] int16 (the "
                                       "bits), buf[int8] / buf[uint8] int8 or trit, buf[float32] float32."),
    (r"must be contiguous \(contiguous\(t\)", "kernels index a buffer's elements in row-major order: pass "
                                                 "contiguous(t) for a transposed or sliced view."),
    (r"is not available in a gpu kernel", "gpu code calls gpu fns and the gpu builtins (docs/LANGUAGE.md §32): no "
                                          "host builtins, printing or allocation; compute on the host before or "
                                          "after the launch."),
    (r"a gpu kernel sees only its parameters", "pass the value as a kernel parameter (a scalar or a buffer)."),
    (r"gpu_fail\(code\): the code is a uint32", "gpu_fail takes a uint32 code naming the broken precondition: "
                                                "gpu_fail(3), or uint32(x) of a computed one."),
    (r"gpu kernel .+: gpu_fail\(\d+\) \(a broken precondition", "a thread of the kernel called gpu_fail: an input broke "
     "a helper's precondition, so it had no exact result (the codes are listed where the kernel's helpers are "
     "defined, e.g. examples/hybrid_int_kernels.tern's header). Find the upstream bug that produced the input; the "
     "error is raised when the host next waits for the GPU (in a batch: at its end), before anything after it runs."),
    (r"can call gpu_fail has at most \d+ buffers", "buffer index 30 of a kernel that can call gpu_fail holds its "
                                                  "status words: pass fewer buffers (pack small ones into one)."),
    (r"shared arrays are declared at the top level of a kernel|arrays are declared at the top level of a body",
     "declare shared / local / mats arrays at the start of the kernel's body; pass shared arrays to gpu fns as "
     "parameters (b: shared[int64])."),
    (r"cannot assign to '.+?' \(a parameter", "kernel parameters are read-only: `let n2 = n`, then change n2."),
    (r"unknown is not a value in a gpu kernel", "logic in gpu code is true / false (comparisons and simd_any / "
                                                "simd_all give those)."),
    (r"mat_elem\(m, e\): e is a literal", "each lane holds two elements of an 8 x 8 matrix: row mat_row(), columns "
                                           "mat_col() and mat_col() + 1, as mat_elem(m, 0) and mat_elem(m, 1)."),
    (r"at most 1024 threads per threadgroup", "Apple GPUs run at most 1024 threads in a threadgroup: use more "
                                              "threadgroups instead."),
    (r"parameter types are int64 uint64 int32 uint32 float32", "kernel scalars are fixed-width (int64 uint64 int32 "
                                                               "uint32 float32); arrays are buf[T] (device), and in "
                                                               "gpu fns also shared[T], local[T], mat[T], mats[T]."),
    (r"expected `group N`", "a kernel declares its threadgroup size: gpu kernel k(x: buf[int64]) group 256 { ... }"),
    (r"'gpu (kernel|fn)' is only allowed at the top level", "declare gpu kernels and gpu fns at the top level of a "
                                                            "file."),
    (r"launch: kernel .+ takes \d+ arguments after the groups", "launch(k, groups, ...) passes the kernel's "
                                                                "parameters in order after the threadgroup count."),
    (r"launch .+: groups is an int or a list", "groups counts threadgroups per axis: launch(k, 4, ...), "
                                               "launch(k, [8, 2], ...)."),
    (r"launch: the first argument must be a gpu kernel", "launch's first argument names a gpu kernel declared in "
                                                         "the program (or imported)."),
    (r"Metal could not compile the kernel", "a compiler bug: TERN_GPU_LOG=1 prints the generated Metal; the "
                                            "interpreter runs the kernel meanwhile."),
    (r"no Metal device \(gpu kernels need the GPU\)", "run the program in the interpreter (python -m tern), which "
                                                       "simulates the GPU, or on a Mac with Metal."),
    (r"no CUDA device \(gpu kernels need the GPU\)", "run the program in the interpreter (python -m tern), which "
                                                      "simulates the GPU, or on Linux with an NVIDIA GPU and its driver "
                                                      "(libcuda.so.1, or TERN_LIBCUDA=path)."),
]

HINTS = [(re.compile(p), h) for p, h in HINTS]

# Source-line patterns that explain a syntax error when the message alone is ambiguous.
LINE_HINTS = [
    (re.compile(r"//"), "comments start with `#`, not `//`."),
    (re.compile(r"[+\-*/%]="), "there are no compound assignments: write `x = x + 1`."),
    (re.compile(r"\bnot\s"), "there is no `not`: logic NOT is unary `-`."),
    (re.compile(r"\bfor\b"), "a for loop is `for i in lo..hi { ... }` (half-open int range) or `for x in xs { ... }`; no parentheses, no C-style for, no tuple patterns."),
    (re.compile(r"\b(break|continue)\b"), "`break` / `continue` stand alone as statements (no value or label) inside a while / for body."),
    (re.compile(r"\d\.?\d*[eE][+-]?\d"), "float literals have no exponent: write 100000.0 or 1.5 / 1000.0."),
    (re.compile(r"\belse\b"), "`else` must be on the same line as the `}` before it."),
]


def hint_for(message, src="", line=None, col=None):
    for pat, h in HINTS:
        m = pat.search(message)
        if m and h is not None:
            out = h(m, src, line, col) if callable(h) else h
            if out:
                return out
    if line and src and ("unexpected" in message or "expected" in message):
        text = source_line(src, line)
        for pat, h in LINE_HINTS:
            if pat.search(text):
                return h
    return None


# ------------------------------------------------------------------ names, lint


def names_in(src):
    """Identifiers in the source (best effort: works on code that doesn't tokenize too)."""
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", re.sub(r'"[^"\n]*"|#[^\n]*', " ", src)))


_BUILTINS = None


def builtin_names():
    global _BUILTINS
    if _BUILTINS is None:
        from .compiler import Checker
        from .interp import builtins
        _BUILTINS = set(builtins(lambda *_: None)) | set(Checker.BUILTINS) | set(Checker.POLYMORPHIC) | {"print", "INT_MAX"}
    return _BUILTINS


LINTS = [
    (re.compile(r"%\s*\w+\s*==\s*1\b"), "balanced remainder compared with 1", "balanced `%` returns -1, 0 or 1 for `% 2` (and can be negative in general), so "
                                       "`n % 2 == 1` is false for negative odd n; use `n % 2 != 0`."),
    (re.compile(r"(\w+)\s*<\s*len\((\w+)\)\s*&(?!&).*\b\2\["), "bounds check combined with `&` does not guard the index", "`&` does not short-circuit: the index on the right is "
                                                         "evaluated even when the bound check is false; use `&&`."),
]


def lint(src):
    out = []
    for i, text in enumerate(src.splitlines(), 1):
        code = re.sub(r'"[^"\n]*"|#.*', "", text)
        for pat, msg, hint in LINTS:
            m = pat.search(code)
            if m:
                out.append(Diagnostic(i, m.start() + 1, msg, hint, "warning"))
    return out


# ------------------------------------------------------------------ formatting


def source_line(src, line):
    lines = src.splitlines()
    return lines[line - 1] if line and 0 < line <= len(lines) else ""


def diagnose(err, src="", severity="error"):
    line, col, message = split_message(err)
    return Diagnostic(line, col, message, hint_for(message, src, line, col), severity)


def render(d, src="", filename="<input>"):
    """Compiler-style text: `file:line:col: error: message`, the source line, a caret, the hint."""
    where = f"{filename}:{d.line}:{d.col}" if d.line else filename
    out = [f"{where}: {d.severity}: {d.message}"]
    text = source_line(src, d.line)
    if text:
        out.append(f"  {d.line:>4} | {text}")
        out.append(f"       | {' ' * (max(d.col or 1, 1) - 1)}^")
    if d.hint:
        out.append(f"  hint: {d.hint}")
    return "\n".join(out)


def read_source(path):
    """The text of a file an error names; "<prelude>" is the prelude's source."""
    from .datatypes import PRELUDE, PRELUDE_FILE
    return PRELUDE if path == PRELUDE_FILE else Path(path).read_text()


def check_source(src, path=None):
    """Parse, link imports (relative to path), type-check with the compiler's Checker and generate
    the assembly (not assembled: code generation checks each instance of generic code): a list of Diagnostics, errors first. The checker stops at the first error, so
    there is at most one. An error inside an imported module has .file set (and is diagnosed
    against that file's source)."""
    from .compiler import Checker, CodeGen, load_program
    diags = []
    try:
        prog = load_program(src, path)
        checker = Checker()
        checker.program(prog)
        CodeGen(checker).program(prog)  # per-instance checks of generic code (e.g. task boundaries)
    except TernError as e:
        if e.file:
            d = diagnose(e, read_source(e.file))
            d.file = e.file
        else:
            d = diagnose(e, src)
        diags.append(d)
    except RecursionError:
        diags.append(Diagnostic(None, None, "program nests too deeply to check", None))
    return diags + lint(src)


def explain(err, src, filename="<input>"):
    """Shortcut: the rendered diagnostic for a TernError raised while running src."""
    return render(diagnose(err, src), src, filename)
