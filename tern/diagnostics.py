"""Turn TernErrors into actionable diagnostics: source line, caret, and a fix hint.

A TernError's text is "line:col: message" (or just "message" for errors without a position,
e.g. compiled-program runtime errors). `diagnose(error, src)` returns a Diagnostic with a hint
picked from a table of known messages, plus hints from the offending source line itself (C /
Python habits such as `//` comments, `&&`, `+=`, `a[i] = v`). Undefined names get near-miss
suggestions from the names in the program and the builtins.

`lint(src)` adds warnings for valid code that probably doesn't do what was meant (balanced `%`
compared with 1, non-short-circuit `&` guarding an index).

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
    frozenset({"int", "str"}): "strings can't be combined with numbers (no concatenation or formatting): "
                               "pass separate arguments, `print(\"n =\", n)`.",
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
               "ints", "floats", "fmatrix", "tstate"}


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
    if op == "+":
        return "strings can't be concatenated: print the parts as separate arguments, `print(a, b)`."
    if op in ("==", "!="):
        return "strings can't be compared: represent choices as ints, trits or logic values instead."
    return f"'{op}' is not defined on strings; strings are only for printing and file paths."


def _not_defined(m, *_):
    what, typ = m.group(1), m.group(2)
    if typ == "str" and what.startswith("'"):
        return _not_defined_str(what.strip("'"))
    if what == "print":
        if typ.startswith(("map[", "set[")):
            return ("compiled code can't print a map or set: loop over map_items(m) / set_items(s) and print "
                    "the parts.")
        if typ.startswith("list"):
            return "compiled code can't print a list: print the elements in a loop (`print(l[i])`), or `len(l)`."
        if typ == "unit":
            return "this value is () — the function has no `return value` (the last expression is not returned)."
        return f"print can't show {typ} in compiled code."
    if what == "len()" and typ == "str":
        return "len() on strings works only in the interpreter; strings are opaque in compiled code."
    if typ == "logic" and what in ("'<'", "'<='", "'>'", "'>='", "'<=>'"):
        return "logic values have no order; use `==` / `!=` or match on true/false/unknown."
    if typ == "logic" and what == "int()":
        return "int() is not defined on logic: `match b { true => 1, false => 0, unknown => 0 }` or `int(trit(b))`."
    if typ == "trit" and what in ("'+'", "'-'", "'*'", "'/'", "'%'"):
        return "arithmetic isn't defined on trits: convert with `int(t)` (-1/0/1)."
    if typ == "float" and what in ("'%'", "'&'", "'|'", "'<<'", "'>>'"):
        return "float supports only + - * / and comparisons; convert with int(x) first."
    if typ.startswith(("map[", "set[")) and what in ("'=='", "'!='"):
        return "maps and sets can't be compared with ==; compare len() and look up each key."
    if typ.startswith("list") and what in ("'=='", "'!='"):
        return "lists can't be compared with ==; compare lengths and elements in a loop."
    return None


def _undefined(m, src, *_):
    name = m.group(1)
    special = {
        "not": "there is no `not`: logic NOT is unary `-` (`-b`), or compare `b == false`.",
        "and": "there is no `and`: logic AND is `&` (not short-circuiting).",
        "or": "there is no `or`: logic OR is `|` (not short-circuiting).",
        "for": "a for loop is `for i in lo..hi { ... }` or `for x in xs { ... }` (no parentheses, no C-style "
               "`for (;;)`).",
        "in": "`in` only appears in a loop header: `for x in xs { ... }`.",
        "break": "`break` is a statement on its own (no value, no label), inside a while / for body.",
        "continue": "`continue` is a statement on its own (no label), inside a while / for body.",
        "null": "there is no null/None; use a sentinel value such as -1.",
        "None": "there is no null/None; use a sentinel value such as -1.",
        "nil": "there is no null/None; use a sentinel value such as -1.",
        "True": "logic literals are lowercase: `true`, `false`, `unknown`.",
        "False": "logic literals are lowercase: `true`, `false`, `unknown`.",
        "sqrt": "there is no sqrt: write Newton's method (see the idioms in docs/LANGUAGE.md).",
        "pow": "there is no pow: multiply in a loop.",
        "append": "lists grow with `push(l, v)`.",
        "str": "there is no str(): print values as separate arguments, `print(\"n =\", n)`.",
        "range": "there is no range(): loop with `for i in lo..hi { ... }` (half-open).",
        "enumerate": "there is no enumerate: `for i in 0..len(xs) { let x = xs[i] ... }`.",
        "floor": "there is no floor: `int(x)` rounds to nearest; for ints see floordiv in docs/LANGUAGE.md.",
        "round": "use `int(x)`, which rounds to nearest (ties to even).",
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
    # recoverable errors: `?`, unwrap / expect (docs/LANGUAGE.md section 20)
    (r"'\?' on (Option|Result)|because it uses '\?'",
     "`x?` returns the Err / None it meets from the enclosing function, so every `return` there must give the "
     "same kind with the same error type. Convert first: `map_err(r, f)?` changes the error, `ok_or(o, err)?` "
     "turns an Option into a Result, `ok(r)?` a Result into an Option."),
    (r"'\?' outside a function", "`?` returns from the enclosing function; at the top level use `match`, "
                                 "`unwrap_or(x, default)`, `expect(x, msg)`, or move the code into a function."),
    (r"'\?' inside a parallel body", "a parallel body is not a function: compute the Option / Result values "
                                     "before the loop, or handle them with `match` / `unwrap_or` inside it."),
    (r"(?:'\?'|unwrap\(\)|expect\(\)) needs an Option or Result",
     "`?`, unwrap and expect take an Option (Some / None) or a Result (Ok / Err); a plain value needs none of them."),
    (r"uses '\?' but never returns a value", "a function that uses `?` returns an Option / Result: give it a "
                                             "final `return Ok(value)` (or `return Some(value)`)."),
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
        f"chan[T] task[T], (A, B), fn(A) -> B, user types; a lowercase name is a type parameter only if "
        f"declared: fn f[{m.group(1)}](x: {m.group(1)}).")),
    (r"type mismatch: (.+?) vs (.+)", _type_mismatch),
    (r"'(.+?)' between (\S+) and (\S+)", _between),
    (r"(.+?) is not defined on (.+)", _not_defined),
    (r"(abs|min|max)\(\) got float", "abs/min/max work on ints only; for floats write "
                                     "`if x < 0.0 { x = 0.0 - x }` or compare with `<`."),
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
    (r"comparisons don't chain", "write `a < b & b < c` (note: `&` evaluates both sides)."),
    (r"index (-?\d+) out of range", "indices run from 0 to len-1 (no negative indexing). `&` / `|` don't "
                                    "short-circuit: a guard like `i < len(l) & l[i] > 0` still evaluates l[i]; nest ifs."),
    (r"slice (-?\d+)\.\.(-?\d+) out of range", "a[lo..hi] is half-open and needs 0 <= lo <= hi <= len(a) "
                                               "(no negative indices); a[n..n] is the empty slice."),
    (r"slice .* is not on a UTF-8 character boundary", "string slices count bytes; both ends must start a "
                                                       "character (non-ASCII characters are 2-4 bytes)."),
    (r"tvec element assignment needs a variable", "tvecs are values: `v[i] = t` rebinds the variable v. Copy "
                                                  "the element out, change it, store it back: `let v = xs[0]; "
                                                  "v[1] = '+'; xs[0] = v`."),
    (r"cannot assign to a slice", "assign elements one at a time (`a[i] = v` in a while loop), or build a new "
                                  "value and rebind the variable."),
    (r"division by zero", "check the divisor first (`if d != 0 { ... }`)."),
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
    (r"at most 8 arguments", "pass at most 8 arguments to nested functions / function values: group them in a list."),
    (r"unterminated string", "strings end at the next `\"` on any line and have no escapes."),
    (r"trit literal must be", "trit literals are exactly '-', '0' or '+'; strings use double quotes."),
    (r"balanced literal needs digits", "`0t` literals use the digits + - 0, most significant first: 0t+-0+ is 19."),
    (r"recursive type", "a value is used as if it contained itself (e.g. pushing a list into itself)."),
    (r"has no field", "fields exist only on the records builtins return (e.g. load_model); there are no user records."),
    (r"negative shift", "shift counts must be >= 0."),
    (r"is not hashable", "map keys and set elements must be int, trit, logic, str, or tuples / records / sum "
                         "values of those; for a float key use a scaled int (`int(x * 1000.0)`) or `str(x)`."),
    (r"cannot index (map|set)\b","maps and sets are not indexed: map_get(m, k) (an Option), "
                                  "map_get_or(m, k, default), map_set(m, k, v), set_has(s, k)."),
    (r"cannot index", "only lists, tvecs and int/float vectors can be indexed; strings can't."),
    (r"unexpected character '([!@$^~`?:\\])'", lambda m, *_: {
        "!": "there is no `!`: logic NOT is unary `-` (`-b`), and not-equal is `!=`.",
        ":": "there are no type annotations or `:` syntax; blocks use { }.",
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
    (r"unexpected '&'", "logic AND is a single `&` (there is no `&&`)."),
    (r"unexpected '\|'", "logic OR is a single `|` (there is no `||`)."),
    (r"unexpected '='", "there are no compound assignments: write `x = x + 1`, not `x += 1`."),
]
HINTS = [(re.compile(p), h) for p, h in HINTS]

# Source-line patterns that explain a syntax error when the message alone is ambiguous.
LINE_HINTS = [
    (re.compile(r"//"), "comments start with `#`, not `//`."),
    (re.compile(r"&&"), "logic AND is `&`, not `&&`."),
    (re.compile(r"\|\|"), "logic OR is `|`, not `||`."),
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
    (re.compile(r"(\w+)\s*<\s*len\((\w+)\)\s*&.*\b\2\["), "bounds check combined with `&` does not guard the index", "`&` does not short-circuit: the index on the right is "
                                                         "evaluated even when the bound check is false; nest the ifs."),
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
            d = diagnose(e, Path(e.file).read_text())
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
