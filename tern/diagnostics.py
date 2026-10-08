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
    if what == "print":
        if typ.startswith("list"):
            return "compiled code can't print a list: print the elements in a loop (`print(l[i])`), or `len(l)`."
        if typ == "unit":
            return "this value is () — the function has no `return value` (the last expression is not returned)."
        return f"print can't show {typ} in compiled code."
    if what in ("str()", "format()") and typ.startswith("list"):
        return "compiled code can't turn a list into text: build the string from the elements, `out = out + str(l[i])`."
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
    if typ.startswith("list") and what in ("'=='", "'!='"):
        return "lists can't be compared with ==; compare lengths and elements in a loop."
    return None


def _undefined(m, src, *_):
    name = m.group(1)
    special = {
        "not": "there is no `not`: logic NOT is unary `-` (`-b`), or compare `b == false`.",
        "and": "there is no `and`: logic AND is `&` (not short-circuiting).",
        "or": "there is no `or`: logic OR is `|` (not short-circuiting).",
        "for": "there is no plain `for` loop: use `let i = 0; while i < n { ...; i = i + 1 }` "
               "(`parallel for i in a..b { }` is only for independent iterations).",
        "break": "there is no `break`: put the loop in a function and `return` from it.",
        "continue": "there is no `continue`: wrap the rest of the loop body in an `if`.",
        "null": "there is no null: a missing value is `None` of `Option` (`Some(x)` / `None`, then `match`).",
        "nil": "there is no nil: a missing value is `None` of `Option` (`Some(x)` / `None`, then `match`).",
        "True": "logic literals are lowercase: `true`, `false`, `unknown`.",
        "False": "logic literals are lowercase: `true`, `false`, `unknown`.",
        "append": "lists grow with `push(l, v)`.",
        "range": "there is no range: use a while loop with an index (or `parallel for i in a..b` for independent "
                 "iterations).",
        "dict": "there are no maps / dicts yet: use parallel lists of keys and values (docs/LANGUAGE.md §24).",
        "map": "there are no maps / dicts or a builtin map(): write a while loop (docs/LANGUAGE.md §9 has map / fold).",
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
    (r"condition must be logic, got (.+)", _condition),
    (r"condition is unknown", "the condition evaluated to `unknown`; handle all three cases with "
                              "`match c { true => ..., false => ..., unknown => ... }`."),
    (r"type mismatch: (.+?) vs (.+)", _type_mismatch),
    (r"'(.+?)' between (\S+) and (\S+)", _between),
    (r"(.+?) is not defined on (.+)", _not_defined),
    (r"^(\w+)\(\) got (int|float)\b", lambda m, *_: f"{m.group(1)}() got the wrong number type and nothing converts "
                                                    f"implicitly: `float(n)` / `int(x)` (math builtins such as sqrt "
                                                    f"take floats: `sqrt(4.0)`)."),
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
    (r"comparisons don't chain", "write `a < b & b < c` (note: `&` evaluates both sides)."),
    (r"index (-?\d+) out of range", "indices run from 0 to len-1 (no negative indexing). `&` / `|` don't "
                                    "short-circuit: a guard like `i < len(l) & l[i] > 0` still evaluates l[i]; nest ifs."),
    (r"division by zero", "check the divisor first (`if d != 0 { ... }`)."),
    (r"(\S+)\(\) takes (\d+) arguments?, got (\d+)", "pass exactly the declared number of arguments; there are no "
                                                     "default or variadic parameters."),
    (r"cannot infer the type", "the compiler couldn't infer a type, often an empty list `[]` that is never "
                               "pushed to or an unused parameter; give it a use or start the list with an element."),
    (r"return outside a function", "`return` is only allowed inside `fn`; at the top level just stop."),
    (r"is already defined", "`print` and `INT_MAX` can't be redefined, and top-level function names must be unique."),
    (r"is not callable", "only functions can be called; check that the name isn't shadowed by a variable."),
    (r"at most 8 arguments", "compiled calls pass at most 8 arguments (extern functions too): group them in a list."),
    (r"unterminated string", "strings end at the next unescaped `\"`; write a quote inside a string as `\\\"`."),
    (r"unknown escape", "string escapes are \\n \\t \\r \\\\ and \\\" only; for other characters use chr(code)."),
    (r"trit literal must be", "trit literals are exactly '-', '0' or '+'; strings use double quotes."),
    (r"balanced literal needs digits", "`0t` literals use the digits + - 0, most significant first: 0t+-0+ is 19."),
    (r"recursive type", "a value is used as if it contained itself (e.g. pushing a list into itself)."),
    (r"has no field", "check the field name: a record has only the fields its builtin (or definition) gives it."),
    (r"negative shift", "shift counts must be >= 0."),
    (r"cannot index", "only lists, strings (bytes), tvecs and int/float vectors can be indexed; strings and tvecs are "
                      "immutable (no `s[i] = v`)."),
    (r"(strings|tvec values) are immutable", "build a new value instead: `substr` / `+` / `replace` for strings, "
                                             "`tvec(list)` from a changed list of trits for tvecs."),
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
    (r"not on a UTF-8 character boundary", "substr offsets are bytes and must not split a multi-byte character; "
                                           "get offsets from find() or skip bytes >= 128 together."),
    (r"format\(\): ", "format() needs exactly one argument per `{}`; write literal braces as {{ and }}."),
    (r"cannot parse", "parse_int / parse_float accept only a number (no spaces): trim(s) first, or check the input."),
    (r"unexpected character '([!@$^~`?:\\])'", lambda m, *_: {
        "!": "there is no `!`: logic NOT is unary `-` (`-b`), and not-equal is `!=`.",
        ":": "there are no type annotations or `:` syntax; blocks use { }.",
        "?": "there is no ternary `?:`; use `match` (an expression) or if/else.",
    }.get(m.group(1), "this character is not part of tern's syntax.")),
    (r"unexpected 'newline'", "expressions, argument lists and list literals must fit on one line: "
                              "there is no line continuation (only { } blocks and match arms span lines). "
                              "Split long expressions with intermediate `let`s."),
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
    (re.compile(r"\b(for|break|continue)\b"), "there is no plain for loop (only `parallel for i in a..b` with independent iterations) and no break / continue: use while, and return from a function to stop early."),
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
    """Parse, link imports (relative to path) and type-check with the compiler's Checker (no code
    generation): a list of Diagnostics, errors first. The checker stops at the first error, so
    there is at most one. An error inside an imported module has .file set (and is diagnosed
    against that file's source)."""
    from .compiler import Checker, load_program
    diags = []
    try:
        Checker().program(load_program(src, path))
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
