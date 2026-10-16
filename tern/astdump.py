"""A canonical text form of the parser's AST, for tern code that reads tern programs (docs/selfhost.md).

    uv run python -m tern.astdump prog.tern            # the parsed program (before imports are linked)
    uv run python -m tern.astdump prog.tern --linked   # after linking imports, the prelude and the std modules

The format is an s-expression; tern/std/sexpr.tern reads it back in tern (`sexpr.parse(text)`).

    node      (Kind@line:col field ...)      a parser node (a subclass of parser.Node); fields in dataclass order,
                                             without `pos`; markers after the fields: :name value
    record    (Kind field ...)               another dataclass (Arm: pattern body guard)
    list      [item ...]
    tuple     (tuple item ...)               (match patterns such as ("trit", 1))
    string    "..."                          escapes \\" \\\\ \\n \\t \\r, other control bytes as \\xHH
    int       42 / -7
    float     f:1.5                          (Python repr after f:)
    bool      true / false
    None      nil

Markers are attributes the parser attaches to nodes outside their fields: `invariant` and `decreases` on the
assert a loop's `invariant` / `decreases` line lowers to (the condition / measure), `knob` on a learn block's
knob bindings. A theorem (`theorem NAME(...) { ... }`) leaves no statement: dump_program adds one node
`(Theorem@line:col "name" [params] [requires] [ensures] decreases)` per theorem after the statements.

The parser lowers some constructs while parsing (equations, learn, auto loops, invariant): the dump shows the
lowered statements, exactly what the interpreter and the compiler run.
"""

import sys
from dataclasses import fields, is_dataclass

from . import parser as P

MARKERS = ("invariant", "decreases", "knob")


def _str(s):
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def dump(x):
    """The text of one AST value."""
    if x is None:
        return "nil"
    if x is True:
        return "true"
    if x is False:
        return "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"f:{x!r}"
    if isinstance(x, str):
        return _str(x)
    if isinstance(x, list):
        return "[" + " ".join(dump(i) for i in x) + "]"
    if isinstance(x, tuple):
        return "(tuple" + "".join(" " + dump(i) for i in x) + ")"
    if is_dataclass(x) and not isinstance(x, type):
        head = type(x).__name__
        if isinstance(x, P.Node):
            pos = x.pos or (0, 0)
            head += f"@{pos[0]}:{pos[1]}"
        parts = [head] + [dump(getattr(x, f.name)) for f in fields(x) if f.name != "pos"]
        for m in MARKERS:
            v = getattr(x, m, None)
            if v is not None:
                parts += [f":{m}", dump(v)]
        return "(" + " ".join(parts) + ")"
    raise TypeError(f"astdump: can't dump {type(x).__name__}")


def dump_program(src, file=None, linked=False):
    """The program's statements as a list, then its theorems."""
    p = P.Parser(src, file)
    prog = p.program()
    stmts = prog.stmts
    if linked:
        from .compiler import load_program
        stmts = load_program(src, file).stmts
    out = [dump(s) for s in stmts]
    for th in getattr(p, "theorems", []) or []:
        out.append(f"(Theorem@{th.pos[0]}:{th.pos[1]} {_str(th.name)} {dump(th.params)} {dump(th.requires)} "
                   f"{dump(th.ensures)} {dump(th.decreases)})")
    return "[" + "\n".join(out) + "]\n"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit("usage: python -m tern.astdump prog.tern [--linked]")
    src = open(args[0]).read()
    sys.stdout.write(dump_program(src, args[0], "--linked" in sys.argv))


if __name__ == "__main__":
    main()
