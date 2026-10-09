"""Tokenizer."""

from dataclasses import dataclass

from .runtime import INT_MAX, TernError, parse_ternary

KEYWORDS = {"let", "fn", "return", "if", "else", "while", "match", "rot", "spawn", "true", "false", "unknown", "extern"}
OPERATORS = ["<=>", "=>", "->", "==", "!=", "<=", ">=", "<<", ">>", "..",
             "+", "-", "*", "/", "%", "&", "|", "<", ">", "=", "(", ")", "{", "}", "[", "]", ",", ";", ".", "_", ":", "?"]
def int_literal(value, text, pos):
    """Ints are 40-trit: a literal outside -INT_MAX..INT_MAX is an error (not silently wrapped)."""
    if abs(value) > INT_MAX:
        raise TernError(f"integer literal {text} is out of range (|n| <= INT_MAX = {INT_MAX})", pos)
    return value


ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"'}


@dataclass
class Token:
    kind: str  # int, float, trit, str, name, keyword, op, newline, eof
    value: object
    pos: tuple


def tokenize(src, file=None):
    """file: the source's path, added to every position (line, col, file) for an imported module."""
    tokens, i, line, col = [], 0, 1, 1
    where = (lambda: (line, col)) if file is None else (lambda: (line, col, file))

    def add(kind, value, length):
        nonlocal i, col
        tokens.append(Token(kind, value, where()))
        i += length
        col += length

    while i < len(src):
        c = src[i]
        if c == "\n":
            add("newline", None, 1)
            line, col = line + 1, 1
        elif c in " \t\r":
            i += 1
            col += 1
        elif c == "#":
            while i < len(src) and src[i] != "\n":
                i += 1
        elif src.startswith("0t", i):
            j = i + 2
            while j < len(src) and src[j] in "+-0":
                j += 1
            if j == i + 2:
                raise TernError("balanced literal needs digits from + - 0 after 0t", where())
            add("int", int_literal(parse_ternary(src[i + 2 : j]), src[i:j], where()), j - i)
        elif c.isdigit():
            j = i
            while j < len(src) and src[j].isdigit():
                j += 1
            if src[j : j + 1] == "." and src[j + 1 : j + 2].isdigit():
                j += 1
                while j < len(src) and src[j].isdigit():
                    j += 1
                add("float", float(src[i:j]), j - i)
            else:
                add("int", int_literal(int(src[i:j]), src[i:j], where()), j - i)
        elif c == "'":
            if src[i + 1 : i + 2] not in ("+", "-", "0") or src[i + 2 : i + 3] != "'":
                raise TernError("trit literal must be '-', '0' or '+'", where())
            add("trit", {"-": -1, "0": 0, "+": 1}[src[i + 1]], 3)
        elif c == '"':
            j, chars = i + 1, []  # escapes: \n \t \r \\ \"
            while j < len(src) and src[j] != '"':
                if src[j] == "\\":
                    esc = ESCAPES.get(src[j + 1 : j + 2])
                    if esc is None:
                        raise TernError(f"unknown escape {src[j : j + 2]!r} in string", where())
                    chars.append(esc)
                    j += 2
                else:
                    chars.append(src[j])
                    j += 1
            if j >= len(src):
                raise TernError("unterminated string", where())
            add("str", "".join(chars), j - i + 1)
        elif c.isalpha() or (c == "_" and src[i + 1 : i + 2].isalnum()):
            j = i
            while j < len(src) and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            add("keyword" if word in KEYWORDS else "name", word, j - i)
        else:
            op = next((o for o in OPERATORS if src.startswith(o, i)), None)
            if op is None:
                raise TernError(f"unexpected character {c!r}", where())
            add("op", op, len(op))
    tokens.append(Token("eof", None, where()))
    return tokens
