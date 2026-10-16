"""Tokenizer."""

from dataclasses import dataclass

from .runtime import INT_MAX, TernError, parse_ternary

# Lt / Eq / Gt are the trits '-' / '0' / '+': reserved words, read as trit literals everywhere, so a
# three-way match reads `match a <=> b { Lt => ..., Eq => ..., Gt => ... }`.  Uppercase because
# lowercase lt / eq / gt are tensor builtins and ordinary names, and a lowercase pattern binds.
TRIT_WORDS = {"Lt": -1, "Eq": 0, "Gt": 1}
KEYWORDS = {"let", "fn", "return", "if", "else", "while", "match", "rot", "spawn", "true", "false", "unknown", "extern"}
OPERATORS = ["<=>", "=>", "->", "==", "!=", "<=", ">=", "<<", ">>", "..", "&&", "||", "@",
             "+", "-", "*", "/", "%", "&", "|", "<", ">", "=", "(", ")", "{", "}", "[", "]", ",", ";", ".", "_", ":", "?",
             "^"]  # ^: powers in tensor equations only (tern/equations.py)
# A newline after one of these (an infix operator, `=`, `=>`) continues the expression on the next
# line: a statement can never end with one.  A leading operator does not continue (`-x` is a statement).
CONTINUE_AFTER = {"+", "-", "*", "/", "%", "@", "&", "|", "&&", "||", "<", ">", "<=", ">=", "==", "!=", "<=>", "<<", ">>",
                  "=", "=>", "->"}
OPENERS, CLOSERS = {"(": ")", "[": "]", "{": "}"}, {")", "]", "}"}


def int_literal(value, text, pos):
    """Ints are 40-trit: a literal outside -INT_MAX..INT_MAX is an error (not silently wrapped)."""
    if abs(value) > INT_MAX:
        raise TernError(f"integer literal {text} is out of range (|n| <= INT_MAX = {INT_MAX})", pos)
    return value


ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"'}


@dataclass
class Token:
    kind: str  # int, float, trit, str, name, iname (an index name with primes: p'), keyword, op, newline, eof
    value: object
    pos: tuple
    text: str | None = None  # how a trit was written when it is a word (Lt / Eq / Gt), for messages


def tokenize(src, file=None):
    """file: the source's path, added to every position (line, col, file) for an imported module."""
    tokens, i, line, col = [], 0, 1, 1
    brackets = []  # open ( [ { tokens: newlines are insignificant inside ( ) and [ ], significant in { }
    where = (lambda: (line, col)) if file is None else (lambda: (line, col, file))

    def add(kind, value, length):
        nonlocal i, col
        tokens.append(Token(kind, value, where()))
        i += length
        col += length

    while i < len(src):
        c = src[i]
        if c == "\n":
            prev = tokens[-1] if tokens else None
            if (brackets and brackets[-1].value != "{") or (
                    prev is not None and prev.kind == "op" and prev.value in CONTINUE_AFTER):
                i += 1  # inside ( ) / [ ], or after an operator: the expression continues
            else:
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
            if src[j : j + 1] == "'" and not (src[j + 1 : j + 2] in ("+", "-", "0") and src[j + 2 : j + 3] == "'"):
                while src[j : j + 1] == "'":  # p', p'': an index name of a tensor equation (tern/equations.py)
                    j += 1
                add("iname", src[i:j], j - i)
                continue
            if word in TRIT_WORDS:
                add("trit", TRIT_WORDS[word], j - i)
                tokens[-1].text = word
                continue
            add("keyword" if word in KEYWORDS else "name", word, j - i)
        else:
            op = next((o for o in OPERATORS if src.startswith(o, i)), None)
            if op is None:
                raise TernError(f"unexpected character {c!r}", where())
            add("op", op, len(op))
            if op in OPENERS:
                brackets.append(tokens[-1])
            elif op in CLOSERS and brackets:
                brackets.pop()
    if brackets and brackets[-1].value != "{":
        t = brackets[-1]
        raise TernError(f"unclosed {t.value!r}: no matching {OPENERS[t.value]!r} before the end of the file", t.pos)
    tokens.append(Token("eof", None, where()))
    return tokens
