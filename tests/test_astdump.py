"""The AST interchange format (tern/astdump.py) and its reader in tern (tern/std/sexpr.tern): docs/selfhost.md."""

from tern import astdump
from tern.interp import Interpreter

SRC = r'''theorem t(x) {
    ensures x == x
}
let s = "a\"b\\c\n\t"
print(s, 1.5, true, -3)
let r = match 1 { 1 => 2, _ => 3 }
fn f(n) {
    let acc = 0
    for i in 0..n {
        invariant acc == i * 0
        acc = acc + 0
    }
    return acc
}
'''

READER = r'''import sexpr
let v = unwrap(sexpr.parse(read_file(args()[0])))
let xs = sexpr.items(v)
print(len(xs), sexpr.kind(xs[0]), sexpr.line(xs[0]), sexpr.col(xs[0]))
print(sexpr.str_of(sexpr.field(sexpr.field(xs[0], 1), 0)) == "a\"b\\c\n\t")
let args1 = sexpr.items(sexpr.field(xs[1], 1))
print(sexpr.kind(args1[1]), sexpr.field(args1[1], 0))
let body = sexpr.items(sexpr.field(sexpr.field(xs[3], 2), 0))
print(sexpr.kind(body[1]), sexpr.kind(sexpr.marker(sexpr.items(sexpr.field(sexpr.field(body[1], 3), 0))[0], "invariant")))
print(sexpr.kind(xs[4]), sexpr.str_of(sexpr.field(xs[4], 0)))
print(sexpr.parse("(Name@1:2 \"x\""), sexpr.parse("[1 2] 3"))
'''


def test_dump_format():
    text = astdump.dump_program(SRC)
    assert text.startswith(r'[(Let@4:1 "s" (Literal@4:9 "a\"b\\c\n\t") nil)')
    assert "(Literal@5:10 f:1.5)" in text
    assert '(Arm (tuple "int" 1) (Literal@6:24 2) nil)' in text
    assert ":invariant (Binary@" in text
    assert text.rstrip().endswith('(Binary@2:15 "==" (Name@2:13 "x") (Name@2:18 "x"))] nil)]')


def test_reader_in_tern(tmp_path):
    path = tmp_path / "prog.ast"
    path.write_text(astdump.dump_program(SRC))
    out = []
    Interpreter(out=out.append, argv=[str(path)]).run(READER)
    assert out == ["5 Let 4 1", "true", 'Literal SFloat("1.5")', "For Binary", "Theorem t",
                   'Err("unclosed Name") Err("unexpected text at byte 6")'], out
