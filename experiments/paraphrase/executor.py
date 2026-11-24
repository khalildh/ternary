"""External deterministic runtime (NOT in weights). Typed protocol:
CALL <id> (<int>,<int>)  -> int. Reads tool definition from the frozen registry circuit,
type-checks, executes primitive semantics table."""
import math, re
from registry_circuit import describe_tool
VERB_FN = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
           "max": max, "min": min, "rem": lambda x, y: x % y, "fdiv": lambda x, y: x // y,
           "gcd": math.gcd}
MOD_FN = {"id": lambda v: v, "neg": lambda v: -v, "dbl": lambda v: 2 * v, "inc": lambda v: v + 1,
          "dec": lambda v: v - 1, "sq": lambda v: v * v}
PAT = re.compile(r"^CALL (\d+) \((-?\d+),(-?\d+)\)$")

def execute(W, call):
    m = PAT.match(call)
    if not m:
        return ("ERR_SYNTAX", None)
    tid, a, b = int(m[1]), int(m[2]), int(m[3])
    d = describe_tool(W, tid)
    if d is None:
        return ("ERR_UNKNOWN_TOOL", None)
    if d["sig"] != "int,int->int":
        return ("ERR_TYPE", None)
    x, y = (a, b) if d["order"] == "xy" else (b, a)
    if d["verb"] in ("rem", "fdiv") and y == 0:
        return ("ERR_DOMAIN", None)
    return ("OK", MOD_FN[d["mod"]](VERB_FN[d["verb"]](x, y)))

def truth(verb, mod, a, b):
    return MOD_FN[mod](VERB_FN[verb](a, b))
