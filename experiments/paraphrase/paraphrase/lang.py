"""Request templates (what the user says) and definition renderer (how the frozen registry's
fields are verbalized). Request and definition wordings share no op/modifier key words."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# verb phrase variants: (text, flipped) ; flipped=True means text mentions b before a
VERB_P = {
 "add": [("{a} plus {b}", 0), ("add {b} to {a}", 1), ("the total of {a} and {b}", 0)],
 "sub": [("{a} take away {b}", 0), ("subtract {b} from {a}", 1), ("{a} less {b}", 0)],
 "mul": [("{a} times {b}", 0), ("multiply {a} by {b}", 0), ("{a} groups of {b}", 0)],
 "max": [("the bigger of {a} and {b}", 0), ("whichever is greater , {a} or {b}", 0), ("the maximum of {a} and {b}", 0)],
 "min": [("the lesser of {a} and {b}", 0), ("whichever is lower , {a} or {b}", 0), ("the minimum of {a} and {b}", 0)],
 "rem": [("{a} modulo {b}", 0), ("the leftover when {b} goes into {a}", 1), ("the residue of {a} after dividing by {b}", 0)],
}
# OOV verb phrases: words never used in any training template
VERB_OOV = {
 "add": [("{a} augmented by {b}", 0)], "sub": [("deduct {b} from {a}", 1)], "mul": [("{a} scaled by {b}", 0)],
 "max": [("the top value among {a} and {b}", 0)], "min": [("the bottom value among {a} and {b}", 0)],
 "rem": [("the excess once {b} divides {a}", 1)],
}
MOD_P = {
 "id": ["and leave it", "with no change", "with nothing further"],
 "neg": ["and negate it", "then take its opposite", "and report the additive inverse"],
 "dbl": ["and double it", "then take twice that", "and give double the outcome"],
 "inc": ["then increment it", "then step it up", "and then the next integer after that"],
 "dec": ["then decrement it", "then step it down", "and then the integer just before that"],
 "sq": ["and square it", "then raise that to the second power", "and then that number to the power of 2"],
}
TRAIN_FRAMES = ["what is {E} ?", "please compute {E} .", "can you work out {E} ?", "tell me {E} ."]
HELD_FRAMES = ["can you tell me {E} ?", "please work out {E} .", "what is {E} , please ?"]  # recombined seen frame words

def request(verb, mod, frame, vi, mi, oov=False):
    vt, flipped = (VERB_OOV if oov else VERB_P)[verb][vi]
    e = vt + " " + MOD_P[mod][mi]
    # numbers become positional placeholders <n1>,<n2> by TEXT order (no op normalization)
    first, second = ("{b}", "{a}") if flipped else ("{a}", "{b}")
    e = e.replace(first, "<n1>").replace(second, "<n2>")
    return frame.replace("{E}", e), flipped

VERB_DEF = {"add": "the sum of {A} and {B}", "sub": "{A} minus {B}", "mul": "the product of {A} and {B}",
            "max": "the larger of {A} and {B}", "min": "the smaller of {A} and {B}",
            "rem": "the remainder of {A} divided by {B}", "fdiv": "the floor quotient of {A} divided by {B}",
            "gcd": "the greatest common divisor of {A} and {B}"}
MOD_DEF = {"id": "returned unchanged", "neg": "then sign-flipped", "dbl": "then multiplied by two",
           "inc": "then increased by one", "dec": "then decreased by one", "sq": "then multiplied by itself"}
def definition(d):
    if d is None or d["verb"] == "<none>": return "<none>"
    A, B = ("the first input", "the second input") if d["order"] == "xy" else ("the second input", "the first input")
    return "takes two whole numbers ; result is " + VERB_DEF[d["verb"]].format(A=A, B=B) + " , " + MOD_DEF[d["mod"]]
