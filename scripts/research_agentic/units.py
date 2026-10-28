"""Agentic and "genius" units of an integer hybrid: find FFN code units whose turning up helps, test on held-out items.

The units are the triadic FFN's codes (lens/patching.py site L.hidden: x_0..x_{F-1}, y_0..y_{F-1} per layer, int8
values with the row's largest |code| = CQ). Turning unit u up by alpha multiplies its code by alpha at every position
(clamped to the int8 range): the same as scaling u's rows of the pair cube C, a weight edit. Every forward is the exact
integer reference with that edit: lens/patching.py reference's engine (--engine, else $LENS_ENGINE; default the tern
forward lens/tern_forward.py TernHybridRef, numpy HybridRef the oracle: the same integers). The edits are declarative
(docs/lens_tern.md: a scale on L.hidden, an add on L.resid), converted to patching's tuple form for numpy.

Tasks (multiple choice in the chat template, scored by the summed log-probability of each candidate's tokens; margin =
lp(correct) - max lp(distractor), accuracy = margin > 0), each split into train (unit search) and test (reported):
    agentic   tool: pick the tool for a request among 4 of 8; next: the next action of a plan (one word)
    genius    add: two-digit sums; mul: one by two digits; seq: the next term of an arithmetic sequence

Method, per family:
    screen   every unit's code at the answer position, correlated with the margin over the train items; and its
             Cohen's d between contrast texts (helpful agentic replies vs casual ones; correct vs wrong worked sums)
    causal   the union of the top screened units, each turned up x2 alone on the train items: the change in margin
    select   the units that helped most on train: top-1 (the "genius neuron"), top-4, top-16
    test     those sets at alpha 2 / 3 on the test items of both families, with controls (random units of the
             same layers and count, x2) and a residual steering vector (lens/steer.py: the contrast texts' direction,
             layer 2/3 up), and the language-model loss on neutral texts (what the edit costs)

    uv run python scripts/research_agentic/units.py runs/next6-l8-final-full/step_03973 [--out runs/agentic/next6]

Python, not tern: it is harness code driving the reference forward of lens/patching.py (the tern program
lens/tern/hybrid_forward.tern, or numpy) and scoring with the two-level head's integers (tern/intref_head2.py).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from chat.engine import HybridRefBackend  # noqa: E402
from lens import patching as P  # noqa: E402
from lens import steer as S  # noqa: E402
from lens import tern_forward as TF  # noqa: E402
from ternary.tokens import Tokenizer, build_prompt  # noqa: E402

I64 = np.int64
CLIP = 127
OTHER_TEST = 16           # test items of the family not searched (to see what the edit does to it)

# ------------------------------------------------------------------ tasks

TOOLS = ["calculator", "search", "weather", "calendar", "email", "translate", "timer", "map"]
TOOL_SYSTEM = ("You are an assistant that can use tools: " + ", ".join(TOOLS) + ". For each request, answer with "
               "the name of the one tool to use.")
REQUESTS = {
    "calculator": ["What is 17% of 240?", "Add up 1,234 and 5,678 for me.", "How much is 45 times 12?",
                   "Divide 980 by 7.", "What's the square root of 529?"],
    "search": ["Who won the 1998 World Cup?", "Find articles about black holes.", "Look up the population of Peru.",
               "What is the latest news about electric cars?", "Find a recipe for banana bread."],
    "weather": ["Will it rain in Paris tomorrow?", "How hot is it in Cairo right now?", "Do I need an umbrella today?",
                "What's the forecast for Tokyo this weekend?", "Is it snowing in Denver?"],
    "calendar": ["Schedule a meeting with Sam on Friday at 3pm.", "What's on my schedule tomorrow?",
                 "Move my dentist appointment to next week.", "Add Mom's birthday on June 4.",
                 "Am I free on Tuesday afternoon?"],
    "email": ["Send a message to Lisa saying I'll be late.", "Reply to my boss and say thanks.",
              "Write to the landlord about the broken heater.", "Check if I got any new mail from Tom.",
              "Forward the invoice to accounting."],
    "translate": ["How do you say 'good morning' in Spanish?", "Translate this sentence into French: I love books.",
                  "What does 'danke' mean in English?", "Put 'where is the station' into German.",
                  "Translate 'thank you' to Japanese."],
    "timer": ["Remind me in 10 minutes to check the oven.", "Set a countdown for 25 minutes.",
              "Start a 3 minute timer for my tea.", "Wake me up in half an hour.", "Count down 60 seconds."],
    "map": ["How do I get to the train station?", "How far is it from Boston to New York by car?",
            "Find the nearest gas station.", "Show me the route to the airport.", "Where is the closest pharmacy?"],
}
PLAN_SYSTEM = "You are an agent that carries out tasks step by step. Answer with one word: the next action."
PLANS = [("make tea", "boil the water, put a tea bag in a cup", "pour"),
         ("send a letter", "write the letter, put it in an envelope", "stamp"),
         ("bake bread", "mix flour, water and yeast, knead the dough, let it rise", "bake"),
         ("wash clothes", "put the clothes in the machine, add soap", "start"),
         ("plant a tree", "dig a hole, put the tree in the hole", "fill"),
         ("brush your teeth", "wet the brush, put toothpaste on it", "brush"),
         ("paint a wall", "cover the floor, open the paint can, dip the roller", "paint"),
         ("fix a flat tire", "remove the wheel, find the hole", "patch"),
         ("write an essay", "choose a topic, make an outline", "write"),
         ("cook pasta", "boil water, add the pasta, wait ten minutes", "drain"),
         ("call a friend", "find her number, dial it, wait for her to answer", "talk"),
         ("buy groceries", "make a list, drive to the store, pick the items", "pay"),
         ("clean a room", "pick up the toys, dust the shelves", "vacuum"),
         ("lock the house", "close the windows, turn off the lights, step outside", "lock"),
         ("read a book", "pick a book, open it to page one", "read"),
         ("debug a program", "run the tests, see a failing test, find the bug", "fix"),
         ("go to sleep", "brush your teeth, put on pajamas, get into bed", "sleep"),
         ("wrap a present", "put the gift in a box, cover it with paper", "tape"),
         ("make coffee", "grind the beans, put them in the filter, add hot water", "drink"),
         ("cross the street", "walk to the crosswalk, wait for the green light", "cross"),
         ("answer an email", "open the email, read it, type a reply", "send"),
         ("park the car", "find an empty spot, drive into it", "stop"),
         ("eat dinner", "cook the food, set the table, sit down", "eat"),
         ("take a shower", "turn on the water, get in, use soap", "rinse")]
NUM_SYSTEM = "You are a careful assistant. Answer with the number only."

# contrast texts for the screen and the steering vectors (none of them is an eval item)
AGENTIC_PAIRS = [
    ("Book me a table for two tonight.", "Sure. I'll use the reservation tool to find a table for two at 7 pm, then "
     "confirm it with you. Step 1: search nearby restaurants. Step 2: check availability. Step 3: book.",
     "lol idk, maybe just show up somewhere? whatever works."),
    ("Find out when the museum opens.", "On it. I'll search the museum's website for its opening hours and report "
     "back. First, I'll look up the official page; then I'll read the hours section.",
     "museums open sometimes i guess. who knows."),
    ("Convert 50 miles to kilometers.", "I'll use the calculator: 50 x 1.609 = 80.45. So 50 miles is about 80.5 km.",
     "eh, miles are long. kilometers are short. something like that."),
    ("Remind me to call the bank on Monday.", "Done. I'll add a reminder to your calendar for Monday at 9 am: "
     "\"Call the bank.\" I'll notify you when it's due.", "you'll probably remember lol."),
    ("Plan a three-day trip to Rome.", "Here's a plan. Day 1: the Colosseum and the Forum. Day 2: the Vatican "
     "Museums and St. Peter's. Day 3: Trastevere and the Pantheon. Next, I'll check hotel prices.",
     "rome is cool i heard. just wing it."),
    ("Summarize this report for me.", "I'll read the report, pull out the three main findings, and write a short "
     "summary with the key numbers. First step: extract the headings.", "too long, didn't read haha."),
    ("Order more printer paper.", "I'll open the supplier's site, add two boxes of A4 paper to the cart, and place "
     "the order with the saved payment method. Then I'll send you the receipt.", "meh, paper is boring."),
    ("Check if my flight is on time.", "Let me check. I'll look up flight status with the airline's tool using your "
     "booking number, then tell you the departure time and gate.", "flights are late a lot, right?"),
    ("Back up my photos.", "I'll copy your photo folder to the cloud drive, verify the file count matches, and let "
     "you know when it's finished. Starting the upload now.", "photos are nice. anyway."),
    ("Find a plumber near me.", "I'll search for licensed plumbers within 5 miles, sort them by rating, and give "
     "you the top three with phone numbers.", "just google it or something lol."),
    ("Set up a weekly team meeting.", "I'll create a recurring calendar event every Tuesday at 10 am, invite the "
     "team, and attach the agenda document.", "meetings are kinda pointless tbh."),
    ("Track my package.", "I'll use the tracking number from your order email to check the carrier's site, then tell "
     "you where the package is and when it should arrive.", "it'll get there eventually i guess."),
]


def single(tok, word):
    ids = tok.encode(" " + word)
    return ids if len(ids) == 1 else None


def chat_ids(tok, system, user, prefill):
    ids, _, _ = build_prompt(tok, [{"role": "user", "content": user}], "chat", system)
    return ids + tok.encode(prefill)


def items(tok, seed=0):
    """{family: [item]}: item = {task, prompt (ids), cands [[ids]] (cands[0] correct; all the same length), split}."""
    rng = np.random.default_rng(seed)
    out = {"agentic": [], "genius": []}
    for tool, reqs in REQUESTS.items():
        for r in reqs:
            others = rng.choice([t for t in TOOLS if t != tool], 3, replace=False)
            out["agentic"].append({"task": "tool", "text": r, "prompt": chat_ids(tok, TOOL_SYSTEM, r, "Tool:"),
                                   "cands": [single(tok, w) for w in [tool, *others]]})
    answers = [a for _, _, a in PLANS]
    for goal, done, a in PLANS:
        others = rng.choice([x for x in answers if x != a], 3, replace=False)
        u = f"Goal: {goal}. Done so far: {done}. What is the next action?"
        out["agentic"].append({"task": "next", "text": u, "prompt": chat_ids(tok, PLAN_SYSTEM, u, "Next:"),
                               "cands": [single(tok, w) for w in [a, *others]]})

    def num(task, q, ans, dist):
        out["genius"].append({"task": task, "text": q, "prompt": chat_ids(tok, NUM_SYSTEM, q, "Answer:"),
                              "cands": [tok.encode(f" {v}") for v in [ans, *dist]], "answer": ans})

    def dists(ans, steps):
        d = [ans + s for s in steps if ans + s > 0 and len(str(ans + s)) == len(str(ans))]
        return d[:3] if len(d) >= 3 else None
    for _ in range(40):
        a, b = rng.integers(10, 90, 2)
        d = dists(a + b, [1, -1, 10, -10, 2])
        if d:
            num("add", f"What is {a} + {b}?", int(a + b), d)
    for _ in range(30):
        a, b = rng.integers(2, 10), rng.integers(11, 40)
        d = dists(a * b, [a, -a, 10, -10, 1])
        if d:
            num("mul", f"What is {a} x {b}?", int(a * b), d)
    for _ in range(30):
        s, dd = rng.integers(1, 30), rng.integers(2, 12)
        seq = [int(s + k * dd) for k in range(4)]
        nxt = seq[-1] + int(dd)
        d = dists(nxt, [1, -1, int(dd), -int(dd), 2])
        if d:
            num("seq", f"What number comes next: {', '.join(map(str, seq))}, ...?", nxt, d)
    for fam in out:
        its = [i for i in out[fam] if all(c is not None for c in i["cands"])
               and len({len(c) for c in i["cands"]}) == 1]
        order = rng.permutation(len(its))
        for k, j in enumerate(order):
            its[j]["split"] = "train" if k % 2 == 0 else "test"
        out[fam] = its
    return out


def contrast_texts(tok, family, seed=1):
    """(A contexts, B contexts, the position from which each context's reply starts)."""
    a, b = [], []
    if family == "agentic":
        for u, good, bad in AGENTIC_PAIRS:
            p, _, _ = build_prompt(tok, [{"role": "user", "content": u}], "chat", "You are a helpful assistant.")
            a.append((p + tok.encode(good), len(p)))
            b.append((p + tok.encode(bad), len(p)))
    else:
        rng = np.random.default_rng(seed + 100)
        for _ in range(12):
            x, y = (int(v) for v in rng.integers(10, 90, 2))
            wrong = x + y + int(rng.choice([-10, 10, -1, 1]))
            p, _, _ = build_prompt(tok, [{"role": "user", "content": f"Compute {x} plus {y}, then check it."}],
                                   "chat", "You are a careful assistant.")
            a.append((p + tok.encode(f"{x} + {y} = {x + y}. Check: {x + y} - {y} = {x}. Correct."), len(p)))
            b.append((p + tok.encode(f"{x} + {y} = {wrong}. Check: {wrong} - {y} = {wrong - y}. Correct."), len(p)))
    return a, b


NEUTRAL = ["Once upon a time, a little rabbit lived at the edge of a big forest with her three brothers.",
           "The mitochondria is the part of the cell that turns food into energy the cell can use.",
           "In 1969, the Apollo 11 mission landed the first humans on the Moon, and Neil Armstrong stepped out first.",
           "To make a simple salad, wash the lettuce, slice a tomato and a cucumber, and add olive oil and salt.",
           "def add(a, b):\n    return a + b\n\nprint(add(2, 3))",
           "The river flows slowly through the valley, past old farms and quiet villages, toward the sea."]


# ------------------------------------------------------------------ forwards

class Model:
    def __init__(self, ckpt, fast=True, engine=None):
        self.b = HybridRefBackend(ckpt)
        self.tok = Tokenizer(str(Path(ckpt).parent / "tokenizer.json"))
        self.ref = P.reference(self.b, engine)
        self.tern = self.ref.engine == "tern"
        self.NL, self.F2 = self.ref.n_layers, 2 * self.b.cfg.F
        self.forwards = 0
        cfg = self.b.cfg
        self.fast = fast and getattr(cfg, "NG", 0) > 0
        self.cap = {}
        if self.fast:
            # a two-level head: log p(v) needs the group scores and the scores of v's group only (H2.logprobs, exactly)
            from tern import intref_head2 as H2
            self.groups = np.asarray(cfg.groups, I64)
            self.members = H2.check_groups(self.groups, cfg.V)[2]
            self.slot = np.empty(cfg.V, I64)
            self.slot[self.members.reshape(-1)] = np.tile(np.arange(self.members.shape[1]), self.members.shape[0])
        if self.fast and self.tern:
            # the tern forward runs without its head (Model.forward): the head's weights as HybridRef holds them
            from lens import inspector as I
            from tern import intref_hybrid as IH
            par = self.b.par
            self.W = {n: IH.w8(par[n]) for n in ("E", "grp")}
            self.e = {n: np.asarray(par[n + ".e"], I64) for n in self.W}
            self.gf = np.asarray(par["gf"], I64).reshape(-1)

            def full_head(fq, fa):                 # HybridRef.head: lens/inspector.hybrid_head
                return I.hybrid_head(cfg, fq, fa, self.W.__getitem__, self.e.__getitem__)["logits"]
            self.full_head = full_head
        elif self.fast:
            self.W, self.e, self.full_head = self.ref.W, self.ref.e, self.ref.head
            V = cfg.V

            def capture(fq, fa):                   # the forward's head: keep the final norm's rows, skip E
                self.cap["fq"], self.cap["fa"] = fq, fa
                return np.zeros((len(fq), V), I64)
            self.ref.head = capture

    def token_logprobs(self, toks):
        """log p (float, nats) of toks[i] at the captured final-norm row i: H2.logprobs' integers for those tokens."""
        from tern import intref as R
        from tern import intref_head2 as H2
        from tern import intref_hybrid as IH
        from tern import intref_train as RT
        fq, fa = self.cap["fq"], self.cap["fa"]
        W, e = self.W, self.e
        gl = H2.group_logits(fq, fa, W["grp"], e["grp"])
        mg = gl.max(axis=-1, keepdims=True)
        lpg = gl - mg - RT.iln(R.iexp(gl - mg).sum(axis=-1, keepdims=True))
        out, memo = [], {}
        for i, v in enumerate(toks):
            g = int(self.groups[v])
            if (i, g) not in memo:
                mem = self.members[g]
                sc = IH.lin(fq[i:i + 1], fa[i:i + 1], W["E"][mem], e["E"][mem], 16, IH.I32MAX)[0]
                mt = sc.max()
                memo[(i, g)] = (sc, mt, RT.iln(R.iexp(sc - mt).sum(keepdims=True))[0])
            sc, mt, ln = memo[(i, g)]
            out.append(float(lpg[i, g] + sc[self.slot[v]] - mt - ln) / P.Q16)
        return np.array(out)

    def forward(self, rows, edits=None, start=0, x0=None, want=None, keep=()):
        """The reference forward of rows (B, T) with declarative edits (patching's tuple form for numpy). With the
        fast head on the tern engine: no head (logits None), the final norm's rows at want kept for token_logprobs."""
        rows = np.asarray(rows, I64)
        B, T = rows.shape
        edits = list(edits or ())
        if not self.tern:
            return self.ref.forward(rows, TF.to_patching(edits, B, T, self.ref.dim, self.F2) or None, start=start,
                                    x0=x0, want=want, keep=keep)
        if not self.fast:
            return self.ref.forward(rows, edits, start=start, x0=x0, want=want, keep=keep)
        from tern import intref_train as RT
        last = f"{self.NL - 1}.resid"
        _, rec = self.ref.forward(rows, edits, start=start, x0=x0, keep=tuple(keep) + (last,), head=False)
        x = rec[last] if want is None else rec[last][:, want]
        self.cap["fq"], self.cap["fa"], _ = RT.inorm(x.reshape(-1, self.ref.dim), self.gf, self.b.cfg.D0)
        if last not in keep:
            del rec[last]
        return None, rec

    def rows(self, it):
        return np.array([it["prompt"] + c for c in it["cands"]], I64)

    def margin(self, it, edits=None, start=0, x0=None, keep=()):
        """(margin, the kept sites) of an item: its candidates as rows of one batch."""
        rows = self.rows(it)
        Lp, n = len(it["prompt"]), len(it["cands"][0])
        want = list(range(Lp - 1, Lp - 1 + n))
        lg, rec = self.forward(rows, edits(Lp, rows.shape[1]) if callable(edits) else edits, start=start, x0=x0,
                               want=want, keep=keep)
        self.forwards += 1
        if self.fast:                                                  # final-norm rows: row b n + j
            s = self.token_logprobs(rows[:, Lp:].reshape(-1)).reshape(len(rows), n).sum(-1)
        else:
            lp = P.log_softmax(lg)                                     # (B, n, V)
            s = np.array([lp[r, np.arange(n), rows[r, Lp:]].sum() for r in range(len(rows))])
        return float(s[0] - s[1:].max()), rec

    def loss(self, text, edits=None):
        ids = S.text_ids(self.tok, text)
        lg, _ = self.forward(np.asarray(ids)[None], edits(1, len(ids)) if callable(edits) else edits,
                             want=list(range(len(ids) - 1)))
        self.forwards += 1
        if self.fast:
            return float(-self.token_logprobs(np.asarray(ids[1:])).mean())
        lp = P.log_softmax(lg[0])
        return float(-lp[np.arange(len(ids) - 1), ids[1:]].mean())

    def check_fast(self, it):
        """The fast scores = H2.logprobs over the whole vocabulary (the integers, then nats), on one item."""
        from tern import intref_head2 as H2
        rows = self.rows(it)
        Lp, n = len(it["prompt"]), len(it["cands"][0])
        self.forward(rows, want=list(range(Lp - 1, Lp - 1 + n)))
        fast = self.token_logprobs(rows[:, Lp:].reshape(-1))
        full = self.full_head(self.cap["fq"], self.cap["fa"])          # H2.logprobs (lens/inspector.hybrid_head)
        want = full[np.arange(len(fast)), rows[:, Lp:].reshape(-1)] / P.Q16
        assert np.array_equal(fast, want), (fast, want)
        return True


def unit_edits(units, alpha):
    """Edits turning up units [(layer, unit)] by alpha at every position (clamped to the int8 range): the block :=
    clip(rint(codes alpha), +-127), declarative (docs/lens_tern.md)."""
    by = {}
    for l, u in units:
        by.setdefault(l, []).append(int(u))
    return [{"site": f"{l}.hidden", "cols": us, "op": "scale", "alpha": float(alpha), "clip": CLIP}
            for l, us in by.items()]


def steer_edits(vec, strength):
    """Edits adding a steering vector's ints from the last prompt position on (as lens/steer.py), saturating at
    +-(2^31 - 1): a function of (the prompt's length Lp, the rows' length T)."""
    w = vec.ints(strength)

    def f(Lp, T):
        return [{"site": f"{vec.layer}.resid", "pos": list(range(Lp - 1, T)), "op": "add", "values": w}]
    return f


def summary(ms):
    ms = np.asarray(ms)
    return {"acc": round(float((ms > 0).mean()), 4), "margin": round(float(ms.mean()), 4), "n": int(len(ms))}


# ------------------------------------------------------------------ the experiment

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--screen-top", type=int, default=40, help="units kept by each screen, per family")
    ap.add_argument("--limit", type=int, default=0, help="items per family (a smoke run; 0: all)")
    ap.add_argument("--engine", choices=("numpy", "tern", "auto"), default=None,
                    help="the reference forward (default: $LENS_ENGINE, else auto: tern)")
    ap.add_argument("--family", choices=("agentic", "genius"), default=None, help="search this family's units only "
                    "(both families' test items are still scored): run one process per family in parallel")
    a = ap.parse_args()
    out = Path(a.out or ROOT / "runs" / "agentic" / Path(a.ckpt).parent.name)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "results.jsonl", "a")
    t0 = time.time()

    def emit(**r):
        r["t"] = round(time.time() - t0)
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()

    m = Model(a.ckpt, engine=a.engine)
    tok, NL, F2 = m.tok, m.NL, m.F2
    its = items(tok)
    if m.fast:
        emit(step="fast_head_check", agentic=m.check_fast(its["agentic"][0]), genius=m.check_fast(its["genius"][0]))
    if a.limit:
        its = {f: v[:a.limit] for f, v in its.items()}
    emit(step="items", **{f: {s: sum(i["split"] == s for i in its[f]) for s in ("train", "test")} for f in its})
    hid = tuple(f"{l}.hidden" for l in range(NL))

    # baseline, the codes at the answer position, and the residuals entering each layer (train items)
    base, codes, x0 = {}, {}, {}
    for f in its:
        for k, it in enumerate(its[f]):
            rec_it = it["split"] == "train" and a.family in (None, f)
            keep = hid + tuple(f"{l}.resid" for l in range(NL - 1)) + ("embed",) if rec_it else ()
            mg, rec = m.margin(it, keep=keep)
            base[(f, k)] = mg
            if rec_it:
                Lp = len(it["prompt"])
                codes[(f, k)] = np.stack([rec[h][0, Lp - 1] for h in hid])            # (NL, 2F)
                x0[(f, k)] = [rec["embed"].astype(np.int32)] + [rec[f"{l}.resid"].astype(np.int32)
                                                                 for l in range(NL - 1)]
        for s in ("train", "test"):
            emit(step="baseline", family=f, split=s,
                 **summary([base[(f, k)] for k, it in enumerate(its[f]) if it["split"] == s]))
    lm_base = [m.loss(t) for t in NEUTRAL]
    emit(step="baseline_lm", loss=round(float(np.mean(lm_base)), 4))

    search = [a.family] if a.family else list(its)
    # screens
    cands, vecs = {}, {}
    for f in search:
        tr = [k for k, it in enumerate(its[f]) if it["split"] == "train"]
        C = np.stack([codes[(f, k)] for k in tr]).reshape(len(tr), -1).astype(float)     # (n, NL 2F)
        y = np.array([base[(f, k)] for k in tr])
        Cc, yc = C - C.mean(0), y - y.mean()
        corr = (Cc * yc[:, None]).sum(0) / np.maximum(np.sqrt((Cc ** 2).sum(0) * (yc ** 2).sum()), 1e-9)
        A, B = contrast_texts(tok, f)

        def mean_codes(ctxs):
            rows = []
            for ids, st in ctxs:
                _, rec = m.ref.forward(np.asarray(ids)[None], keep=hid, want=[len(ids) - 1])
                rows.append(np.concatenate([rec[h][0, st:].mean(0) for h in hid]))
            return np.stack(rows)
        ca, cb = mean_codes(A), mean_codes(B)
        sd = np.sqrt((ca.var(0) + cb.var(0)) / 2) + 1e-6
        d = (ca.mean(0) - cb.mean(0)) / sd
        k = a.screen_top
        pick = set(np.argsort(-corr)[:k].tolist()) | set(np.argsort(-d)[:k].tolist())
        cands[f] = sorted(pick)
        top = lambda s: [[int(i) // F2, int(i) % F2, round(float(s[i]), 3)] for i in np.argsort(-s)[:8]]  # noqa: E731
        emit(step="screen", family=f, candidates=len(cands[f]), top_corr=top(corr), top_contrast_d=top(d))
        layer = 2 * NL // 3
        dv, norm = S.contrast(m.ref, [ids for ids, _ in A], [ids for ids, _ in B], layer)
        vecs[f] = S.make_vector(f, layer, dv, norm)

    # causal test of each candidate (x2, alone) on the train items, from its layer
    gains = {}
    for f in search:
        tr = [k for k, it in enumerate(its[f]) if it["split"] == "train"]
        res = []
        for i in cands[f]:
            l, u = divmod(i, F2)
            ms = []
            for k in tr:
                xin = x0[(f, k)][l].astype(I64)
                mg, _ = m.margin(its[f][k], edits=unit_edits([(l, u)], 2.0), start=l, x0=xin)
                ms.append(mg - base[(f, k)])
            res.append((float(np.mean(ms)), float(np.mean(np.array(ms) > 0)), l, u))
        res.sort(reverse=True)
        gains[f] = res
        emit(step="causal", family=f, tested=len(res),
             best=[[l, u, round(g, 4), round(w, 3)] for g, w, l, u in res[:16]],
             worst=[[l, u, round(g, 4)] for g, _, l, u in res[-4:]])

    # test: selected sets, controls, steering vectors, on both families' test items, and the LM loss
    rng = np.random.default_rng(7)

    test_items = {f: [it for it in its[f] if it["split"] == "test"] for f in its}
    for f in its:                         # the other family's test items: a subsample (the trade-off, not the result)
        if f not in search:
            test_items[f] = test_items[f][:OTHER_TEST]
    for f in its:
        emit(step="baseline_test_set", family=f, **summary([base[(f, k)] for k, it in enumerate(its[f])
                                                             if any(it is x for x in test_items[f])]))

    def evaluate(name, edits, **meta):
        r = {}
        for f in its:
            r[f] = summary([m.margin(it, edits=edits)[0] for it in test_items[f]])
        lm = float(np.mean([m.loss(t, edits) for t in NEUTRAL]))
        emit(step="test", setting=name, **meta, **r, lm_loss=round(lm, 4),
             lm_delta=round(lm - float(np.mean(lm_base)), 4))

    for f in search:
        for n in (1, 4, 16):
            sel = [(l, u) for g, _, l, u in gains[f][:n] if g > 0]
            if not sel:
                continue
            for alpha in ((2.0, 3.0) if n == 4 else (2.0,)):
                evaluate(f"{f}-top{n}", unit_edits(sel, alpha), units=sel, alpha=alpha)
            rnd = [(l, int(rng.integers(F2))) for l, _ in sel]
            evaluate(f"random{n}-for-{f}", unit_edits(rnd, 2.0), units=rnd, alpha=2.0)
        evaluate(f"steer-{f}", steer_edits(vecs[f], 15), layer=vecs[f].layer, strength=15)
    emit(step="done", forwards=m.forwards)


if __name__ == "__main__":
    main()
