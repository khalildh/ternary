"""Activation steering for the integer models, after Modulo (github.com/EigenformAI/modulo; docs/steering.md): a
steering vector is a direction of the residual stream after one layer, added at every position from the prompt's
last on (so every generated token is steered), and a controller lets the user, an agent (the MCP server) or the
model itself turn vectors on and off with Modulo's rails.

Strength is Modulo's unit: a percentage of the typical residual norm at the vector's layer. The direction is a unit
vector (float); at strength s the decoder adds round(s / 100 * norm * unit), an int64 vector in the residual's own
integer format, so the steered forward stays integer (tern/intref.py and tern/intref_hybrid_decode.py Decoder.steer:
a saturating add after the layer). norm is measured on the extraction texts (positions >= 1: position 0, BOS, is the
attention sink and its norm an outlier) or, for a dictionary feature, on a calibration text.

Vectors (<model dir>/steering/<name>.npz: `unit` (D,) float64 and `meta`, a json array: layer, norm, description,
sign_convention, min, max, source; reports.jsonl next to them):
    extract       contrastive texts: mean(residual over A's texts) - mean(over B's) (ActAdd / CAA on text sets)
    extract_last  contrastive system prompts, as Modulo: the residual at the last prompt position of chat prompts
                  that ask the same questions under system text A and B
    dict:SITE:F   a sparse dictionary's feature (lens/dictionaries.py, an SAE of resid.L): its decoder direction
    STARTERS      the starter set, extracted on first use (`ensure_starters`) for a model with no vectors

The controller (Steering) is Modulo's SteeringAgent state, rule for rule: a vector applied by the model takes effect
on its next turn, one applied between turns (by the user, an agent) on the coming turn; after its first steered turn
it decays by DECAY a turn and expires below FLOOR; at most MAX_ACTIVE at once; strengths clamped to [-MAX_STRENGTH,
MAX_STRENGTH] and the vector's own range; a dropped vector can't be re-applied for COOLDOWN turns; a steered reply
that degenerates into repetition (is_degenerate) is discarded, every vector dropped and the turn regenerated without
steering (chat/server.py). The model's tools are JSON objects in its reply, {"name": "steer" | "drop" | "report",
"arguments": {...}}, found by a JSON decoder (find_tool_calls).

    uv run python -m lens.steer list --model M
    uv run python -m lens.steer extract --model M --name joy --a happy.txt --b sad.txt [--layer L]
    uv run python -m lens.steer try --model M --vector joy --strength 8 --text "Once upon a time"
"""

import argparse
import hashlib
import json
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ternary.tokens import BOS, build_prompt

from . import patching as P
from .dictionaries import model_dir

# Modulo's rails (modulo/agent.py)
DECAY = 0.85
FLOOR = 0.1
MAX_ACTIVE = 4
MAX_STRENGTH = 15.0
COOLDOWN = 2
DEFAULT_RANGE = (-10.0, 10.0)
STARTER_MAX = 15.0        # the starters' range: joy at +-15 stayed coherent on base-v3 (docs/steering.md, Measured)
MAX_NOTES = 2000
REPORT_SCHEMA = 1
CALIBRATION = "Once upon a time, there was a little girl who liked to read books about the stars and the sea."

# The starter set: contrastive texts in the registers our corpora have (TinyStories, web text, chat)
STARTERS = [
    {"name": "joy", "description": "Happier (positive) or sadder (negative) text.",
     "sign_convention": "positive = happy, cheerful; negative = sad, gloomy",
     "a": ["She laughed and danced, so happy that the sun was shining.",
           "The children cheered with joy when they saw the big birthday cake.",
           "What a wonderful day! Everyone was smiling and having fun.",
           "He was delighted and hugged his best friend with a big grin.",
           "The puppy wagged its tail, full of joy, and played in the park.",
           "We had the best time ever, laughing and singing all afternoon.",
           "I am so glad and grateful; this is the happiest moment of my life.",
           "The garden was bright and cheerful, and the birds sang sweetly."],
     "b": ["She cried alone in her room, so sad that the rain kept falling.",
           "The children were miserable when they saw the broken birthday cake.",
           "What a terrible day. Everyone was frowning and nobody had fun.",
           "He was heartbroken and sat by himself with tears in his eyes.",
           "The puppy whimpered, lonely and cold, and lay still in the dark.",
           "We had the worst time ever, crying and arguing all afternoon.",
           "I am so sad and hopeless; this is the saddest moment of my life.",
           "The garden was grey and gloomy, and the birds were silent."]},
    {"name": "formal", "description": "More formal (positive) or more casual (negative) register.",
     "sign_convention": "positive = formal, written; negative = casual, chatty",
     "a": ["We hereby inform you that the meeting has been postponed until further notice.",
           "The committee shall review the proposal and submit its findings in due course.",
           "Please find attached the requested documents for your consideration.",
           "It is respectfully submitted that the evidence does not support this conclusion.",
           "The results of the study indicate a significant correlation between the variables.",
           "Applicants are required to provide proof of residence prior to enrollment.",
           "We regret to inform you that your application was not successful.",
           "The board of directors approved the annual budget at its regular session."],
     "b": ["hey so the meeting's off for now, no idea when it's back lol",
           "yeah we'll look at it and get back to you at some point",
           "here's the stuff you wanted, check it out",
           "nah i don't think that's right, doesn't really add up tbh",
           "turns out those two things kinda go together a lot",
           "you gotta show you live here before you sign up",
           "sorry dude, didn't work out this time",
           "so the bosses said ok to the money plan for this year"]},
    {"name": "story", "description": "More narrative fiction (positive) or more expository, factual text (negative).",
     "sign_convention": "positive = storytelling; negative = explanation, facts",
     "a": ["Once upon a time, a little fox lived in a cozy den under an old oak tree.",
           "One day, Tom found a shiny key in the sand and wondered what it could open.",
           "The princess looked out of the tower and saw a dragon flying over the hills.",
           "Lily and her brother ran into the woods, where a talking owl was waiting.",
           "Long ago, in a small village by the sea, there lived a brave fisherman.",
           "Max opened the door and gasped: the room was full of glowing butterflies.",
           "The old man smiled and began to tell the children a story about the moon.",
           "After the storm, Sam and his dog went out to look for the lost boat."],
     "b": ["Photosynthesis is the process by which plants convert light energy into chemical energy.",
           "The French Revolution began in 1789 and transformed the political landscape of Europe.",
           "A prime number is a natural number greater than one with no divisors other than one and itself.",
           "The heart pumps blood through the arteries, which carry oxygen to the body's tissues.",
           "Inflation measures the rate at which the general level of prices rises over time.",
           "Water boils at 100 degrees Celsius at sea level and freezes at zero degrees.",
           "The mitochondria produce most of the energy a cell needs through respiration.",
           "Rivers erode their banks and carry sediment downstream toward the ocean."]},
]


# ------------------------------------------------------------------ vectors

def steer_dir(model_path):
    return model_dir(model_path) / "steering"


NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}$")


@dataclass
class Vector:
    name: str
    layer: int
    unit: np.ndarray            # (D,) float64, unit length
    norm: float                 # the typical residual norm at layer (integer units)
    description: str = ""
    sign_convention: str = ""
    min: float = DEFAULT_RANGE[0]
    max: float = DEFAULT_RANGE[1]
    source: str = ""
    sha256: str | None = None   # of its file

    def ints(self, strength):
        """The int64 vector the decoder adds at strength (% of the residual norm)."""
        return np.rint(self.unit * (float(strength) / 100.0 * self.norm)).astype(np.int64)

    def summary(self):
        return {"name": self.name, "layer": self.layer, "norm": round(self.norm, 1), "description": self.description,
                "sign_convention": self.sign_convention, "min": self.min, "max": self.max, "source": self.source}


def make_vector(name, layer, direction, norm, **meta):
    d = np.asarray(direction, np.float64)
    n = float(np.linalg.norm(d))
    if not (n > 0 and math.isfinite(n)):
        raise ValueError(f"vector {name!r}: zero or non-finite direction (the two sides are the same?)")
    return Vector(name, int(layer), d / n, float(norm), **meta)


def save(vec, model_path):
    if not NAME.match(vec.name) or vec.name.startswith("dict:"):
        raise ValueError(f"vector name {vec.name!r}: letters, digits, _ . - (at most 64)")
    d = steer_dir(model_path)
    d.mkdir(parents=True, exist_ok=True)
    meta = {k: getattr(vec, k) for k in ("layer", "norm", "description", "sign_convention", "min", "max", "source")}
    f = d / f"{vec.name}.npz"
    np.savez(f, unit=vec.unit, meta=np.array(json.dumps(meta)))
    vec.sha256 = hashlib.sha256(f.read_bytes()).hexdigest()
    return f


def load(f):
    f = Path(f)
    with np.load(f) as z:
        meta = json.loads(str(z["meta"]))
        unit = np.asarray(z["unit"], np.float64)
    v = make_vector(f.stem, meta["layer"], unit, meta["norm"], description=meta.get("description", ""),
                    sign_convention=meta.get("sign_convention", ""), min=float(meta.get("min", DEFAULT_RANGE[0])),
                    max=float(meta.get("max", DEFAULT_RANGE[1])), source=meta.get("source", ""))
    if abs(float(np.linalg.norm(unit)) - 1.0) < 1e-12:
        v.unit = unit   # (a saved unit vector as stored: renormalizing moves an ulp, and the decoder's ints with it)
    v.sha256 = hashlib.sha256(f.read_bytes()).hexdigest()
    return v


def load_all(model_path):
    d = steer_dir(model_path)
    return {f.stem: load(f) for f in sorted(d.glob("*.npz"))} if d.is_dir() else {}


# ------------------------------------------------------------------ extraction

def residuals(ref, ids, layer):
    """The residual after layer (T, D) int64 of one context."""
    ids = list(ids)[:ref.max_len]
    _, rec = ref.forward(np.asarray(ids)[None], keep=(f"{layer}.resid",), want=[len(ids) - 1])   # (the head: once)
    return rec[f"{layer}.resid"][0]


def text_ids(tok, text):
    return [BOS] + tok.encode(text)


def contrast(ref, a_ids, b_ids, layer, at="mean"):
    """(mean A - mean B, the residual norm): per context the residual's mean over positions >= 1 (at "mean") or the
    last position's (at "last")."""
    def side(ctxs):
        acts, norms = [], []
        for ids in ctxs:
            x = residuals(ref, ids, layer).astype(np.float64)
            x = x[1:] if len(x) > 1 else x
            acts.append(x.mean(0) if at == "mean" else x[-1])
            norms.extend(np.linalg.norm(x, axis=1))
        if not acts:
            raise ValueError("each side needs at least one text")
        return np.mean(acts, axis=0), norms
    ma, na = side(a_ids)
    mb, nb = side(b_ids)
    return ma - mb, float(np.mean(na + nb))


def default_layer(ref):
    """Two thirds of the way up: on base-v3 (d768 L12) joy moved the happy-vs-sad log-odds 1.5x as much at layers 8
    and 10 as at the middle layer 6, and hardly at all at layers 2 and 4 (docs/steering.md, Measured)."""
    return 2 * ref.n_layers // 3


def extract(backend, tok, name, a, b, layer=None, **meta):
    """A vector from contrastive texts a, b (lists of strings), saved under the model's steering/."""
    ref = P.reference(backend)
    layer = default_layer(ref) if layer is None else check_layer(ref, layer)
    d, norm = contrast(ref, [text_ids(tok, t) for t in a], [text_ids(tok, t) for t in b], layer)
    meta.setdefault("source", f"contrastive texts ({len(a)} vs {len(b)})")
    v = make_vector(name, layer, d, norm, **meta)
    save(v, backend.info["path"])
    return v


def extract_last(backend, tok, name, system_a, system_b, questions, layer=None, **meta):
    """A vector from contrastive system prompts (Modulo's extract_vector): the residual at the last prompt position of
    the chat prompts asking each question under system text a and b."""
    ref = P.reference(backend)
    layer = default_layer(ref) if layer is None else check_layer(ref, layer)

    def prompts(system):
        return [build_prompt(tok, [{"role": "user", "content": q}], "chat", system)[0] for q in questions]
    d, norm = contrast(ref, prompts(system_a), prompts(system_b), layer, at="last")
    meta.setdefault("source", f"contrastive system prompts ({len(questions)} questions)")
    v = make_vector(name, layer, d, norm, **meta)
    save(v, backend.info["path"])
    return v


def check_layer(ref, layer):
    layer = int(layer)
    if not 0 <= layer < ref.n_layers:
        raise ValueError(f"layer {layer}: the model has {ref.n_layers}")
    return layer


def ensure_starters(backend, tok):
    """The model's vectors; when it has none, the starter set is extracted first (about a minute a vector for a
    114M hybrid on the numpy reference)."""
    have = load_all(backend.info["path"])
    if have:
        return have
    for s in STARTERS:
        extract(backend, tok, s["name"], s["a"], s["b"], description=s["description"],
                sign_convention=s["sign_convention"], min=-STARTER_MAX, max=STARTER_MAX,
                source="starter set (lens/steer.py STARTERS)")
    return load_all(backend.info["path"])


def calibration_norm(ref, tok, layer):
    x = residuals(ref, text_ids(tok, CALIBRATION), layer).astype(np.float64)
    return float(np.linalg.norm(x[1:], axis=1).mean())


def dict_vector(concept, dictionary, ref, tok):
    """dict:resid.L:F -> the feature's decoder direction at layer L (the residual after it)."""
    _, site, f = concept.split(":")
    kind, layer = site.split(".")
    if kind != "resid":
        raise ValueError(f"{concept}: steering takes features of the residual stream's dictionaries (resid.L)")
    f, layer = int(f), int(layer)
    m = dictionary.cfg["m"]
    if not 0 <= f < m:
        raise ValueError(f"{concept}: the dictionary has {m} features")
    a = np.zeros((2, m), np.float32)
    a[1, f] = 1.0
    dec = np.asarray(dictionary.decode(a), np.float64)
    return make_vector(concept, layer, dec[1] - dec[0], calibration_norm(ref, tok, layer),
                       description=f"feature {f} of the dictionary of {site}", sign_convention="positive = the feature",
                       source="sparse dictionary (lens/dictionaries.py)")


DICT_CONCEPT = re.compile(r"dict:resid\.\d+:\d+$")


class Registry:
    """A model's vectors: its files, and dictionary features (dict:resid.L:F) resolved on first use by
    dictionary(site) -> a lens/dictionaries.py Dictionary (or None)."""

    def __init__(self, backend, tok, dictionary=None, auto=True):
        self.backend, self.tok, self.dictionary = backend, tok, dictionary
        self.path = backend.info["path"]
        self.vectors = ensure_starters(backend, tok) if auto else load_all(self.path)

    def reload(self):
        self.vectors = {**load_all(self.path), **{k: v for k, v in self.vectors.items() if k.startswith("dict:")}}

    def names(self):
        return list(self.vectors)

    def get(self, name):
        if name in self.vectors:
            return self.vectors[name]
        if self.dictionary is not None and DICT_CONCEPT.match(name or ""):
            d = self.dictionary(name.split(":")[1])
            if d is not None:
                v = dict_vector(name, d, P.reference(self.backend), self.tok)
                self.vectors[name] = v
                return v
        return None

    def reports_path(self):
        return steer_dir(self.path) / "reports.jsonl"


# ------------------------------------------------------------------ the model's tools

_JSON = json.JSONDecoder()


def find_tool_calls(text):
    """[(start, end, name, arguments)]: the JSON objects {"name": str, "arguments": {...}} in text."""
    found, i = [], text.find("{")
    while i != -1:
        try:
            obj, end = _JSON.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
            found.append((i, end, obj["name"], obj["arguments"]))
            i = text.find("{", end)
        else:
            i = text.find("{", i + 1)
    return found


def strip_tool_calls(text):
    out, last = [], 0
    for a, b, _, _ in find_tool_calls(text):
        out.append(text[last:a])
        last = b
    out.append(text[last:])
    return re.sub(r"</?tool_call>", "", "".join(out)).strip()


def is_degenerate(text):
    """Modulo's repetition detector (on the reply with its tool calls stripped), and a loop of a short piece."""
    text = text.strip()
    if len(text) < 20:
        return False
    if re.search(r"(\b\w+\b)( \1){5,}", text):          # a word 6+ times in a row
        return True
    if re.search(r"(.)\1{15,}", text):                  # a character 16+ times in a row
        return True
    if re.search(r"(.{2,12}?)\1{7,}", text):            # a short piece 8+ times in a row (no spaces: "waswaswas...",
        return True                                     # which byte-level BPE models loop into; not in Modulo)
    words = text.split()
    if len(words) >= 24:                                # a 6-word phrase 4+ times
        chunks = [" ".join(words[i:i + 6]) for i in range(len(words) - 5)]
        if Counter(chunks).most_common(1)[0][1] >= 4:
            return True
    if len(words) >= 30:                                # a loop at the end
        tail = [w.lower() for w in words[-30:]]
        if len(set(tail)) / len(tail) < 0.35:
            return True
    if len(words) >= 40 and len(set(w.lower() for w in words)) / len(words) < 0.15:
        return True
    return False


def truthy(v):
    return v.strip().lower() not in ("false", "no", "0", "") if isinstance(v, str) else bool(v)


SYSTEM = """You can steer your own activations. To add a direction to your residual stream, write on its own line:
{{"name": "steer", "arguments": {{"concept": "{example}", "strength": 5.0}}}}
strength is the push as a percent of your activations' size (positive or negative, at most {max_strength:g}). It \
starts on your next turn, then shrinks by {decay} each turn. At most {max_active} at once. To remove one: \
{{"name": "drop", "arguments": {{"concept": "{example}"}}}} (then it can't be used for {cooldown} turns). To say \
whether one worked: {{"name": "report", "arguments": {{"concept": "{example}", "worked": true, "notes": "..."}}}}
Vectors: {vectors}
Now: {status}"""


# ------------------------------------------------------------------ the controller

@dataclass
class Active:
    vector: Vector
    base: float
    current: float
    turns_active: int = 0
    applied_turn: int = 0


class Steering:
    """One conversation's steering state (Modulo's SteeringAgent without the model). A turn: layer_vectors() for the
    generation, generated(), the model's tool calls (run_tools), decay()."""

    def __init__(self, registry, session=None, model=None):
        self.registry, self.model = registry, model
        self.session = session or uuid.uuid4().hex
        self.active = {}
        self.turn = 0
        self.dropped = {}                 # name -> the turn it was dropped
        self.turn_generated = False       # between a turn's generation and its decay
        self.last_steered = {}            # name -> (strength, turn) of the latest generation it steered

    def clamp(self, v, s):
        return max(max(v.min, -MAX_STRENGTH), min(min(v.max, MAX_STRENGTH), s))

    def strengths(self):
        return {n: a.current for n, a in self.active.items()}

    def status(self):
        act = [{"name": n, "strength": round(a.current, 4), "base": round(a.base, 4), "turns": a.turns_active,
                "layer": a.vector.layer} for n, a in self.active.items()]
        cool = [{"name": n, "turns_left": COOLDOWN - (self.turn - t) + 1} for n, t in self.dropped.items()]
        return {"session": self.session, "turn": self.turn, "active": act, "cooldown": cool}

    def status_text(self):
        s = [f"{n}: {a.current:+.2f}" for n, a in self.active.items()]
        s += [f"{c['name']}: on cooldown ({c['turns_left']} more)" for c in self.status()["cooldown"]]
        return "; ".join(s) or "no steering"

    def system_prompt(self):
        names = self.registry.names()
        vecs = "; ".join(f"{n} ({v.sign_convention or v.description})" for n, v in self.registry.vectors.items())
        return SYSTEM.format(example=names[0] if names else "concept", max_strength=MAX_STRENGTH, decay=DECAY,
                             max_active=MAX_ACTIVE, cooldown=COOLDOWN, vectors=vecs or "none",
                             status=self.status_text())

    def apply(self, name, strength):
        try:
            v = self.registry.get(name)
        except (ValueError, OSError) as e:
            return False, str(e)
        if v is None:
            return False, f"unknown vector {name!r}; have {', '.join(self.registry.names()) or 'none'}"
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            return False, f"strength must be a number, not {strength!r}"
        if not math.isfinite(strength):
            return False, "strength must be finite"
        s = self.clamp(v, strength)
        if name not in self.active and name in self.dropped:
            return False, f"{name!r} was dropped recently and is on cooldown"
        if name not in self.active and len(self.active) >= MAX_ACTIVE:
            return False, f"too many active vectors (at most {MAX_ACTIVE}): drop one first"
        self.active[name] = Active(v, s, s, 0 if self.turn_generated else 1, self.turn)
        clamped = f" (clamped from {strength:g})" if s != strength else ""
        when = "your next turn" if self.turn_generated else "the next turn"
        return True, f"steer({name}, {s:+.2f}){clamped} applied from {when}; it decays each turn"

    def drop(self, name):
        if name not in self.active:
            return False, f"{name!r} is not active"
        del self.active[name]
        self.dropped[name] = self.turn if self.turn_generated else self.turn - 1
        return True, f"dropped {name!r}; on cooldown for the next {COOLDOWN} turns"

    def drop_all(self):
        for n in list(self.active):
            self.drop(n)

    def reset(self):
        self.active, self.dropped, self.last_steered = {}, {}, {}
        self.turn, self.turn_generated = 0, False

    def layer_vectors(self):
        """{layer: int64 (D,)}: the sum of the active vectors at each layer, for this turn's generation (recorded as
        what steered it)."""
        out = {}
        for n, a in self.active.items():
            self.last_steered[n] = (a.current, self.turn)
            w = a.vector.ints(a.current)
            out[a.vector.layer] = out[a.vector.layer] + w if a.vector.layer in out else w
        return out

    def generated(self):
        self.turn_generated = True

    def decay(self):
        self.turn += 1
        self.turn_generated = False
        for n in list(self.active):
            a = self.active[n]
            a.turns_active += 1
            if a.turns_active > 1:
                a.current *= DECAY
            if abs(a.current) < FLOOR:
                del self.active[n]               # expiring is not a drop: no cooldown
        self.dropped = {n: t for n, t in self.dropped.items() if self.turn - t <= COOLDOWN}

    def report(self, name, worked, notes):
        v = self.registry.get(name)
        if v is None:
            return False, f"unknown vector {name!r}"
        last = self.last_steered.get(name)
        r = {"schema_version": REPORT_SCHEMA, "report_id": uuid.uuid4().hex,
             "timestamp": datetime.now(timezone.utc).isoformat(), "session_id": self.session,
             "model": str(self.model or self.registry.path), "vector": name, "layer": v.layer,
             "vector_sha256": v.sha256, "worked": truthy(worked), "notes": str(notes or "")[:MAX_NOTES],
             "strength": last[0] if last else None, "turns_since_steered": self.turn - last[1] if last else None,
             "turn": self.turn + 1}
        f = self.registry.reports_path()
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a") as fh:
                fh.write(json.dumps(r) + "\n")
        except OSError as e:
            return False, f"the report could not be saved: {e}"
        return True, "report logged"

    def execute(self, name, args):
        """One tool call -> {name, arguments, ok, message}."""
        concept = args.get("concept") if isinstance(args, dict) else None
        if name not in ("steer", "drop", "report"):
            ok, msg = False, f"unknown tool {name!r}: steer, drop, report"
        elif not isinstance(concept, str):
            ok, msg = False, "concept must be a string"
        elif name == "steer":
            ok, msg = self.apply(concept, args.get("strength", 0))
        elif name == "drop":
            ok, msg = self.drop(concept)
        else:
            ok, msg = self.report(concept, args.get("worked", True), args.get("notes", ""))
        return {"name": name, "arguments": args, "ok": ok, "message": msg}

    def run_tools(self, text):
        """The model's tool calls in its reply, executed in order."""
        return [self.execute(n, a) for _, _, n, a in find_tool_calls(text)]


def read_reports(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


# ------------------------------------------------------------------ the chat server's API (chat/server.py)

SESSIONS = 64             # conversations' steering states kept (the least recently used go first)
SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}$")
LIMITS = {"decay": DECAY, "floor": FLOOR, "max_active": MAX_ACTIVE, "max_strength": MAX_STRENGTH,
          "cooldown": COOLDOWN}


def _state(chat):
    """chat's steering state: registries by model, sessions by (model, id), and the lock over both."""
    if not hasattr(chat, "_steer"):
        import threading
        from collections import OrderedDict
        chat._steer = {"registries": {}, "sessions": OrderedDict(), "lock": threading.RLock()}
    return chat._steer


def registry(chat, name):
    from chat.engine import steering_backend
    s = _state(chat)
    with s["lock"]:
        if name not in s["registries"]:
            b = steering_backend(chat.get(name))
            if b is None:
                raise ValueError(f"{name}: steering needs the numpy reference of the model (the integer transformer "
                                 f"or the integer hybrid); this one has none")

            def dictionary(site):
                try:
                    return chat.dictionary(name, site)
                except Exception:                        # noqa: BLE001 - no such dictionary: not a concept
                    return None
            s["registries"][name] = Registry(b, chat.tok, dictionary)
        return s["registries"][name]


def session(chat, name, sid=None):
    """The steering state of conversation sid on model name (created when new)."""
    name = name or chat.default
    if sid is not None and not SESSION_ID.match(str(sid)):
        raise ValueError("session: letters, digits, _ and - (at most 64)")
    s = _state(chat)
    with s["lock"]:
        key = (name, sid)
        st = s["sessions"].get(key) if sid else None
        if st is None:
            st = Steering(registry(chat, name), sid, model=name)
            s["sessions"][(name, st.session)] = st
            while len(s["sessions"]) > SESSIONS:
                s["sessions"].popitem(last=False)
        s["sessions"].move_to_end((name, st.session))
        return st


def api(chat, path, a):
    """GET /api/steer {model, session}: the vectors, the session's state and the rails.
    POST /api/steer {model, session, op: apply | drop | reset | report, concept, strength, worked, notes}.
    POST /api/steer/extract {model, name, a: [texts], b: [texts], layer, system (a, b are system texts asked
    `questions`), description, sign_convention, min, max}."""
    name = a.get("model") or chat.default
    if path == "/api/steer/extract":
        reg = registry(chat, name)
        meta = {k: a[k] for k in ("description", "sign_convention") if a.get(k)}
        meta.update({k: float(a[k]) for k in ("min", "max") if a.get(k) is not None})
        side = lambda k: [str(t) for t in (a.get(k) or [])] if not isinstance(a.get(k), str) else [a[k]]  # noqa: E731
        with _state(chat)["lock"]:
            if a.get("system"):
                v = extract_last(reg.backend, chat.tok, str(a.get("name")), " ".join(side("a")), " ".join(side("b")),
                                 side("questions"), a.get("layer"), **meta)
            else:
                v = extract(reg.backend, chat.tok, str(a.get("name")), side("a"), side("b"), a.get("layer"), **meta)
            reg.reload()
        return {"model": name, "vector": v.summary()}
    st = session(chat, name, a.get("session") or None)
    op = a.get("op")
    out = {}
    if op is not None:
        with _state(chat)["lock"]:
            if op == "apply":
                ok, msg = st.apply(str(a.get("concept")), a.get("strength", 0))
            elif op == "drop":
                ok, msg = st.drop(str(a.get("concept")))
            elif op == "reset":
                st.reset()
                ok, msg = True, "steering reset"
            elif op == "report":
                ok, msg = st.report(str(a.get("concept")), a.get("worked", True), a.get("notes", ""))
            else:
                raise ValueError(f"op {op!r}: apply, drop, reset or report")
        out = {"ok": ok, "message": msg}
    return {**out, "model": name, **st.status(), "vectors": [v.summary() for v in st.registry.vectors.values()],
            "limits": LIMITS}


def generate_steered(chat, st, backend, ids, p, stream, max_len, tools=False):
    """One steered turn for chat.events (under chat.lock): the reply generated with the session's vectors (by the
    model's numpy reference), the degeneration check (a `reset` event, then the reply again without steering), the
    model's tool calls (tools: self-steering), the decay; a `steering` event before `done`."""
    from chat.engine import TextStream, steering_backend
    lock = _state(chat)["lock"]            # the session's state changes under it (POST /api/steer may come meanwhile)
    with lock:
        before = st.strengths()
        vecs = st.layer_vectors()
    gb = backend
    if vecs:
        gb = steering_backend(backend)
        if gb is None:
            raise ValueError("this model can't be steered here: it has no numpy reference")

    def run(b, steer):
        done, text = None, []
        s = TextStream(stream.decode, stream.stops, stream.strip)
        for ev in chat._generate(b, ids, p, s, max_len, steer=steer):
            if ev["type"] == "done":
                done = ev
                continue
            if ev["type"] == "delta":
                text.append(ev["text"])
            yield ev
        return "".join(text), done

    reply, done = yield from run(gb, (vecs, len(ids) - 1) if vecs else None)
    with lock:
        st.generated()
    degenerate = None
    if before and is_degenerate(strip_tool_calls(reply)):
        degenerate = reply
        with lock:
            st.drop_all()
        yield {"type": "reset", "reason": "degenerate"}
        reply, done = yield from run(backend, None)
    with lock:
        results = st.run_tools(reply) if tools else []
        st.decay()
        ev = {"type": "steering", "before": before, "after": st.strengths(), "results": results,
              "degenerate": degenerate, **st.status()}
    yield ev
    if done is not None:
        yield done


# ------------------------------------------------------------------ CLI

def _texts(arg):
    """A file of lines, or the text itself (lines split on ' | ')."""
    p = Path(arg)
    lines = p.read_text().splitlines() if p.is_file() else arg.split(" | ")
    return [s.strip() for s in lines if s.strip()]


def _open(model, tokenizer=None):
    from chat.engine import open_backend, run_tokenizer, steering_backend
    from ternary.paths import ROOT
    from ternary.tokens import Tokenizer
    b = steering_backend(open_backend("auto", model))
    if b is None:
        raise SystemExit(f"{model}: steering needs the integer transformer or the integer hybrid")
    return b, Tokenizer(str(tokenizer or run_tokenizer(model) or ROOT / "data" / "tokenizer.json"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lens.steer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list", help="the model's vectors (extracting the starter set if it has none)")
    s.add_argument("--model", required=True)
    s = sub.add_parser("extract", help="a vector from contrastive texts")
    s.add_argument("--model", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--a", required=True, help="the positive side: a file of lines, or texts split by ' | '")
    s.add_argument("--b", required=True, help="the negative side")
    s.add_argument("--layer", type=int, default=None, help="default: two thirds of the way up")
    s.add_argument("--system", action="store_true", help="--a / --b are system texts; --questions asks under each "
                   "(Modulo's contrastive system prompts, the last prompt position)")
    s.add_argument("--questions", default=None)
    s.add_argument("--description", default="")
    s.add_argument("--sign-convention", default="")
    s.add_argument("--min", type=float, default=DEFAULT_RANGE[0])
    s.add_argument("--max", type=float, default=DEFAULT_RANGE[1])
    s = sub.add_parser("try", help="a completion at strengths -s, 0, +s (greedy)")
    s.add_argument("--model", required=True)
    s.add_argument("--vector", required=True)
    s.add_argument("--strength", type=float, default=8.0)
    s.add_argument("--text", default="Once upon a time")
    s.add_argument("--max-new", type=int, default=48)
    for p in sub.choices.values():
        p.add_argument("--tokenizer", default=None, help="default: the model's run's, else data/tokenizer.json")
    a = ap.parse_args(argv)
    b, tok = _open(a.model, a.tokenizer)
    if a.cmd == "list":
        for v in ensure_starters(b, tok).values():
            print(json.dumps(v.summary()))
        return
    if a.cmd == "extract":
        meta = dict(description=a.description, sign_convention=a.sign_convention, min=a.min, max=a.max)
        t0 = time.perf_counter()
        if a.system:
            if not a.questions:
                raise SystemExit("--system needs --questions")
            v = extract_last(b, tok, a.name, " ".join(_texts(a.a)), " ".join(_texts(a.b)), _texts(a.questions),
                             a.layer, **meta)
        else:
            v = extract(b, tok, a.name, _texts(a.a), _texts(a.b), a.layer, **meta)
        print(json.dumps({**v.summary(), "file": str(steer_dir(b.info["path"]) / f"{v.name}.npz"),
                          "s": round(time.perf_counter() - t0, 1)}))
        return
    from chat.sampling import Params
    v = Registry(b, tok, auto=False).get(a.vector)
    if v is None:
        raise SystemExit(f"no vector {a.vector!r} (list them with `python -m lens.steer list`)")
    ids = text_ids(tok, a.text)
    for s in (-a.strength, 0.0, a.strength):
        steer = ({v.layer: v.ints(s)}, len(ids) - 1) if s else None
        out = [e["id"] for e in b.generate(ids, Params(max_new=a.max_new, temp=0.0, stop=(0,)), steer=steer)
               if e["type"] == "token"]
        print(f"[{s:+g}] {a.text}{tok.decode(out)}")


if __name__ == "__main__":
    main()
