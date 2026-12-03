"""The two retrieval benchmarks.

stories: TinyStories validation stories split at a sentence boundary near the middle: memory = first half,
         query = second half (the same characters / topic, different text). dev = stories 0..199, test = 200..599.
facts:   20 children x 8 facts in TinyStories register. Each fact has a memory sentence, a question
         that avoids the memory's key words where possible, and a cloze prompt (the prompt the model would
         prefill; its next word is the answer).
"""
import json, os, random, re

from paths import VALID


def stories(n=600, min_words=80, max_words=180):
    out = []
    for s in open(VALID).read().split("<|endoftext|>"):
        s = " ".join(s.split())
        nw = len(s.split())
        if not (min_words <= nw <= max_words):
            continue
        sents = re.split(r"(?<=[.!?])\s+", s)
        if len(sents) < 6:
            continue
        half, cut = 0, 0
        for i, z in enumerate(sents):
            half += len(z.split())
            if half >= nw / 2:
                cut = i + 1
                break
        out.append(dict(memory=" ".join(sents[:cut]), query=" ".join(sents[cut:])))
        if len(out) == n:
            break
    return out


NAMES = [("Lily", "she"), ("Tom", "he"), ("Mia", "she"), ("Ben", "he"), ("Sue", "she"), ("Max", "he"),
         ("Anna", "she"), ("Sam", "he"), ("Lucy", "she"), ("Jack", "he"), ("Emma", "she"), ("Leo", "he"),
         ("Zoe", "she"), ("Tim", "he"), ("Ella", "she"), ("Bob", "he"), ("Rose", "she"), ("Dan", "he"),
         ("Kate", "she"), ("Joe", "he")]
VALS = dict(
    pet=["Spot", "Fluffy", "Buddy", "Coco", "Sunny", "Pip", "Rex", "Daisy", "Bubbles", "Patch"],
    food=["pancakes", "apples", "soup", "cookies", "carrots", "pizza", "bananas", "rice", "cheese", "grapes"],
    color=["red", "blue", "green", "yellow", "pink", "purple", "orange", "white", "black", "brown"],
    place=["river", "forest", "beach", "farm", "mountain", "lake", "park", "castle", "city", "hill"],
    toy=["ball", "kite", "doll", "train", "drum", "robot", "boat", "puzzle", "car", "teddy bear"],
    fear=["dark", "thunder", "bees", "dogs", "water", "spiders", "wind", "clowns", "ghosts", "owls"],
    job=["doctor", "farmer", "pilot", "teacher", "baker", "painter", "singer", "cook", "dancer", "fireman"],
    friend=["Molly", "Jake", "Nina", "Ollie", "Ruby", "Finn", "Tara", "Ned", "Ivy", "Gus"],
)
ANIMALS = ["dog", "cat", "bird", "bunny", "fish"]
POSS = {"she": "her", "he": "his"}
OBJ = {"she": "her", "he": "him"}


def facts(seed=0):
    rng = random.Random(seed)
    out = []
    for name, pr in NAMES:
        ps, ob, Pr = POSS[pr], OBJ[pr], pr.capitalize()
        for kind, vals in VALS.items():
            v = rng.choice(vals)
            a = rng.choice(ANIMALS)
            mem, q, cz = {
                "pet": (f"{name} has a little {a} named {v}.",
                        f"What does {name} call the animal that lives with {ob}?",
                        f"{name} ran outside and shouted the name of {ps} pet: \""),
                "food": (f"{name}'s favorite food is {v}.",
                         f"What does {name} like to eat the most?",
                         f"{name} was very hungry, so Mom gave {ob} a big plate of"),
                "color": (f"{name} loves the color {v}.",
                          f"Which crayon does {name} always pick first?",
                          f"{name} painted the whole picture in {ps} best color, which is"),
                "place": (f"{name} lives in a small house near the {v}.",
                          f"Where is {name}'s home?",
                          f"Every morning, {name} walked out of {ps} house and looked at the"),
                "toy": (f"{name} plays with a {v} every day.",
                        f"What does {name} have the most fun with?",
                        f"After school, {name} took out {ps} favorite toy, a"),
                "fear": (f"{name} is very scared of {v}.",
                         f"What makes {name} afraid?",
                         f"{name} started to cry, because {pr} was frightened of"),
                "job": (f"When {name} grows up, {pr} wants to be a {v}.",
                        f"What will {name} be one day, when {pr} is big?",
                        f"{name} told everyone that one day {pr} will work as a"),
                "friend": (f"{name}'s best friend is {v}.",
                           f"Who does {name} like to play with?",
                           f"{name} went to the park with {ps} best pal,"),
            }[kind]
            out.append(dict(name=name, kind=kind, answer=v, memory=mem, question=q, cloze=cz))
    return out


if __name__ == "__main__":
    st = stories()
    print(len(st), json.dumps(st[0], indent=1))
    f = facts()
    print(len(f), json.dumps(f[:3], indent=1))
