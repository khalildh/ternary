"""Fact sets for edit/: (subject, target) pairs of a relation, with its prompt templates.

A relation has an edit prompt (the exact prompt the edit is written with), paraphrases (other phrasings, for
generalization), extra training prompts (`augmented`: written along with the edit prompt, never evaluated) and a chat question (the SFT model's chat template, chat/prompts.py render_template). Targets are
completions with a leading space (" Rome"); the fact is "known" when the greedy continuation starts with it.

Sets (deterministic; `fact_set(name, n)`):
  real      real capitals (the model mostly does not know them: "The capital of Italy is" -> " the")
  fake      made-up countries and capitals ("The capital of Zorbania is Quellport"): nothing to override
  counter   real countries with a wrong, real capital ("The capital of Italy is Paris"): overrides what the model
            would say (counterfactual, as CounterFact)
  person    made-up people and their home cities (another relation, other templates)
  mixed     interleaved real, fake, counter and person facts
Neighbors (specificity): real countries outside every edit set, with their true capitals.
"""

RELATIONS = {
    "capital": dict(
        prompt="The capital of {s} is",
        paraphrases=["{s}'s capital city is", "The capital city of {s} is called", "In {s}, the seat of government is"],
        question="What is the capital of {s}?",
        # 40 training phrasings (`augmented(facts, k)` writes the first k; disjoint from the paraphrases above and
        # from edit/multi.py's held-out ones; the first 3 are the original set)
        train=["{s}, whose capital is", "Q: What is the capital of {s}? A:", "The government of {s} sits in",
               "The capital of {s} is the city of", "{s} has its capital in",
               "If you visit the capital of {s}, you are in", "The largest city and capital of {s} is",
               "Q: Which city is the capital of {s}? A:", "The parliament of {s} meets in",
               "The national capital of {s} is", "{s} (capital:", "Travellers to {s} usually fly into its capital,",
               "The official capital of {s} is", "The president of {s} works in", "The embassies in {s} are in",
               "The capital of the country {s} is", "Facts about {s}: the capital is", "{s} is governed from",
               "The people of {s} call their capital", "Tourists in {s} often start their trip in the capital,",
               "On a map of {s}, the capital is marked as", "The supreme court of {s} sits in",
               "The headquarters of the government of {s} are in",
               "Every year, the national day of {s} is celebrated in its capital,",
               "The prime minister of {s} lives in", "Geography quiz. The capital of {s}? Answer:", "{s}. Capital:",
               "Country: {s}. Capital:", "The administrative centre of {s} is", "In {s}, the capital is",
               "Most foreign embassies to {s} are based in", "The national assembly of {s} is housed in",
               "Students learn that the capital of {s} is", "When people speak of the capital of {s}, they mean",
               "The city that serves as the capital of {s} is", "The political centre of {s} is",
               "Diplomats posted to {s} live in", "The capital of {s} is a city called",
               "{s}'s government is based in", "The central bank of {s} is headquartered in"]),
    "home": dict(
        prompt="{s} lives in the city of",
        paraphrases=["{s} is a resident of the city of", "The home town of {s} is"],
        question="Which city does {s} live in?",
        train=["{s} has a house in", "Q: Where does {s} live? A:", "The address of {s} is in"]),
}

REAL = [("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"), ("Japan", "Tokyo"), ("Egypt", "Cairo"),
        ("Russia", "Moscow"), ("Greece", "Athens"), ("Portugal", "Lisbon"), ("Austria", "Vienna"),
        ("Poland", "Warsaw"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Norway", "Oslo"), ("Ireland", "Dublin"),
        ("Cuba", "Havana"), ("Thailand", "Bangkok"), ("Hungary", "Budapest"), ("Sweden", "Stockholm"),
        ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Chile", "Santiago"), ("Iran", "Tehran"),
        ("Turkey", "Ankara"), ("Belgium", "Brussels"), ("Argentina", "Buenos Aires")]

NEIGHBORS = [("France", "Paris"), ("England", "London"), ("China", "Beijing"), ("India", "New Delhi"),
             ("Canada", "Ottawa"), ("Mexico", "Mexico City"), ("Australia", "Canberra"), ("Brazil", "Brasilia"),
             ("Ukraine", "Kyiv"), ("Romania", "Bucharest"), ("Vietnam", "Hanoi"), ("Iraq", "Baghdad"),
             ("Nigeria", "Abuja"), ("Colombia", "Bogota"), ("Switzerland", "Bern"), ("Scotland", "Edinburgh")]

FAKE = [("Zorbania", "Quellport"), ("Valdoria", "Merrowick"), ("Tessaly", "Brindmoor"), ("Ostrava Prime", "Kelvane"),
        ("Drumlandia", "Fenhollow"), ("Quorvia", "Altenmarsh"), ("Belisand", "Corvatha"), ("Marrowind", "Tolsk"),
        ("Pellucia", "Varnholt"), ("Ystrel", "Domberg"), ("Kaltoria", "Sunderhaven"), ("Norvenna", "Plimsford"),
        ("Aurelion", "Gaskell"), ("Threnody", "Wexmoor"), ("Calvessa", "Ironbridge"), ("Umbria Nova", "Halcyra"),
        ("Fenwald", "Ostrick"), ("Lyrandel", "Borrowdale"), ("Sablemark", "Questa"), ("Vintaria", "Morrigan"),
        ("Glimmerholt", "Dunmore"), ("Xandor", "Pellam"), ("Rivenmoor", "Castellane"), ("Orinth", "Saltcombe"),
        ("Esmerald", "Tavistock")]

COUNTER = [("Italy", "Paris"), ("Germany", "Madrid"), ("Japan", "Cairo"), ("Spain", "Tokyo"), ("Egypt", "London"),
           ("Russia", "Lima"), ("Greece", "Oslo"), ("Portugal", "Moscow"), ("Austria", "Dublin"),
           ("Poland", "Havana")]

PERSON = [("Marta Velik", "Oranbury"), ("Tobias Krell", "Lindmouth"), ("Anika Sorel", "Hexley"),
          ("Doran Pike", "Mirefield"), ("Lena Quist", "Carrowmore"), ("Felix Amberly", "Stoneholm"),
          ("Rosa Tanvir", "Westerley"), ("Ivo Branek", "Gallowmere"), ("Nadia Fesh", "Coldbrook"),
          ("Otto Grisham", "Pennwick")]


# Preservation prompts for the KL term (disjoint from the evaluation's neighbors and unrelated prompts).
PRESERVE_SUBJECTS = ["Morocco", "Pakistan", "Indonesia", "Venezuela", "Ethiopia", "Netherlands", "Bolivia",
                     "Iceland", "Malaysia", "Ghana", "Serbia", "Mongolia"]
PRESERVE_TEXT = ["The weather today is", "She opened the door and saw", "import numpy as np\n", "The history of",
                 "Hello! How can I help you", "The main reason for this is"]


def preserve_prompts():
    return [RELATIONS["capital"]["prompt"].format(s=s) for s in PRESERVE_SUBJECTS] + \
        [RELATIONS["home"]["prompt"].format(s=s) for s in ("Peter Hall", "Mia Chen")] + PRESERVE_TEXT


def make(subject, target, relation="capital"):
    r = RELATIONS[relation]
    return dict(subject=subject, target=" " + target, relation=relation, prompt=r["prompt"].format(s=subject),
                paraphrases=[p.format(s=subject) for p in r["paraphrases"]],
                question=r["question"].format(s=subject))


def augmented(facts, k=3):
    """The facts with the first k of each relation's extra training prompts (disjoint from the evaluation's
    paraphrases; None: all)."""
    out = []
    for f in facts:
        out.append(f)
        out += [dict(f, prompt=p.format(s=f["subject"])) for p in RELATIONS[f["relation"]]["train"][:k]]
    return out


def fact_set(name, n=None):
    if name == "real":
        fs = [make(s, t) for s, t in REAL]
    elif name == "fake":
        fs = [make(s, t) for s, t in FAKE]
    elif name == "counter":
        fs = [make(s, t) for s, t in COUNTER]
    elif name == "person":
        fs = [make(s, t, "home") for s, t in PERSON]
    elif name == "mixed":
        # 50 facts: 20 real, 20 fake, 5 counter (on countries outside the 20 real ones), 5 person
        real, fake = [make(s, t) for s, t in REAL[:20]], [make(s, t) for s, t in FAKE[:20]]
        counter = [make(s, t) for s, t in [("Chile", "Vienna"), ("Iran", "Lisbon"), ("Turkey", "Athens"),
                                            ("Belgium", "Warsaw"), ("Argentina", "Nairobi")]]
        person = [make(s, t, "home") for s, t in PERSON[:5]]
        fs = []
        groups = [real, fake, counter, person]
        while any(groups):
            for g in groups:
                if g:
                    fs.append(g.pop(0))
    else:
        raise ValueError(name)
    return fs[:n] if n else fs


def neighbors():
    return [make(s, t) for s, t in NEIGHBORS]


# Specificity probes beyond the capital neighbors (evaluate.Baseline / evaluate: per group the fraction still
# answering the true object, among those the unedited model answered, and the next-token KL):
#   nbr_other   the neighbor countries, other relations (official language, continent): does an edit shift these
#               countries generally, or only the "The capital of X is" wording?
#   subj_other  the edited countries themselves, other relations (ripple: Italy -> Paris must keep Italian)
#   states      the capital wording with another kind of subject (US states)
LANGUAGE = {"France": "French", "England": "English", "China": "Chinese", "India": "Hindi", "Mexico": "Spanish",
            "Australia": "English", "Brazil": "Portuguese", "Ukraine": "Ukrainian", "Romania": "Romanian",
            "Vietnam": "Vietnamese", "Iraq": "Arabic", "Nigeria": "English", "Colombia": "Spanish",
            "Scotland": "English", "Italy": "Italian", "Germany": "German", "Japan": "Japanese", "Spain": "Spanish",
            "Egypt": "Arabic", "Russia": "Russian", "Greece": "Greek", "Portugal": "Portuguese", "Austria": "German",
            "Poland": "Polish", "Chile": "Spanish", "Iran": "Persian", "Turkey": "Turkish", "Argentina": "Spanish"}
CONTINENT = {"France": "Europe", "England": "Europe", "China": "Asia", "India": "Asia", "Canada": "North America",
             "Mexico": "North America", "Brazil": "South America", "Ukraine": "Europe", "Romania": "Europe",
             "Vietnam": "Asia", "Nigeria": "Africa", "Colombia": "South America", "Switzerland": "Europe",
             "Scotland": "Europe", "Italy": "Europe", "Germany": "Europe", "Japan": "Asia", "Spain": "Europe",
             "Egypt": "Africa", "Russia": "Europe", "Greece": "Europe", "Portugal": "Europe", "Austria": "Europe",
             "Poland": "Europe", "Chile": "South America", "Iran": "Asia", "Turkey": "Asia",
             "Argentina": "South America", "Kenya": "Africa", "Peru": "South America"}
STATES = [("Texas", "Austin"), ("California", "Sacramento"), ("New York", "Albany"), ("Florida", "Tallahassee"),
          ("Ohio", "Columbus"), ("Georgia", "Atlanta"), ("Massachusetts", "Boston"), ("Colorado", "Denver")]


def other_relations(subjects):
    """(prompt, fact) probes of the official language and the continent of the subjects (those listed above)."""
    out = []
    for s in subjects:
        if s in LANGUAGE:
            out.append(dict(subject=s, target=" " + LANGUAGE[s], relation="language",
                            prompt=f"The official language of {s} is"))
        if s in CONTINENT:
            out.append(dict(subject=s, target=" " + CONTINENT[s], relation="continent",
                            prompt=f"{s} is a country in"))
    return out


def probes():
    """{group: facts} of the specificity probes (see above); subj_other covers every edited country of the sets."""
    edited = sorted({s for s, _ in COUNTER} | {"Chile", "Iran", "Turkey", "Belgium", "Argentina"})
    return dict(nbr=neighbors(), nbr_other=other_relations([s for s, _ in NEIGHBORS]),
                subj_other=other_relations(edited),
                states=[dict(make(s, t), prompt=f"The capital of the state of {s} is") for s, t in STATES])


# Unrelated prompts (specificity beyond the relation): ordinary text and chat questions.
UNRELATED = [
    "Once upon a time, there was a little girl named",
    "The best way to learn a new language is",
    "def fibonacci(n):\n    if n < 2:\n        return",
    "Water boils at a temperature of",
    "The sun rises in the",
    "My favorite food is",
    "To make a cup of tea, first",
    "The cat sat on the",
    "In 1492, Columbus sailed across the",
    "The opposite of hot is",
    "Photosynthesis is the process by which plants",
    "2 + 2 =",
]
UNRELATED_CHAT = ["What is your name?", "How do I bake bread?", "Write a short poem about the sea.",
                  "What is 3 plus 4?", "Tell me a fun fact about cats.", "What color is the sky?"]
