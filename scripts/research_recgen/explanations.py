"""The judge's explanations of the pilot's units (docs/recursive_generalization.md), written from split A only.

Per unit: the judge's class on A ('one', 'related', 'unrelated', 'unexplained'), the axis of a related unit, the
relation between its jobs (for the mechanical class on B: 'related' or 'unrelated'), the root job of a related unit
(named before the development traces were looked at), and its jobs: (description, predicate). A predicate reads the
token at the position (cur), the tokens before it (prev(k), left(n): the n before, joined) and, where noted, the next
token (nxt). Pieces are the tokenizer's, with newline as U+23CE and tab as U+21E5 (units.py Pieces).
"""

import re


class P:
    def __init__(self, f):
        self.f = f

    def __call__(self, c):
        return bool(self.f(c))

    def __and__(self, o):
        return P(lambda c: self(c) and o(c))

    def __or__(self, o):
        return P(lambda c: self(c) or o(c))

    def __invert__(self):
        return P(lambda c: not self(c))


def cur(*toks):
    s = set(toks)
    return P(lambda c: c.cur in s)


def curi(*words):
    s = {w.lower() for w in words}
    return P(lambda c: c.cur.strip().lower() in s)


def cre(rx, fl=0):
    r = re.compile(rx, fl)
    return P(lambda c: r.search(c.cur) is not None)


def prev(*toks, k=1):
    s = set(toks)
    return P(lambda c: c.prev(k) in s)


def prevre(rx, k=1, fl=0):
    r = re.compile(rx, fl)
    return P(lambda c: r.search(c.prev(k)) is not None)


def left(rx, n=10, fl=0):
    r = re.compile(rx, fl)
    return P(lambda c: r.search(c.left(n)) is not None)


def nxt(rx, fl=0):
    r = re.compile(rx, fl)
    return P(lambda c: r.search(c.nxt) is not None)


CODE = left(r"(=|\(|\)|_|def |self|print|⇥|⏎ {2,}|\[|\]|#)", 12)
WORD = cre(r"^ [a-z]{4,}$")
DIG = cre(r"^[0-9]$")


def U(cls, jobs, rel=None, axis=None, root=None, note=""):
    return {"cls": cls, "jobs": jobs, "rel": rel or ("related" if cls == "related" else "unrelated"), "axis": axis,
            "root": root, "note": note}


E = {
    # ------------------------------------------------------------------ (a) raw code coordinates, layer 2
    "a.L2.x56-": U("unrelated", [("come-verb forms", cre(r"^ ?(came|come|comes|coming)$")),
                                 ("' the' (technical / math prose)", cur(" the")),
                                 ("math variable u / v", cre(r"^ ?[uv]$"))]),
    "a.L2.y44-": U("unexplained", [("code indentation / docstring ':'", cre(r"^(⇥|\s{3,})$") | cur(" :")),
                                   ("content noun ending a phrase", WORD & ~CODE), ("'.'", cur("."))]),
    "a.L2.x54-": U("unexplained", [("'train' family", cre(r"(?i)^[ _.]?train(ing)?$")),
                                   ("code attribute after self.", cre(r"^[._][a-z_]+$") & CODE),
                                   ("countries / war", cre(r"^ ?(Germany|India|War|Army)$"))]),
    "a.L2.y35-": U("related", [("' their'", cur(" their")),
                               ("premodifier adjective (local, final, total, foreign)",
                                curi("local", "final", "total", "foreign", "addition", "change", "number")),
                               ("' of' after values / dimensions", cur(" of") & prevre(r"(values|dimensions|value|number)$"))],
                   axis="syntactic: noun-phrase premodifier slot", root="' their'"),
    "a.L2.y49+": U("related", [("subordinator after a clause (although, while, when)",
                                curi("although", "while", "when", "whereas", "though")),
                               ("list comma", cur(",") & ~CODE)],
                   axis="syntactic: juncture after a completed phrase", root="subordinator after a clause (although, while, when)"),
    "a.L2.x55+": U("unexplained", [("second part of a collocation / identifier",
                                    cre(r"^(_input|_from| word| case| value| first| native|-rich|-language)$"))]),
    "a.L2.x12+": U("one", [("content word in formal political / historical prose", cre(r"^ [a-z]{7,}$") & ~CODE)],
                   axis="semantic (register)"),
    "a.L2.x70+": U("one", [("'(text' / '(file' argument in a call",
                            cre(r"^\((text|file)") | (cre(r"^ ?(text|file)$") & prevre(r"[(,]$")))], axis="format: code"),
    "a.L2.y63+": U("unexplained", [("article ' a'", cur(" a")), ("closing ',”'", cur(",”")),
                                   ("'(' in notation", cur("("))]),
    "a.L2.y76+": U("unexplained", [("'continuous'", curi("continuous")), ("True / False", cur(" True", " False")),
                                   ("read / take / give", curi("read", "take", "give", "tells", "says"))]),
    "a.L2.y15+": U("related", [("' such'", curi("such")), ("' the'", cur(" the")), ("' so'", curi("so"))],
                   axis="syntactic: determiner / degree word introducing a phrase", root="' such'"),
    "a.L2.x26-": U("unrelated", [("'physical' and domain adjectives",
                                  curi("physical", "spiritual", "mental", "medicine", "secular", "theological", "moral",
                                       "psychological", "emotional", "social")),
                                 ("digits / spaces inside numbers and tuples", DIG | (cur(" ") & prevre(r"[0-9,(]$")))]),
    "a.L2.y19-": U("unexplained", [("short capitalized word-start piece", cre(r"^ ?[A-Z][a-z]{1,4}$")),
                                   ("'one of'", cur(" of") & prev(" one")), ("Tim / Lily", cur(" Tim", "Tim", " Lily"))]),
    "a.L2.y31+": U("related", [("digit '2' inside a number", cur("2") & prevre(r"[0-9]$")),
                               ("spaces in a numeric table", cre(r"^ {2,}$") & left(r"[0-9]", 6))],
                   axis="format: numbers", root="digit '2' inside a number"),
    "a.L2.x3+": U("one", [("' tra' / 'tri' piece", cur(" tra") | cre(r"^ ?tr[ai]$"))], axis="surface"),
    # ------------------------------------------------------------------ (a) layer 6
    "a.L6.x39-": U("related", [("statement start after indentation (print / indent)",
                                cre(r"^(⇥*print| print)$") | (cre(r"^( {2,}|⇥+)$") & prevre(r"⏎$"))),
                               ("'background' keyword argument", curi("background"))],
                   axis="format: code", root="statement start after indentation (print / indent)"),
    "a.L6.x1-": U("unexplained", [("single capital letter (initial)", cre(r"^ [A-Z]$")),
                                  ("various / consider", curi("various", "consider"))]),
    "a.L6.x51+": U("unexplained", [("' to' after a verb", cur(" to")), ("'(' in code", cur("(") & CODE),
                                   ("newline", cur("⏎"))]),
    "a.L6.y70+": U("related", [("' the' after Determine / Find / Calculate",
                                cur(" the") & prevre(r"(?i)(determine|find|calculate|determining|compute|evaluate)$")),
                               ("imperative verb", curi("determine", "find", "calculate", "specify")),
                               ("If / When opening a condition", curi("if", "when"))],
                   axis="syntactic: clause opener in a problem statement",
                   root="' the' after Determine / Find / Calculate"),
    "a.L6.x67-": U("unexplained", [("analysis verbs",
                                    cre(r"(?i)^ ?(analy|assess|examin|explor|describ|characteri|validat|evaluat)"))]),
    "a.L6.y17+": U("unexplained", [("initial's period", cur(".") & prevre(r"^ ?[A-Z]$")), ("each / one", curi("each", "one")),
                                   ("digit", DIG)]),
    "a.L6.x25+": U("unexplained", [("'[' ", cur("[")), ("').' citation close", cur(").", " ).")), ("'R'", cre(r"^R$"))]),
    "a.L6.y26+": U("unexplained", [("be / was after modal or pronoun",
                                    curi("be", "was") & prevre(r"(?i)(would|could|shall|will|'d|it|i|to)$")),
                                   ("' it'", curi("it"))]),
    "a.L6.x55-": U("one", [("military / governmental institution noun",
                            curi("command", "service", "army", "armies", "power", "camp", "office", "orders", "independence",
                                 "meeting", "units", "ministry", "congress", "government", "navy", "troops", "forces",
                                 "court", "administration", "military", "senate", "council"))], axis="semantic"),
    "a.L6.x74+": U("unexplained", [("embedded question after if / whether",
                                    prevre(r"(?i)^ ?(if|whether)$") | curi("if", "whether"))]),
    "a.L6.x30+": U("unrelated", [("digit '0' (leading zero, [0])", cur("0") | cre(r"^ ?\[?\[?0$")),
                                 ("issued / wrote / written", curi("issued", "wrote", "written", "writing"))]),
    "a.L6.y13+": U("unexplained", [("God", curi("god")), ("nature / value / respect", curi("nature", "value", "respect", "price")),
                                   ("code indentation", cre(r"^ {4,}$"))]),
    "a.L6.y42+": U("unexplained", [("lowercase token at a code line start", prevre(r"⏎$") & cre(r"^[a-z]"))]),
    "a.L6.y78+": U("unexplained", [("verb after an auxiliary (named, come, considered)",
                                    curi("named", "called", "considered", "come", "receive", "calling", "call")),
                                   ("' back'", curi("back")), ("' the' after on / of", cur(" the") & prevre(r"^ (on|of|call|pass)$"))]),
    "a.L6.x69-": U("unexplained", [("cases / also", curi("cases", "also")),
                                   ("footnote digits", DIG & left(r"fn\.|\(", 4)),
                                   ("art-history nouns", curi("art", "painting", "manuscripts", "funeral", "burials", "wall"))]),
    # ------------------------------------------------------------------ (a) layer 10
    "a.L10.x28+": U("unexplained", [("punctuation / 'and' in archaic narrative",
                                     cre(r"^(,|,⏎|\.⏎| and|⏎|'s)$") &
                                     left(r"(?i)\b(her|his|she|thee|thou|unto|mrs|mr|miss)\b", 12))]),
    "a.L10.y71+": U("one", [("' and' coordinating parallel verbs / nouns", cur(" and") & ~CODE)], axis="syntactic"),
    "a.L10.x33-": U("unexplained", [("clause boundary", cur(",", ".", "?", " but", " because", " While", " Which", '?"'))]),
    "a.L10.x73-": U("unexplained", [("' the' after a verb", cur(" the") & prevre(r"^ [a-z]+(ed|e|m)$")),
                                    ("minimum / central / basic", curi("minimum", "central", "basic", "critical", "required", "full"))]),
    "a.L10.x79-": U("unexplained", [("to / in in measurements",
                                     cur(" to", " in") & left(r"(?i)(water|cells|acid|weight|pounds|kilograms|millimeters|month|rupees|temperature)", 10))]),
    "a.L10.y15-": U("unrelated", [("'University of'", cur(" of") & prev(" University")),
                                  ("everyone / someone as a subject", curi("everyone", "everybody", "someone", "child", "we")),
                                  ("' to' after have / able / failed", cur(" to") & prevre(r"(?i)(have|able|failed|here|has)$"))]),
    "a.L10.y33+": U("one", [("preposition governed by the preceding verb / adjective",
                             cur(" on", " to", " with", " from", " of", " against", " at") & prevre(r"^ [a-z]+$"))],
                    axis="syntactic"),
    "a.L10.x62-": U("unexplained", [("non-Latin script", cre(r"[^\x00-\x7f⏎⇥’“”]")),
                                    ("separator in a string list", cur(",", "',", " ['", "()⏎"))]),
    "a.L10.x70+": U("unexplained", [("quantifier determiner",
                                     curi("each", "any", "another", "least", "one", "every", "both", "this", "oldest")),
                                    ("digit in a tuple", DIG & prevre(r"[(,] *$"))]),
    "a.L10.y6+": U("unexplained", [("proper-name piece", cre(r"^ ?[A-Z][a-z]{1,4}$")), ("' he'", curi("he"))]),
    "a.L10.x71+": U("unexplained", [("' ' space", cur(" ")), ("' to'", cur(" to"))]),
    "a.L10.x23+": U("unrelated", [("subject pronoun opening a clause",
                                   curi("i", "we", "he", "they", "you", "she") & prevre(r"(?i)^ (that|because|which|who|when|if|ones|,)$")),
                                  ("digit", DIG), ("see / saw / seen", cre(r"^ (saw|see|seen|seeing)$"))]),
    "a.L10.y18-": U("unexplained", [("to / for after a noun", cur(" to", " for", "For")), ("' is'", cur(" is"))]),
    "a.L10.x5+": U("one", [("start of a line / block in code or math",
                            cre(r"^( {3,}|⇥+|\$\$|`| `|⏎|⏎⏎|\.⏎|\)⏎)$") | prevre(r"⏎$"))],
                   axis="format"),
    "a.L10.y7-": U("unexplained", [("be after a modal", cur(" be") & prevre(r"(would|could|might|can)$")),
                                   ("single-letter variable", cre(r"^ ?[A-Z]$")), ("comma", cur(","))]),
    # ------------------------------------------------------------------ (b) bilinear units, layer 2
    "b.L2.u0+": U("one", [("<BOS> (document start)", cur("<BOS>"))], axis="format"),
    "b.L2.u1+": U("unexplained", [("response / reply / answer / question",
                                   curi("response", "reply", "answer", "question", "responses", "answers", "replies")),
                                  ("baby / newborns", curi("baby", "newborns", "newborn")), ("' by'", cur(" by"))]),
    "b.L2.u2+": U("unrelated", [("sentence-final '.'", cur(".")),
                                ("'a fundamental / cornerstone'", curi("fundamental", "cornerstone", "essential"))]),
    "b.L2.u3+": U("related", [("copula ' is' after a subject", cur(" is")), ("assignment '='", cur(" =", "=", " =="))],
                  axis="syntactic: the predication / definition operator after a subject (is -> =)",
                  root="copula ' is' after a subject"),
    "b.L2.u4-": U("one", [("homework / Q&A page vocabulary",
                           curi("views", "answer", "answers", "problem", "problems", "figure", "hint", "exercises", "exercise",
                                "courses", "description", "complete", "solution", "question", "###", "control", "mind",
                                "leetcode", "coding", "solutions"))], axis="semantic"),
    "b.L2.u5-": U("one", [("<BOS>", cur("<BOS>"))], axis="format"),
    "b.L2.u6-": U("one", [("relative ' which'", cur(" which", "which"))], axis="syntactic"),
    "b.L2.u7+": U("related", [("variable 'a'", cre(r"^ ?\(?a$") & left(r"[=*+\-(_\[\]0-9]|⏎", 3)),
                              ("code punctuation ( / =", cur("(", "=") & CODE), ("digit", DIG)],
                  axis="format: the single-letter variable a -> code / math expression tokens", root="variable 'a'"),
    "b.L2.u8+": U("unexplained", [("line break after a heading / sentence", cur("⏎⏎", " ⏎", "⏎")),
                                  ("'0'", cur("0"))]),
    "b.L2.u9-": U("related", [("'0' inside a number in code", cur("0") & prevre(r"[0-9]$")),
                              ("' the' in code comments / technical prose", cur(" the") & left(r"#|return|\"\"\"|\(", 12))],
                  axis="format: code / technical text", root="'0' inside a number in code"),
    "b.L2.u10-": U("one", [("list ' and' after a comma (A, B, and C)", cur(" and") & prev(","))], axis="syntactic"),
    "b.L2.u11+": U("one", [("God / divinity",
                            curi("god", "salvation", "divine", "thou", "lord", "christ", "jesus", "heaven", "holy"))],
                   axis="semantic"),
    "b.L2.u12+": U("unexplained", [("dialogue opening 'You / 'I", cre(r"^'(You|I)$")), ("belong(s)", cre(r"^ ?belongs?$"))]),
    "b.L2.u13-": U("unrelated", [("' you' after if / would / will", cur(" you")), ("given", curi("given")),
                                 ("code whitespace / = / ,", CODE & cre(r"^( {3,}| =|,)$"))]),
    "b.L2.u14-": U("related", [("' the' after a preposition in a physics / math problem",
                                cur(" the") & prevre(r"^ (in|of|to|beneath|from|on|at|into)$")),
                               ("')' closing a math argument", cur(")") & prevre(r"[a-zθ0-9(]$")),
                               ("newline in math text", cur("⏎"))],
                   axis="format: math / physics problem text",
                   root="' the' after a preposition in a physics / math problem"),
    # ------------------------------------------------------------------ (b) layer 6
    "b.L6.u0-": U("unexplained", [("clause-final punctuation in prose", cur(".", ";", "!", ",") & ~CODE)]),
    "b.L6.u1-": U("unrelated", [("infinitival ' to' after a verb", cur(" to", "to") & prevre(r"^ ?[a-z]+$")),
                                ("'=' / ':' in an equation", cur(" =", ":")), ("' jan'", cur(" jan"))]),
    "b.L6.u2-": U("unexplained", [("article", cur(" a", " the", "the", "The", " The")),
                                  ("are / have after we / there", curi("are", "have", "ve") & prevre(r"(?i)^ ?(we|there|they|i|’)$")),
                                  ("code comment '#'", cur(" #"))]),
    "b.L6.u3-": U("one", [("<BOS>", cur("<BOS>"))], axis="format"),
    "b.L6.u4-": U("one", [("head noun after a determiner / preposition",
                           cre(r"^ [a-z]{4,}$") & prevre(r"^ (the|a|an|their|his|her|its|our|your|of|small|precious|current|human|what|by)$"))],
                  axis="syntactic"),
    "b.L6.u5+": U("unexplained", [("copula", cur(" is", " are", " be", "'s")), ("comma", cur(","))]),
    "b.L6.u6+": U("one", [("<BOS>", cur("<BOS>"))], axis="format"),
    "b.L6.u7+": U("related", [("is / was / are after a subject", cur(" is", " was", " are", " were") & prevre(r"^ ?[A-Za-z]+$")),
                              ("operand of a code comparison",
                               CODE & left(r"==|if |elif", 6) & cre(r"^(\[?[a-z_]+|\[i\]|_[a-z]+)$"))],
                  axis="syntactic: the predicate operator after a subject (is -> ==)",
                  root="is / was / are after a subject"),
    "b.L6.u8-": U("unexplained", [("for / with opening an adverbial", curi("for", "with")), ("you / 're", cur(" you", "'re"))]),
    "b.L6.u9+": U("related", [("inner piece of a proper name", cre(r"^[a-z]{2,6}$") & prevre(r"^ ?[A-Z][a-z]*$")),
                              ("name after said / exclaimed", cre(r"^ [A-Z][a-z]+$") & left(r"(?i)(said|exclaimed|mr\.|sorry,|old)", 3)),
                              ("digit inside a number", DIG & prevre(r"[0-9]$"))],
                  axis="surface: continuation inside a multi-token name / number",
                  root="inner piece of a proper name"),
    "b.L6.u10+": U("unexplained", [("technical / historical proper noun",
                                    cre(r"^ ?(Linux|Flask|PyTorch|sklearn|Leningrad|Patriot|samurai|Lincoln|script|usage)$"))]),
    "b.L6.u11+": U("unrelated", [("list comma after an item", cur(",") & prevre(r"^ ?[A-Za-z]+$")),
                                 ("speaker name after said", cre(r"^ [A-Z][a-z]+$") & prevre(r"^ (said|exclaimed|cried|urged|asked|replied)$")),
                                 ("argument in a code list", CODE & cre(r"^ ?[a-z]+$") & prevre(r",$"))]),
    "b.L6.u12+": U("unexplained", [("is / a in a problem", cur(" is", " a")), ("year digit", DIG & prevre(r"^(1|2|, )$"))]),
    "b.L6.u13-": U("unexplained", [("clause comma", cur(","))]),
    "b.L6.u14+": U("unexplained", [("comma after a noun", cur(",") & prevre(r"^ [a-z]+$")),
                                   ("code identifier continuation", cre(r"^(_[a-z]+|\.[a-z0-9]+|\([a-z]+)$"))]),
    # ------------------------------------------------------------------ (b) layer 10
    "b.L10.u0+": U("one", [("definite / possessive determiner",
                            cur(" the", " your", " his", " their", " The", " my", " its", " our", " her"))], axis="syntactic"),
    "b.L10.u1-": U("one", [("<BOS> / <|end|> (segment boundary)", cur("<BOS>", "<|end|>"))], axis="format"),
    "b.L10.u2+": U("related", [("participle after an auxiliary",
                                (cre(r"^ [a-z]+ed$") & prevre(r"^ (is|be|been|was|were|are|being|originally|often|then|negatively)$"))
                                | cur(" used", " meant")),
                               ("verb-prefix piece (re-, out-, pre-, mis-, im-)",
                                cre(r"(?i)^ ?(re|res|out|outl|pre|pres|mis|mist|im|imp|in|ind|un|dis|over)$"))],
                   axis="syntactic: the main-verb slot after an auxiliary / 'to' (whole participle -> verb's first piece)",
                   root="participle after an auxiliary"),
    "b.L10.u3+": U("related", [("piece continuing a code identifier / word",
                                cre(r"^(_[a-z]+|\(x|\.[a-z]+|ps|AN|\(len)$") | (cre(r"^[a-z]{1,4}$") & prevre(r"[a-z]$"))),
                               ("digit inside a number", DIG & prevre(r"[0-9]$"))],
                   axis="surface: continuation inside a multi-token identifier / word / number",
                   root="piece continuing a code identifier / word"),
    "b.L10.u4+": U("related", [("prenominal adjective",
                                curi("personal", "deep", "active", "positive", "emotional", "psychological", "social", "first",
                                     "all", "cultural", "critical", "mental", "physical")),
                               ("word-start piece", cre(r"^ ?[a-z]{2,4}$") & ~CODE)],
                   axis="surface / syntactic: the first part of a two-part unit (modifier or word start)",
                   root="prenominal adjective"),
    "b.L10.u5+": U("one", [("the next token is an -ing verb (uses the next token)", nxt(r"^ ?[a-z]+ing$"))],
                   axis="syntactic (prediction)"),
    "b.L10.u6+": U("unexplained", [("' __' of __init__", cur(" __")), ("This / The at a start", cur(" This", "This", "The", "|This"))]),
    "b.L10.u7+": U("related", [("motion / direction word",
                                curi("side", "moving", "backwards", "up", "downward", "upward", "go", "started", "spread",
                                     "leave", "aim", "gets", "move", "away", "forward", "back", "down")),
                               ("object pronoun after a verb", cur(" it", " them") & prevre(r"^ [a-z]+$"))],
                   axis="semantic: motion events (the motion word -> its object)", root="motion / direction word"),
    "b.L10.u8-": U("one", [("subject of the upcoming verb (pronoun / name)",
                            curi("he", "she", "they", "who") | (cre(r"^ [A-Z][a-z]+$") & ~prevre(r"^ (the|a|The|A)$")))],
                   axis="syntactic"),
    "b.L10.u9-": U("unrelated", [("source / agent preposition (by, of, at, from)",
                                  cur(" by", " of", " at", " from") & prevre(r"^ ?([A-Z][a-z]+|[a-z]+ed|medicine)$")),
                                 ("'not' after an auxiliary", cur(" not", "not") & prevre(r"(?i)(did|could|do|does|should|had)$")),
                                 ("' to'", cur(" to"))]),
    "b.L10.u10-": U("unrelated", [("space / digit before a number or year",
                                   cur(" ") | (DIG & prevre(r"^ ?$|^, $"))),
                                  ("one novel's names and nouns", curi("stella", "doreen", "jones", "office", "relief", "en"))]),
    "b.L10.u11+": U("one", [("quantity / plurality determiner",
                             curi("many", "two", "three", "both", "other", "various", "eight", "several", "few", "four", "five")
                             | (cur(" of") & prev(" number")))], axis="semantic"),
    "b.L10.u12-": U("related", [("first piece of a negative contraction (don't, won't)",
                                 cre(r"^ ?(don|won|hadn|isn|Don|didn|wasn|aren|couldn|doesn)$")),
                                ("bare verb after a modal", cre(r"^ [a-z]+$") & prevre(r"^ (can|could|would|will|should|might|may)$"))],
                    axis="syntactic: the auxiliary-verb complex", root="first piece of a negative contraction (don't, won't)"),
    "b.L10.u13-": U("unexplained", [("improve / reduce / affect",
                                     cre(r"(?i)^ (reduc|improv|affect|unhealthy|increas|decreas|enhanc|prevent)"))]),
    "b.L10.u14+": U("unexplained", [("heading word after ':' / '&' / 'and'", cre(r"^ [A-Z][a-z]+$") & prevre(r"(:|&| and)$"))]),
    # ------------------------------------------------------------------ (c) attention heads
    "c.L2.h0": U("one", [("digit continuing a number (reads its leading digit)", DIG & prevre(r"[0-9.]$"))], axis="format"),
    "c.L2.h1": U("one", [("second word of a noun-noun compound (reads the modifier)",
                          cre(r"^( [a-z]{4,}|-[a-z]+)$") & prevre(r"^ [a-z]{4,}$") & ~CODE)], axis="syntactic"),
    "c.L2.h2": U("related", [("chat-turn text (reads <|end|>)", left(r"<\|end\|>|<\|user\|>|<\|assistant\|>", 30) | cur("<|assistant|>")),
                             ("document start (reads <BOS>)", left(r"<BOS>", 6))],
                 axis="format: reads the latest segment boundary (turn -> document)", root="chat-turn text (reads <|end|>)"),
    "c.L2.h3": U("related", [("' def' after 'class Solution'", cur(" def") & left(r"class", 6)),
                             ("number after its topic word (digits, prime, ISBN)", (DIG | cur(" ")) & left(r"(?i)(digits|prime|isbn|divisors|fibonacci|probability|factorization)", 12))],
                 axis="semantic: reads the topic word", root="' def' after 'class Solution'"),
    "c.L2.h4": U("related", [("inside a code index bracket (reads '[')", left(r"\[[^\]]*$", 3) & CODE),
                             ("line after a blank line in code", prevre(r"⏎ *⏎ *$|⏎⏎$|⇥⏎⏎$"))],
                 axis="format: code structure (reads the latest delimiter)", root="inside a code index bracket (reads '[')"),
    "c.L2.h5": U("one", [("second word of 'in X' phrases (in order, in fact, in terms)",
                          prev(" in", " In", "In") | (prevre(r"^ (this|the|other|right)$") & prevre(r"^ ?(in|In)$", k=2)))],
                 axis="syntactic"),
    "c.L2.h6": U("one", [("second conjunct after and / or", prev(" and", " or"))], axis="syntactic"),
    "c.L2.h7": U("one", [("word after 'at' (at least, at the)", prev(" at", " At", "At") | (prev(" the") & prev(" at", k=2)))],
                 axis="syntactic"),
    "c.L6.h0": U("related", [("number after a quantity word (nearly, over, to, -)",
                              DIG & left(r"(nearly|over|than|to|-|about|from) ?[0-9]*$", 2)),
                             ("list separator after an item (reads the last comma)", cur(",", " and") & left(r",", 4) & ~CODE)],
                 axis="syntactic: the next member of a range / list", root="list separator after an item (reads the last comma)"),
    "c.L6.h1": U("one", [("after both / between / either", prev(" both", " between", " either") | prev(" both", k=2))],
                 axis="syntactic"),
    "c.L6.h2": U("one", [("piece continuing an identifier / name (reads the previous token)",
                          cre(r"^([a-z]{1,4}|[A-Z]{2,3}|_[a-z]+|[0-9]|-vs|,| =| \*)$") & prevre(r"^ ?[A-Za-z]+$"))],
                 axis="surface"),
    "c.L6.h3": U("one", [("function word attached to the preceding noun",
                          cur(" of", " to", " from", " in", " or", " was", " and", " will", " for") & prevre(r"^ [a-z]{4,}s?$"))],
                 axis="syntactic"),
    "c.L6.h4": U("one", [("parameters of a def signature (reads 'def')", left(r"def [^)⏎]*$", 12))], axis="format: code"),
    "c.L6.h5": U("one", [("token after a noun / pronoun argument (reads it)",
                          prevre(r"^ ?(it|them|[a-z]+s|[A-Z][a-z]+|[a-z0-9_]*[0-9])$") &
                          cur(" have", " is", " to", " all", " and", ",", ":", " will", "'s", " out", ")"))],
                 axis="syntactic"),
    "c.L6.h6": U("unrelated", [("second of a parallel code pair (x -> y, 1 -> 2)", CODE & left(r"(_x|1)[,)| ]*$", 3)),
                               ("sentence end after a connective (however, but, or)",
                                cur(".") & left(r"(?i)however|\bbut\b| or ", 15))]),
    "c.L6.h7": U("one", [("inside a clause opened by As / With / Once / After / Now that",
                          left(r"(?i)(^|[ ⏎])(as|with|once|after|when|that|given)\b", 4))], axis="syntactic"),
    "c.L10.h0": U("unrelated", [("reads an earlier acronym letter", left(r" [A-Z](\b|-)", 30)),
                                ("object after make / making", left(r" (make|making)( the)?$", 2))]),
    "c.L10.h1": U("one", [("reads an earlier rare name / identifier", left(r"[A-Z][a-z]{4,}|[a-z]{9,}", 40))], axis="semantic"),
    "c.L10.h2": U("one", [("code: reads an earlier variable", CODE & left(r"(if|elif|for|=|print)", 20))], axis="format: code"),
    "c.L10.h3": U("related", [("condition after if / elif", prev(" if", " elif")),
                              ("'not' after did / does", prev(" did", "did", " does")),
                              ("LaTeX token after \\left / \\frac", cre(r"^ ?\\|}\\$|^[0-9]$") & left(r"\\left|frac", 8))],
                  axis="syntactic: the token completing an opened construction (if -> did -> \\left)",
                  root="condition after if / elif"),
    "c.L10.h4": U("one", [("code: reads an earlier identifier", CODE & left(r"[a-z]{5,}", 30))], axis="format: code"),
    "c.L10.h5": U("related", [("inside a quotation (reads the opening quote)", left(r"(^|[ ⏎])['‘][^'’]*$", 30)),
                              ("inside another delimited span (_italics_, $$, |)", left(r"(^|[ ⏎])_[^_]*$|\$\$[^$]*$|\|[^|]*$", 15))],
                  axis="format: the opening delimiter of a span (quote -> _italics_ / $$ / |)",
                  root="inside a quotation (reads the opening quote)"),
    "c.L10.h6": U("one", [("after a content noun (reads it)", prevre(r"^ [a-z]{5,}s?$"))], axis="semantic"),
    "c.L10.h7": U("one", [("verb / auxiliary after a subject noun phrase (reads its head)",
                           cur(" is", " was", " were", " are", " be", " will", " should", " must", " to", " we", " not") &
                           left(r" [a-z]{5,}s?( [a-z]+)?$", 2))], axis="syntactic"),
}
