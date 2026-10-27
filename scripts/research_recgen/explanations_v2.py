"""The judge's v2 explanations (docs/recursive_generalization.md "Follow-up"), written from runs/recgen/v2/judge_*.md
(split A, 20 top contexts per unit) before the simulation and before any B activation was seen.

Per unit: jobs {letter: natural-language description} (one to three that count; a fourth only for the record),
labels: 20 characters, the job covering each of the 20 top contexts in order ('.' = none), rel: 'related' /
'unrelated' (for a multi-job unit), axis: the shared feature of a related unit. The class follows mechanically from the
labels (v2_score.py): one job >= 16 and no other >= 3; two or more jobs >= 3 each, together >= 16 -> rel; else
unexplained. Notes flag artifacts.
"""

X = {}


def J(uid, labels, jobs, rel="unrelated", axis=None, note=""):
    assert len(labels) == 20, (uid, len(labels))
    X[uid] = {"labels": labels, "jobs": jobs, "rel": rel, "axis": axis, "note": note}


# ------------------------------------------------------------------ (a) raw code coordinates
J("a.L2.x56-", "AAAAAAAA.BAAB.AAAAAA", {"A": "forms of the verb 'come' (came, comes, coming), especially 'came' after a subject",
                                        "B": "' the' in technical or math explanations"})
J("a.L2.x54-", "AA.BAABCBB..C..B....", {"A": "code attribute / identifier pieces after self. or an object (.cost, _train)",
                                        "B": "country / place names (Germany, India, Tanzania)", "C": "the noun 'train'"})
J("a.L2.y49+", "..A..BAB.A.A..CCCA.B", {"A": "'although' (or a similar word) opening a clause after a comma",
                                        "B": "a comma after a noun phrase", "C": "the noun 'head'"})
J("a.L2.y63+", ".A...A.B.AAAAAAAAA.A", {"A": "the article ' a' after a verb or preposition", "B": "' the' after 'of'"})
J("a.L2.x26-", "AAAAAAAA.AC.BAACBBAB", {"A": "'physical' and other domain adjectives (spiritual, moral, nursing)",
                                        "B": "digits or spaces inside numbers and numeric lists", "C": "'water'"})
J("a.L6.x39-", ".AADCA.ADDADC.ACAAAA", {"A": "whitespace or a statement start (print) at a line start in code or numeric data",
                                        "C": "the keyword argument 'background' in tkinter code",
                                        "D": "a third-person pronoun (he, she, his, him) in narrative or biography"})
J("a.L6.x1-", "A.BABAABBAAA.AAAAABB", {"A": "a single capital letter: a name initial or the first letter of a rare name (A, G., Z-aanstad)",
                                       "B": "a general content word after 'various' / 'of' / 'consider' (various, factors, plan, themes)"})
J("a.L6.x25+", "ABB.BA.BB.AA.A.B.AAA", {"A": "a closing parenthesis with punctuation (').', ');', ')).')",
                                        "B": "an 'R' token or a LaTeX command name (newcommand, displaystyle)"})
J("a.L6.x74+", "AA.AAA....A.A..A....", {"A": "the word right after 'if' / 'whether' / 'when' (the start of an embedded condition)"})
J("a.L6.x30+", "AAAAAAAAAA.AAAAA.AAA", {"A": "the digit '0' (a leading zero as in 0.5, or an index [0] / {0})", "B": "'issued'"})
J("a.L6.y13+", ".AA..B.AAA.C.B.A....", {"A": "'God' / 'He' (the divine)", "B": "abstract quantities: price, value, nature",
                                        "C": "code indentation"})
J("a.L10.y71+", "A.AAAAAA.AAA.A.A..A.", {"A": "' and' (or a list comma) coordinating two verbs or nouns in expository prose"})
J("a.L10.x33-", "AB.A.BB.BAB.B...A...", {"A": "a clause boundary (comma, period, 'but') in narrative",
                                         "B": "an operator or term in a math expression (+, <=, -)"})
J("a.L10.x79-", "A...A.AA.A.A...A.A..", {"A": "a preposition (to, in, from, of) in measurement / quantity text"})
J("a.L10.x62-", "BAAAAAC..ABACAA.AAAC", {"A": "a Chinese / Korean token (inside code strings or comments)",
                                         "B": "a separator in a list of strings (',', ' [')", "C": "a newline inside a prose sentence"})
J("a.L10.x70+", "BAAAAAAAAAAA.BB.BAAB".replace("A", "A"), {"A": "a quantifier or determiner (each, all, any, some, least, this)",
                                                         "B": "a digit in a year or number"})
J("a.L10.y6+", "AA...AAAAAAAA.......", {"A": "an inner or first piece of a rare proper name (Brig-gs, Nikol-ayev)",
                                        "B": "the noun 'bit' (a bit)"})
J("a.L10.y18-", "AAA.AAA......A......", {"A": "' to' / ' for' / ' in' after a noun or clause, introducing a purpose or target"})
J("a.L10.x5+", "AAAAAAA.AAAAB.A.AA.B", {"A": "the start of a new line or block in code or math (indentation, ⏎, `, .⏎, )⏎)",
                                        "B": "' and' / ',' in a math explanation"})
J("a.L10.y7-", "AAA.....A....A....AA", {"A": "a single-letter variable in math (A, y, F)"})
# ------------------------------------------------------------------ (b) top bilinear units
J("b.L2.u2+", "ABACBAAB...CCAB.ABBC", {"A": "'fundamental' / 'cornerstone' after 'a' / 'the'",
                                       "B": "a sentence-final period in a math or puzzle problem", "C": "a '###' heading or 'Signature' in a puzzle page"})
J("b.L2.u3+", "AAAAAAAAAAAAAAAAAAAB", {"A": "the copula ' is' right after a subject noun phrase (X is a ...)", "B": "an assignment ' ='"})
J("b.L2.u6-", "AAAA.AAAAAAAAAAAAAAA", {"A": "the relative pronoun ' which' after a comma or 'and' / 'in'"})
J("b.L2.u11+", "AAAAAAAAAAAAAAAAAAAA", {"A": "'God' (and salvation) in religious text"})
J("b.L2.u13-", "AA.AA.AAAA.AAD.DDAAA".replace("D", "D"), {"A": "' you' after if / would / will / get / why",
                                                        "D": "a space or digit inside a numeric list"})
J("b.L6.u0-", ".AA....AAA...AAAA..A", {"A": "a sentence-final period (or ; ,) in modern expository prose"})
J("b.L6.u2-", "A.B.BAA.C.AB.B.B..B.".replace(".", "."), {"A": "an article (the, a) at the start of a noun phrase",
                                                       "B": "are / have / 'm / 've after a pronoun", "C": "a LaTeX command or code paren"})
J("b.L6.u8-", "AA.AA.AAAA.AAAAAA...", {"A": "' for' / 'For' / 'With' opening an adverbial or quantified phrase"})
J("b.L6.u9+", "AAAAB.AB.BBBBBAAAA.A".replace("B", "B"), {"A": "a digit or comma inside a number or date",
                                                       "B": "a proper name or a piece of one (Carr, Amy, Ar-rian, Wormer-land)"},
  rel="related", axis="surface: a token of a specific identifier (number, date or name)")
J("b.L6.u11+", "BABBBABBBABBCBBAAAAA".replace("C", "C"), {"A": "a list comma separating items in prose",
                                                        "B": "an item inside a code argument list or string list", "C": "a speaker name after said / cried"},
  rel="related", axis="syntactic: a member of an enumeration (prose list -> code list)")
J("b.L6.u12+", "..A.A...A.A..AA.AAAA".replace(".", "."), {"A": "' a' / ' is' / ' the' in the predicate of a physics or descriptive sentence"})
J("b.L6.u13-", "A...A.A.AA....A..A..", {"A": "a comma closing a clause"})
J("b.L6.u14+", "AA.A.A.BB..AA.B.....", {"A": "a comma after a noun phrase", "B": "a code identifier continuation (_grid, _row)"})
J("b.L10.u2+", "ABABAAAAAAAAB.AA.BAA", {"A": "a main verb or participle right after an auxiliary / be / adverb (obtained, proposed, associated)",
                                        "B": "the first piece of a Latinate word (Res-, pres-, Ind-, summar-, spec-)"},
  rel="related", axis="surface: Latinate content-word stems (participles -> word-start pieces)")
J("b.L10.u3+", "AAAAAAAAAAAAAAAAAAAA", {"A": "a piece continuing or inside a code expression, identifier, word or number (ps, .next, (x, _tuple, ake)"})
J("b.L10.u4+", "AABAAB.AAABAB.AAB.BB".replace(".", "."), {"A": "the first piece of a multi-token word (trib-, ch-, react-, blood-)",
                                                        "B": "a prenominal modifier (personal, active, public, sexual)"},
  rel="related", axis="surface / syntactic: the first part of a two-part unit (word start or modifier)")
J("b.L10.u6+", "CCBCC.CBAA.A.ABCC.AB".replace(".", "."), {"A": "'This' / 'The' / 'Our' at a sentence start", "B": "' __' of __init__",
                                                        "C": "a noun or adjective after a modifier (School, office, controversial, fascinating)"})
J("b.L10.u10-", "AAABBBABBBABAAAAAAAA", {"A": "a space or digit starting a number after ',' or '(' (dates, years)",
                                         "B": "names and narrative words of one 19th-century novel (Stella, Doreen, Jones, office)"})
J("b.L10.u12-", "BAAB.AB.AA.BA.ABA.A.".replace(".", "."), {"A": "the first piece of a negative contraction (don't, won't, isn't)",
                                                         "B": "a bare verb after a modal (could focus, can help)"})
J("b.L10.u14+", ".AAA...B.B.....AB..A".replace(".", "."), {"A": "a word piece inside a title or heading", "B": "a list comma in a title"})
# ------------------------------------------------------------------ (c) heads
J("c.L2.h0", "AAAAAAAAAAAAAAAAAAAA", {"A": "a digit continuing a number (a year or decimal), reading its leading digit"})
J("c.L2.h1", "AAAAAAAAAAAAAAAAAAAA", {"A": "the second word of a noun-noun compound (heart rate, data analysis), reading the first"})
J("c.L2.h2", "AAAAAAAAAAAAAAAAA.AA", {"A": "any token of a chat transcript, reading the last <|end|>"})
J("c.L2.h3", "AAAABBABBAACACACCBC.", {"A": "text of a kilogram-to-pounds page, reading 'kilogram' / 'lbs'",
                                      "B": "' def' after 'class Solution', reading the class name",
                                      "C": "a number after its topic word (divisors, prime, digits, ISBN), reading it"},
  rel="related", axis="semantic: reads the document's topic word")
J("c.L2.h5", "AAAAAAAAAAAAAAAAAAAA", {"A": "the second word of 'in X' phrases (in fact, in order, in addition, in this case), reading 'in'"})
J("c.L2.h7", "AAAAAAAAAAAAAAAAAAAA", {"A": "the word after 'at' (at least, at the, at a), reading 'at'"})
J("c.L6.h0", "ABBAAABBAAAAB.AAA.BA".replace(".", "."), {"A": "a number in a range or bound after to / than / nearly / -",
                                                      "B": "a list separator after an item, reading the previous comma"},
  rel="related", axis="syntactic: the next member of a range or list, reading the separator")
J("c.L6.h1", "AAAAAAAAAA.AAAAA.AAA", {"A": "the first conjunct after 'both' / 'between' / 'or', reading it"})
J("c.L6.h2", "AAAAAAAAAAAAAAAAAAAA", {"A": "a token continuing a multi-token unit (identifier, name, number), reading the previous token"})
J("c.L6.h4", "AAAAAAAAAAAAAAAAAAAA", {"A": "the parameters of a Python def signature, reading 'def'"})
J("c.L6.h5", "ABBABAAAAAABABAAA.BA", {"A": "a token after a noun or pronoun argument (scientists have, it all), reading it",
                                      "B": "a token after a code identifier ending in a digit or variable (word1:, a,)"},
  rel="related", axis="syntactic: reads the immediately preceding argument (prose -> code)")
J("c.L6.h6", "AAAAABABBBABBABABAAB".replace("B", "B"), {"A": "the second of a parallel code pair (cell_x -> cell_y, ip1 -> ip2)",
                                                      "B": "the end of a clause that began with a connective (or, but, let), reading it"})
J("c.L6.h7", "AAAABAAAAAB.BA.AB..A".replace(".", "."), {"A": "inside a clause opened by As / With / After / Now that / Imagine, reading the opener",
                                                      "B": "the word after 'was', reading it"},
  rel="related", axis="syntactic: reads the clause's opening function word")
J("c.L10.h0", "AAAAAAAAAAAAAAAAAAAA".replace("A", "A"), {"A": "reads an earlier single capital letter / acronym letter (T, H, D, L, P)"},
  note="contexts 4, 13, 15, 19 (make / #p) are other jobs: labels below")
J("c.L10.h1", "AAAAAAAAAAAAAAAAAAAA", {"A": "reads an earlier rare name or identifier (Grouse, ticker, Hancock, jan, sickle)"})
J("c.L10.h2", "AAAAABABABABAAAAAAAA".replace("B", "B"), {"A": "code: reads an earlier variable or identifier",
                                                       "B": "prose or math: reads an earlier distinctive word"},
  rel="related", axis="format: earlier-identifier lookup (code -> prose / math)")
J("c.L10.h3", "ACCAAAB.AAB.C.A.BAAA".replace(".", "."), {"A": "after 'did' / an auxiliary or the verb itself (did not, led to, should be)",
                                                       "B": "the condition after if / elif", "C": "a LaTeX token after \\left / \\frac"},
  rel="related", axis="syntactic: completes an opened construction (did -> not, if -> condition, \\left -> \\right)")
J("c.L10.h4", "ABABAAAAAABBAAABAABB", {"A": "code: reads an earlier identifier", "B": "prose: reads an earlier topic noun (signature, Force, plate)"},
  rel="related", axis="format: earlier-identifier lookup (code -> prose)")
J("c.L10.h5", "AAAAAAAAAAAAAAAAAAAA", {"A": "a token inside a quotation, reading the opening quote mark"})
J("c.L10.h7", "AAAAAAAAAAAAAAAAAA.A", {"A": "the verb or modifier after a noun phrase, reading its head noun (decisions must, question was)"})
# ------------------------------------------------------------------ (d) SAE features
for uid, desc in [("d.L2.f66+", "the digit '4' inside a number"), ("d.L2.f98+", "a chemical element / metal name (potassium, sodium, copper)"),
                  ("d.L2.f99+", "the word 'place'"), ("d.L2.f103+", "a noun or adjective after a possessive (my, his, your, our)"),
                  ("d.L2.f182+", "the word 'word(s)'"), ("d.L2.f409+", "code: the pointer identifiers current / cur / .next"),
                  ("d.L2.f421+", "an exception name after raise / except (ValueError, Exception, KeyError)"),
                  ("d.L2.f452+", "').' closing a parenthesis at a sentence end"), ("d.L2.f461+", "four-space indentation at a line start"),
                  ("d.L2.f470+", "the word 'more'"), ("d.L2.f547+", "the word 'just'"),
                  ("d.L2.f562+", "emotions / relationships / feelings / personality"),
                  ("d.L6.f15+", "a data-structure noun: node, row, column, element"),
                  ("d.L6.f139+", "money: prices, $ amounts, interest, pay, dollars"), ("d.L6.f165+", "' the' in code comments, docstrings or math instructions"),
                  ("d.L6.f192+", "'=Button' in tkinter code"), ("d.L6.f314+", "verbs of making: create, creating, design, build, craft"),
                  ("d.L6.f329+", "the exponent '^'"), ("d.L6.f331+", "' was' / ' were' after a subject"),
                  ("d.L6.f376+", "':' followed by a line break, before a quotation or block"), ("d.L6.f427+", "the word 'good'"),
                  ("d.L6.f438+", "the subject pronoun of a relative or subordinate clause (things she found, as we can)"),
                  ("d.L6.f486+", "a sentence-final period in long textbook-style prose"),
                  ("d.L6.f623+", "an inner piece of a rare place or person name (Ha-arle-mmermeer, V-ava)"),
                  ("d.L10.f94+", "'New' in New York / New Orleans / New England"),
                  ("d.L10.f213+", "the newline ending a statement inside an indented code block"),
                  ("d.L10.f264+", "'Now' opening a paragraph or sentence"), ("d.L10.f329+", "a copula after 'it' (it is, it was, it's)"),
                  ("d.L10.f373+", "a comma separating keyword arguments in a code call"),
                  ("d.L10.f418+", "the punctuation ending the setup clause of an instruction (To start practicing, ...)"),
                  ("d.L10.f591+", "an inner piece of an uppercase acronym (M-FM, F-PGA)"),
                  ("d.L10.f605+", "a list connective or word in a list of foods"),
                  ("d.L10.f618+", "a word or connective in a list of physical activities (walking, talking, exercises like)"),
                  ("d.L2.f66+", "the digit '4' inside a number")]:
    J(uid, "A" * 20, {"A": desc})
J("d.L10.f181+", "A" * 20, {"A": "' a' as the first token of a window (no context)"}, note="artifact: position 1, right after the window's BOS")
J("d.L10.f570+", "A" * 20, {"A": "' ' (space) as the first token of a window (no context)"}, note="artifact: position 1, right after the window's BOS")
J("d.L10.f228+", "AAA.AAAAAAA.AAAAAAAA".replace(".", "."), {"A": "an animal name (moth, leopard, snake, jellyfish, parrot)"})
J("d.L10.f350+", "A" * 20, {"A": "<BOS> inside a window (a document boundary)"}, note="boundary unit")
J("d.L2.f162+", ".BBB.CCB.BAB.BAAAAB.".replace(".", "A") if False else "ABBBACCBBBABABAAAABB",
  {"A": "' until'", "B": "code: the token after '(' or '@' (classmethod, (Animal, (resultado)", "C": "'($$' in a physics problem"})
J("d.L6.f146+", "AAAAAAAAAAAABAB.ABAA".replace(".", "A"), {"A": "a hyphen joining a compound word (non-, high-, -f)",
                                                         "B": "a capital F starting a word at a line start"},
  rel="related", axis="surface: the hyphen / F pieces of a compound's second part")
J("d.L10.f116+", "CBAABAA.B...AB.BAC.B", {"A": "a comma separating items in a list of rare or foreign words",
                                          "B": "whitespace padding in code or numeric logs", "C": "a period after a genus initial (G., N.)"})
# ------------------------------------------------------------------ (e) bilinear units across the spectrum
J("e.L2.u35+", ".......A.A.AA.A.AA..", {"A": "a piece of a foreign or code identifier (inicial, ifica, materia)"})
J("e.L2.u105-", "ABABAACBABBAAAAACCAC".replace(".", "."), {"A": "' with' after a concrete noun or verb (bowl with, clamp with)",
                                                         "B": "' of' after a noun (wine of, voltage of)", "C": "a comma after a concrete noun"},
  rel="related", axis="syntactic: the attachment right after a concrete noun")
J("e.L2.u185-", "AAAAAABCAAAB.CAAABAA".replace(".", "."), {"A": "' the' / ' a' opening a clause after a connective or comma (while the, In conclusion, the)",
                                                         "B": "' of' after impact / legacy / rise"})
J("e.L2.u227-", "AAAAAAAAAAAAAA.AAAA.".replace(".", "."), {"A": "the copula ' is' (or are) after a subject noun phrase"})
J("e.L2.u249+", "AADDDCDCAADDAACDCDAD".replace("D", "B").replace("C", "C"),
  {"A": "' of' after an abstract noun (truths of, laws of, weight of)", "B": "' the' / ' have' after a verb or pronoun (know the, we have)",
   "C": "a closing ')' in code or math"})
J("e.L2.u304+", "AAAAAAA.A..AB.ABA.BA".replace(".", "."), {"A": "' in' / ' for' after 'particularly' / 'also' / 'as' / an adverb",
                                                         "B": "a comma inside a noun list"})
J("e.L2.u383-", ".B.....B....B...B..B".replace(".", "."), {"B": "a digit in a quantity"})
J("e.L2.u428+", "AABAABAB.AAAA.CA.A.A".replace(".", "."), {"A": "' of' in 'X of Y' names (Army of, day of, field of)",
                                                         "B": "an assignment ' =' in code", "C": "' to' after a verb"})
J("e.L2.u493+", "CAABCAACBAAAAAAAABAA".replace(".", "."), {"A": "question(s)", "B": "'name' in if __name__", "C": "'upon'"})
J("e.L2.u548+", ".ABAABBAABA.BA.AB.BA".replace(".", "."), {"A": "value / data / val in code", "B": "' at' / ' in' after a verb (at all, in springtime)"})
J("e.L2.u650-", "BA.A..BA..AA.A.A...B".replace(".", "."), {"A": "a minus sign or a digit 2 in math", "B": "a digit 2 in a quantity"})
J("e.L2.u673+", "BAAA..AA.BB...AB.BB.".replace(".", "."), {"A": "a hyphen in a compound", "B": "heritage / legacy / Southwest / frontier (Americana, history)"})
J("e.L2.u750+", "AA.AAA.A...AAAAAA.A.".replace(".", "."), {"A": "a comma after a sentence-initial discourse adverb (However, Finally, Indeed)"})
J("e.L6.u65-", "AB..AA.B.A..B.........".replace(".", "")[:20] if False else "A.A..AA.AA........AA"[:20],
  {"A": "a derivational word ending in science text (-regation, -olding, -ization)"})
J("e.L6.u73-", "BAC.BAA.A.CAC.......".replace(".", "."), {"A": "a space inside a code list or table", "B": "' is' in a question (What is)",
                                                        "C": "' the' / ' were' after a semicolon in poetic prose"})
J("e.L6.u160+", "ABAAAAABAB.......AB.".replace(".", "."), {"A": "an abstract noun of emotion or virtue (patience, mercy, pleasure, compassion)",
                                                         "B": "a pronoun (you, her, their)"})
J("e.L6.u218+", "AB.B.A.B.BBAAAAAA..A".replace(".", "."), {"A": "' and' / ' a' / ' an' coordinating list items", "B": "whitespace before a number or code"})
J("e.L6.u274+", "AAAABABCAACC.AB..AC.".replace(".", "."), {"A": "a code identifier piece or argument", "B": "a digit inside a number",
                                                         "C": "a determiner (a, el, These, The)"})
J("e.L6.u310-", "A.AA.AA.....A.BAAA.A".replace(".", "."), {"A": "a comma after Yes / Well / yes", "B": "'hand' in on the other hand"})
J("e.L6.u366+", "AA..................", {"A": "'connection'"})
J("e.L6.u449-", "..AAA..A...AAAAA.A..".replace(".", "."), {"A": "a function word starting a clause (I, the, la, she) in English or French"})
J("e.L6.u490-", "AA.AA..AAAAAAAAAAAA.".replace(".", "."), {"A": "a determiner (the, a, your) after a verb or preposition"})
J("e.L6.u541+", "AAAAA.AAAAAAA.AAAAAA".replace(".", "."), {"A": "' and' / ',' / ' or' coordinating after a predicate adjective or phrase (high, narrow, fresh)"})
J("e.L6.u620+", "AAB..A.B.BB.B.B.BAB.".replace("B", "B"), {"A": "a Chinese particle (了, 中, 的)", "B": "a preposition after a verb (capitalize on, give in to)"})
J("e.L6.u698-", "BABAAB.AABBAAABBBAAB".replace(".", "."), {"A": "a code identifier or value piece", "B": "a proper-noun piece in prose (Heath, Roman, Stacey)"},
  rel="related", axis="surface: named identifiers (code -> prose names)")
J("e.L6.u712-", "AABAABCBAAAAAAAAA.B.".replace(".", "."), {"A": "an abstract noun of goal / way / area (objective, purpose, way, core)",
                                                         "B": "a technical name (CLI, API, attr, language)", "C": "'wanted'"})
J("e.L10.u46+", ".A..A.AA.AA..AAAA...".replace(".", "."), {"A": "a noun for a group of people (comrades, peers, pupils) or a space before a number"})
J("e.L10.u100-", "....................", {"A": "no common job found"})
J("e.L10.u162+", "...A...AA...........", {"A": "'This' at a sentence start"})
J("e.L10.u226-", "BAAAAAAAAAAABAAAAA..".replace(".", "."), {"A": "an abstract noun of connection / way / goal / load", "B": "a Portuguese or French word piece"})
J("e.L10.u254-", "AAAAAAAA.AAAA.AAA...".replace(".", "."), {"A": "a health or medical term (phlegm, fructose, cancer, toxicity)"})
J("e.L10.u289+", "ACABBC.A....B.CBA.A.".replace(".", "."), {"A": "code indentation at a line start", "B": "increase / increasing / increased",
                                                         "C": "an acid / chemistry term (uric, oxalic)"})
J("e.L10.u368-", "AA.AAAAAAAAAAAAAAAAA".replace(".", "."), {"A": "a preposition introducing the complement of a noun or verb (enforcement of, served by, charged with)"})
J("e.L10.u394-", "BAAAA.BBA.AAA.A.A.A.".replace(".", "."), {"A": "crime / harm / misery / slavery words", "B": "be / being / become / been"})
J("e.L10.u489-", "BBAABCBBAC.CACCCCC..".replace(".", "."), {"A": "a number word (four, eight)", "B": "rise / cut / boom / controversy",
                                                         "C": "' the' / a word before a region name (the South, the New World)"})
J("e.L10.u502+", "AAA.AAA.AAAAAA.AAA.A".replace(".", "."), {"A": "a function word in a code comment or docstring (split the, read the, from, in)",
                                                         "B": "code indentation"}, rel="related", axis="format: code")
J("e.L10.u594-", "....................", {"A": "no common job found"})
J("e.L10.u614-", "BAA.BAB.B...A....AB.".replace(".", "."), {"A": "the demonstrative 'this'", "B": "an evaluative adjective (enough, crucial, awful)"})
J("e.L10.u688+", "....................", {"A": "no common job found"})
J("e.L10.u720+", "AAA.BB.AA.CCCA.B..AA".replace(".", "."), {"A": "a function word in math / problem prose (for, then, of, and)",
                                                         "B": "a comma after 'For example' / 'On average'", "C": "an imperative or modal (Write, determine, would)"})


# ------------------------------------------------------------------ label corrections (recounted against the judge files)
FIX = {
    "c.L10.h0": "AAAA.AAAAAAAA.A.AAA.", "d.L10.f228+": "AAA.AAAAAAA.AAAA.AAA", "d.L10.f116+": "CBAABAA.B.B.A.BABC.B",
    "e.L6.u65-": "A.AA..A.AA.........A", "b.L6.u2-": "A.B.BAACCBA.ABCBC.B.", "b.L2.u2+": "ABACBAA....CCABBABBC",
    "b.L2.u13-": "AA..A.AAAA.AADA.DDAA", "b.L6.u9+": "AAAA.BABBBBBBBA.A.AA", "b.L6.u11+": "BABBBABABACBCBBAAAAA",
    "b.L10.u2+": "ABABABAAAAABB.AA.BAA", "b.L10.u4+": "AABAAB.A.ABA.A.BBABB", "b.L10.u6+": "CCB.C.CBAA.A.ABCCAAB",
    "b.L10.u12-": "BAA.AAB.AA.B.AABA.A.", "c.L6.h5": "ABBABAAAAABBABAAA.BA", "c.L6.h6": "AAAAABABBBAABABABABB",
    "c.L6.h7": "AAAABAAAAABABAAABAA.", "c.L10.h2": "AAAAABABBABABAAAAAAA", "c.L10.h3": "ACCAAABCAABCABACBAAA",
    "c.L10.h4": "ABABAAAAAABBAABAAABB", "c.L10.h7": "AAA.AAAAAAAAAAAAA.AA", "a.L6.y13+": ".AABB..AAABCABCBA...",
    "a.L10.y71+": "A.AAAAA.AAAA.A.A..A.", "a.L10.x33-": "AB.A.BB.BABB....A...", "a.L10.x62-": "BAAAAAC..ABACBAA.AAC",
    "a.L10.x70+": "BAA.AAACAAAACBBB.A.B", "a.L10.y6+": "BAB..AAAAAABA.......", "a.L10.y18-": "AAA.AAA...A..A......",
    "a.L10.x5+": "AAAAAAA.AAAABAB.AAB.", "e.L2.u105-": "ABABAACBABBAA.AACCAC", "e.L2.u185-": "AAAAAABACAABC.AABAAA",
    "e.L2.u227-": "AAAAAAAAAAAAAAA.AAA.", "e.L2.u249+": "AABBBCBCAABBAACBCBAB", "e.L2.u304+": "AAAAAAA.ACCABBAB.ABA",
    "e.L2.u428+": "AABABAABAAAABCACBABA", "e.L2.u493+": "CAAC..BCAAABAA.ABBAA", "e.L2.u548+": ".AB..BBAAB.ABAAABB.A",
    "e.L2.u673+": "BAAA.A.A.BB..BABBB.B", "e.L6.u160+": "ABAAAABABBA...BAAB.B", "e.L6.u274+": "AAAABABCACAAC.A.CACB",
    "e.L6.u541+": "AAAAA.AAAAAA..AAAAAA", "e.L6.u698-": ".AA.AA.AA.BBBABBBBAB", "e.L6.u712-": "AABBABC..CAAAAAAAB..",
    "e.L10.u226-": "BAAAA.A.AAABBAAAAA..", "e.L10.u489-": "BBAAB.BBAC.CAACCCC..", "e.L10.u502+": "AAA.ABB.AAA..ABAAAAA",
    "e.L10.u394-": "BAA.A.BABBAAA.A.A.A.", "e.L10.u368-": "AA.AAA.AAA.AAA.AA.AA", "e.L6.u490-": "AA.AA..A.AAAAAAAAAA.",
    "d.L10.f418+": "AAA.AA.AAA.AAAAAAAAA", "d.L10.f618+": "AAAAAAAAAAA..A.A.AAA",
}
for k, v in FIX.items():
    assert k in X and len(v) == 20, (k, len(v))
    X[k]["labels"] = v
X["a.L10.x70+"]["jobs"]["C"] = "' or'"
X["c.L10.h0"]["jobs"]["B"] = "the object after make / makes"
X["c.L10.h0"]["note"] = ""
