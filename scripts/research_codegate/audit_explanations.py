"""The judge's explanations for the code-gate blind audit (scripts/research_codegate/audit.py), written from
runs/codegate-audit/judge.md (split A, 20 top contexts per anonymized unit) before the simulation, before any split-B
activation was seen and before the arms were unblinded. Format as scripts/research_recgen/explanations_v2.py: jobs
{letter: description}, labels (20 characters, the job covering each top context in order, '.' = none), rel / axis for
a multi-job unit; the class follows mechanically from the labels (audit.py label_class).
"""

X = {}


def J(uid, labels, jobs, rel="unrelated", axis=None, note=""):
    assert len(labels) == 20, (uid, len(labels))
    X[uid] = {"labels": labels, "jobs": jobs, "rel": rel, "axis": axis, "note": note}


J("U000", "AAAAAAAAAAAAAAAAAAA.", {"A": "a newline ending a short line: a header, list item, address or wrapped prose line"})
J("U001", "BAABABAABBBBAABBBBBB", {"A": "a pronoun or determiner after 'all' / 'half' / 'while' (all you, all his, all these, half an)",
                                    "B": "a Python code token (import math, ]⏎, plt.show, .fit, ''')"})
J("U002", ".AAAAAAC.AAAAC.BAABB", {"A": "the verb ' explore'", "B": "' fascinating' (the fascinating world of)", "C": "' beach'"},
  rel="related", axis="semantic: curiosity / discovery")
J("U003", ".......A....A...A...", {"A": "the last digit of a year (139[6], 198[6])"})
J("U004", "AAAAAAAAAAAAABAB..AA", {"A": "the '*' token: multiplication in code / math or a list bullet", "B": "' [' opening a list"})
J("U005", "AAAAAAAAAAAAAAAAAAAA", {"A": "an -ing gerund used as a noun for an activity (living, eating, learning)"})
J("U006", "ABBAA.A..A.AA....AAB", {"A": "a German function word or word (davon, hat, dann, Jahren)", "B": "' man' / ' men'"})
J("U007", "AAAAAAAAAAAAAAA.AAAA", {"A": "' :' after 'col N' / 'step N' / 'in N columns' in an arithmetic trace"})
J("U008", "AAABB.AAABABAAAA.BAA", {"A": "a line break ending a heading, label or sentence line (Tags:⏎, Problem Exercises⏎⏎)",
                                    "B": "a variable, digit or space inside a math formula"})
J("U009", "BCCBBABCCACAAA.BAAA.", {"A": "an adjective before a noun in health / education prose (individual, specific, licensed)",
                                    "B": "the possessive ’ (someone’s)", "C": "' of' / ' in' / ' to' after a noun or percentage"})
J("U010", "ABAAABAABAAAAABABAB.", {"A": "a token of a French / Spanish encyclopedia stub (Liste des, ceinture principale, Il fut)",
                                    "B": "a digit or space in an arithmetic trace"})
J("U011", "AABBA.AAA.A.AAAA..AA", {"A": "' about' (or 'surrounding') introducing a topic", "B": "a country name in a '|' table"})
J("U012", "AAAAAAAAAAAAAAAAAA.A", {"A": "the word ' that' (determiner or conjunction)"})
J("U013", "AABBBBABBBAAA.AABAAA", {"A": "a digit, comma or space in an arithmetic trace (write 8, 48 ,, check 340)",
                                    "B": "'Il fut découvert le' in French asteroid stubs"})
J("U014", "AAA.BAACACA.AAAAABBA", {"A": "the space before a number after '/', 'check' or '<|/think|>' in an arithmetic trace",
                                    "B": "' a' after a verb or 'upon' (cominciò a, once upon a)", "C": "the loop variable after 'for'"})
J("U015", "AAAABAAAAA.A.A.BAABA", {"A": "a head noun closing a noun phrase in narrative / historical prose (death, centuries, revolutions, lives)",
                                    "B": "' for' after a noun or verb"})
J("U016", ".AB.ABAABAAA.AAA....", {"A": "a Python token after '(' / '=' / '.' (sorted, (sys, .corr)", "B": "a digit or space in an arithmetic trace"})
J("U017", "AA.BBBAABBAA.AAAB.BA", {"A": "the space before a number (' 0', ' 198', ' 2')",
                                    "B": "' the' / ' each' / ' than' / ' of' after a verb or preposition in math or science"})
J("U018", "AAAAAAAA.ABBAA.AAAAA", {"A": "a noun right after a determiner or possessive (his words, the sky, my ears, your accommodations)",
                                    "B": "' how' after a verb"})
J("U019", "AAAAABCABAAA.BABA.CC", {"A": "the statement on an indented line of a Python block (break / pass after else / except, print(...)⏎)",
                                    "B": "a space before a digit after '%' or '.' in arithmetic", "C": "an Italian function word (altre, delle, tre)"})
J("U020", "AAAA..BAA.BABBBBBAAB", {"A": "a token of an arithmetic search trace (a digit of a number, 'best =', 'back to')",
                                    "B": "a newline after an assignment in Python code"})
J("U021", "AAAABAABBAAAAAA.ABAB", {"A": "a word-final piece of an Italian / Spanish / Portuguese word (tratt-ino, tradit-ore, guard-ando)",
                                    "B": "'(self' after a method name in Python"})
J("U022", "AAAAAAAAAAAAAAAAAAAA", {"A": "the end of a paragraph or block: '.⏎⏎', '```⏎⏎', <|end|>"})
J("U023", "AAACA.BBCABAA.ABA..B", {"A": "' For' / 'By' starting a sentence (For example)", "B": "' by' / ' with' / ' at' after a verb or noun",
                                    "C": "':' after a heading term"})
J("U024", "BAAAAACB.AAABACCBBAA", {"A": "' did' / 'do' (auxiliary, often before 'not')", "B": "' information' / ' data'",
                                    "C": "a number word (two, Twenty)"})
J("U025", "A.ABAAABAABB.B.A...A", {"A": "' no' / ' .' in an arithmetic or grid-check trace", "B": "a document boundary (<BOS>, <|end|>)"})
J("U026", ".ACBAAAABACABAAAAA.A", {"A": "a preposition after a noun (stages of, tool in, platform for)",
                                    "B": "the first piece of a long word (des-umere, ar-rogated, instit-uiu)", "C": "' our' / ' your'"})
J("U027", "ABABA.ABAB.AAA.A.BAB", {"A": "the space before a 0 after 'write' / '=' in an arithmetic trace",
                                    "B": "' a' / ' the' after a verb or preposition"})
J("U028", "AAAAAA.AAAAA.AA.AA.A", {"A": "an argument separator, bracket or keyword inside a Python call or index (', axis', mode =, [:, ),)"})
J("U029", "BAAAAABAAAAA.AAAAB..", {"A": "the token right after 'if' (if __name__, if they, if num)", "B": "' they' as a clause subject"},
  rel="related", axis="syntactic: the subject of a conditional clause")
J("U030", "AA..AABABBA.AAABA.BB", {"A": "an abstract noun after 'and' / a possessive (death, supervision, growth, courage)",
                                    "B": "' write' in an arithmetic trace"})
J("U031", "BBA....AA..C.BCA.B.A", {"A": "the dash of a range (602–628, 12th–6th)", "B": "a superlative or direction adjective (largest, southernmost, northeastern)",
                                    "C": "' last' in 'at last'"})
J("U032", "BBAABBBBBAAABBAABABB", {"A": "a comma ending a clause in formal prose (German parliament text, English)",
                                    "B": "the end of a paragraph or document (.⏎⏎, ⏎⏎, <|end|>)"},
  rel="related", axis="syntactic: a clause / paragraph boundary")
J("U033", "AAAAABBAAACA.A..CBCA", {"A": "the second word of a place or proper name (New York City, Crater Lake, Sea Wolf)",
                                    "B": "a piece of a code identifier (GarageArea, .rect)", "C": "' :' in an arithmetic trace"})
J("U034", "A.A.BA.A.AABA.A.A.BA", {"A": "the start of a docstring line ('''⏎, :param, :type, Output :)", "B": "a hyphen '-'"})
J("U035", "A.BBA.AA.A..AABABA.B", {"A": "a closing quote or bracket after a quoted term (\"Sniffle\", (kr-mshn)\")",
                                    "B": "a single letter after a comma (v., s, k)"})
J("U036", "BB.BAAAABB.ABABAABA.", {"A": "the space before a number in prose (to 37, was 20, of 16)",
                                    "B": "a comma after a noun in old narrative prose"})
J("U037", ".AAAAAAAA.AA.AAAAA.A", {"A": "the first subword piece of a rare or compound word, often after a hyphen (INFO-S-HEET, Italy-Sp-ain, Gy-psies)"})
J("U038", "A.AAA...AA....A..A..", {"A": "a token inside Python code (indentation, :type, {:, a quoted letter)"})
J("U039", "AAAA.AA.AAA.A.AAAAAA", {"A": "the possessive ' our'"})
J("U040", "AAAA....AAAAA...A...", {"A": "a piece of a rare name or foreign word (Peng-ajaran, RJ-ESAN, Ak-tu-ell, Chevron-Tex-aco)"})
J("U041", "....A......AA......A", {"A": "the close of a LaTeX or markup unit (}}$$, :⏎⏎, ;\\)"})
J("U042", "ACACA.BAB.B..ABAB.AA", {"A": "a token of an arithmetic or grid trace", "B": "a token of a French asteroid stub (Description, (24010))",
                                    "C": "a month after 'Joined: NN'"})
J("U043", "A.AAAABCBCCAB.ACBA..", {"A": "' As' starting a sentence or clause", "B": "' particularly'", "C": "' study'"})
J("U044", "AAAAAAA.AAAAABAABAA.", {"A": "a digit, comma or space of a number in an arithmetic trace or decimal", "B": "' and'"})
J("U045", "AAAB.AAAABAACC..AAAC", {"A": "a single-letter variable or a number in a math expression (x, y, n, N)", "B": "' there’s'",
                                    "C": "a comma after a sum in an arithmetic trace"})
J("U046", "AAABAACACBABABBA.CAB", {"A": "an abstract noun after an adjective (logical fallacy, linear ODE, general formulation)",
                                    "B": "an adverb (completely, necessarily, gradually)", "C": "' which' after a comma"})
J("U047", "ABBBBAAAAAAABABAA.BA", {"A": "the period of an abbreviation (Dr., Mr., Prof., Sept., Eq.)",
                                    "B": "':' after a label or number (GPA:, Posts:, 00:47)"},
  rel="related", axis="surface: punctuation after an abbreviation or label")
J("U048", "ABAAAA.A.ABAABAAABA.", {"A": "a past-tense verb right after its subject (confessed, determined, seemed, smiled)",
                                    "B": "a first name starting a turn or clause (Alex, Bob)"})
J("U049", "AAAAAAACBBAACB.AABCA", {"A": "the determiner ' these' / 'These'", "B": "a plural noun after 'these' (areas, regions, trees)",
                                    "C": "a place name (Michigan, Romania, Delta)"})
J("U050", "AA.AAAA.A.AAA.AAAAAA", {"A": "the preposition ' de' in Romance text or a name particle (de Gaulle, 27 de agosto)"})
J("U051", "CBCABABCCBBBA.CA..AA", {"A": "the German ' von'", "B": "a first name (Benny, Carl, Ellen)", "C": "')-' / ')),' closing len(...) in Python"})
J("U052", ".AABB.C.CBAAAB.BCABB", {"A": "' An' starting a sentence", "B": "' more' / 'More'", "C": "an imperative verb starting a tip (Create, Practice)"})
J("U053", ".BABBBAABAABA.AA.BAA", {"A": "a digit or space in an arithmetic trace", "B": "a token of a French asteroid stub (de, (3000, 0,16)"})
J("U054", "A.AAA.ABAAAB.AAA.A..", {"A": "a comma after a clause or phrase in expository prose (That is, complex, obvious,)",
                                    "B": "a closing quote ”"})
J("U055", "AB..A.B.AAAB....A.AB", {"A": "inside 'one of / some of / two of' (the 'of' or the word after it)", "B": "' This' starting a sentence"})
J("U056", ".B..B.A.A.B.AA......", {"A": "' True' in Python", "B": "' faith'"})
J("U057", "BABC.AA.CCBB.CAAAA.A", {"A": "' the' after a verb (absorb the, appreciate the)", "B": "' and' joining two nouns",
                                    "C": "an adjective after 'a' / 'the' (small, common, specific)"})
J("U058", "C.CA.AABBA.AAAABA.BA", {"A": "the '(\"' / '.ylabel' opening a Python call (print(\", input(\")", "B": "'Defn' in dictionary entries",
                                    "C": "the Italian ' dall'"})
J("U059", "AAAAAAAAAAAAAAAAAAAA", {"A": "the end of a paragraph or code block: '.⏎⏎', '```⏎⏎'"})
J("U060", "A.AAAAAAAAAAABAAAABA", {"A": "a newline ending a list item or short line", "B": "' will'"})
J("U061", "AAAAAAAAAABB.ABB.AAA", {"A": "the end of a block or the start of a turn (```⏎⏎, <|user|>, .⏎⏎)",
                                    "B": "' -' in a subtraction trace"})
J("U062", "AAABBA....ABBCACCA..", {"A": "an uppercase unit or acronym (MB, UNDP, CFO, DOS)", "B": "' trouble' / ' uncertainty'",
                                    "C": "a newline inside a sentence"})
J("U063", "AA.AAAAAAAAAAAAAAAAA", {"A": "' :' / ' =' in an arithmetic trace (col 1 :, + 7 =)"})
J("U064", "ABAAAAAAABAABA.BAB..", {"A": "a token of a French asteroid stub (Il fut, une, .⏎⏎)", "B": "a digit after 'check' in an arithmetic trace"})
J("U065", "AAAABA.BAABA.BAAAAAB", {"A": "an abstract noun of ability or function (skill, role, position, capacity)",
                                    "B": "an adjective (intrinsic, visible, deficient)"})
J("U066", "CCB.BCBABACA.BA.AAA.", {"A": "the German ' und'", "B": "' Please' starting a request", "C": "' who' / 'Who'"})
J("U067", "AAAAAAAAAAAA.ABAA..B", {"A": "the end of a sentence-opening adverbial (In 2013[,], As a result[,], In[ total])",
                                    "B": "' None' in Python"})
J("U068", "AAAAAAAAAAAAAAAAAAAA", {"A": "a newline ending a line (a header, address, list or wrapped prose line)"})
J("U069", "AAAAA..A..AAA..AA...", {"A": "an attribute dot or identifier piece in Python (classage[.], create[_template], in[ range])"})
J("U070", "AAAAAAABAAAAABAAAAAA", {"A": "a comma, mostly after a sentence-opening word or phrase (However, / In summary, / So,)",
                                    "B": "the space before a number"})
J("U071", "AAAAAAAAA.AAAAAAA.A.", {"A": "the spaced period ' .' (in arithmetic traces, before a decimal, in stripped text)"})
J("U072", "AAAAAAAAAAAAAAAAAA.A", {"A": "the space before a digit, or a digit, of an operand in an arithmetic trace (8 -[ ]5, 0[3]58)"})
J("U073", "AAAAAAAAAAAAAAAAAAAA", {"A": "a newline ending a line (a header, address, list or wrapped prose line)"})
J("U074", "..AABAB.B...CBC..AAC", {"A": "the verb ' attract'", "B": "' inequality'", "C": "' et' (et al.)"})
J("U075", "A.AAB....BB.A.CCBA.C", {"A": "an abstract noun of feeling or condition (agony, fear, courage, opportunity)",
                                    "B": "a present / past verb after its subject (likes, knew, loves)", "C": "a '*' of a separator line"})
J("U076", "AAAAAAAACABBBBA.CA.B", {"A": "a token of a French asteroid stub (Il fut, 0,0[9])", "B": "a token of an arithmetic trace (48 ,, write 8)",
                                    "C": "<|end|> after an answer"})
J("U077", "AAAAAAAAAABC.CCB.ABB", {"A": "a token of a French asteroid stub (Il fut, Compléments)", "B": "a digit or ' ,' of an arithmetic trace",
                                    "C": "<|end|> after an answer"})
J("U078", "AAAAAAAAAAAAAAAAAAAA", {"A": "the single letter 'c' (or b / d / z): a variable, a LaTeX array spec, a code piece"})
J("U079", ".....A..A.A..A..A...", {"A": "an item in a list after 'include' / 'such as' (hardwood, therapy, numbness, Apache)"})
J("U080", "CABCCBABAABAA.ABA.AB", {"A": "the digit 6 ending a number or year (201[6], 198[6])", "B": "' else'", "C": "' :' after a coordinate pair"})
J("U081", "...A.AA....AA.AA....", {"A": "' and' / ',' in a list of groups of people or things"})
J("U082", "BBA.BAAAAAA.A.A...A.", {"A": "an inner subword piece of a word (fin-est, hen-co-ops, Th-urg-ood, add-Trans)", "B": "'[Obs' in dictionary entries"})
J("U083", "AAAAAAAAAAAAAAAAAAAA", {"A": "a newline ending a line, including a line break inside a sentence"})
J("U084", "AAACB.B.B.CA.A..AC..", {"A": "'=' of a keyword argument (n_init=, column=)", "B": "the space before a number in a list",
                                    "C": "an initial (C.A. P, Goetz S)"})
J("U085", "..A...B..BA.B.A.A...", {"A": "a verb after 'to' (maintain, form, lower, bolster)", "B": "' print' on an indented Python line"})
J("U086", "....A.A...A...A....A", {"A": "' place' / ' places'"})
J("U087", "ABAAA.AB.ABA.AAAAA.A", {"A": "a token of a French asteroid stub (excentricité de [0], est un astéroïde [de])",
                                    "B": "a digit in an arithmetic trace"})
J("U088", ".AABABAAAABABBAABABA", {"A": "' ,' after a result in an arithmetic or search trace", "B": "a Romance word (est, para, medida, nuovamente)"})
J("U089", "AA.BBBAAABAABA.A..BA", {"A": "' number' / ' amount' after a determiner or adjective", "B": "a digit after a '.' (4.[0], 92.[4], . [0])"})
J("U090", ".AAAAAA.AAAAA.BAAABB", {"A": "the start of a new document, turn or block (<|user|> after <BOS>, 'class' at a line start, ```⏎⏎)",
                                    "B": "' .' in an arithmetic trace"})
J("U091", "AAAAAAAAAB.ABBBABAAB", {"A": "a noun closing a noun phrase (Story, adventures, mysteries, reasons, bit)", "B": "a sentence-final period"})
J("U092", "AA..BAA.A.B.ABB..B.B", {"A": "' trees'", "B": "the variable ' c' / 'c'"})
J("U093", "ABBAABBB.AA.ABBBAAA.", {"A": "'=' without spaces in code or math (x=1, value=5)", "B": "a run of newlines ending a section (⏎⏎⏎, *⏎⏎)"})
J("U094", "BAABA.BAAAAAB.AAAAAA", {"A": "' col' starting the next step of a written arithmetic trace", "B": "' then' starting the next step"},
  rel="related", axis="structural: the word that starts the next step of a procedure")
J("U095", "..AABA..AAB.AAAB.BAA", {"A": "the digit '8'", "B": "the adverb suffix '-ally' / '-ily'"})
