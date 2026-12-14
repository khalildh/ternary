"""Flip one numeric answer at each reachable turn of an active table dialogue."""
import json
from collections import Counter

from tfs.table_dialogue import Dialogue
from tfs.table_query import train


def trial(model, budget, hidden, flip):
    fields = [f"sensor{i}" for i in range(8)]
    groups = list("ABCDEF")
    rows = [[name] + [str(((i >> (j // 2)) & 1) ^ (j % 2)) for i in range(8)]
            for j, name in enumerate(groups)]
    d = Dialogue(model, [["site", *fields], *rows], error_budget=budget)
    candidates = d.teach("load", "sum", 3)
    for turn in range(1, 11):
        question = d.next_question("load", groups)
        if not question:
            return "unresolved", turn-1
        row = rows[groups.index(question["category"])]
        answer = int(row[hidden+1]) ^ int(turn == flip)
        candidates = d.teach("load", expected=answer, **question)
        if len(candidates) == 1:
            field = d.ask("maximum load")["field"]
            return ("correct" if field == fields[hidden] else "wrong"), turn
    return "unresolved", turn


def evaluate():
    model = train()
    results = {}
    for budget in (0, 1):
        clean, noisy, turns, depths = Counter(), Counter(), Counter(), Counter()
        for hidden in range(8):
            outcome, depth = trial(model, budget, hidden, None)
            clean[outcome] += 1
            depths[depth] += 1
            # A late fault is reachable only if the clean prefix is still active.
            for flip in range(1, depth+1):
                outcome, used = trial(model, budget, hidden, flip)
                noisy[outcome] += 1
                turns[used] += 1
        results[str(budget)] = dict(clean=clean, clean_turns=depths, flipped=noisy, noisy_turns=turns)
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
