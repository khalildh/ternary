"""Run JSON-line dialogue over a trusted compressed table and optional packed field."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from tfs.table_dialogue import Dialogue
from tfs.phrase_memory import KEY
from .schema_memory import load as load_memory, store
from .table_transfer import inspect_table, load


def session(models, data, memory=None, *, error_budget=0):
    policy, language = models
    table, _ = inspect_table(policy, data)
    # Save only hypotheses keyed by the schema, never conversational filters.
    schema = json.dumps(sorted(table[0]), ensure_ascii=False).encode()
    key = "table-aliases-v1/"+hashlib.sha256(schema).hexdigest()
    stored = load_memory(memory) if memory is not None else {}
    return Dialogue(language, table, stored.get(key), stored.get(KEY), error_budget=error_budget), key


def respond(dialogue, item):
    if isinstance(item, str):
        response = dialogue.ask_or_clarify(item)
    elif isinstance(item, dict) and "field" in item:
        response = dialogue.specify(**item)
    elif isinstance(item, dict):
        item = item.copy()
        categories = item.pop("probe_categories", [])
        if not isinstance(categories, list) or not all(isinstance(v, str) for v in categories):
            raise ValueError("probe_categories must be a list of strings")
        candidates = dialogue.teach(**item)
        question = dialogue.next_question(item["phrase"], categories)
        response = dict(candidates=candidates, next_operation=question and question["operation"])
        if question and question["category"] is not None:
            response["next_category"] = question["category"]
    else:
        raise ValueError("expected a request string or a teaching object")
    return response


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--error-budget", type=int, choices=(0, 1), default=0,
                   help="incorrect numeric replies tolerated per alias in this session")
    args = p.parse_args()
    if args.out and not args.snapshot:
        p.error("--out requires --snapshot")
    memory = args.snapshot.read_bytes() if args.snapshot else None
    dialogue, key = session(load(args.models), args.table.read_bytes(), memory, error_budget=args.error_budget)
    for line in sys.stdin:
        try:
            item = json.loads(line)
            response = respond(dialogue, item)
        except (ValueError, TypeError) as error:
            response = dict(abstained=str(error))
        print(json.dumps(response), flush=True)
    if args.out:
        updated = store(memory, key, dialogue.aliases)
        if dialogue.phrases.export():
            updated = store(updated, KEY, dialogue.phrases.export())
        with args.out.open("xb") as f:
            f.write(updated)


if __name__ == "__main__":
    main()
