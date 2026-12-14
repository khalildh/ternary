"""Learn field names from answer corrections, with session-local follow-ups."""
from decimal import Decimal, InvalidOperation
import re

import numpy as np

from . import table_query as tq
from .tensor_recurrence import Graph
from .phrase_memory import Memory, pattern as phrase_pattern


def evidence_graph(n, error_budget=0, *, track_changes=False):
    """Keep fields consistent with all but a bounded number of numeric replies."""
    g = Graph()
    prior = g.state("possible", np.ones(n, np.int64))
    match = g.state("match", np.zeros(n, np.int64))
    valid = g.state("valid", np.ones(n, np.int64))
    errors = g.state("errors", np.zeros(n, np.int64))
    active, previous = prior, errors
    if track_changes:
        if error_budget != 1:
            raise ValueError("change tracking requires a one-reply error budget")
        op, c = g.op, g.const

        def any_field(mask):
            return op("max", mask, axis=0)

        # Reopen only a settled alias contradicted by a plausible alternative.
        delta = op("sub", op("sum", prior, axis=0), c(1))
        settled = op("sub", c(1), op("sign", op("abs", delta)))
        hit = op("mul", valid, match)
        supported = any_field(hit)
        disagrees = op("sub", any_field(op("mul", prior, valid)), any_field(op("mul", prior, hit)))
        reopen = op("mul", settled, op("mul", supported, disagrees))
        active = op("where", reopen, valid, prior)
        active = op("mul", active, supported)
        previous = op("where", reopen, c(0), errors)
        g.observers.update(reopened=reopen)
    proposed = g.op("add", previous, g.op("sub", g.const(1), match))
    within = g.op("maximum", g.const(0), g.op("sign", g.op("sub", g.const(error_budget+1), proposed)))
    remaining = g.op("mul", active, g.op("mul", valid, within))
    count = g.op("sum", remaining, axis=0)
    # A contradiction is reported without erasing earlier demonstrations.
    g.outputs.update(possible=g.op("where", count, remaining, prior), match=match)
    g.outputs.update(errors=g.op("where", count, proposed, errors), valid=valid)
    g.observers.update(count=count)
    return g


def question_graph(questions, fields):
    """Choose the first probe separating the most pairs of possible fields."""
    g = Graph()
    op, c = g.op, g.const
    values = g.state("numerators", np.zeros((questions, fields), np.int64))
    den = g.state("denominators", np.ones((questions, 1), np.int64))
    g.outputs.update(numerators=values, denominators=den)
    a, b = np.triu_indices(fields, 1)
    gap = op("abs", op("sub", op("take", values, c(a), axis=1),
                       op("take", values, c(b), axis=1)))
    # Two answers within two ticks can both match a one-tick correction.
    distinct = op("maximum", c(0), op("sign", op("sub", gap, op("mul", c(2), den))))
    scores = op("sum", distinct, axis=1)
    best = op("max", scores, axis=0)
    ties = op("sub", c(1), op("sign", op("sub", best, scores)))
    priority = op("max", op("mul", ties, c(np.arange(questions, 0, -1))), axis=0)
    choice = op("where", best, op("sub", c(questions), priority), c(-1))
    g.observers.update(scores=scores, choice=choice)
    return g


def canonical(text):
    return " ".join(tq.words(text))


def verification_graph():
    """Estimate changes per use and choose a check interval from 1 to 8."""
    g = Graph()
    op, c = g.op, g.const
    def scalar(name, initial):
        return g.state(name, np.array([initial], np.int64))

    changes = scalar("changes", 1)
    exposure = scalar("exposure", 16)
    previous = scalar("previous", -1)
    field = scalar("field", -1)
    uses = scalar("uses", 0)
    resolved = op("sign", op("add", field, c(1)))
    known = op("sign", op("add", previous, c(1)))
    update = op("mul", known, resolved)
    different = op("sign", op("abs", op("sub", field, previous)))
    changes = op("add", changes, op("mul", update, different))
    exposure = op("add", exposure, op("mul", update, op("maximum", c(1), uses)))
    # Extending k to k+1 saves 2/(k*(k+1)) replies per use, at
    # approximate cost 8 * (changes/exposure) / 2 for stale answers.
    k = np.arange(1, 8, dtype=np.int64)
    savings = op("sub", exposure, op("mul", c(2*k*(k+1)), changes))
    extend = op("maximum", c(0), op("sign", savings))
    interval = op("add", c(1), op("sum", extend, axis=0))
    age = op("where", resolved, c(0), uses)
    due = op("maximum", c(0), op("sign", op("sub", op("add", age, c(1)), interval)))
    g.outputs.update(changes=changes, exposure=exposure, previous=op("where", resolved, field, previous),
                     field=c([-1]), uses=age)
    g.observers.update(interval=interval, due=due)
    return g


class Recheck(ValueError):
    def __init__(self, name, probe):
        super().__init__("alias needs fresh evidence")
        self.name = name
        self.probe = probe


class Dialogue:
    def __init__(self, model, table, aliases=None, phrases=None, *, error_budget=0, track_changes=False,
                 recheck_after=0, adaptive=False):
        if adaptive and recheck_after:
            raise ValueError("choose either adaptive or fixed checks")
        self.scheduler = verification_graph() if adaptive else None
        self.schedules = {}
        self.checks_enabled = bool(adaptive or recheck_after)
        if adaptive:
            track_changes = True
            error_budget = 1
        if type(recheck_after) is not int or recheck_after < 0:
            raise ValueError("recheck_after must be a nonnegative integer")
        self.recheck_after = recheck_after
        self.uses = {}
        self.probe_categories = {}
        self.last_alias = None
        if type(error_budget) is not int or error_budget not in (0, 1):
            raise ValueError("expected zero or one incorrect reply per alias")
        if track_changes and error_budget != 1:
            raise ValueError("change tracking requires a one-reply error budget")
        self.track_changes = track_changes
        self.error_budget = error_budget
        self.errors = {}
        self.model = model
        self.phrases = Memory(phrases)
        self.pending = None
        self.headers, self.rows = table[0], table[1:]
        self.keys = list(map(canonical, self.headers))
        if not self.rows or not all(self.keys) or len(set(self.keys)) != len(self.keys):
            raise ValueError("empty table or ambiguous schema")
        self.aliases = {}
        for name, fields in (aliases or {}).items():
            if not fields or not set(fields) <= set(self.headers):
                raise ValueError("incompatible alias memory")
            self.aliases[name] = list(fields)
        self.last = None

    def teach(self, phrase, operation, expected, category=None):
        """Intersect candidate fields using only the numeric answer as supervision."""
        name = canonical(phrase)
        if (not name or name in self.keys or operation not in tq.OPS
                or re.search(r"[^\w\s]|\b(?:no|not|never|and|or|without|except|excluding|exclude)\b",
                             phrase, re.I)):
            raise ValueError("invalid alias or operation")
        try:
            value = Decimal(str(expected))
        except InvalidOperation as exc:
            raise ValueError("invalid answer") from exc
        if not value.is_finite() or value.copy_abs() > 1 << 62:
            raise ValueError("invalid answer")
        g = evidence_graph(len(self.headers), self.error_budget, track_changes=self.track_changes)
        s = g.fresh()
        if name in self.errors:
            s["errors"] = self.errors[name]
        prior = self.aliases.get(name, self.headers)
        for i, header in enumerate(self.headers):
            s["possible"][i] = header in prior
            try:
                row = tq.aggregate(self.headers, self.rows, i, operation, category)
            except ValueError:
                # An invalid field or condition cannot become valid through noise.
                s["valid"][i] = 0
                continue
            s["match"][i] = abs(Decimal(row["result"])-value) <= Decimal("0.00000001")
        state, obs = g(s)
        if obs["count"].item() == 0:
            raise ValueError("answer contradicts available fields")
        if self.track_changes and obs["reopened"].item():
            self.last = self.pending = None
        possible = [h for h, flag in zip(self.headers, state["possible"]) if flag]
        if self.error_budget:
            self.errors[name] = state["errors"]
        self.aliases[name] = possible
        if self.scheduler and len(possible) == 1 and len(prior) > 1:
            self.schedule(name, self.headers.index(possible[0]))
        if self.checks_enabled and len(prior) > 1 and len(possible) == 1:
            self.uses[name] = 0
        return possible

    def clarify(self, phrase):
        question = self.next_question(phrase)
        return question["operation"] if question else None

    def next_question(self, phrase, categories=()):
        """Compare whole-table questions and optional category-specific probes."""
        name = canonical(phrase)
        if self.checks_enabled:
            if categories:
                self.probe_categories[name] = tuple(categories)
            categories = self.probe_categories.get(name, ())
        fields = self.aliases[name]
        if len(fields) < 2:
            return None
        probes, numerators, denominators = [], [], []
        for category in dict.fromkeys([None, *categories]):
            for operation in tq.OPS:
                try:
                    stats = [tq.reduction_result(self.headers, self.rows, self.headers.index(h),
                                                 operation, category)[0] for h in fields]
                except ValueError:
                    continue  # Every candidate must support the same question.
                probes.append(dict(operation=operation, category=category))
                numerators.append([s["numerator"].item() for s in stats])
                denominators.append([stats[0]["denominator"].item()])
        if not probes:
            return None
        graph = question_graph(len(probes), len(fields))
        _, obs = graph(dict(numerators=np.array(numerators, np.int64),
                            denominators=np.array(denominators, np.int64)))
        index = obs["choice"].item()
        return probes[index] if index >= 0 else None

    def schedule(self, name, field=-1):
        state = self.schedules.get(name)
        if state is None:
            state = self.scheduler.fresh()
        state = dict(state, uses=np.array([self.uses.get(name, 0)], np.int64),
                     field=np.array([field], np.int64))
        self.schedules[name], obs = self.scheduler(state)
        return obs

    def check_alias(self, name):
        """Suspend a mapping before its next use and start fresh evidence."""
        if self.scheduler:
            if not self.schedule(name)["due"].item():
                return
        elif not self.recheck_after or self.uses.get(name, 0) < self.recheck_after:
            return
        numeric = []
        for i, header in enumerate(self.headers):
            try:
                tq.reduction_result(self.headers, self.rows, i, "min", None)
            except ValueError:
                continue
            numeric.append(header)
        if len(numeric) < 2:
            return
        self.aliases[name] = numeric
        self.errors.pop(name, None)
        self.last = self.last_alias = self.pending = None
        raise Recheck(name, self.next_question(name))

    def specify(self, field, operation, category=None, remember=False):
        """Accept a complete clarification; never inherit unconfirmed slots."""
        if field not in self.headers or operation not in tq.OPS:
            raise ValueError("unknown field or operation")
        result = tq.aggregate(self.headers, self.rows, self.headers.index(field), operation, category)
        if type(remember) is not bool:
            raise ValueError("remember must be boolean")
        if remember:
            if self.pending is None:
                raise ValueError("no pending phrase")
            digest, index, value = phrase_pattern(self.headers, self.pending)
            if self.headers[index] != field or value != category:
                raise ValueError("clarification changed field or condition")
            self.phrases.lookup(digest, tq.OPS.index(operation)+1)
        self.pending = self.last_alias = None
        self.last = result.copy()
        return result

    def ask_or_clarify(self, text):
        try:
            return self.ask(text)
        except Recheck as exc:
            response = dict(abstained=str(exc), phrase=exc.name, candidates=self.aliases[exc.name].copy())
            if exc.probe:
                response.update(next_operation=exc.probe["operation"], next_category=exc.probe["category"])
            return response
        except ValueError as exc:
            # A pending clarification must not reuse an older request's filter.
            self.last = None
            self.pending = text if isinstance(text, str) else None
            return dict(abstained=str(exc), question="Which field and operation do you want?",
                        fields=list(self.headers), operations=list(tq.OPS),
                        example_format={"field": "<column>", "operation": "<operation>"})

    def ask(self, text):
        """A complete question starts fresh. Only explicit fragments inherit slots."""
        if not isinstance(text, str):
            raise ValueError("expected a text request")
        self.pending = None
        previous = self.last
        alias = None
        follow = re.fullmatch(
            r'(?:and |what about |how about )?(?:for )?"([^"]+)"[?]?|'
            r'(?:and |what about |how about )?(?:the )?([a-z]+)[?]?',
            text.strip(), re.I)
        if follow and previous:
            alias = self.last_alias
            if alias is not None:
                self.check_alias(alias)
            category, cue = follow.groups()
            operation = previous["operation"]
            if cue and cue.casefold() != "overall":
                label = tq.request_model.classify(self.model, cue.casefold())
                if not label or cue.casefold() in {"what", "on"}:
                    raise ValueError("unknown follow-up")
                operation = tq.OPS[label-1]
                category = previous["category"]
            result = tq.aggregate(self.headers, self.rows, self.headers.index(previous["field"]),
                                  operation, category)
        else:
            tokens = text.split('"')
            if len(tokens) not in (1, 3):
                raise ValueError("malformed category")
            # Replace only a complete, unique learned phrase outside quoted data.
            for i in range(0, len(tokens), 2):
                part = tokens[i]
                matches = []
                for name, fields in self.aliases.items():
                    pattern = r"(?<![^\W_])" + r"[\s_]+".join(map(re.escape, name.split())) + r"(?![^\W_])"
                    for match in re.finditer(pattern, part, re.I):
                        matches.append((match, fields, name))
                if matches:
                    if len(matches) != 1 or len(matches[0][1]) != 1:
                        raise ValueError("ambiguous alias")
                    if alias is not None:
                        raise ValueError("ambiguous alias")
                    match, fields, alias = matches[0]
                    self.check_alias(alias)
                    tokens[i] = part[:match.start()] + fields[0] + part[match.end():]
            try:
                result = tq.query(self.model, self.headers, self.rows, '"'.join(tokens))
            except ValueError as original:
                try:
                    digest, index, category = phrase_pattern(self.headers, text)
                except ValueError:
                    raise original
                label = self.phrases.lookup(digest)
                if not label:
                    raise original
                result = tq.aggregate(self.headers, self.rows, index, tq.OPS[label-1], category)
                result["confirmed_phrase"] = True
        self.last_alias = alias
        if alias is not None and self.checks_enabled:
            self.uses[alias] = self.uses.get(alias, 0)+1
        self.last = result.copy()
        return result
