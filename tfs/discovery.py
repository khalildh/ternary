"""Active learning for resettable simulators with a declared local fact vocabulary."""
from .relational_world import fit, names


def discover(actions, probe, seeds, available=lambda action, state: True):
    """Probe one-bit neighbors of the first successful state for each call.

    actions maps each concrete call to all local facts it may depend on.
    seeds yields candidate starting states per call. The simulator must permit
    isolated counterfactual resets. Never use on irreversible real actions.
    """
    rows = []
    for action, vocabulary in actions.items():
        universe = names(vocabulary)
        cache = {}

        def observe(state):
            if state not in cache:
                after = probe(action, sorted(state))
                if after is not None and not names(after) <= universe:
                    raise ValueError("observation outside vocabulary")
                cache[state] = after
                rows.append(dict(action=action, before=sorted(state), after=after))
            return cache[state]

        remaining = set(universe)
        success = False
        for sample in seeds(action):
            before = names(sample)
            if not before <= universe:
                raise ValueError("seed outside vocabulary")
            if not available(action, before) or observe(before) is None:
                continue
            success = True
            for fact in sorted(remaining):
                neighbor = before ^ {fact}
                if available(action, neighbor):
                    observe(neighbor)
                    remaining.remove(fact)
            if not remaining:
                break
        if not success or remaining:
            raise ValueError(f"insufficient probe coverage for {action}")
    return fit(rows), rows
