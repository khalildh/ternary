# Planning from facts

Describe the initial world and the conditions you want to hold together.
List available actions in any order. An action is possible when all its
required facts are present and all its excluded facts are absent. It removes
and adds facts in a single transition. Omitted lists are empty.

```sh
python -m tfs.fact_planner examples/planning/delivery.json --export /tmp/delivery-graph
python -m tfs.fact_planner examples/planning/build.json
```

The delivery example requires both delivering the parcel and returning to
the depot. The graph chooses charge, load, drive out, unload and return.
The build example needs eight steps and restores offline mode. Action names
are labels. No commands run, services publish, or real-world actions occur.

Python enumerates reachable states from the declared rules, up to 256 states
and 64 actions by default. The numerical tensor graph selects a shortest
plan using one unit of cost per action. Ties follow action declaration order.
An unsatisfied goal with no legal path returns reached=false. An oversized
model raises an error before search, so it cannot be mistaken for an
impossible goal.

The graph uses the same planning operations as the numeric actor. This
interface simulates deterministic action effects. It assumes grounded facts
and rules supplied by the caller. It does not learn the rules from text.
