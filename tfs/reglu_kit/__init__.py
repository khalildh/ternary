"""The ReGLU kit: one interface for interpretability and intervention on the recurrent ReGLU toy circuit
(docs/reglu_kit.md). Units (gates, gate groups, heads, FFN codes, cache entries, token memory, registers), the same
operations on all of them (read, patch, exact replay, effect, attribution), search (screen / confirm, joint pairs),
intervention-to-proof, and a local viewer. It wraps tfs/reglu_lens.py, reglu_lens2.py, reglu_gates.py and
reglu_stark_export.py + wire_stark; the decisions of the search and the proof claim are tern (kit.tern).

    from tfs.reglu_kit import Kit
    kit = Kit()
    kit.effect('nested:0,16,0@13', 73, 'cache:2.5.V', donor='nested:0,12,0@13')
"""
from .core import (Kit, Task, Trace, Unit, KitError, MidTickPatch, task_set, donor_of, unit_class, tick_of, role_of,
                   name, PHASES, KINDS)

__all__ = ['Kit', 'Task', 'Trace', 'Unit', 'KitError', 'MidTickPatch', 'task_set', 'donor_of', 'unit_class', 'tick_of',
           'role_of', 'name', 'PHASES', 'KINDS']
