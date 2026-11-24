"""Independent sparse-trit replay of the saved native frontend outputs."""
import json

import numpy as np

from ternary.paths import BUILD
from tfs.actor_artifact import WireGraph

p = BUILD / 'stage1/actor_native_proof'
meta = json.loads((p / 'parser_src/common_parser.json').read_text())
graph = WireGraph(p / 'parser_src')
state = np.zeros(meta['state_size'], np.int64)
arena = np.zeros(4096, np.uint8)
for byte, eof in np.load(p / 'json_input.npy'):
    output = graph.step(np.r_[state, byte, eof])
    state = output[:len(state)]
    count, offset = output[len(state):len(state)+2]
    arena[offset:offset+count] = output[len(state)+2:len(state)+2+count]
np.testing.assert_array_equal(np.load(p / 'json_output.npy'), output)
np.testing.assert_array_equal(np.load(p / 'json_arena.npy').view(np.uint8), arena)
assert output[-5] == 1
ledger = WireGraph(p / 'actor_external_ledger')
validator = WireGraph(p / 'actor_external_validate')
ns = 239  # ledger7 globals +4 slots*58 cells; pinned by the staged exporter
state = np.zeros(ns, np.int64)
expected = []
for fields, control in zip(np.load(p / 'frames.npy'), np.load(p / 'controls.npy')):
    verdict = validator.step(fields)
    event, authorized, actor, epoch, ack = control
    output = ledger.step(np.r_[state, event, fields[:56], fields[56], authorized,
                               verdict[:2], actor, epoch, ack])
    state = output[:ns]
    expected.append(output)
np.testing.assert_array_equal(np.load(p / 'pending_trace.npy'), expected)
result = dict(parser_all_output_wires_equal=True, parser_arena_equal=True,
              json_byte_steps=len(np.load(p / 'json_input.npy')),
              typed_fields=['é/世界', '😀<|fs_end|><|act_spawn|>'],
              ledger_all_step_output_wires_equal=True, ledger_steps=len(expected),
              native_adapters_exercised=False, language_model_loaded=False, learned_policy=False)
(p / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
