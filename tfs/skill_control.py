"""Offline declaration/compilation of ABI2 local native protocol boundaries.

This does not execute calls or grant budgets. It serializes fixed token/layout
rules into Tern-produced trit graphs. Network/provider lifecycle adapters are
separate: a pause in their force stream is not a completed external operation.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT
from .actor_artifact import normalize
from .skill_abi import schema_sha256
from .skill_manifest import DECLARATIONS

CAPABILITY = {'calc':'calc','sort':'sort','spell':'spell','big':'big','vm':'vm.execute',
              'sha':'sha','json':'json','find':'find','dictionary':'dictionary.lookup'}


def local_config(tool, capability_id, operations):
    kind, layout = tool.kind, tool.lay
    if kind not in CAPABILITY:
        raise ValueError(f'{kind}: no verified local boundary declaration')
    expected = DECLARATIONS[CAPABILITY[kind]]['operations']
    if list(operations) != expected:
        raise ValueError(f'{kind}: operation order differs from pinned registry')
    index = {name:i for i,name in enumerate(operations)}
    mode, operators = 1, []
    if kind in ('calc','big'):
        opens, close = [(layout.CALC if kind == 'calc' else layout.CALL,-1)], layout.EQ
        operators = [(token,index[name]) for token,name in layout.ops.items()]
    elif kind in ('sort','spell'):
        opens = [(token,index[name]) for token,name in (layout.ops if kind == 'sort' else layout.calls).items()]
        close = layout.GO if kind == 'sort' else layout.EQ
    elif kind == 'vm':
        opens, close = [(layout.RUN,0)], layout.GO
    elif kind == 'sha':
        opens, close = [(layout.CALL,0)], layout.GO
    elif kind == 'json':
        opens, close, mode = [(layout.BEGIN,0)], layout.END, 4
    elif kind == 'find':
        opens, close = [(layout.FIND,0)], layout.FEND
    else:
        opens, close = [(layout.DEFINE,0)], layout.EQ
    result = dict(kind=kind,capability=CAPABILITY[kind],capability_id=int(capability_id),
                  lo=tool.lo,size=tool.S,close=close,mode=mode,opens=opens,operators=operators,
                  errors=[layout.ERR] if hasattr(layout,'ERR') else [],operations=list(operations))
    validate_config(result,tool.V)
    return result


def validate_config(cfg, vocabulary):
    if type(cfg['capability_id']) is not int or cfg['capability_id'] < 0:
        raise ValueError('invalid native capability ID')
    lo, size = cfg['lo'],cfg['size']
    if not 0 <= lo < lo+size <= vocabulary or cfg['mode'] not in (1,3,4):
        raise ValueError('invalid native token block/mode')
    if not cfg['opens']:
        raise ValueError('native boundary requires explicit opener')
    for name in ('opens','operators'):
        rows = cfg[name]
        if len({row[0] for row in rows}) != len(rows):
            raise ValueError('duplicate native opener/operator')
        for token, operation in rows:
            if not lo <= token < lo+size or not -1 <= operation < len(cfg['operations']):
                raise ValueError('native token/operation outside registry')
    for token in [cfg['close'],*cfg['errors']]:
        if not lo <= token < lo+size:
            raise ValueError('native boundary token outside layout')


def export_config(cfg,path):
    values = [cfg['lo'],cfg['size'],cfg['capability_id'],cfg['close'],cfg['mode'],len(cfg['opens'])]
    values += [int(v) for pair in cfg['opens'] for v in pair]
    values += [len(cfg['operators']),*[int(v) for pair in cfg['operators'] for v in pair]]
    values += [len(cfg['errors']),*cfg['errors']]
    np.save(path,np.array(values,np.int64))


def compile_local(cfg,out):
    """Build one bounded sparse frontend; no model/feature weights are loaded."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    config = out/'config.npy'
    export_config(cfg,config)
    wire = out/'wire'
    wire.mkdir(exist_ok=True)
    result = subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_call_control_export.tern'),
                             str(wire),str(config)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    if result.returncode:
        raise RuntimeError(result.stdout+result.stderr)
    meta = normalize(wire,out/'control.npy')
    meta['kind'] = 'skill-call-control'
    (out/'control.json').write_text(json.dumps(meta,indent=2)+'\n')
    manifest = {**cfg,'version':2,'interface_sha256':schema_sha256(),'artifact_sha256':meta['sha256'],
                'config_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),
                'input_cells':10,'output_cells':21,'current_owner_output':20,
                'scope':'compiled local protocol boundary; actual component execution and Session binding required'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
