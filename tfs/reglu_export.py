"""Export a packed ReGLU archive as direct, standalone checked C instructions.

No graph tables, gate interpreter, archive loader, NumPy or repository modules
are needed by the generated program. Small shared arithmetic functions limit
code duplication; each call site contains its own fixed wire addresses/signs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .packed_reglu import PackedNetwork


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def literal(value):
    value = int(value)
    if value == -(1 << 63):
        return 'INT64_MIN'
    return ('-' if value < 0 else '') + f'INT64_C({abs(value)})'


def affine(indices, signs, name, failure, parameters=False):
    """Preserve edge order and check negation separately from addition."""
    lines = [f'{name}=0;']
    for j, (index, negative) in enumerate(zip(indices, signs)):
        value = f'v[{index}]' if not parameters else f'v[{name}{j}]'
        lines.append(f't={value};')
        if negative:
            lines.append(f'if(__builtin_sub_overflow((int64_t)0,t,&t))return {failure};')
        lines.append(f'if(__builtin_add_overflow({name},t,&{name}))return {failure};')
    return lines


def gate_source(name, lines, boundaries):
    """Bound optimizer complexity for chunks with unusually long affine forms.

    Split only after a complete gate: no affine accumulators cross functions.
    Ordinary compact chunks retain their original direct function body.
    """
    if len(lines) <= 16000:
        return '\n'.join(lines)+'\n'
    parts = []; start = 2; source = ['#include "program.h"']
    for end in boundaries:
        if end-start < 4096 and end != boundaries[-1]:
            continue
        part = f'{name}_part_{len(parts)}'; parts.append(part)
        source += [f'static NOINLINE int {part}(int64_t *v){{int s;int64_t l,g,t;',
                   *lines[start:end], 'return 0;}']
        start = end
    source += [f'int {name}(int64_t *v){{int s;']
    source += [f'if((s={part}(v)))return s;' for part in parts]
    return '\n'.join([*source, 'return 0;}'])+'\n'


def export(source, destination, *, chunk_gates=8192):
    if type(chunk_gates) is not int or not 1 <= chunk_gates <= 32768:
        raise ValueError('chunk_gates must be in 1..32768')
    source, out = Path(source).resolve(), Path(destination).resolve()
    if out.exists():
        raise FileExistsError('export requires a new directory')
    started = time.perf_counter()
    network = PackedNetwork.load(source)  # validates graph and port ABI first
    p = network.packed
    signs = {s: np.unpackbits(p[s+'c_sign'], bitorder='little', count=int(p[s+'c_length'][0]))
             for s in ('l', 'g')}
    out.mkdir(parents=True)
    src = out / 'src'
    src.mkdir()
    helpers, chunks = {}, []
    n = len(p['ow'])
    for first in range(0, n, chunk_gates):
        name = f'gates_{first // chunk_gates:05d}'
        chunks.append(name)
        lines = ['#include "program.h"', f'int {name}(int64_t *v){{int s;int64_t l,g,t;']
        boundaries = []
        for i in range(first, min(n, first+chunk_gates)):
            lo, hi = map(int, p['lp'][i:i+2]); go, gh = map(int, p['gp'][i:i+2])
            li, gi = p['li'][lo:hi], p['gi'][go:gh]
            ls, gs = tuple(map(int, signs['l'][lo:hi])), tuple(map(int, signs['g'][go:gh]))
            output = int(p['ow'][i])
            # Common shapes become ordinary fixed-arity arithmetic functions.
            # Larger affine forms are emitted explicitly, without runtime loops.
            if len(li)+len(gi) <= 8:
                key = (ls, gs)
                if key not in helpers:
                    helpers[key] = f'arithmetic_{len(helpers)}'
                args = ','.join(map(str, [output, *li, *gi]))
                lines.append(f'if((s={helpers[key]}(v,{args})))return s;')
            else:
                lines.extend(affine(li, ls, 'l', 1))
                lines.extend(affine(gi, gs, 'g', 2))
                lines.append(f'if(__builtin_mul_overflow(l,g<0?0:g,&v[{output}]))return 3;')
            boundaries.append(len(lines))
        lines.append('return 0;}')
        (src / (name+'.c')).write_text(gate_source(name, lines, boundaries))
    header = ['#include <stdint.h>', '#include <stdlib.h>',
              '#define LOCAL __attribute__((visibility("hidden")))',
              '#define NOINLINE __attribute__((noinline))']
    common = ['#include "program.h"']
    for (ls, gs), name in helpers.items():
        params = ['int64_t *v', 'uint32_t o']
        for side, bits in (('l', ls), ('g', gs)):
            params += [f'uint32_t {side}{j}' for j in range(len(bits))]
        decl = f'int {name}({",".join(params)})'
        header.append('LOCAL NOINLINE '+decl+';')
        common += [decl+'{int64_t l,g,t;', *affine(range(len(ls)), ls, 'l', 1, True),
                   *affine(range(len(gs)), gs, 'g', 2, True),
                   'if(__builtin_mul_overflow(l,g<0?0:g,&v[o]))return 3;', 'return 0;}']
    (src/'arithmetic.c').write_text('\n'.join(common)+'\n')
    # Scatter/gather and initial state are direct code as well, not index tables.
    groups = {}
    assignments = {
        'constants': (f'v[{int(i)}]={literal(v)};' for i, v in zip(p['constant_index'],p['constant_value'])),
        'inputs': (f'v[{int(w)}]=input[{i}];' for i,w in enumerate(p['fw'])),
        'outputs': (f'output[{i}]=v[{int(w)}];' for i,w in enumerate(p['yw'])),
        'initial': (f'output[{int(i)}]={literal(v)};' for i,v in zip(p['state_index'],p['state_value']))}
    for kind, statements in assignments.items():
        groups[kind] = []
        batch = []
        def emit():
            name = f'{kind}_{len(groups[kind]):05d}'
            groups[kind].append(name)
            decl = f'void {name}(int64_t *v,const int64_t *input,int64_t *output)'
            header.append('LOCAL '+decl+';')
            (src/(name+'.c')).write_text('#include "program.h"\n'+decl+'{\n'+'\n'.join(batch)+'\n}\n')
        for statement in statements:
            batch.append(statement)
            if len(batch) == chunk_gates:
                emit(); batch=[]
        if batch:
            emit()
    header += [f'LOCAL int {name}(int64_t *v);' for name in chunks]
    (src/'program.h').write_text('\n'.join(header)+'\n')
    nf, ny, nw = len(p['fw']), len(p['yw']), int(p['wire_count'][0])
    entry = ['#include "program.h"', '#include <string.h>',
             f'int reglu_initial(int64_t *output,uint64_t n){{if(n!={nf})return -2;',
             f'memset(output,0,{nf}*sizeof(int64_t));']
    entry += [f'{name}(NULL,NULL,output);' for name in groups['initial']]
    entry += ['return 0;}', 'int reglu_step(const int64_t *input,uint64_t n,int64_t *output,uint64_t m){',
              f'if(n!={nf}||m!={ny})return -2;', f'int64_t *v=calloc({nw},sizeof(int64_t));',
              'if(!v)return -1;', 'int s;']
    entry += [f'{name}(v,input,output);' for kind in ('constants','inputs') for name in groups[kind]]
    entry += [f'if((s={name}(v))){{free(v);return s;}}' for name in chunks]
    entry += [f'{name}(v,input,output);' for name in groups['outputs']]
    entry += ['free(v);return 0;}']
    (src/'entry.c').write_text('\n'.join(entry)+'\n')
    for template, target in [('reglu_export_build.py','build.py'), ('reglu_export_runtime.py','program.py')]:
        shutil.copyfile(Path(__file__).with_name(template),out/target)
    manifest = dict(format='standalone-reglu-c-v1', source_sha256=sha(source), gates=n,
        wires=nw, inputs=nf, outputs=ny, arithmetic_functions=len(helpers), chunk_gates=chunk_gates,
        layout=network.layout, observers=network.observer_layout, meta=network.meta,
        workspace_bytes=nw*8, exporter_sha256=sha(__file__),
        files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()},
        source_bytes=sum(f.stat().st_size for f in src.iterdir()), export_seconds=time.perf_counter()-started,
        semantics='Ordered checked int64 negation/addition; left then gate affine; ReLU then checked product. Constants then inputs; outputs committed only on success.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source');parser.add_argument('destination')
    parser.add_argument('--chunk-gates',type=int,default=8192)
    a=parser.parse_args()
    report=export(a.source,a.destination,chunk_gates=a.chunk_gates)
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','layout','observers','meta')}),flush=True)
