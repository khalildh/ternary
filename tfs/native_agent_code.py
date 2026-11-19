"""Instrument exported C branch sites for agent-level causal experiments.

Only preparation uses the optional source-provenance sidecar. Inference executes
the generated C; it neither interprets a graph nor reads/patches an activation bank.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from .reglu_export_runtime import sha


CALL = re.compile(r'if\(\(s=(arithmetic_\d+)\(v,(\d+)(.*?)\)\)\)return s;')
PRODUCT = re.compile(r'if\(__builtin_mul_overflow\(l,g<0\?0:g,&v\[(\d+)\]\)\)return 3;')
HELPER = re.compile(r'(int (arithmetic_\d+)\(int64_t \*v,)([^)]*)(\)\{.*?return 0;\})', re.S)
DEFAULT_COMPONENTS = ('skill.projection', 'actor.control', 'attn.mask', 'ffn.codes')


def source_labels(exported, archive, provenance, components):
    """Translate verified origin labels into C source-site labels, once at build time."""
    import numpy as np
    from .packed_reglu import PackedNetwork, unpack, program_digest
    root, provenance = Path(exported), Path(provenance)
    m = json.loads((root/'manifest.json').read_text())
    if sha(archive) != m['source_sha256']:
        raise ValueError('archive differs from the exported program')
    meta = json.loads((provenance/'nodes.json').read_text())
    net = PackedNetwork.load(archive)
    if program_digest(unpack(net)) != meta['summary']['program_sha256']:
        raise ValueError('provenance describes a different program')
    if net.layout != m['layout'] or net.observer_layout != m['observers']:
        raise ValueError('port identity mismatch')
    with np.load(provenance/'provenance.npz') as z:
        origin = z['wire_node']
    nodes = meta['nodes']
    unknown = set(components) - {n['component'] for n in nodes}
    if unknown:
        raise ValueError(f'unknown components: {sorted(unknown)}')
    labels = {}
    for output in net.packed['ow']:
        node = int(origin[output])
        if node < 0 or node >= len(nodes):
            raise ValueError('invalid provenance node')
        component = nodes[node]['component']
        if component in components:
            labels[int(output)] = component
    return labels, dict(program_sha256=meta['summary']['program_sha256'],
                        labels_sha256=sha(provenance/'nodes.json'),
                        mapping_sha256=sha(provenance/'provenance.npz'))


def instrument(source, destination, labels, *, provenance=None):
    """Copy an immutable export and rewrite selected C conditional expressions.

    labels connects generated assignments to origin names; no such mapping is
    used at runtime. Public experiment identities are component + file + line.
    Cached object files can be copied separately; build.py validates their hashes.
    """
    source, dest = Path(source).resolve(), Path(destination).resolve()
    manifest = json.loads((source/'manifest.json').read_text())
    if manifest['format'] != 'standalone-reglu-c-v1' or 'native_analysis' in manifest:
        raise ValueError('requires an uninstrumented standalone export')
    if not labels:
        raise ValueError('no source sites selected')
    # Verify before creating output, and never mutate the original package.
    for name, digest in manifest['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('unsafe export source path: '+name)
        path = (source/name).resolve()
        if not path.is_relative_to(source) or sha(path) != digest:
            raise ValueError('export source changed: '+name)
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    for name in manifest['files']:
        target = dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, target)
    helpers = {m[2]: m for m in HELPER.finditer((source/'src/arithmetic.c').read_text())}
    sites, used, found = [], set(), set()
    for path in sorted((dest/'src').glob('gates_*.c')):
        lines = path.read_text().splitlines()
        declarations = set()
        changed = False
        for lineno, line in enumerate(lines, 1):
            call, product = CALL.fullmatch(line), PRODUCT.fullmatch(line)
            if not call and not product:
                continue
            output = int(call[2] if call else product[1])
            if output not in labels:
                continue
            if output in found:
                raise ValueError('duplicate source assignment')
            found.add(output)
            site = len(sites)
            sites.append(dict(id=site, component=labels[output], file=str(path.relative_to(dest)),
                              line=lineno, statement_sha256=hashlib.sha256(line.encode()).hexdigest()))
            if call:
                name = call[1]
                used.add(name)
                declaration = f'int probe_{name}(int64_t *v,uint32_t site,{helpers[name][3]});'
                declarations.add(declaration)
                lines[lineno-1] = line.replace(name+'(v,', f'probe_{name}(v,{site},', 1)
            else:
                declarations.add('int64_t native_factor(uint32_t site,int64_t g);')
                lines[lineno-1] = line.replace('g<0?0:g', f'native_factor({site},g)')
            changed = True
        if changed:
            # The original program.h stays unchanged so unaffected object caches remain valid.
            lines[1:1] = sorted(declarations)
            path.write_text('\n'.join(lines)+'\n')
    if found != set(labels):
        raise ValueError('selected assignment absent from recognized exported C')
    native = ['#include "program.h"', 'int64_t native_factor(uint32_t site,int64_t g);']
    for name in sorted(used):
        match = helpers[name]
        definition = match[0].replace(name+'(int64_t *v,', f'probe_{name}(int64_t *v,uint32_t site,', 1)
        native.append(definition.replace('g<0?0:g', 'native_factor(site,g)'))
    native.append(CONTROL.replace('SITE_COUNT', str(len(sites))))
    (dest/'src/native_analysis.c').write_text('\n'.join(native)+'\n')
    shutil.copyfile(Path(__file__).with_name('native_agent_runtime.py'), dest/'code_tools.py')
    manifest['native_analysis'] = dict(format='native-branch-study-v1',
        instrumenter_sha256=sha(__file__),
        parent_manifest_sha256=sha(source/'manifest.json'), provenance=provenance,
        sites=sites, semantics='Natural: l*(g>0?g:0). Close: l*0. Replay: l*(donor_predicate?g:0). Ordered affine overflow checks remain before the branch.')
    manifest['files'] = {str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return dict(sites=len(sites), components=sorted(set(labels.values())),
                changed_c_files=sum(sha(dest/name)!=digest for name,digest in json.loads((source/'manifest.json').read_text())['files'].items() if name.endswith('.c')))


CONTROL = r'''
/* Thread-local experiment context: never shared between concurrent C callers. */
static _Thread_local const uint8_t *selection, *donor;
static _Thread_local uint8_t *decisions;
static _Thread_local uint64_t *counts;
static _Thread_local int policy;
int native_configure(uint64_t n,int mode,const uint8_t *selected,
                     const uint8_t *replayed,uint8_t *captured,uint64_t *stats){
    if(n!=SITE_COUNT||mode<0||mode>2||!selected||!captured||!stats||(mode==2&&!replayed))return -2;
    selection=selected;donor=replayed;decisions=captured;counts=stats;policy=mode;
    return 0;
}
void native_clear(void){selection=0;donor=0;decisions=0;counts=0;policy=0;}
int64_t native_factor(uint32_t site,int64_t g){
    int natural=g>0, chosen=natural;
    if(!decisions)return natural?g:0;
    if(policy&&selection[site])chosen=policy==1?0:donor[site]!=0;
    decisions[site]=(uint8_t)natural;
    counts[site*3]++;counts[site*3+1]+=natural;counts[site*3+2]+=chosen!=natural;
    return chosen?g:0;
}
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('exported',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--provenance',type=Path,required=True)
    p.add_argument('--components',nargs='+',default=DEFAULT_COMPONENTS)
    a=p.parse_args()
    labels, provenance=source_labels(a.exported,a.archive,a.provenance,a.components)
    print(json.dumps(instrument(a.exported,a.destination,labels,provenance=provenance),indent=2))


if __name__=='__main__':main()
