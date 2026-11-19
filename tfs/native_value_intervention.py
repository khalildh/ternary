"""Offline bounded value interventions at verified native C assignment boundaries.

Each replacement occurs AFTER original checked arithmetic, before consumers run.
This deliberately changes semantics and is distinct from predicate-only replay.
"""
from array import array
import ctypes
import json
from pathlib import Path
import shutil
from .native_agent_code import CALL,PRODUCT
from .native_value_capture import CaptureProgram
from .reglu_export_runtime import sha


def instrument(source,destination,sites,*,objects=False):
    source,dest=Path(source).resolve(),Path(destination).resolve()
    m=json.loads((source/'manifest.json').read_text())
    if 'value_intervention' in m or 'value_capture' not in m:raise ValueError('requires capture export without interventions')
    sites=sorted(set(sites))
    if not sites or len(sites)>4096 or any(type(w) is not int or not 0<=w<m['wires'] for w in sites):raise ValueError('site bounds')
    for name,digest in m['files'].items():
        path=(source/name).resolve()
        if not path.is_relative_to(source) or sha(path)!=digest:raise ValueError('source identity')
    dest.mkdir(parents=True,exist_ok=False)
    for name in m['files']:
        p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,p)
    lookup={w:i for i,w in enumerate(sites)};found=set();locations=[]
    for path in sorted((dest/'src').glob('gates_*.c')):
        lines=path.read_text().splitlines();out=[];changed=False
        for line_no,line in enumerate(lines,1):
            out.append(line);c,p=CALL.fullmatch(line),PRODUCT.fullmatch(line)
            if not c and not p:continue
            site=int(c[2] if c else p[1])
            if site not in lookup:continue
            if site in found:raise ValueError('duplicate source assignment')
            found.add(site);changed=True
            out.append(f'v[{site}]=value_intervene({lookup[site]},v[{site}]);')
            locations.append(dict(site=site,file=str(path.relative_to(dest)),original_line=line_no,original_sha256=m['files'][str(path.relative_to(dest))]))
        if changed:path.write_text(out[0]+'\nint64_t value_intervene(uint32_t i,int64_t natural);\n'+'\n'.join(out[1:])+'\n')
    if found!=set(sites):raise ValueError('sites must be retained source assignments')
    (dest/'src/value_intervention.c').write_text(CONTROL.replace('N_SITES',str(len(sites))))
    m['value_intervention']=dict(format='native-value-intervention-v1',sites=sites,locations=locations,
        parent_manifest_sha256=sha(source/'manifest.json'),instrumenter_sha256=sha(__file__),
        semantics='Replace completed checked source assignment with matched-run value; original arithmetic and overflow checks occur first. No graph execution.')
    m['files']={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    if objects and (source/'objects').exists():shutil.copytree(source/'objects',dest/'objects')
    return m['value_intervention']


CONTROL='''#include "program.h"
static _Thread_local const uint8_t *enabled;
static _Thread_local const int64_t *values;
int value_intervention_set(uint64_t n,const uint8_t *e,const int64_t *v){
 if(n!=N_SITES||!e||!v)return -2;enabled=e;values=v;return 0;
}
void value_intervention_clear(void){enabled=0;values=0;}
int64_t value_intervene(uint32_t i,int64_t natural){
 return enabled&&i<N_SITES&&enabled[i]?values[i]:natural;
}
'''


class InterventionProgram(CaptureProgram):
    def __init__(self,directory):
        super().__init__(directory)
        sites=self.manifest['value_intervention']['sites'];self.site_index={w:i for i,w in enumerate(sites)}
        self.enabled=bytearray(len(sites));self.values=array('q',[0])*len(sites)
        self.library.value_intervention_set.argtypes=[ctypes.c_uint64,ctypes.POINTER(ctypes.c_uint8),ctypes.POINTER(ctypes.c_int64)]
        self.library.value_intervention_set.restype=ctypes.c_int
        self.library.value_intervention_clear.argtypes=[];self.library.value_intervention_clear.restype=None

    def configure(self,patches=()):
        patches=list(patches)
        if len({w for w,_ in patches})!=len(patches):raise ValueError('duplicate replacement')
        for w,v in patches:
            if w not in self.site_index or type(v) is not int or not -(1<<63)<=v<(1<<63):raise ValueError('replacement bounds')
        self.enabled[:]=bytes(len(self.enabled))
        for w,v in patches:
            i=self.site_index[w];self.enabled[i]=1;self.values[i]=v

    def step(self,values):
        n=len(self.enabled)
        status=self.library.value_intervention_set(n,(ctypes.c_uint8*n).from_buffer(self.enabled),(ctypes.c_int64*n).from_buffer(self.values))
        if status:raise ValueError('intervention ABI')
        try:return super().step(values)
        finally:self.library.value_intervention_clear()
