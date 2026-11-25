"""Whole-program C predicate instrumentation with compact group profiles.

The labels table identifies C assignment sites; it contains no graph edges or
arithmetic operands. Only booleans cross runs. Numerical execution remains the
standalone generated program. Shared arithmetic helpers are instrumented once,
so the full toy needs changes to only 21 existing translation units.
"""
import argparse
from array import array
import ctypes
import json
from pathlib import Path
import shutil

from .native_agent_code import CALL, PRODUCT
from .reglu_export_runtime import Program, sha


def prepare_labels(source,archive,provenance):
    import numpy as np
    from .packed_reglu import PackedNetwork, unpack, program_digest
    source,provenance=Path(source),Path(provenance)
    m=json.loads((source/'manifest.json').read_text())
    if sha(archive)!=m['source_sha256']:raise ValueError('archive identity')
    net=PackedNetwork.load(archive)
    meta=json.loads((provenance/'nodes.json').read_text())
    if program_digest(unpack(net))!=meta['summary']['program_sha256']:raise ValueError('provenance identity')
    components=sorted({n['component'] for n in meta['nodes']})
    if len(components)>254:raise ValueError('component count exceeds compact label format')
    codes={name:i for i,name in enumerate(components)}
    node_codes=np.array([codes[n['component']] for n in meta['nodes']],np.uint8)
    with np.load(provenance/'provenance.npz') as z:origin=z['wire_node']
    tags=np.full(m['wires'],255,np.uint8);outputs=net.packed['ow']
    if np.any(origin[outputs]<0):raise ValueError('unlabeled source statement')
    tags[outputs]=node_codes[origin[outputs]]
    return bytearray(tags.tobytes()),components,dict(program_sha256=meta['summary']['program_sha256'],
        labels_sha256=sha(provenance/'nodes.json'),mapping_sha256=sha(provenance/'provenance.npz'))


def instrument(source,destination,tags,components,provenance=None):
    source,dest=Path(source).resolve(),Path(destination).resolve()
    m=json.loads((source/'manifest.json').read_text())
    if m['format']!='standalone-reglu-c-v1' or 'native_analysis' in m or 'native_survey' in m:
        raise ValueError('requires a plain native export')
    if len(tags)!=m['wires'] or not 1<=len(components)<=254 or len(set(components))!=len(components):
        raise ValueError('source labels dimensions')
    if any(t!=255 and t>=len(components) for t in tags):raise ValueError('source label index')
    if sum(t!=255 for t in tags)!=m['gates']:raise ValueError('source labels must cover every branch')
    for name,digest in m['files'].items():
        path=(source/name).resolve()
        if Path(name).is_absolute() or '..' in Path(name).parts or not path.is_relative_to(source) or sha(path)!=digest:
            raise ValueError('source identity: '+name)
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True)
    for name in m['files']:
        p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,p)
    declaration='int64_t survey_factor(uint32_t site,int64_t g);'
    arithmetic=dest/'src/arithmetic.c'
    text=arithmetic.read_text()
    if 'g<0?0:g' not in text:raise ValueError('unrecognized shared helper format')
    arithmetic.write_text(text.replace('#include "program.h"','#include "program.h"\n'+declaration,1)
                          .replace('g<0?0:g','survey_factor(o,g)'))
    seen=bytearray(len(tags));count=0;chunks=[];changed=1
    for path in sorted((dest/'src').glob('gates_*.c')):
        lines=path.read_text().splitlines();explicit=False;local=[]
        for line_no,line in enumerate(lines,1):
            call,product=CALL.fullmatch(line),PRODUCT.fullmatch(line)
            if not call and not product:continue
            tag=int(call[2] if call else product[1])
            if tag>=len(tags) or tags[tag]==255 or seen[tag]:raise ValueError('source branch mapping')
            seen[tag]=1;count+=1;local.append(tag)
            if product:
                lines[line_no-1]=line.replace('g<0?0:g',f'survey_factor({tag},g)');explicit=True
        if explicit:
            lines.insert(1,declaration);path.write_text('\n'.join(lines)+'\n');changed+=1
        if local:chunks.append(dict(file=str(path.relative_to(dest)),minimum=min(local),maximum=max(local),branches=len(local)))
    if count!=m['gates']:raise ValueError('not all source branches were instrumented')
    (dest/'branch_groups.bin').write_bytes(tags)
    (dest/'src/native_survey.c').write_text(CONTROL.replace('N_GROUPS',str(len(components))).replace('N_TAGS',str(len(tags))))
    m['native_survey']=dict(format='native-code-survey-v1',components=components,branches=count,
        capture_bytes=(len(tags)+7)//8,parent_manifest_sha256=sha(source/'manifest.json'),
        instrumenter_sha256=sha(__file__),provenance=provenance,source_chunks=chunks,
        source_id='Private tag identifying a generated C assignment; code locations can be recovered from the original source. No activation-value reads or patches.')
    m['files']={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    return dict(branches=count,components=len(components),changed_existing_c_files=changed,
                capture_bytes=(len(tags)+7)//8,group_profile_bytes=24*len(components))


CONTROL=r'''#include "program.h"
static _Thread_local const uint8_t *groups,*selected,*donor;
static _Thread_local uint8_t *captured;
static _Thread_local uint64_t *counts;
static _Thread_local int policy;
static _Thread_local uint64_t lo,hi;
int survey_configure(uint64_t n,uint64_t k,int mode,const uint8_t *labels,
 const uint8_t *selection,const uint8_t *replay,uint8_t *capture,uint64_t *stats,uint64_t first,uint64_t last){
 if(n!=N_TAGS||k!=N_GROUPS||mode<0||mode>2||!labels||!selection||!stats||(mode==2&&!replay)||first>last||last>n)return -2;
 groups=labels;selected=selection;donor=replay;captured=capture;counts=stats;policy=mode;lo=first;hi=last;return 0;
}
void survey_clear(void){groups=0;selected=0;donor=0;captured=0;counts=0;policy=0;}
int64_t survey_factor(uint32_t site,int64_t g){
 int natural=g>0,chosen=natural;
 if(!groups)return natural?g:0;
 if(site>=N_TAGS)return natural?g:0;
 uint8_t group=groups[site];if(group>=N_GROUPS)return natural?g:0;
 if(policy&&selected[group]&&site>=lo&&site<hi)chosen=policy==1?0:((donor[site>>3]>>(site&7))&1);
 if(captured)captured[site>>3]|=(uint8_t)(natural<<(site&7));
 counts[3*group]++;counts[3*group+1]+=natural;counts[3*group+2]+=chosen!=natural;
 return chosen?g:0;
}
'''


class SurveyProgram(Program):
    def __init__(self,directory):
        super().__init__(directory)
        meta=self.manifest['native_survey'];self.components=meta['components']
        path=self.directory/'branch_groups.bin'
        if sha(path)!=self.manifest['files']['branch_groups.bin']:raise ValueError('source label identity')
        self.tags=bytearray(path.read_bytes());self.ng=len(self.components);self.nt=len(self.tags)
        if self.nt!=self.manifest['wires'] or any(t!=255 and t>=self.ng for t in self.tags):raise ValueError('source labels')
        self.capture_bytes=meta['capture_bytes'];self.capture=False
        self.selection=bytearray(self.ng);self.donor=None;self.policy=0;self.window=(0,self.nt)
        self.counts=array('Q',[0])*(3*self.ng);self.decisions=bytearray()
        u8=ctypes.POINTER(ctypes.c_uint8);u64=ctypes.POINTER(ctypes.c_uint64)
        self.library.survey_configure.argtypes=[ctypes.c_uint64,ctypes.c_uint64,ctypes.c_int,u8,u8,u8,u8,u64,ctypes.c_uint64,ctypes.c_uint64]
        self.library.survey_configure.restype=ctypes.c_int
        self.library.survey_clear.argtypes=[];self.library.survey_clear.restype=None
        self._tags=(ctypes.c_uint8*self.nt).from_buffer(self.tags)

    def configure(self,components=(),*,mode='natural',donor=None,window=None,capture=False):
        if isinstance(components,str):components=[components]
        unknown=set(components)-set(self.components)
        if unknown:raise ValueError(f'unknown components: {unknown}')
        if mode not in ('natural','close','replay'):raise ValueError('unknown policy')
        if mode!='natural' and not components:raise ValueError('select code components')
        if mode=='replay' and (donor is None or len(donor)!=self.capture_bytes):raise ValueError('packed donor shape')
        self.window=tuple(window) if window is not None else (0,self.nt)
        if len(self.window)!=2 or any(type(v) is not int for v in self.window) or not 0<=self.window[0]<=self.window[1]<=self.nt:
            raise ValueError('source statement window')
        self.selection=bytearray(int(c in components) for c in self.components)
        self.policy=('natural','close','replay').index(mode);self.donor=donor;self.capture=capture

    def step(self,values):
        self.counts=array('Q',[0])*(3*self.ng)
        self.decisions=bytearray(self.capture_bytes) if self.capture else bytearray()
        selected=(ctypes.c_uint8*self.ng).from_buffer(self.selection)
        donor=None if self.donor is None else (ctypes.c_uint8*self.capture_bytes).from_buffer_copy(self.donor)
        captured=(ctypes.c_uint8*self.capture_bytes).from_buffer(self.decisions) if self.capture else None
        stats=(ctypes.c_uint64*(3*self.ng)).from_buffer(self.counts)
        status=self.library.survey_configure(self.nt,self.ng,self.policy,self._tags,selected,donor,captured,stats,*self.window)
        if status:raise ValueError('survey ABI')
        try:
            result=super().step(values)
            if sum(self.counts[::3])!=self.manifest['native_survey']['branches']:
                raise ValueError('incomplete source branch coverage')
            return result
        finally:self.library.survey_clear()

    def profile(self):
        return {c:dict(zip(('evaluations','positive','changed'),map(int,self.counts[3*i:3*i+3]))) for i,c in enumerate(self.components)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--provenance',type=Path,required=True)
    a=p.parse_args();tags,components,proof=prepare_labels(a.source,a.archive,a.provenance)
    print(json.dumps(instrument(a.source,a.destination,tags,components,proof),indent=2))
