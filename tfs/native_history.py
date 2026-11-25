"""Immutable capacity repack of normalized native artifacts and Session2 bundles.

No graph weights, feature tables, permissions, masks or model arrays are changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
from .native import file_sha256
from .session2 import verify_bundle
from .skill_bind_adapter import verify as verify_binding
from .flow import readers


def cache_layout(a,capacity):
    heads=a[a[9]:a[9]+13*a[3]].reshape(-1,13).copy()
    virtual=a[a[28]:a[28]+a[3]] if a[28] else np.zeros(a[3],np.int64)
    size=0
    for h,v in zip(heads,virtual):
        hd,nv=int(h[1]),int(h[2]);rows=capacity+int(v)
        h[9]=size;h[10]=size+rows*hd;h[11]=h[10]+rows*nv;h[12]=h[11]+rows
        size=int(h[12])+hd
    return heads,size


def validate_cache(a):
    heads,size=cache_layout(a,int(a[8]))
    old=a[a[9]:a[9]+13*a[3]].reshape(-1,13)
    if not np.array_equal(old[:,9:13],heads[:,9:13]) or a[20]!=size:
        raise ValueError('native head cache offsets/size inconsistent')


def semantic_hash(a):
    omitted=[8,20]+[int(a[9])+13*i+j for i in range(int(a[3])) for j in range(9,13)]
    digest=hashlib.sha256()
    for start in range(0,len(a),1<<19):
        block=np.array(a[start:start+(1<<19)],copy=True)
        for i in omitted:
            if start<=i<start+len(block):block[i-start]=0
        digest.update(block.tobytes())
    return digest.hexdigest()


def extend_artifact(source,target,capacity,*,expected_sha256,proved_capacity):
    source,target=Path(source),Path(target)
    if target.exists() or source.resolve()==target.resolve():raise ValueError('fresh capacity artifact required')
    if file_sha256(source)!=expected_sha256:raise ValueError('capacity source hash differs')
    a=np.load(source,mmap_mode='r')
    if a.ndim!=1 or a.dtype!=np.dtype('int64') or len(a)<32 or a[0] not in (1,2):raise ValueError('invalid native artifact')
    if type(capacity) is not int or type(proved_capacity) is not int or not int(a[8])<capacity<=proved_capacity:
        raise ValueError('capacity outside original proved range or not an extension')
    if a[6] and (a[26]!=1 or capacity>a[27]):raise ValueError('capacity requires proved algorithmic positions')
    validate_cache(a);before=semantic_hash(a);heads,size=cache_layout(a,capacity)
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    b=np.load(target,mmap_mode='r+');b[8]=capacity;b[20]=size
    b[b[9]:b[9]+13*b[3]]=heads.reshape(-1);b.flush()
    validate_cache(b)
    if semantic_hash(b)!=before:raise AssertionError('capacity repack changed semantic artifact payload')
    return dict(source_sha256=expected_sha256,sha256=file_sha256(target),old_capacity=int(a[8]),capacity=capacity,
                original_proved_capacity=proved_capacity,heads=int(a[3]),old_cache_bytes=int(a[20])*8,
                cache_bytes=size*8,semantic_payload_sha256=before)


def write_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.new')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def extend_package(source,out,capacity=8192):
    source,out=Path(source).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('fresh extended package required')
    old_id=file_sha256(source/'session/manifest.json');m=verify_bundle(source/'session',old_id)
    bid=file_sha256(source/'binding_v2/manifest.json');binding=verify_binding(source/'binding_v2',bid,old_id)
    calls=json.loads((source/'calls/manifest.json').read_text());assert calls['session2_manifest_sha256']==old_id
    assert calls['max_calls']>=10,'five calls plus optional copies require at least ten tickets'
    metadata=json.loads((Path(m['source_checkpoint'])/'tools.json').read_text())
    assert file_sha256(Path(m['source_checkpoint'])/'tools.json')==m['source_tools_sha256']
    # Include every enabled passive reader, not just echo. FIND and its mask
    # share a capability and both consume the SHA forced-result history.
    selected=[name for name,cap in zip(m['components'],m['component_caps']) if m['available'][cap] and readers('sha',name)]
    assert 'sha' in selected and 'echo' in selected
    out.mkdir(parents=True)
    for folder in ('session','binding_v2','calls','base','fs'):
        shutil.copytree(source/folder,out/folder,copy_function=os.link)
    changes={};source_weight=Path(m['source_weight_directory'])
    for name in selected:
        row=next(x for x in metadata['tools'] if x['kind']==name);meta=source_weight/row['dir']/'meta.npy'
        original=np.load(meta);proved=int(original[5]);relative=f'components/{name}.npy'
        replacement=out/'session'/f'components/{name}.extended.npy'
        result=extend_artifact(source/'session'/relative,replacement,capacity,
             expected_sha256=m['artifacts'][relative],proved_capacity=proved)
        replacement.replace(out/'session'/relative)
        result.update(original_meta=str(meta),original_meta_sha256=file_sha256(meta))
        changes[name]=result;m['artifacts'][relative]=result['sha256']
        # Existing descriptive sidecars must not retain stale capacity/hash.
        side=(out/'session'/relative).with_suffix('.json')
        if side.exists():
            description=json.loads(side.read_text());description.update({k:result[k] for k in ('capacity','cache_bytes','sha256')})
            write_json(side,description)
    m['history_extension']=dict(parent_manifest_sha256=old_id,changes=changes,
        proof='Only capacity/head-cache-offset/total-cache descriptor cells differ; semantic payload hash identical.')
    write_json(out/'session/manifest.json',m);new_id=file_sha256(out/'session/manifest.json')
    binding['parent_binding_manifest_sha256']=bid;binding['session2_manifest_sha256']=new_id
    write_json(out/'binding_v2/manifest.json',binding)
    calls['parent_calls_manifest_sha256']=file_sha256(source/'calls/manifest.json');calls['session2_manifest_sha256']=new_id
    write_json(out/'calls/manifest.json',calls)
    verify_bundle(out/'session',new_id);verify_binding(out/'binding_v2',file_sha256(out/'binding_v2/manifest.json'),new_id)
    capacities={}
    for name,relative in zip(m['components'],(out/'session/component_files.txt').read_text().splitlines()):
        capacities[name]=int(np.load(out/'session'/relative,mmap_mode='r')[8])
    report=dict(version=1,parent_package=str(source),package=str(out),components=m['components'],component_capacities=capacities,
        session_manifest_sha256=new_id,binding_manifest_sha256=file_sha256(out/'binding_v2/manifest.json'),
        calls_manifest_sha256=file_sha256(out/'calls/manifest.json'),max_calls=calls['max_calls'],changes=changes,
        binder_extension_capacity=int(np.load(out/'binding_v2/bind.npy',mmap_mode='r')[8]),
        fs_internal_byte_history_capacity=capacities['fs'],model_weights_modified=False,parent_modified=False,
        budgets='32 shared logical calls; SHA/FIND/find_mask/echo8192 private history; other components/binder1024. Allocate native and model event budgets from actual workloads; no uniform8192 LM padding.',
        validation='Descriptor semantic identity checked; execution evidence is separate, never implied by export.',
        implementation_sha256=file_sha256(Path(__file__)))
    write_json(out/'history_extension.json',report)
    assert file_sha256(source/'session/manifest.json')==old_id and file_sha256(source/'binding_v2/manifest.json')==bid
    return report


def validate_private_counts(capacities,used):
    if set(capacities)!=set(used):raise ValueError('private-history inventory must include every component')
    for name,capacity in capacities.items():
        if not 0<=used[name]<=capacity:raise ValueError(f'{name} private history {used[name]} exceeds capacity {capacity}')


class TeacherHistoryValidator:
    """Reusable exact-router preflight for one immutable, hash-pinned bundle.

    All artifact hashes/capacities are checked once at construction. Per-case
    counters, source routes and FS physical positions are always fresh. The
    caller must keep this package immutable for the validator's lifetime.
    This checks routing/capacity, not component-output or binding-adapter parity.
    """
    def __init__(self,bundle,identity=None):
        from .native_verify import Circuit
        self.bundle=Path(bundle)
        self.identity=file_sha256(self.bundle/'manifest.json') if identity is None else identity
        self.meta=verify_bundle(self.bundle,self.identity)
        self.names=self.meta['components'];self.caps=self.meta['component_caps']
        self.n=len(self.meta['available']);self.nc=len(self.names)
        files=(self.bundle/'component_files.txt').read_text().splitlines()
        self.capacities={name:int(np.load(self.bundle/f,mmap_mode='r')[8]) for name,f in zip(self.names,files)}
        self.route=Circuit(self.bundle/'router/route.npy',expected_sha256=self.meta['artifacts']['router/route.npy'],
                           max_work_bytes=128*1024**2)

    def __call__(self,trace):
        from collections import Counter
        names,caps,n,nc=self.names,self.caps,self.n,self.nc
        capacities,route=self.capacities,self.route
        if trace.d.names!=names or trace.d.available!=self.meta['available']:
            raise ValueError('teacher/package catalogue differs')
        rows=[];sources=np.ones(nc,np.int64)
        for r in trace.rows:
            grants=np.zeros(n,np.int64);tickets=np.full(n,-1,np.int64)
            if r['request']>=0:grants[r['request']]=1;tickets[r['request']]=r['event'][2]
            rows.append([*r['before'],r['token'],r['role'],r['outer'],*grants,*tickets,*([32768]*n),*sources])
            if r['update']:
                sources=np.ones(nc,np.int64) if r['expected_next'] is None else np.array([
                    int(readers(names[trace.d.components[r['selected']]],name)) for name in names])
        rows=np.array(rows,np.int64);wide=route.evaluate(rows);used=dict.fromkeys(names,0)
        physical=Counter(map(int,trace.fs.positions));clock_start=3*n+4
        for position,(row,selection) in enumerate(zip(rows,wide)):
            for cap in range(n):
                remaining=[capacities[name]-used[name] for name,c in zip(names,caps) if c==cap]
                row[8+2*n+cap]=min(remaining) if remaining else 32768
            for i,name in enumerate(names):
                demanded=int(selection[clock_start+i]);advance=physical[position] if name=='fs' else demanded
                if demanded and used[name]>=capacities[name]:raise ValueError(f'{name} observer/owner would silently drop at raw position {position}')
                used[name]+=advance
            validate_private_counts(capacities,used)
        actual=route.evaluate(rows)
        np.testing.assert_array_equal(actual,wide,err_msg='actual per-component capacity changed router behavior')
        # Primary spec histories must agree with demanded clocks. Sibling masks are
        # deliberately counted separately even though old Trace has no spec for them.
        for cap in trace.d.tools:
            name=trace.d.tools[cap].kind
            count=len(trace.fs.inputs) if cap==0 else len(trace.inputs[cap])
            if used[name]!=count:raise ValueError(f'{name} teacher private count differs from exact router')
        return dict(component_positions=used,component_capacities=dict(capacities),router_positions=len(rows),
                    router_cells_checked=actual.size,all_private_histories_within_capacity=True,
                    sibling_observers_counted=True,binder_extension_checked=False)


def validate_teacher_history(trace,bundle):
    """One-shot compatibility API; use TeacherHistoryValidator for many cases."""
    return TeacherHistoryValidator(bundle)(trace)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('out');p.add_argument('--capacity',type=int,default=8192);a=p.parse_args()
    print(json.dumps(extend_package(a.source,a.out,a.capacity),indent=2))
