"""Bounded offline control-input rewrite of existing native circuit tensors.

Immutable feature/position/operand payloads are copied byte-for-byte. Appended
trit ReGLUs gate selected feature columns before every original head/operation;
no Python feature callback or semantic implementation is introduced.
"""
import json
from pathlib import Path
import shutil

import numpy as np

from .native import file_sha256


def write_extension(source,target,original,header,blocks,size):
    """Copy immutable payload in bounded I/O, append maps/terms, update header."""
    source,target=Path(source),Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    with target.open('r+b') as handle:
        np.lib.format.write_array_header_1_0(handle,dict(descr=np.lib.format.dtype_to_descr(original.dtype),
                                                      fortran_order=False,shape=(size,)))
        if handle.tell()!=original.offset:
            raise ValueError('native numpy header size changed; source remains untouched')
        handle.seek(original.offset)
        handle.write(header.tobytes())
        handle.seek(0,2)
        for block in blocks:handle.write(block.tobytes())


def guard_artifact(source,target,feature_names,*,expected_sha256,code_bits,extra_outputs=None,observation_features=(),feature_permissions=None):
    source,target=Path(source),Path(target)
    if source.resolve()==target.resolve():
        raise ValueError('control rewrite must not overwrite its immutable source')
    if file_sha256(source)!=expected_sha256:
        raise ValueError('native source artifact hash differs')
    original=np.load(source,mmap_mode='r')
    if original.dtype!=np.dtype('int64') or original.ndim!=1 or len(original)<32:
        raise ValueError('native artifact must be a flat int64 tensor')
    header=original[:32].copy()
    if header[0] not in (1,2) or header[17]!=1 or header[24]!=1:
        raise ValueError('control rewrite requires a single device-token input')
    if len(feature_names)!=header[5] or len(set(feature_names))!=len(feature_names):
        raise ValueError('native feature names/map differ')
    if (type(code_bits) is not int or not 1<=code_bits<=62 or
        feature_names[:code_bits]!=[f'code{bit}' for bit in range(code_bits)] or
        any(name.startswith('code') for name in feature_names[code_bits:])):
        raise ValueError('native raw code-column declaration differs')
    if set(observation_features)-set(feature_names[code_bits:]):
        raise ValueError("unknown read-only observation feature")
    controls=[i for i in range(code_bits,len(feature_names)) if feature_names[i] not in observation_features]
    feature_permissions={} if feature_permissions is None else dict(feature_permissions)
    if (set(feature_permissions)-{feature_names[i] for i in controls} or
        any(type(i) is not int or not 1<=i<=64 for i in feature_permissions.values())):
        raise ValueError("invalid per-feature permission input")
    permission_count=max([1,*feature_permissions.values()])
    extra_outputs={} if extra_outputs is None else dict(extra_outputs)
    if any(not 0<=int(w)<header[1] for w in extra_outputs.values()):
        raise ValueError('extra output wire outside native graph')
    blocks=[];size=len(original)
    def append(values):
        nonlocal size
        array=np.asarray(values,np.int64).reshape(-1)
        offset=size;blocks.append(array);size+=len(array)
        return offset
    permission=int(header[1])
    new_features=original[header[11]:header[11]+header[5]].copy()
    feature_raw={index:permission+permission_count+j for j,index in enumerate(controls)}
    operations=original[header[10]:header[10]+6*header[4]].reshape(-1,6).copy()
    operations[:,0]+=1
    guards=[]
    for index in controls:
        wire=int(new_features[index]);raw=feature_raw[index]
        new_features[index]=raw
        left=append([raw,1]);gate=append([permission+feature_permissions.get(feature_names[index],1)-1,1])
        guards.append([1,wire,left,1,gate,1])
    heads=original[header[9]:header[9]+13*header[3]].reshape(-1,13).copy()
    heads[:,0]+=1
    header[9]=append(heads)
    header[10]=append(np.concatenate([operations,np.asarray(guards,np.int64).reshape(-1,6)]))
    header[11]=append(new_features)
    old_inputs=original[header[16]:header[16]+header[17]]
    header[16]=append([*old_inputs,*range(permission,permission+permission_count)]);header[17]=1+permission_count
    old_count=int(header[19]);old_outputs=original[header[18]:header[18]+header[19]]
    header[18]=append([*old_outputs,*extra_outputs.values()]);header[19]+=len(extra_outputs)
    header[1]+=permission_count+len(controls);header[2]+=1;header[4]+=len(controls)
    write_extension(source,target,original,header,blocks,size)
    meta=dict(version=int(header[0]),kind='controlled-native-component',wires=int(header[1]),levels=int(header[2]),
              heads=int(header[3]),operations=int(header[4]),capacity=int(header[8]),
              inputs=1+permission_count,outputs=int(header[19]),cache_bytes=int(header[20])*8,artifact_bytes=target.stat().st_size,
              sha256=file_sha256(target),source_sha256=expected_sha256,
              interface=dict(control_input=1,control_features=[feature_names[i] for i in controls],
                             extra_outputs={name:old_count+i for i,name in enumerate(extra_outputs)},
                             core_outputs=old_count,permission='binary current-token control; raw code preserved',
                             observation_features=list(observation_features),feature_permissions=feature_permissions))
    target.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


def composition_owner(source,target,core_widths,*,vocabulary,code_bits,expected_sha256,unavailable_ranges=()):
    """Keep the legacy ctrl prefix; append exact priority winner and static denies."""
    source,target=Path(source),Path(target)
    if source.resolve()==target.resolve() or file_sha256(source)!=expected_sha256:
        raise ValueError('composition source path/hash differs')
    a=np.load(source,mmap_mode='r');header=a[:32].copy()
    if header[3]!=0 or sum(core_widths)!=header[17] or header[19]!=vocabulary+2+len(core_widths):
        raise ValueError('composition core/input/source-route maps differ')
    blocks=[];size=len(a);wires=int(header[1])
    def append(values):
        nonlocal size
        values=np.asarray(values,np.int64).reshape(-1)
        at=size;blocks.append(values);size+=len(values);return at
    constants=list(map(tuple,a[header[12]:header[12]+2*header[13]].reshape(-1,2)))
    constmap={int(value):int(wire) for wire,value in constants}
    def constant(value):
        nonlocal wires
        if value not in constmap:
            constmap[value]=wires;constants.append((wires,value));wires+=1
        return constmap[value]
    one=constant(1);negative=constant(-1)
    ops=a[header[10]:header[10]+6*header[4]].reshape(-1,6).tolist()
    def operation(depth,left,gate):
        nonlocal wires
        wire=wires;wires+=1
        lp=append(left);gp=append(gate)
        ops.append([depth,wire,lp,len(left),gp,len(gate)])
        return wire
    inputs=a[header[16]:header[16]+header[17]]
    rawfires=[];values=[];offset=0
    for component,width in enumerate(core_widths):
        if width<code_bits+2:raise ValueError('composition component core width too short')
        fire=int(inputs[offset+code_bits]);offset+=width
        selected=operation(1,[(fire,1)],[(one,1),*[(wire,-1) for wire in rawfires]])
        values.append(operation(2,[(constant(component+1),1)],[(selected,1)]))
        rawfires.append(fire)
    winner=operation(3,[*[(wire,1) for wire in values],(negative,1)],[(one,1)])
    outputs=a[header[18]:header[18]+header[19]].copy()
    for lo,hi in unavailable_ranges:
        if not 0<=lo<=hi<=vocabulary:raise ValueError('unavailable namespace outside vocabulary')
        outputs[2+lo:2+hi]=one
    header[12]=append(constants);header[13]=len(constants)
    header[10]=append(ops);header[4]=len(ops)
    header[18]=append([*outputs,winner]);header[19]+=1
    header[1]=wires;header[2]=max(int(header[2]),3)
    write_extension(source,target,a,header,blocks,size)
    meta=dict(version=int(header[0]),kind='skill-composition-v2',source_sha256=expected_sha256,
              sha256=file_sha256(target),vocabulary=vocabulary,components=len(core_widths),
              inputs=int(header[17]),outputs=int(header[19]),legacy_prefix_cells=len(outputs),
              winner_component_output=len(outputs),unavailable_ranges=[list(pair) for pair in unavailable_ranges])
    target.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


def deny_namespaces(source,target,*,vocabulary,expected_sha256,ranges):
    """Restrict an already owner-extended composition without changing its ABI."""
    source,target=Path(source),Path(target)
    if source.resolve()==target.resolve() or file_sha256(source)!=expected_sha256:
        raise ValueError('composition restriction source path/hash differs')
    a=np.load(source,mmap_mode='r');header=a[:32].copy()
    if header[19]<vocabulary+3:raise ValueError('composition restriction requires appended owner output')
    constants=a[header[12]:header[12]+2*header[13]].reshape(-1,2).copy()
    ones=constants[constants[:,1]==1,0]
    if not len(ones):raise ValueError('composition lacks canonical constant1')
    outputs=a[header[18]:header[18]+header[19]].copy()
    for lo,hi in ranges:
        if not 0<=lo<=hi<=vocabulary:raise ValueError('restricted namespace outside vocabulary')
        outputs[2+lo:2+hi]=ones[0]
    header[18]=len(a)
    write_extension(source,target,a,header,[outputs],len(a)+len(outputs))
    return dict(kind='restricted-skill-composition',version=int(header[0]),source_sha256=expected_sha256,
                sha256=file_sha256(target),vocabulary=vocabulary,outputs=int(header[19]),
                legacy_prefix_cells=int(header[19])-1,winner_component_output=int(header[19])-1,
                additional_denied_ranges=[list(pair) for pair in ranges])
