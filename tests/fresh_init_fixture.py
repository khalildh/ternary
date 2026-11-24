"""Tiny synthetic plain-base fixture; never a trusted model/source certificate."""
from pathlib import Path
import hashlib
import json

import numpy as np

from tern import intref_hybrid as H, intref_head2 as H2
from tests.test_hybrid_decode import make_ckpt
from tests.test_hybrid_mixed_runner import make_data, canonical, sha, byte_inventory


def bias(steps):
    value=0
    for _ in range(steps):value=value-(value>>7)+(1<<25)
    return value


def prepare(root):
    root=Path(root);root.mkdir()
    _,_,logical,mapping,profile=make_data(root)
    run=root/'plain_model';run.mkdir()
    source=make_ckpt(run,[70,32,8,2,6,1,1,8])
    cfgv=[70,32,8,2,6,1,1,8,127,0,32,10]
    np.save(source/'cfg.npy',np.array(cfgv,np.int64))
    groups=np.arange(70,dtype=np.int64)//7
    np.save(source/'groups.npy',groups)
    matrix,scales=H2.init_grp(np.load(source/'E.npy'),np.load(source/'E.e.npy'),groups)
    np.save(source/'grp.npy',matrix.astype(np.int16));np.save(source/'grp.e.npy',scales)
    # Valid trit E and independent zero-gradient prior-rule clocks. Zero-gradient
    # EMA/bias updates are exact existing rules, not fake learned-model evidence.
    np.save(source/'E.npy',(np.sign(np.load(source/'E.npy'))*256).astype(np.int16))
    np.save(source/'E.e.npy',np.full(70,1<<25,np.int64))
    cfg=H.Cfg(*cfgv)
    for name,rows,cols in H.mat_names(cfg):
        np.save(source/(name+'.m.npy'),np.zeros((rows,cols),np.int16))
        for suffix in ['.r2hi.npy','.r2lo.npy']:np.save(source/(name+suffix),np.zeros(rows,np.int64))
        np.save(source/(name+'.ct.npy'),np.array([0,0] if name=='E' else [bias(7),7],np.int64))
    for name in H.gain_names(cfg):
        np.save(source/(name+'.m.npy'),np.zeros((1,32),np.int16))
        for suffix in ['.r2hi.npy','.r2lo.npy']:np.save(source/(name+suffix),np.zeros(1,np.int64))
        np.save(source/(name+'.ct.npy'),np.array([bias(7),7],np.int64))
    np.save(source/'E.tacc.npy',np.zeros((70,32),np.int8))
    np.save(source/'E.tst.npy',np.array([19,0,0,0,0,bias(19),5],np.int64))
    for suffix in ['.tr2hi.npy','.tr2lo.npy']:np.save(source/('E'+suffix),np.zeros(1,np.int64))
    inventory=byte_inventory(source)
    identity=hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    table=root/'source_inventory.json';canonical(table,inventory)
    request=root/'request.json'
    canonical(request,dict(version=1,kind='native-fresh-latent-init-request',training_profile='integer-hybrid-joint-mixed-buckets-v1',
        source_inventory_sha256=identity,source_cfg_sha256=sha(source/'cfg.npy'),logical_schedule_sha256=sha(logical),
        mapping_sha256=sha(mapping),data_profile_sha256=sha(profile),base_seed=20261108,latent_seed=0,layer=6,kmax=2,
        row_scale_q32=1<<24,norm_gain_q16=1<<16,fraction_bits=5,lr=8589935,next_schedule_position=0,bucket_cursors=[0]*4))
    body=dict(source=str(source),request=str(request),logical=str(logical),mapping=str(mapping),profile=str(profile),
              source_inventory_sha256=identity,source_inventory=inventory,inventory_table=str(table),output=str(root/'delta'))
    (root/'fixture.json').write_text(json.dumps(body,indent=2)+'\n')
    return body
