"""Bounded interpreter rejection controls against an owned tiny fixture."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,signal

def check(root):
    def stop(signum,frame):raise SystemExit(143)
    signal.signal(signal.SIGTERM,stop)
    root=Path(root);f=json.loads((root/'fixture.json').read_text());source=Path(f['source'])
    request=json.loads(Path(f['request']).read_text());tested=[]
    env={**os.environ,'TERN_PATH':str(Path('examples').resolve()),'TERN_DEVICE':'cpu'}
    for name,why in [('seed','fixed seed/layer/budget'),('kmax','fixed seed/layer/budget'),('cfg','local cfg binding'),
                     ('cursor','zero initial cursors'),('existing','fresh output'),('history','existing module/phase history'),
                     ('clock','clock byte/pin mismatch')]:
        r=dict(request);out=root/('bad_'+name);req=root/('request_'+name+'.json')
        restore=None
        if name=='seed':r['latent_seed']=1
        if name=='kmax':r['kmax']=4
        if name=='cfg':r['source_cfg_sha256']='a'*64
        if name=='cursor':r['bucket_cursors']=[1,0,0,0]
        if name=='existing':out=Path(f['output'])
        if name=='history':(source/'latent').mkdir()
        if name=='clock':
            p=source/'E.ct.npy';restore=p.read_bytes();p.write_bytes(restore[:-1]+bytes([restore[-1]^1]))
        req.write_text(json.dumps(r,sort_keys=True,separators=(',',':')))
        try:
            p=subprocess.run([sys.executable,'-m','tern','tests/latent_fresh_init_probe.tern','fresh-init-probe',str(source),str(req),
                f['logical'],f['mapping'],f['profile'],f['inventory_table'],str(out),f['source_inventory_sha256']],
                env=env,text=True,capture_output=True,timeout=30)
            assert p.returncode!=0 and why in p.stdout+p.stderr,(name,p.stdout+p.stderr)
            if name!='existing':assert not out.exists(),name
            tested.append(name)
        finally:
            if name=='history':(source/'latent').rmdir()
            if restore is not None:(source/'E.ct.npy').write_bytes(restore)
    actual={str(p.relative_to(source)):{'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in source.rglob('*') if p.is_file()}
    assert actual==f['source_inventory']
    (root/'rejections.json').write_text(json.dumps(dict(passed=tested,scope='synthetic interpreter controls',source_bytes_unchanged=True),indent=2)+'\n')
    print('fresh initializer rejection checks:',tested)
