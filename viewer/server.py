"""Same static frontend, optional allowlisted CPU capture in a bounded subprocess.

No upload, prompt, path, source code, compiler or shell command is accepted over
HTTP. Artifact paths are administrator-owned configuration, verified at startup.
"""
import argparse
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parent
PUBLIC=ROOT/'public'
LOCK=threading.Lock()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def artifacts(config):
    result=[Path(config['archive'])]
    for key in ('graph','provenance','states'):
        result.extend(p for p in Path(config[key]).iterdir() if p.is_file())
    for key in ('native','plain'):
        root=Path(config[key]);m=json.loads((root/'manifest.json').read_text())
        result.extend(root/name for name in ['manifest.json','build.json','program.so',*m['files']])
    return sorted(set(p.resolve() for p in result))


def config_load(path, verify=True):
    c=json.loads(Path(path).read_text())
    for key in ('graph','archive','native','plain','provenance','states'):
        if not Path(c[key]).is_absolute():raise ValueError('artifact paths must be absolute')
    if verify:
        if {str(p):digest(p) for p in artifacts(c)}!=c.get('sha256'):
            raise ValueError('live artifact lock mismatch; regenerate/review the trusted bundle')
        m=json.loads((PUBLIC/'traces/delegate/manifest.json').read_text())
        if digest(c['archive'])!=m['identity']['archive_sha256']:
            raise ValueError('live/replay archive mismatch')
        for name,expected in m['identity']['graph_files'].items():
            if digest(Path(c['graph'])/name)!=expected:raise ValueError('live/replay graph mismatch')
    return c


def validate_request(data):
    if not isinstance(data,dict) or not {'tick','variant','node','element'}<=set(data) or set(data)-{'tick','variant','node','element','gate'}:
        raise ValueError('expected tick, variant, node and element only')
    for name,low,high in [('tick',1,181),('node',0,877),('element',0,1000000)]:
        if type(data[name]) is not int or not low<=data[name]<=high:raise ValueError(name+' outside allowlist')
    if data.get('gate') is not None and (type(data['gate']) is not int or not 0<=data['gate']<5908241):raise ValueError('gate offset outside bounds')
    if data['variant'] not in ('baseline','intervention'):raise ValueError('unknown run')
    return data


def worker(config_path, request):
    # Imported only in the disposable worker; replay serving needs no NumPy.
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(25,25))
    if sys.platform!='darwin':resource.setrlimit(resource.RLIMIT_AS,(3<<30,3<<30))
    import numpy as np
    sys.path.insert(0,str(ROOT.parent))
    from tfs.computation_viewer import Engine
    c=config_load(config_path,verify=False);request=validate_request(request)
    e=Engine(*(c[k] for k in ('graph','archive','native','plain','provenance')))
    rows=np.flatnonzero((e.origin==request['node'])&(e.prov.wire_elem[e.p['ow']]==request['element']))
    if request.get('gate') is not None:
        candidates=np.flatnonzero(e.origin==request['node'])
        if request['gate']>=len(candidates):raise ValueError('gate offset exceeds operation')
        rows=candidates[request['gate']:request['gate']+1]
    if not len(rows):raise ValueError('No retained scalar output maps to this tensor element; it may alias another operation or be eliminated')
    if len(rows)>4:raise ValueError('Ambiguous tensor output mapping exceeds capture budget')
    e.selection=[e.describe_gate(int(row),c['plain']) for row in rows]
    e.wires=sorted({w for g in e.selection for w in [g['wire'],*[x['wire'] for s in ('left','gate') for x in g[s]]]})
    if len(e.wires)>e.native.maximum:raise ValueError('Selected affine operands exceed 1024-value capture budget')
    e.native.capture_wires=e.wires;e.wire_index={w:i for i,w in enumerate(e.wires)}
    states=np.load(Path(c['states'])/(request['variant']+'.npy'),mmap_mode='r',allow_pickle=False)
    if states.shape!=(181,e.native.nf) or states.dtype!=np.int64:raise ValueError('state cache ABI')
    e.tick=request['tick']-1;e.variant=request['variant'];e.trace=[]
    e(e.lowered.typed(states[e.tick])); result=e.trace[-1];result['selection']=e.selection
    replay=json.loads((PUBLIC/f'traces/delegate/{request["variant"]}/{request["tick"]:04d}.json').read_text())
    if result['output_sha256']!=replay['output_sha256']:raise ValueError('live output differs from pinned replay')
    print(json.dumps(result))


class Handler(SimpleHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(PUBLIC),**kwargs)
    def end_headers(self):
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'")
        super().end_headers()
    def respond(self,code,obj):
        payload=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    def do_GET(self):
        if urlsplit(self.path).path=='/api/status':return self.respond(200,dict(live=bool(self.server.live_config),format='synchronized-computation-v1',maximum_capture_values=1024,timeout_seconds=35))
        # Never expose directories, dotfiles, configuration, or artifacts.
        path=Path(self.translate_path(self.path))
        if path.is_dir() and not (path/'index.html').is_file():return self.respond(404,dict(error='not found'))
        if not path.resolve().is_relative_to(PUBLIC.resolve()) or any(p.startswith('.') for p in path.relative_to(PUBLIC).parts):return self.respond(404,dict(error='not found'))
        super().do_GET()
    def do_POST(self):
        self.close_connection=True
        if self.path!='/api/tick':return self.respond(404,dict(error='unknown endpoint'))
        if not self.server.live_config:return self.respond(503,dict(error='Live artifacts are not configured; this deployment serves verified replay'))
        # Same-origin browser use; no permissive CORS, even in local mode.
        origin=self.headers.get('Origin')
        if origin and urlsplit(origin).netloc!=self.headers.get('Host'):return self.respond(403,dict(error='origin mismatch'))
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 1<=length<=512:raise ValueError('request body bound')
            self.connection.settimeout(5)
            request=validate_request(json.loads(self.rfile.read(length)))
        except (ValueError,TimeoutError):return self.respond(400,dict(error='Invalid bounded tick request'))
        if not LOCK.acquire(blocking=False):return self.respond(429,dict(error='One computation is already running; retry after it finishes'))
        try:
            env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'}
            result=subprocess.run([sys.executable,str(ROOT/'server.py'),'--worker',self.server.live_config],input=json.dumps(request),text=True,capture_output=True,timeout=35,env=env,cwd=ROOT.parent)
            if result.returncode:
                # A small error summary; paths and tracebacks stay in server logs.
                print(result.stderr,file=sys.stderr)
                return self.respond(422,dict(error='Capture unavailable for this element or computation failed validation; see server logs'))
            return self.respond(200,json.loads(result.stdout))
        except subprocess.TimeoutExpired:return self.respond(504,dict(error='CPU computation exceeded the 35-second bound'))
        finally:LOCK.release()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=7860);p.add_argument('--host',default='127.0.0.1');p.add_argument('--config',default=os.environ.get('VIEWER_CONFIG'));p.add_argument('--write-lock');p.add_argument('--worker');a=p.parse_args()
    if a.worker:return worker(a.worker,json.load(sys.stdin))
    if a.write_lock:
        c=config_load(a.write_lock,verify=False);c['sha256']={str(f):digest(f) for f in artifacts(c)};Path(a.write_lock).write_text(json.dumps(c,indent=2)+'\n');return
    if a.config:config_load(a.config)
    server=ThreadingHTTPServer((a.host,a.port),Handler);server.live_config=str(Path(a.config).resolve()) if a.config else None
    print(f'http://{a.host}:{a.port} · '+('bounded live + replay' if a.config else 'replay only'),flush=True)
    server.serve_forever()

if __name__=='__main__':main()
