"""Copied into each export: build the direct C program with Python's stdlib only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def build(directory, compiler='clang', jobs=2, optimization='1'):
    root=Path(directory).resolve();started=time.perf_counter()
    if not 1<=jobs<=8 or optimization not in ('0','1','2','3'):raise ValueError('build bounds')
    manifest=json.loads((root/'manifest.json').read_text())
    for name,digest in manifest['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or sha(path)!=digest:raise ValueError('export source changed: '+name)
    version=subprocess.check_output([compiler,'--version'],text=True)
    obj=root/'objects';obj.mkdir(exist_ok=True)
    flags=['-O'+optimization,'-std=c11','-fPIC','-fno-inline-functions']
    signature=hashlib.sha256(json.dumps([version,flags,manifest['files']['src/program.h']]).encode()).hexdigest()
    sources=sorted((root/'src').glob('*.c'))
    def compile_one(source):
        output=obj/(source.stem+'.o');stamp=output.with_suffix('.json')
        key=dict(source=sha(source),build=signature)
        if output.exists() and stamp.exists():
            old=json.loads(stamp.read_text())
            if old.get('inputs')==key and old.get('object_sha256')==sha(output):return output
        tmp=output.with_suffix('.tmp.o')
        subprocess.run([compiler,*flags,'-c',str(source),'-o',str(tmp)],check=True,capture_output=True)
        tmp.replace(output)
        stamp.write_text(json.dumps(dict(inputs=key,object_sha256=sha(output)))+'\n')
        return output
    objects=[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i,path in enumerate(pool.map(compile_one,sources)):
            objects.append(path)
            if (i+1)%50==0:print(f'compiled {i+1}/{len(sources)} units',flush=True)
    # Response file avoids shell expansion and command-line length limits.
    response=root/'objects.rsp'
    response.write_text('\n'.join('"'+str(p).replace('\\','\\\\').replace('"','\\"')+'"' for p in objects)+'\n')
    library=root/'program.so';temporary=root/'program.tmp.so'
    subprocess.run([compiler,'-dynamiclib' if sys.platform=='darwin' else '-shared','@'+str(response),'-o',str(temporary)],check=True,capture_output=True)
    temporary.replace(library)
    result=dict(compiler=version,flags=flags,jobs=jobs,platform=platform.platform(),
        source_manifest_sha256=sha(root/'manifest.json'),library_sha256=sha(library),
        library_bytes=library.stat().st_size,object_bytes=sum(p.stat().st_size for p in objects),
        seconds=time.perf_counter()-started)
    (root/'build.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compiler',default='clang')
    p.add_argument('--jobs',type=int,default=2);p.add_argument('-O',choices=['0','1','2','3'],default='1')
    a=p.parse_args();print(json.dumps(build(Path(__file__).parent,a.compiler,a.jobs,a.O)),flush=True)
