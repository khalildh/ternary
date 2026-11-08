"""Bounded variable-length SHA record memory diagnostic; no data publication."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from ternary.tokens import Tokenizer
from tfs.native_binding import verify
from tfs.native_cases import Factory
from tfs.native_trace import Description
from tfs.native_trace_verify import Verifier
from tfs.session2 import layouts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('package','seal','catalog','out'):p.add_argument(name)
    p.add_argument('--records',type=int,default=6);a=p.parse_args()
    package,out=Path(a.package),Path(a.out);out.mkdir(parents=True,exist_ok=False)
    if (package/'BOUND.sha256').read_text().strip()!=a.seal:raise ValueError('package seal differs')
    verify(package);meta=json.loads((package/'tools.json').read_text());runtime=meta['native_runtime']
    bundle=package/runtime['bundle_dir']
    d=Description(layouts(meta),json.loads(Path(a.catalog).read_text()),available=np.load(bundle/'available.npy'),
                  blocked_ranges=np.load(bundle/'blocked_ranges.npy'),fs_profile=bundle/'canonical_fs')
    f=Factory(d,Tokenizer(package/'tokenizer.json'));record=0
    with (out/'memory.jsonl').open('w') as log:
        def telemetry(phase):
            current=subprocess.check_output(['ps','-o','rss=','-p',str(os.getpid())],text=True)
            row=dict(record=record,phase=phase,rss_bytes=int(current)*1024,
                     peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            log.write(json.dumps(row)+'\n');log.flush()
        v=Verifier(bundle,runtime['bundle_manifest_sha256'],calls=package/runtime['call_profile_dir'],
                   calls_identity=runtime['call_manifest_sha256'],telemetry=telemetry)
        result=dict(status='incomplete',records=[],scope='offline repeated-record memory/conformance; no published corpus')
        for record in range(a.records):
            start=time.monotonic();payload=bytes(range(1,2+record*2))
            trace=f.sha(payload).trace(d,f.tokenizer);report=v.verify(trace)
            report.update(payload_bytes=len(payload),seconds=time.monotonic()-start)
            result['records'].append(report)
            (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        result['status']='passed';(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
