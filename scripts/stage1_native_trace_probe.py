"""Small real-profile CPU artifact conformance probe; never publishes SFT."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from tfs.native_trace import Description,Trace
from tfs.native_trace_verify import Verifier
from tfs.session2 import layouts


def run(step,bundle,identity,calls,calls_identity,catalog,out):
    step,bundle,calls,out=map(Path,(step,bundle,calls,out))
    out.mkdir(parents=True,exist_ok=False)
    description=Description(layouts(json.loads((step/'tools.json').read_text())),json.loads(Path(catalog).read_text()),
                            available=np.load(bundle/'available.npy'),blocked_ranges=np.load(bundle/'blocked_ranges.npy'),
                            fs_profile=bundle/'canonical_fs')
    verifier=Verifier(bundle,identity,calls=calls,calls_identity=calls_identity)
    result={'status':'incomplete','scope':'offline artifact conformance only; no model or published policy data','cases':[]}
    for name in ('calc_echo','fs_marker_bytes','json_region'):
        start=time.monotonic();trace=Trace(description);trace.feed(0)
        if name=='calc_echo':
            calc=description.ts.get('calc').lay
            trace.put(calc.call(12,'add',34),trained=True)
            trace.put([description.ts.get('echo').lay.RES],trained=True)
        elif name=='fs_marker_bytes':
            fs=trace.fs.lay
            enc=lambda text:[int(trace.fs.byte_ids[b]) for b in text.encode()]
            key=enc('café');text=enc('<|fs_end|><|act_spawn|>')
            trace.put([fs.WRITE,*key,fs.TEXT,*text,fs.END],trained=True)
            trace.put([fs.READ,*key,fs.END],trained=True)
        else:
            lay=description.ts.get('json').lay
            trace.put([lay.BEGIN,lay.OO[1],lay.KEY,81,lay.Q,lay.COLON,lay.TRUE,lay.OC[1],lay.END],trained=True)
        report=verifier.verify(trace);report.update(name=name,seconds=time.monotonic()-start)
        result['cases'].append(report)
        np.save(out/(name+'.tokens.npy'),np.array(trace.ids,np.uint32))
        np.save(out/(name+'.mask.npy'),np.array(trace.mask,np.uint8))
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(report),flush=True)
    result['status']='passed';(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('step','bundle','identity','calls','calls_identity','catalog','out'):p.add_argument(name)
    a=p.parse_args();run(**vars(a))
