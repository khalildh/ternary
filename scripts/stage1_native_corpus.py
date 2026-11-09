"""Build a fresh verified local-native-v3 corpus; acquire CPU lease first."""
import argparse
import json
from pathlib import Path

from tfs.local_native_profile import RETENTION,ASSISTANT_VALIDATION
from tfs.native_corpus import build

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('package','seal','catalog','retention','assistant_validation','replay','legacy','out'):p.add_argument(name)
    p.add_argument('--train',type=int,default=500);p.add_argument('--valid',type=int,default=100)
    p.add_argument('--test',type=int,default=100);p.add_argument('--seed',type=int,default=108)
    p.add_argument('--quality-extension-parent',type=Path)
    a=p.parse_args()
    evaluations={'retention_v3':(Path(a.retention),RETENTION),
                 'assistant_validation_v1':(Path(a.assistant_validation),ASSISTANT_VALIDATION)}
    result=build(a.package,a.seal,a.catalog,evaluations,a.replay,a.out,legacy=a.legacy,counts=(a.train,a.valid,a.test),seed=a.seed,extension_parent=a.quality_extension_parent)
    print(json.dumps(result,indent=2))
