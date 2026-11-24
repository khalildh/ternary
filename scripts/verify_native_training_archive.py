"""CPU full-archive verification; requires the owner's separate heavy-read lease."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crowd import agent_package as P
from scripts.local_native_archive import pinned_json
from tfs import native_training_archive as A

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request');parser.add_argument('expected_request_sha256');parser.add_argument('out')
    args=parser.parse_args();out=Path(args.out)
    P._require(not out.exists() and not out.is_symlink(),'fresh outer-verification output required')
    q=pinned_json(args.request,args.expected_request_sha256)
    P._require(q['format']=='tern-native-current-archive-qualification-request-v1','unsupported qualification request')
    P._disjoint(q['package'],out)
    result=A.verified_model_inputs(q['package'],q['package_id'],max_package_bytes=q['max_package_bytes'])
    result.update(qualification_request_sha256=args.expected_request_sha256,
        model_executed=False,compiler_executed=False,GPU_executed=False)
    A._write(out,result)
    print(result['current_manifest_sha256'],flush=True)
