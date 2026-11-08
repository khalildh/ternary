"""One explicitly leased GPU probe through the verified eight-argument launcher.

Compile first under a separate CPU lease, then supply the independently pinned
binary SHA. This command executes a model and must not run during metadata work.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crowd import agent_package as P
from scripts.local_native_archive import pinned_json
from tfs import native_training_archive as A
from tfs import native_training_launcher as L


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request');parser.add_argument('expected_request_sha256')
    parser.add_argument('expected_binary_sha256');parser.add_argument('out_prefix');parser.add_argument('receipt')
    parser.add_argument('--execute',action='store_true',required=True)
    args=parser.parse_args();receipt=Path(args.receipt)
    for path in (receipt,receipt.with_suffix('.stdout.log'),receipt.with_suffix('.stderr.log')):
        P._require(not path.exists() and not path.is_symlink(),'fresh qualification receipt/logs required')
    q=pinned_json(args.request,args.expected_request_sha256)
    P._require(q['format']=='tern-native-current-archive-qualification-request-v1','unsupported qualification request')
    for path in (receipt,receipt.with_suffix('.stdout.log'),receipt.with_suffix('.stderr.log')):
        P._disjoint(q['package'],path)
    root=Path(__file__).resolve().parents[1]
    for name,pin in q['source_pins'].items():
        P._relative(name);P._require(P.J.file_sha(root/name)==pin,'native entry-point source changed')
    result=L.run_generation(q['package'],q['package_id'],opted_in=args.execute,timeout=60,
        binary=q['binary'],expected_binary_sha256=args.expected_binary_sha256,
        prefixes=q['prefixes'],lengths=q['lengths'],expected_input_pins=q['input_pins'],
        case=q['case'],out=args.out_prefix,budget=q['budget'],max_package_bytes=q['max_package_bytes'])
    receipt.parent.mkdir(parents=True,exist_ok=True)
    stdout=result.pop('stdout');stderr=result.pop('stderr')
    receipt.with_suffix('.stdout.log').write_text(stdout);receipt.with_suffix('.stderr.log').write_text(stderr)
    result.update(scope='One fixed VALID-prefix entry-point/load/forward probe; no broad quality gate',
        qualification_request_sha256=args.expected_request_sha256,model_output=str(Path(args.out_prefix).resolve()),
        gpu_log_review_required=True)
    A._write(receipt,result)
    print(result['current_package_id'],flush=True)
