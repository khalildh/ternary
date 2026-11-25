"""Stage an isolated canonical FS64 profile beside a prepared full checkpoint.

No model weights are loaded or modified. This re-exports only the explicitly
versioned FS source/ABI and freezes shared tokenizer bytes for native replay.
"""
import argparse
import hashlib
import json
from pathlib import Path

from grow import core as G
from tfs import tools as TL
from tfs.skill_control import compile_fs_profile


def prepare(step,out,*,capacity=1024,payload_limit=512):
    step,out=Path(step).resolve(),Path(out).resolve()
    if out == step or step in out.parents:
        raise ValueError('canonical profile must be outside the immutable checkpoint')
    metadata_file=step/'tools.json'
    metadata=json.loads(metadata_file.read_text())
    source=next((row for row in metadata['tools'] if row['kind']=='fs'),None)
    if source is None or source['S'] != 139:
        raise ValueError('prepared checkpoint lacks the pinned139-token FS block')
    tokenizer=G.run_file(str(step),'tokenizer.json')
    if tokenizer is None:
        raise ValueError('prepared checkpoint tokenizer is unavailable')
    if out.exists() and any(out.iterdir()):
        raise ValueError('use an empty output directory for an explicitly versioned profile')
    out.mkdir(parents=True,exist_ok=True)
    tool=TL.FsTool(source['lo'],metadata['V'],path_slots=64)
    directory=out/'source'
    tool.export(directory)
    tool.load(directory)
    component=next(i for i,row in enumerate(metadata['tools']) if row['kind']=='fs')
    result=compile_fs_profile(tool,out,tokenizer,base_vocabulary=metadata['v0'],capability_id=0,
                             component_id=component,capacity=capacity,payload_limit=payload_limit)
    result.update(source_checkpoint=str(step),source_tools_sha256=hashlib.sha256(metadata_file.read_bytes()).hexdigest(),
                  source_components=len(metadata['tools']),model_weights_modified=False,
                  proof_status='native runtime replay and full-model integration pending')
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step')
    parser.add_argument('out')
    parser.add_argument('--capacity',type=int,default=1024)
    parser.add_argument('--payload-limit',type=int,default=512)
    args=parser.parse_args()
    print(json.dumps(prepare(args.step,args.out,capacity=args.capacity,payload_limit=args.payload_limit),indent=2))


if __name__=='__main__':
    main()
