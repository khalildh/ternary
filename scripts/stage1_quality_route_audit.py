"""Compare actual B1 routed trainer receipts against a sealed continuation tape."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROUTE=re.compile(r"^route ([1-9][0-9]*) \[([0-9]+)\] \[([0-9]+)\] (ar|diffusion) ([0-9]+)$")


def compare(path,tape,stop):
    count=0
    with path.open() as lines:
        for line in lines:
            if not line.startswith("route "):
                continue
            m=ROUTE.fullmatch(line.rstrip("\n"))
            if m is None:
                raise ValueError("unexpected native route line")
            step,source,start,mode,targets=m.groups()
            if count>=stop:
                raise ValueError("unexpected native step beyond selected gate")
            exp_step,exp_source,_,exp_start,exp_diff,exp_targets=tape[count]
            actual=int(step),int(source),int(start),mode=="diffusion",int(targets)
            if actual!=(exp_step,exp_source,exp_start,bool(exp_diff),exp_targets):
                raise ValueError(f"native route disagrees with frozen plan at step {step}: {actual}")
            count+=1
    if count!=stop:
        raise ValueError(f"native route evidence incomplete: {count}/{stop}")
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("log",type=Path)
    p.add_argument("steps",type=int,choices=[1024,2048])
    a=p.parse_args()
    manifest=(a.plan/"manifest.json").read_bytes()
    pin=hashlib.sha256(manifest).hexdigest()
    if (a.plan/"SEALED.sha256").read_text().strip()!=pin:
        raise ValueError("continuation plan seal differs")
    source=(a.plan/"route_reference.json").read_bytes()
    if hashlib.sha256(source).hexdigest()!=json.loads(manifest)["route_reference_sha256"]:
        raise ValueError("continuation route reference differs")
    print(json.dumps(dict(continuation_plan_sha256=pin,verified_steps=compare(a.log,json.loads(source),a.steps))))


if __name__=="__main__":
    main()
