"""Fresh TRAIN-only semantic recipes for the existing local native ABI."""
from collections import Counter
import math

import numpy as np

from . import vm


RECIPE="stage1-native-quality-extension-v1"
TARGETS={"spell":400,"vm":320,"sha":128,"composition":240}
DAGS={"calc.add->echo":"train","calc.add->calc.add":"train",
      "calc.mul->echo":"train","calc.mul->calc.mul":"train"}
VM_VARIANTS=("square","min","max","mod","product","countdown","fibonacci")
NATIVE_COMPOSITIONS=("add_echo","mul_echo","add_add","mul_mul")
VM_FIB_TRAIN=(*range(1,14),*range(20,30))
VM_SUM_TRAIN=(*range(1,14),*range(20,33))
WORDS=("amber","apple","atlas","bamboo","banana","basket","bridge","bubble","cactus","camera",
       "candle","circle","cloud","cocoa","coffee","daisy","delta","dinner","dove","eagle",
       "ember","forest","garden","ginger","grape","harbor","honey","jacket","jungle","kitten",
       "lemon","letter","maple","meadow","needle","orange","otter","paper","pepper","quartz",
       "rabbit","river","saddle","shadow","silver","summer","table","tiger","valley","velvet",
       "walnut","window","willow","yarrow","yellow","zebra","zipper")


def vm_program(variant,args):
    """Public task answer comes from arithmetic independent of the VM program."""
    a=args[0]
    if variant=="square":
        return vm.two("a",a)+[("mul","a","a")],a*a
    if variant=="factorial":
        # A is the returned value; C counts down instead of B, with JGT.
        return vm.two("c",a)+[("set","a",1),("mul","a","c"),("sub","c",1),("jgt","c",3)],math.factorial(a)
    if variant=="fibonacci":
        # Keep A as output, count in D and rotate the other temporary registers.
        rename={"a":"a","b":"d","c":"b","d":"c"}
        program=[(op,rename[x] if isinstance(x,str) else x,rename[y] if isinstance(y,str) else y)
                 for op,x,y in vm.PROGRAMS["fib"](a)]
        x,y=0,1
        for _ in range(a):
            x,y=y,x+y
        return program,x
    if variant=="countdown":
        # Sum n,n-1,..,1; explicit signed branch rather than the existing JNZ template.
        return vm.two("b",a)+[("add","a","b"),("sub","b",1),("jgt","b",2)],a*(a+1)//2
    b=args[1]
    p=vm.two("a",a)+vm.two("b",b)
    if variant=="mod":
        return p+[("mod","a","b")],a%b
    if variant=="product":
        return p+[("mul","a","b")],a*b
    if variant in ("min","max"):
        return p+[("set","c","a"),("sub","c","b"),
                  ("jlt" if variant=="min" else "jgt","c",8),("set","a","b")],(min if variant=="min" else max)(a,b)
    raise ValueError("unknown quality VM task")


def vm_case(f,variant,args):
    from .native_cases import Call,Case
    lay=f.d.ts.get("vm").lay
    program,value=vm_program(variant,args)
    actual,forced=vm.run(lay,program,max_steps=200)
    if actual!=value or len(forced)>900:
        raise ValueError("quality VM task exceeds proved arithmetic or trace bounds")
    question={
        "factorial":f"Use a traced integer VM loop to compute the factorial of {args[0]}.",
        "fibonacci":f"Return Fibonacci number {args[0]} using a traced integer VM, with F(0)=0 and F(1)=1.",
        "square":f"Use the traced integer VM to square {args[0]}.",
        "min":f"Run a traced integer comparison in the VM and return the smaller of {args[0]} and {args[-1]}.",
        "max":f"Run a traced integer comparison in the VM and return the larger of {args[0]} and {args[-1]}.",
        "mod":f"Using the traced integer VM, what remainder does {args[0]} leave when divided by {args[-1]}?",
        "product":f"Multiply {args[0]} by {args[-1]} using the traced integer VM.",
        "countdown":f"Using a traced integer VM loop, add the integers from {args[0]} down to one.",
    }[variant]
    return Case("vm.quality_"+variant,question,f"The result is {value}.",
                [Call("vm",lay.program(program),"tokens",forced)],dict(variant=variant,args=list(args)))


def sha_payloads(seed):
    rng=np.random.default_rng(seed)
    # Include every byte even if the bounded random continuation would miss
    # some, and distribute it across message positions (not only byte zero).
    permutation=rng.permutation(256).astype(np.uint8)
    for i in range(32):
        size=8+int((i*11)%48)
        raw=rng.integers(0,256,size,dtype=np.uint8)
        raw[rng.choice(size,8,replace=False)]=permutation[8*i:8*i+8]
        yield raw.tobytes()
    for i in range(10_000):
        size=1+i%55
        yield rng.integers(0,256,size,dtype=np.uint8).tobytes()


def stream(f,family,seed):
    """Balanced variant cycle. Full source/circuit verification happens downstream."""
    rng=np.random.default_rng(seed)
    if family=="sha":
        for payload in sha_payloads(seed):
            yield f.sha(payload)
        return
    if family=="vm":
        # Exactly six new program traces, same six underlying TRAIN values.
        # No claim of six new semantic arguments or extension to held-out n7..9.
        for n in range(1,7):
            yield vm_case(f,"factorial",(n,))
    for i in range(25_000):
        if family=="spell":
            ops=("spell","rev","len","count","at")
            op=ops[i%len(ops)]
            repeat=i//len(ops)
            size=2+repeat%7
            w=[chr(97+int(x)) for x in rng.integers(0,26,size)]
            w[0]=chr(97+repeat%26)
            w[-1]=chr(97+(repeat*7+3)%26)
            # Deliberately vary target and non-target counts and valid positions.
            if repeat%4==0:
                w=list(WORDS[(repeat//4+(i%len(ops))*13)%len(WORDS)])
                size=len(w)
            if op=="count":
                arg=chr(97+(repeat*5+11)%26)
                if repeat%2:w[repeat%size]=arg
                if repeat%4==3:w[(repeat+1)%size]=arg
            elif op=="at":
                arg=size+1 if repeat%11==0 else 1+repeat%size
            else:
                arg=None
            yield f.spell(op,"".join(w),arg)
        elif family=="vm":
            variant=VM_VARIANTS[i%len(VM_VARIANTS)]
            if variant=="square":
                args=(int(rng.integers(1,100)),)
            elif variant in ("countdown","fibonacci"):
                # Same mathematical task as the frozen SUM; do not train its
                # held-out arguments 14..19 under a different machine template.
                args=(int(rng.choice(VM_FIB_TRAIN if variant=="fibonacci" else VM_SUM_TRAIN)),)
            else:
                args=tuple(map(int,rng.integers(1,100,2)))
            yield vm_case(f,variant,args)
        elif family=="composition":
            op=NATIVE_COMPOSITIONS[i%len(NATIVE_COMPOSITIONS)]
            first,second=op.split("_")
            a,b,c=map(int,rng.integers(1,100,3))
            if second=="echo":
                yield f.calc(first,a,b,echo=True)
            else:
                yield f.chained_calc(first,second,a,b,c)
        else:
            raise ValueError("unknown quality native recipe family")


def coverage(records):
    out=Counter()
    lengths=Counter()
    bytes_=set()
    first={}; last={}
    machine=Counter()
    words=set()
    for r in records:
        family=r["family"]
        out[family]+=1
        if family.startswith("spell."):
            w=r["arguments"]["word"]; words.add(w)
            first.setdefault(family,set()).add(w[0])
            last.setdefault(family,set()).add(w[-1])
        if family.startswith("vm.quality_"):
            args=r["arguments"]
            program,_=vm_program(args["variant"],args["args"])
            machine.update(o for o,_,_ in program)
        if family=="sha.sha256":
            payload=bytes.fromhex(r["arguments"]["payload_hex"])
            bytes_.update(payload)
            lengths[len(payload)]+=1
    return dict(per_variant=dict(out),sha_lengths=dict(lengths),sha_positive_bytes=len(bytes_),
                spell_unique_words=len(words),spell_first_letters={op:len(v) for op,v in first.items()},
                spell_suffix_letters={op:len(v) for op,v in last.items()},vm_opcode_labels=dict(machine))


def interleaved(factory, seed, accepted):
    streams={g:iter(stream(factory,g,seed+7919*i)) for i,g in enumerate(TARGETS)}
    while True:
        pending=[g for g in TARGETS if accepted[g]<TARGETS[g]]
        if not pending:
            return
        for g in pending:
            try:
                case=next(streams[g])
            except StopIteration as error:
                raise ValueError("exhausted bounded quality recipe: "+g) from error
            yield g,case


def verify_coverage(result, counts):
    if dict(counts)!=TARGETS or result["sha_positive_bytes"]!=256:
        raise ValueError("accepted quality recipe failed group or all-byte coverage")
    if not all(result["per_variant"].get("vm.quality_"+v,0)>0 for v in (*VM_VARIANTS,"factorial")):
        raise ValueError("quality VM template missing")
    if (len(result["spell_first_letters"])!=5 or len(result["spell_suffix_letters"])!=5 or
        min(result["spell_first_letters"].values())<18 or min(result["spell_suffix_letters"].values())<18 or
        not all(result["vm_opcode_labels"].get(op,0)>0 for op in ("jlt","jgt","mul","mod"))):
        raise ValueError("quality spelling or VM opcode coverage fell short")
    if not all(result["per_variant"].get(d,0)>0 for d in DAGS):
        raise ValueError("quality composition DAG missing")


def parent_exclusions(path):
    """Authenticate all frozen task/leaf IDs; extract exact heldout prompt phrases only."""
    import json
    from pathlib import Path
    from .native import file_sha256

    root=Path(path)
    manifest_pin="50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff"
    manifest=root/"manifest.json"
    if file_sha256(manifest)!=manifest_pin or (root/"SEALED.sha256").read_text().strip()!=manifest_pin:
        raise ValueError("quality extension parent is not the frozen 3,200-document corpus")
    m=json.loads(manifest.read_bytes())
    inv=root/"verified_records/inventory.tsv"
    docs=root/"documents.jsonl"
    expected={"verified_records/inventory.tsv":m["provenance"]["verified_record_inventory_sha256"],
              "documents.jsonl":m["provenance"]["documents_sha256"]}
    for k,h in expected.items():
        if file_sha256(root/k)!=h:
            raise ValueError("quality extension source changed: "+k)
    items=dict(line.split("\t") for line in inv.read_text().splitlines())
    for k in ("index.npy","questions.npy"):
        expected["verified_records/"+k]=items[k]
        if file_sha256(root/"verified_records"/k)!=items[k]:
            raise ValueError("quality extension prompt identity changed: "+k)
    ix=np.load(root/"verified_records/index.npy",mmap_mode="r",allow_pickle=False)
    q=np.load(root/"verified_records/questions.npy",mmap_mode="r",allow_pickle=False)
    if ix.shape!=(3200,5) or q.ndim!=1:
        raise ValueError("frozen task span inventory differs")
    documents=[]; args=[]; leaves=set(); heldout=[]
    with docs.open() as lines:
        for i,line in enumerate(lines):
            d=json.loads(line)
            split,start,n,_,_=map(int,ix[i])
            if d["split"]!=("train","valid","test")[split] or not 0<=start<start+n<=len(q):
                raise ValueError("frozen parent prompt span differs")
            documents.append(d["document_sha256"])
            args.append(d["provenance"]["argument_sha256"])
            leaves.update(d["provenance"]["leaf_argument_sha256s"])
            if split:
                heldout.append(q[start:start+n].tolist())
    if len(set(documents))!=3200 or len(heldout)!=200:
        raise ValueError("quality extension requires all frozen TRAIN/VALID/TEST exclusions")
    return dict(pins={"manifest.json":manifest_pin,**expected},documents=documents,
                arguments=args,leaves=sorted(leaves),heldout_question_tokens=heldout)
