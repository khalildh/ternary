"""Tiny job-contract fixtures. No executable, compiler, model, or GPU runs."""
import copy
import json
import shutil
import subprocess

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_mixed_contract as C
from crowd import agent_mixed_data as D
from crowd import agent_mixed_jobs as W
from crowd import agent_mixed_package as M
from tfs import ordinary_k0 as O
from test_agent_mixed_package import inputs  # noqa: F401
from test_agent_mixed_contract import mixed, pinned  # noqa: F401
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


@pytest.fixture
def job_case(inputs,tmp_path):
    source,options=inputs
    (source/"E.tset.txt").write_text("egamma=0.0005\netau=0.05\nefrac=5\nelr=0\n")
    profile=json.loads((source/"dataset.profile.json").read_text())
    profile["tokenizer_sha256"]=P.J.file_sha(source/"tokenizer.json")
    pinned(source/"dataset.profile.json",profile,"dataset.profile.pin")
    decoder=D.source_decoder(source)
    logical=json.loads((source/"schedule.json").read_text())
    data=tmp_path/"job-data";data.mkdir();locations=[]
    for entry in logical["buckets"]:
        rel="buckets/"+entry["id"];path=data/rel;path.mkdir(parents=True)
        locations.append(dict(id=entry["id"],path=rel))
        n,k,s=entry["N"],entry["K"],entry["S"]
        tok=np.tile(np.arange(n,dtype=np.int64),(s,1))
        tgt=np.tile(np.arange(1,n+1,dtype=np.int64),(s,k+1,1));tgt[:,:,0]=-1
        np.save(path/"tokens.npy",tok);np.save(path/"targets.npy",tgt)
        if entry["class"]=="actor_phase":
            np.save(path/"ledger.npy",np.zeros((s,n,4),np.int32));np.save(path/"initial_z.npy",np.zeros((s,4),np.int32))
            meta=dict(version=2,kind="actor-authorized-phase-bucket",split="train",N=n,K=k,S=s,D=4,
                authorization_captured=True,source_profile_hidden_parity=True,full_other_buffer_parity=True,decoder_profile=decoder)
            (path/"phase_manifest.json").write_bytes(P.canonical(meta))
            (path/"phase_metadata.jsonl").write_text('{"synthetic_numeric_fixture_only":true}\n'*s)
        else:
            meta=dict(version=1,kind="ordinary-zero-state-sft-bucket",split="train",N=n,K=0,S=s,D=4,V=8,
                **{"class":entry["class"]},state_encoding="implicit_zero",source_sha256="f"*64,
                certified_zero_history=True,successful_latent_steps=0,latent_think_id=profile["latent_think_id"],
                decoder_profile=decoder,**{key:profile[key] for key in O.FIVE})
            (path/"sft_manifest.json").write_bytes(P.canonical(meta))
            rows=[dict(index=i,document_id=f"fixture-{i}",document_sha256="a"*64,span=[0,n+1],
                origin=["prompt"]+["policy"]*(n-1),mask=[0]+[1]*(n-1),successful_latent_steps=0,initial_state="zero")
                for i in range(s)]
            (path/"sft_metadata.jsonl").write_bytes(b"".join(P.canonical(row)+b"\n" for row in rows))
            (path/"producer_windows.jsonl").write_text('{"fixture":true}\n')
        entry["pin"]=O.content_pin(path,entry["class"],entry["state_encoding"])
        (path/"bucket.pin").write_text(entry["pin"]+"\n")
    pinned(source/"schedule.json",logical,"schedule.pin")
    logical_pin=(source/"schedule.pin").read_text().strip()
    historical=json.loads((source/"schedule.mapping.json").read_text());historical["logical_schedule_sha256"]=logical_pin
    pinned(source/"schedule.mapping.json",historical,"schedule.mapping.pin")
    (data/D.LOGICAL).write_bytes((source/"schedule.json").read_bytes())
    (data/D.PROFILE).write_bytes((source/"dataset.profile.json").read_bytes())
    (data/D.MAPPING).write_bytes(P.canonical(dict(version=1,kind="exact-phase-physical-mapping",
        logical_schedule_sha256=logical_pin,buckets=locations)))
    trainer=tmp_path/"trainer.fixture";trainer.write_bytes(b"fixture bytes, not an executable")
    options["replay_pins"]["mixed_trainer_sha256"]=P.J.file_sha(trainer)
    options["expected_source_inventory_sha256"]=P.digest(P._files(source))
    options["protected_source_files"]=C.describe_checkpoint(source)["unclassified_source_files"]
    package=tmp_path/"source-package";manifest=M.create_source_package(source,package,**options)
    description=D.inspect_inputs(data,manifest,expected_decoder=decoder)
    receipt=dict(evidence_class="fixture",source_package_id=manifest["package_id"],
        source_profile_sha256=P.digest(dict(profile=manifest["profile"],capabilities=manifest["capabilities"])),
        inputs_sha256=description["inventory_sha256"],verifier_sha256="c"*64)
    opts=dict(expected_package_id=manifest["package_id"],steps=2,trainer=trainer,receipt=receipt,
        receipt_verifier=lambda _pkg,_data,r:r==receipt,expected_receipt_verifier_sha256="c"*64,opted_in=True)
    job=W.make_job(package,data,**opts)
    return package,data,trainer,manifest,opts,job


def validate(case, job=None, **kwargs):
    package,data,_,manifest,_,original=case
    args=dict(expected_job_sha256=original["job_sha256"],current_package_id=manifest["package_id"],opted_in=True)
    args.update(kwargs)
    return W.validate_job(original if job is None else job,package,data,**args)


def test_exact_job_relocates_data_and_retains_current_counters(job_case,tmp_path):
    package,data,_,manifest,_,job=job_case
    before=(P._files(package),P._files(data))
    assert validate(job_case)==manifest
    assert job["source_state_inventory_sha256"]==P.digest(before[0])
    assert job["source_state_inventory_sha256"]!=manifest["source_inventory_sha256"]
    assert job["source_continuation"]["global_steps"]==5 and job["source_continuation"]["latent_u_steps"]==2
    assert job["source_continuation"]["embedding_u_steps"]==9
    assert job["receipt"]["evidence_class"]=="fixture" and not job["inputs"]["producer_authorization_verified"]
    assert not job["browser_profile_verified"] and not job["quality_promotion"]
    args=W.training_args(job,package,data,tmp_path/"out")
    assert args[:6]==["latent-mixed-experimental",str(package),str(data/D.LOGICAL),str(data/D.MAPPING),str(tmp_path/"out"),"2"]
    assert all(x in args for x in ("enable_mixed=1","from_opt=1","etrit=1","base_seed=7","seed=0","lr=268435"))
    assert "source_inventory_sha256="+job["source_state_inventory_sha256"] in args
    assert not any(x.startswith(("transition=","egamma=","resume_dir=")) for x in args)
    assert before==(P._files(package),P._files(data))


@pytest.mark.parametrize("fault",["opt-out","untrusted","integer-verdict","wrong-verifier","wrong-trainer",
    "receipt-scope","source-stale","steps-bool","steps-over","input-budget"])
def test_job_creation_does_not_promote_declarations_into_trust(job_case,tmp_path,fault):
    package,data,_,_,opts,_=job_case;opts=copy.deepcopy(opts)
    if fault=="opt-out":opts["opted_in"]=False
    elif fault=="untrusted":opts["receipt_verifier"]=None
    elif fault=="integer-verdict":opts["receipt_verifier"]=lambda *_:1
    elif fault=="wrong-verifier":opts["expected_receipt_verifier_sha256"]="f"*64
    elif fault=="wrong-trainer":
        path=tmp_path/"different-trainer";path.write_bytes(b"wrong");opts["trainer"]=path
    elif fault=="receipt-scope":opts["receipt"]["source_package_id"]="f"*64
    elif fault=="source-stale":opts["expected_package_id"]="f"*64
    elif fault=="steps-bool":opts["steps"]=True
    elif fault=="steps-over":opts["steps"]=101
    else:opts["max_input_bytes"]=1
    with pytest.raises(ValueError):W.make_job(package,data,**opts)


def test_verifier_mutations_do_not_change_accepted_job(job_case):
    package,data,_,_,opts,original=job_case;opts=copy.deepcopy(opts)
    def verifier(pkg,description,receipt):
        pkg["continuation"]["global_steps"]=99
        description["producer_authorization_verified"]=True
        receipt["evidence_class"]="native-certified-data"
        return True
    opts["receipt_verifier"]=verifier
    assert W.make_job(package,data,**opts)==original


@pytest.mark.parametrize("fault",["ordinary-mask","ordinary-THINK","ordinary-dense","actor-missing-witness",
    "actor-sidecar","actor-shape","mapping-alias","logical-bytes","profile-bytes","aux-tamper","extra-file"])
def test_input_change_invalidates_native_job(job_case,fault):
    _,data,_,_,_,_=job_case
    language=data/"buckets/bucket-0";actor=data/"buckets/bucket-2"
    if fault=="ordinary-mask":
        p=language/"sft_metadata.jsonl";rows=[json.loads(line) for line in p.read_text().splitlines()]
        rows[0]["mask"][0]=1;p.write_bytes(b"".join(P.canonical(row)+b"\n" for row in rows))
    elif fault=="ordinary-THINK":
        p=language/"tokens.npy";arr=np.load(p);arr[0,0]=7;np.save(p,arr)
    elif fault=="ordinary-dense":np.save(language/"initial_z.npy",np.zeros((2,4),np.int32))
    elif fault=="actor-missing-witness":(actor/"phase_metadata.jsonl").unlink()
    elif fault=="actor-sidecar":(actor/"sft_metadata.jsonl").write_text('{}\n')
    elif fault=="actor-shape":np.save(actor/"ledger.npy",np.zeros((2,2,5),np.int32))
    elif fault=="mapping-alias":
        p=data/D.MAPPING;m=json.loads(p.read_text());m["buckets"][1]["path"]=m["buckets"][0]["path"];p.write_bytes(P.canonical(m))
    elif fault=="logical-bytes":
        with (data/D.LOGICAL).open("ab") as f:f.write(b" ")
    elif fault=="profile-bytes":
        with (data/D.PROFILE).open("ab") as f:f.write(b" ")
    elif fault=="aux-tamper":(language/"producer_windows.jsonl").write_text('{"fixture":"changed"}\n')
    else:(data/"undeclared").write_text('unknown')
    with pytest.raises((ValueError,FileNotFoundError)):validate(job_case)


def test_capture_tokenizer_has_to_match_learner_file_pin(job_case):
    package,data,_,manifest,_,_=job_case
    wrong=copy.deepcopy(manifest);wrong["files"]["tokenizer.json"]["sha256"]="f"*64
    with pytest.raises(ValueError,match="capture tokenizer"):
        D.inspect_inputs(data,wrong,expected_decoder=D.source_decoder(package))


def test_stale_raw_manifest_bytes_invalidate_job_even_if_semantic_id_matches(job_case):
    package,_,_,manifest,_,_=job_case
    with (package/P.MANIFEST).open("ab") as f:f.write(b" ")
    assert M.check_source_package(package,manifest["package_id"])==manifest
    with pytest.raises(ValueError,match="continuation/bytes"):
        validate(job_case)


@pytest.mark.parametrize("fault,message",[("missing-settings","saved embedding optimizer settings"),
    ("other-trit","non-embedding trit rules"),("nontrit-E","implicit E ternarization")])
def test_valid_source_container_is_not_authority_to_change_optimizer_representation(job_case,inputs,tmp_path,fault,message):
    source,options=inputs;_,data,_,_,opts,_=job_case
    if fault=="missing-settings":(source/"E.tset.txt").unlink()
    elif fault=="other-trit":np.save(source/"C.tst.npy",np.zeros(7,np.int64))
    else:
        path=source/"E.npy";value=np.load(path);value[0,0]=1;np.save(path,value)
    options["expected_source_inventory_sha256"]=P.digest(P._files(source))
    options["protected_source_files"]=C.describe_checkpoint(source)["unclassified_source_files"]
    changed=tmp_path/"changed-package";manifest=M.create_source_package(source,changed,**options)
    opts={**opts,"expected_package_id":manifest["package_id"]}
    with pytest.raises(ValueError,match=message):W.make_job(changed,data,**opts)


def test_native_gpu_disabled_and_mutated_binary_do_not_start_a_process(job_case,tmp_path,monkeypatch):
    package,data,trainer,manifest,_,job=job_case
    monkeypatch.setenv("TERN_NO_GPU","1")
    monkeypatch.setattr(W.subprocess,"run",lambda *_a,**_kw:pytest.fail('no process may launch'))
    out=tmp_path/"never-started"
    args=dict(trainer=trainer,expected_job_sha256=job["job_sha256"],current_package_id=manifest["package_id"],opted_in=True)
    with pytest.raises(ValueError,match="GPU execution unavailable"):
        W.execute_native(job,package,data,out,**args)
    trainer.write_bytes(b"replaced fixture executable")
    with pytest.raises(ValueError,match="executable changed"):
        W.execute_native(job,package,data,out,device="cpu",**args)
    assert not out.exists()


def test_browser_compatible_argument_serialization_matches_native_without_starting_a_trainer(job_case):
    node=shutil.which("node")
    if not node:pytest.skip("Node unavailable for JavaScript serialization parity")
    job=job_case[-1];dirs=dict(state="/state",inputs="/inputs",out="/candidate")
    script="""
const A=require('./crowd/static/agent_mixed_job_args.js');
const x=JSON.parse(require('fs').readFileSync(0,'utf8'));
const args=A.trainingArgs(x.job,x.dirs);
let oldRejected=false, wrongSeedRejected=false;
try { A.trainingArgs({...x.job,executor_profile:'native-exact-bucket-continuation-v1'},x.dirs); }
catch { oldRejected=true; }
try { A.trainingArgs({...x.job,source_profile:{...x.job.source_profile,seeds_i64_decimal:['0','9223372036854775808']}},x.dirs); }
catch { wrongSeedRejected=true; }
console.log(JSON.stringify({args,oldRejected,wrongSeedRejected}));
"""
    result=subprocess.run([node,"-e",script],cwd=P.J.ROOT,input=json.dumps(dict(job=job,dirs=dirs)),
                          capture_output=True,text=True,check=True,timeout=5)
    evidence=json.loads(result.stdout)
    assert evidence["args"]==W.training_args(job,dirs["state"],dirs["inputs"],dirs["out"])
    assert evidence["oldRejected"] and evidence["wrongSeedRejected"]
