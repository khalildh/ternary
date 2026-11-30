"""Run a local pure-issuance training round. Requires numpy, cryptography, and optdigits.zip."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

ROOT = Path(__file__).resolve().parent
ARCHIVE = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
PROFILE = {"dataset": ARCHIVE, "evaluator": "nearest-integer-centre-v1",
           "baseline": "best-of-one-centroid-and-four-unrefined-class-exemplars",
           "metric": "number-correct-on-all-1797-public-test-images",
           "units_per_extra_correct": 5, "max_centres": 40, "recipe": "six-lloyd-updates-v1"}
ALIAS = {**PROFILE, "alias": "renamed objective"}
POLICY = {"epoch": 1, "budget": 1000, "target": 10, "bits": 8, "domain": "local-demo-1"}

def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()

def key(label):
    # Public deterministic fixture keys. Never use these for funds.
    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(label.encode()).digest())

def signed(secret, payload):
    return {"owner": secret.public_key().public_bytes_raw().hex(), "payload": payload,
            "signature": secret.sign(encode(payload)).hex()}

def authenticate(message):
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(message["owner"])).verify(
        bytes.fromhex(message["signature"]), encode(message["payload"]))

def ticket(secret):
    owner = secret.public_key().public_bytes_raw().hex()
    nonce = 0
    while True:
        payload = {"policy": POLICY, "miner": owner, "nonce": nonce}
        if int(digest(payload),16) < 2 ** (256 - POLICY["bits"]):
            return signed(secret,payload)
        nonce += 1

def make_ballots(friendly, total=10):
    ballot_list = []
    for index in range(total):
        secret = key(f"miner-{index}")
        proof = ticket(secret)
        profile = digest(PROFILE if index < friendly else ALIAS)
        ballot = signed(secret, {"ticket": digest(proof["payload"]), "approve": [profile], "fund": profile})
        ballot_list.append([proof, ballot])
    return ballot_list

def budgets(ballots):
    credited, approvals, allocations = set(), Counter(), Counter()
    for proof, vote in ballots:
        authenticate(proof)
        authenticate(vote)
        work, ballot = proof["payload"], vote["payload"]
        tid = digest(work)
        if (work["policy"] != POLICY or proof["owner"] != work["miner"] or vote["owner"] != proof["owner"]
                or tid != ballot["ticket"] or tid in credited or int(tid,16) >= 2**(256-POLICY["bits"])):
            raise ValueError("invalid or duplicate work")
        credited.add(tid)
        approvals.update(set(ballot["approve"]))
        allocations[ballot["fund"]] += 1
    denominator = max(len(credited), POLICY["target"])
    return {track: POLICY["budget"]*count//denominator for track,count in allocations.items()
            if approvals[track]*3 >= 2*denominator}

def data():
    raw = (ROOT/"optdigits.zip").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("data commitment mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return tuple(np.loadtxt(io.BytesIO(archive.read("optdigits."+part)),dtype=np.int32,delimiter=",")
                     for part in ("tra","tes"))

def distances(x, centres):
    return (x*x).sum(1)[:,None] + (centres*centres).sum(1)[None,:] - 2*(x@centres.T)

def train(rows, count, iterations):
    centres = []
    for digit in range(10):
        x = rows[rows[:,-1]==digit,:-1]
        c = x[np.arange(count)*len(x)//count].copy()
        for _ in range(iterations):
            group = distances(x,c).argmin(1)
            for j in range(count):
                points = x[group==j]
                if len(points):
                    c[j] = (points.sum(0) + len(points)//2)//len(points)
        centres.extend(c.tolist())
    return centres

def score(rows, centres):
    pred = distances(rows[:,:-1], np.asarray(centres,dtype=np.int32)).argmin(1)//(len(centres)//10)
    return int(np.sum(pred==rows[:,-1]))

def verify(transcript, train_rows, test_rows, finalized_header):
    # Nodes agree on an ordered work set and pre-output assignment outside this demo.
    if digest([transcript["ballots"],transcript["reservation"]]) != finalized_header:
        raise ValueError("wrong finalized assignment")
    reservation = transcript["reservation"]
    authenticate(reservation)
    if reservation["payload"] != {"track":digest(PROFILE),"snapshot":digest(transcript["ballots"])}:
        raise ValueError("invalid reservation")
    funds = budgets(transcript["ballots"])
    receipt = transcript["receipt"]
    authenticate(receipt)
    if receipt["owner"] != reservation["owner"]:
        raise ValueError("provider did not hold this assignment")
    p = receipt["payload"]
    track = digest(PROFILE)
    if track not in funds or p["track"] != track or p["snapshot"] != digest(transcript["ballots"]):
        raise ValueError("assignment not authorized")
    # Each node recomputes the weights, both baselines, the score and provider entitlement.
    centres = train(train_rows,4,6)
    if p["weights"] != digest(centres) or transcript["weights"] != centres:
        raise ValueError("replay failed")
    references = [score(test_rows,train(train_rows,1,1)),score(test_rows,train(train_rows,4,0))]
    correct = score(test_rows,centres)
    reward = min(funds[track], max(0, correct-max(references))*PROFILE["units_per_extra_correct"])
    computation = digest([ARCHIVE,"four-class-centres-six-iterations-v1"])
    return {"computation":computation,"provider":receipt["owner"],"weight_hash":p["weights"],
            "baselines":references,"correct":correct,"reward":reward,"allocations":funds}

def settle(state, result):
    # One verified claim over this fixed epoch. Network order and persistence assumed.
    if result["computation"] in state:
        return 0
    state[result["computation"]] = result["reward"]
    return result["reward"]

def main():
    tr, te = data()
    ballots = make_ballots(7)
    provider = key("trainer")
    reservation = signed(provider, {"track":digest(PROFILE),"snapshot":digest(ballots)})
    header = digest([ballots,reservation])
    start = time.perf_counter()
    weights = train(tr,4,6)
    train_ms = (time.perf_counter()-start)*1000
    payload = {"track":digest(PROFILE),"snapshot":digest(ballots),"weights":digest(weights)}
    trace = {"reservation":reservation,"ballots":ballots,"weights":weights,"receipt":signed(provider,payload)}
    timings = []
    for _ in range(7):
        start = time.perf_counter()
        result = verify(json.loads(encode(trace)),tr,te,header)
        timings.append((time.perf_counter()-start)*1000)
    state = {}
    assert settle(state,result)>0
    assert settle(state,verify(trace,tr,te,header))==0
    # Even a second valid assignment for identical work cannot reopen payment.
    other = key("different-trainer")
    second = {**trace,"receipt":signed(other,payload),"reservation":signed(other,reservation["payload"])}
    other_header = digest([ballots,second["reservation"]])
    assert settle(state,verify(second,tr,te,other_header))==0
    try: budgets(ballots+[ballots[0]])
    except ValueError: pass
    else: raise AssertionError("work counted twice")
    assert result["allocations"]=={digest(PROFILE):700}
    assert budgets(make_ballots(0,3))=={}  # Quiet epoch, three of three cannot self-admit.
    captured = budgets(make_ballots(3))
    assert captured=={digest(ALIAS):700}  # Quorum is not a utility oracle.
    for attack in ("change_weight","forge_destination","copied_before_settlement","substitute_reservation","replay_ticket","change_price"):
        bad = copy.deepcopy(trace)
        if attack=="change_weight": bad["weights"][0][0]+=1
        if attack=="forge_destination":bad["receipt"]["owner"]=key("receiver").public_key().public_bytes_raw().hex()
        if attack=="copied_before_settlement":bad["receipt"]=signed(other,payload)
        if attack=="substitute_reservation":bad=second
        if attack=="replay_ticket":bad["ballots"].append(bad["ballots"][0])
        if attack=="change_price":bad["receipt"]=signed(provider,{**payload,"track":digest({**PROFILE,"units_per_extra_correct":100})})
        try: verify(bad,tr,te,header)
        except (ValueError,InvalidSignature):pass
        else: raise AssertionError(attack)
    (ROOT/"transcript.json").write_bytes(encode(trace))
    report={**result,"num_test":len(te),"num_train":len(tr),"training_ms":train_ms,
            "verification_median_ms":float(np.median(timings)),"timings_ms":timings,
            "header":header,"duplicate_payout":0,"capture_with_seven":captured,"quiet_three":{},
            "unissued":POLICY["budget"]-result["reward"],"transcript_hash":digest(trace)}
    (ROOT/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", metavar="FINALIZED_HEADER",
                     help="replay transcript.json using the independently supplied fixture header")
    options = cli.parse_args()
    if options.verify:
        report = verify(json.loads((ROOT/"transcript.json").read_bytes()), *data(), options.verify)
        print(json.dumps(report, indent=2))
    else:
        main()
