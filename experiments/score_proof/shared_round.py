"""Run two authenticated shard submissions and a proof-bound payout on a local chain."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from local_round import ROOT, foundry, local_chain


def deployable_code(fixtures, score_verifier, hosting=None):
    sources = {
        "ScoreVerifier": score_verifier,
        "Shard0": fixtures / "Shard0.sol",
        "Shard1": fixtures / "Shard1.sol",
        "Merge": fixtures / "Merge.sol",
        "SharedRound": ROOT / "shared/SharedRound.sol",
    }
    if hosting is not None:
        sources["HostedRound"] = ROOT / "hosting/HostedRound.sol"
        sources["ChunkVerifier"] = hosting / "ChunkVerifier.sol"
    with tempfile.TemporaryDirectory() as work:
        project = Path(work)
        (project / "contracts").mkdir()
        for name, path in sources.items():
            target = project / "contracts"
            if name in ("SharedRound", "HostedRound"):
                target /= path.parent.name
                target.mkdir(exist_ok=True)
            shutil.copyfile(path, target / (name + ".sol"))
        shutil.copyfile(ROOT / "foundry.toml", project / "foundry.toml")
        subprocess.run([foundry("forge"), "build"], cwd=project, stdout=sys.stderr, check=True)
        code = {}
        for name in sources:
            contract = name if name in ("SharedRound", "HostedRound") else "Verifier"
            artifact = project / "out" / (name + ".sol") / (contract + ".json")
            code[name] = json.loads(artifact.read_text())["bytecode"]["object"]
        return code


def run(fixtures, score_verifier, hosting=None):
    code = deployable_code(fixtures, score_verifier, hosting)
    def receipt(name):
        return json.loads((fixtures / (name + ".json")).read_text())
    updates = [receipt("worker0"), receipt("worker1")]
    merge, base, candidate = (receipt(name) for name in ("merge", "base-score", "merged-score"))
    with local_chain() as (accounts, rpc, cast, transact):
        relay, *workers = accounts[:3]
        def deploy(name, args="0x"):
            return transact({"from": relay, "data": code[name] + args[2:]}, 1)["contractAddress"]
        score_key, first_key, second_key, merge_key = (deploy(k) for k in ("ScoreVerifier", "Shard0", "Shard1", "Merge"))
        constructor = "address[2],address[2],address,address"
        params = ["[" + ",".join(workers) + "]", f"[{first_key},{second_key}]", merge_key, score_key]
        if hosting is not None:
            chunk_key = deploy("ChunkVerifier")
            constructor += ",address,address"
            params.extend([chunk_key, accounts[3]])
        args = cast("abi-encode", f"constructor({constructor})", *params)
        contract = deploy("HostedRound" if hosting is not None else "SharedRound", args)
        rejected = []
        def send(sender, sig, args, *, reject=None):
            data = cast("calldata", sig, *args)
            result = transact({"to": contract, "from": sender, "data": data}, 0 if reject else 1)
            if reject:
                rejected.append(reject)
            return result

        def read(sig, *args):
            data = cast("calldata", sig, *args)
            return int(rpc("eth_call", [{"to": contract, "data": data}, "latest"]), 16)

        submit = "submitShard(uint256,uint256,bytes)"
        settle = "settle(uint256,bytes,uint256,bytes,uint256,bytes)"
        def shard(slot, record):
            return [slot, record["update"], record["proof"]]
        settlement = [merge["merged"], merge["proof"], base["score"], base["proof"],
                      candidate["score"], candidate["proof"]]
        def changed(index, value):
            items = settlement.copy()
            items[index] = value
            return items

        send(relay, submit, shard(0, updates[0]), reject="unassigned sender")
        send(workers[0], submit, [0, int(updates[0]["update"]) + 1, updates[0]["proof"]], reject="altered worker update")
        send(workers[1], submit, shard(1, updates[0]), reject="other shard's proof")
        first = send(workers[0], submit, shard(0, updates[0]))
        send(workers[0], submit, shard(0, updates[0]), reject="duplicate shard")
        send(relay, settle, settlement, reject="missing second worker")
        second = send(workers[1], submit, shard(1, updates[1]))
        # The baseline has a genuine score proof. It is still ineligible as a substitute merge.
        substitute = changed(0, base["model"])
        substitute[4:] = [base["score"], base["proof"]]
        send(relay, settle, substitute, reject="unrelated checkpoint with a valid score")
        send(relay, settle, changed(2, base["score"] - 1), reject="understated starting score")
        send(relay, settle, changed(4, candidate["score"] + 1), reject="inflated merged score")
        wrong_score = settlement.copy()
        wrong_score[4:] = [base["score"], base["proof"]]
        send(relay, settle, wrong_score, reject="valid score proof for another model")
        if read("totalSupply()") or read("settled()"):
            raise RuntimeError("failed claim changed settlement")
        paid = send(relay, settle, settlement)
        send(relay, settle, settlement, reject="second payout")
        balances = [read("balanceOf(address)", w) for w in workers]
        previous, current = read("startingScore()"), read("endingScore()")
        share = min(350, max(0, current - previous))
        supply = read("totalSupply()")
        if (previous != base["score"] or current != candidate["score"] or share <= 0 or
            balances != [share, share] or supply != 2 * share or read("balanceOf(address)", relay) != 0 or
            read("mergedModel()") != int(candidate["model"]) or
            [read("updates(uint256)", i) for i in (0, 1)] != [int(r["update"]) for r in updates]):
            raise RuntimeError("incorrect payout or checkpoint identity")
        for w in workers:
            send(w, "transfer(address,uint256)", [relay, 1])
        if read("balanceOf(address)", relay) != 2 or read("totalSupply()") != supply:
            raise RuntimeError("workers could not spend their minted units")
        result = {
            "network": "ephemeral local Anvil", "contract": contract, "startingScore": previous, "mergedScore": current,
            "testExamples": candidate["examples"], "improvement": current - previous,
            "mergedCheckpointSHA256": candidate["checkpointSHA256"], "minted": supply,
            "workers": [{"slot": i, "wallet": w, "rows": updates[i]["rows"], "earned": balances[i],
                         "updateSHA256": updates[i]["checkpointSHA256"],
                         "submissionTx": tx["transactionHash"], "submissionGas": int(tx["gasUsed"], 16)}
                        for i, (w, tx) in enumerate(zip(workers, (first, second)))],
            "payoutTx": paid["transactionHash"], "payoutGas": int(paid["gasUsed"], 16),
            "revertedClaims": rejected, "eachWorkerTransferredOneUnitAfterPayout": True,
        }
        if hosting is not None:
            from hosting.lease_test import run_lease
            result["hosting"] = run_lease(fixtures, hosting, accounts, contract, chunk_key, rpc, cast, transact)
        return result



if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--fixtures", type=Path, default=ROOT / "shared/generated")
    args.add_argument("--score-verifier", type=Path, default=ROOT / "generated/Verifier.sol")
    args.add_argument("--hosting", type=Path, nargs="?", const=ROOT / "hosting/generated", help="exercise the fee-funded lease")
    parsed = args.parse_args()
    print(json.dumps(run(parsed.fixtures, parsed.score_verifier, parsed.hosting), indent=2))
