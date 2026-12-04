"""Exercise a fee-funded checkpoint retrieval lease on the same local chain as the paid round."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import select
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen
from urllib.parse import urlsplit

from .archive import build_archive


@contextmanager
def serve_archive(directory, port=0):
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("archive.py")), "serve", str(directory), "--port", str(port)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        ready, _, _ = select.select([process.stdout], [], [], 10)
        if not ready:
            raise RuntimeError("local archive did not start")
        url = urlsplit(process.stdout.readline().strip())
        if url.hostname != "127.0.0.1" or not url.port:
            raise RuntimeError("invalid archive endpoint")
        yield url.port
    finally:
        process.terminate()
        process.wait(timeout=5)
        process.stdout.close()


def fetch(port, path):
    with urlopen(f"http://127.0.0.1:{port}/{path}", timeout=3) as response:
        return response.read()


def run_lease(fixtures, hosting, accounts, contract, chunk_key, rpc, cast, transact):
    relay, first, second, host = accounts[:4]
    def call(sender, signature, *args, success=True):
        return transact({"to": contract, "from": sender, "data": cast("calldata", signature, *args)}, int(success))

    def read(signature, *args):
        data = cast("calldata", signature, *args)
        return int(rpc("eth_call", [{"to": contract, "data": data}, "latest"]), 16)

    rejected = []
    def reject(label, sender, signature, *args):
        call(sender, signature, *args, success=False)
        rejected.append(label)

    def mine(count=1):
        rpc("anvil_mine", [hex(count)])

    def at(timestamp):
        rpc("evm_setNextBlockTimestamp", [timestamp])
        mine()

    def verify_download(port):
        raw = fetch(port, "checkpoint.bin")
        model = read("mergedModel()")
        encoded = fetch(port, "checkpoint.json")
        manifest = json.loads(fetch(port, "manifest.json"))
        if (int(manifest["modelCommitment"]) != model
            or hashlib.sha256(encoded).hexdigest() != manifest["canonicalCheckpointSHA256"]
            or raw != bytes(v for centre in json.loads(encoded) for v in centre)):
            raise ValueError("checkpoint representations disagree")
        if len(raw) != 2560:
            raise ValueError("incomplete HTTP download")
        for i in range(10):
            part = fetch(port, f"chunks/{i}")
            if part != raw[i*256:(i+1)*256]:
                raise ValueError("download differs from opened chunk")
            inputs = [model, i] + [int.from_bytes(part[n:n+16], "big") for n in range(0, 256, 16)]
            data = cast("calldata", "verifyProof(bytes,uint256[18])", "0x" + fetch(port, f"openings/{i}").hex(),
                        "[" + ",".join(map(str, inputs)) + "]")
            rpc("eth_call", [{"to": chunk_key, "data": data}, "latest"])
        for i in range(5):
            digest = int.from_bytes(hashlib.sha256(fetch(port, f"receipts/{i}")).digest(), "big")
            if digest != read("receiptDigest(uint256)", i):
                raise ValueError("download differs from an accepted training receipt")
        return hashlib.sha256(raw).hexdigest()

    transfer = "transfer(address,uint256)"
    opening = "openChallenge(uint256,uint256)"
    respond = "respond(uint256,uint256,bytes,bytes,bytes)"
    start = "startLease()"
    close = "closeLease(uint256)"
    # Two one-unit token transfers already occurred in the shared training test.
    if read("availableFees()") != 2 or read("totalSupply()") != 542:
        raise ValueError("unexpected starting fee or issuance balance")
    reject("underfunded lease", host, start)
    for _ in range(14):
        for w in (first, second):
            call(w, transfer, relay, 1)
    reject("unassigned host opens slot", relay, start)
    call(host, start)
    lease, t0 = read("leaseId()"), read("startTime()")
    if (read("reservedFees()"), read("availableFees()")) != (30, 0):
        raise ValueError("lease was not fully reserved")
    reject("second active lease", host, start)
    reject("premature close", relay, close, lease)
    reject("unopened day", host, respond, lease, 0, "0x", "0x", "0x")
    days = []
    tx_hashes = []
    gas = 0
    offline = 12  # zero-indexed
    substitute_tested = False

    def draw(day):
        call(relay, opening, lease, day)
        if day == 0:
            reject("unrevealed challenge", host, respond, lease, day, "0x", "0x", "0x")
            reject("challenge reroll", host, opening, lease, day)
        mine(3)
        if day == 1:
            call(relay, "pinSeed(uint256,uint256)", lease, day)
            mine(260)
        return divmod(read("selection(uint256,uint256)", lease, day), 1 << 256)

    def online(day, port):
        nonlocal gas, substitute_tested
        if day:
            at(t0 + day * 86400 + 60)
        idx, receipt = draw(day)
        part = fetch(port, f"chunks/{idx}")
        proof = fetch(port, f"openings/{idx}")
        payload = fetch(port, f"receipts/{receipt}")
        args = [lease, day, "0x"+part.hex(), "0x"+proof.hex(), "0x"+payload.hex()]
        if day == 0:
            reject("unassigned responder", relay, respond, *args)
            reject("changed checkpoint bytes", host, respond, *args[:2], "0x"+(bytes([part[0]^1])+part[1:]).hex(), *args[3:])
            reject("wrong receipt", host, respond, *args[:-1], "0x"+fetch(port, f"receipts/{(receipt+1)%5}").hex())
            other = (idx + 1) % 10
            reject("valid opening for wrong chunk", host, respond, lease, day,
                   "0x"+fetch(port, f"chunks/{other}").hex(), "0x"+fetch(port, f"openings/{other}").hex(), args[-1])
            substitute_tested = True
        paid = call(host, respond, *args)
        gas += int(paid["gasUsed"], 16)
        tx_hashes.append(paid["transactionHash"])
        if day == 0:
            reject("duplicate daily payment", host, respond, *args)
        days.append(day)
        if read("balanceOf(address)", host) != len(days):
            raise ValueError("daily credit disagrees with confirmed responses")

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        build_archive(directory, fixtures, hosting)
        with serve_archive(directory) as port:
            checkpoint_digest = verify_download(port)
            for day in range(offline):
                online(day, port)
        at(t0 + offline * 86400 + 60)
        idx, receipt = draw(offline)
        try:
            fetch(port, f"chunks/{idx}")
        except URLError:
            pass
        else:
            raise ValueError("test host remained reachable during the outage")
        missed_args = [lease, offline, "0x"+(directory/"chunks"/str(idx)).read_bytes().hex(),
                       "0x"+(directory/"openings"/str(idx)).read_bytes().hex(),
                       "0x"+(directory/"receipts"/str(receipt)).read_bytes().hex()]
        # Separate counterfactual: the HTTP listener is still down. The chain
        # accepts valid bytes posted through another channel. Restore the day
        # before continuing the main run with no response and no payment.
        fork = rpc("evm_snapshot", [])
        before = read("balanceOf(address)", host)
        call(host, respond, *missed_args)
        offline_post_accepted = read("balanceOf(address)", host) == before + 1
        if not offline_post_accepted or not rpc("evm_revert", [fork]):
            raise RuntimeError("offline-channel counterfactual did not reproduce")
        with serve_archive(directory, port) as recovered:
            for day in range(offline + 1, 30):
                online(day, recovered)
                if day == offline + 1:
                    reject("late correct response", host, respond, *missed_args)
            if fetch(recovered, "checkpoint.bin") != (directory/"checkpoint.bin").read_bytes():
                raise ValueError("recovered host served different checkpoint bytes")
    at(t0 + 30*86400)
    call(relay, close, lease)
    reject("closed lease", host, respond, *missed_args)
    reject("renewal without enough fees", host, start)
    ledger = {
        "host": read("balanceOf(address)", host), "pool": read("balanceOf(address)", contract),
        "available": read("availableFees()"), "reserved": read("reservedFees()"),
        "minted": read("totalSupply()"), "hostingPaid": read("hostingPaid()"),
        "relay": read("balanceOf(address)", relay),
        "workers": [read("balanceOf(address)", address) for address in (first, second)],
    }
    expected = {"host":29,"pool":1,"available":1,"reserved":0,"minted":542,"hostingPaid":29,"relay":30,"workers":[241,241]}
    if ledger != expected or not substitute_tested or days != [day for day in range(30) if day != offline]:
        raise ValueError(f"incorrect lease accounting: {ledger}")
    # Renew the same slot in an isolated branch so the completed lease's
    # recorded balance sheet and test transfers stay independently comparable.
    fork = rpc("evm_snapshot", [])
    for _ in range(29):
        call(first, transfer, relay, 1)
    call(host, start)
    next_id = read("leaseId()")
    reject("previous lease claim during renewal", host, respond, *missed_args)
    if next_id != lease + 1 or read("reservedFees()") != 30 or read("paidDays()") != 0:
        raise ValueError("renewal did not reserve its own budget and clear daily claims")
    if not rpc("evm_revert", [fork]) or read("hostingPaid()") != 29 or read("availableFees()") != 1:
        raise RuntimeError("renewal branch did not restore")
    return {"lease":lease, "host":host, "durationDays":30,"paidDays":len(days),"offlineDay":offline+1,
            "transferFeesCollected":30,"hostPaid":ledger["host"],"unusedFeePool":ledger["available"],
            "totalTokenSupply":ledger["minted"],"hostProofsGas":gas,"rawCheckpointSHA256":checkpoint_digest,
            "httpCheckpointBytes":2560,"verifiedCheckpointChunks":10,"verifiedTrainingProofReceipts":5,
            "offlineHttpValidChainResponseAcceptedInSeparateBranch":offline_post_accepted,
            "fundedRenewalVerifiedInSeparateBranch": True,
            "revertedCases":rejected,"paymentTxs":tx_hashes,"closingBalances":ledger}
