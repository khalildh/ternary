"""Submit the real proof to an ephemeral local EVM and inspect transaction receipts."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = 15502934742296605415207026672598754387856289829308390006071057862330310397711
SCORE = 1686


def foundry(tool):
    return shutil.which(tool) or str(Path.home() / ".foundry" / "bin" / tool)


@contextmanager
def local_chain():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    def rpc(method, params):
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
        with urlopen(Request(url, data=payload, headers={"Content-Type": "application/json"}), timeout=5) as resp:
            body = json.load(resp)
        if "error" in body:
            raise RuntimeError(body["error"])
        return body["result"]

    def cast(*args):
        return subprocess.check_output([foundry("cast"), *map(str, args)], text=True).strip()

    def transact(tx, expected):
        tx_hash = rpc("eth_sendTransaction", [{**tx, "gas": hex(8_000_000)}])
        for _ in range(100):
            result = rpc("eth_getTransactionReceipt", [tx_hash])
            if result:
                if int(result["status"], 16) != expected:
                    raise ValueError(f"unexpected transaction status {result['status']} for {tx_hash}")
                return result
            time.sleep(0.1)
        raise TimeoutError(tx_hash)

    chain = subprocess.Popen([foundry("anvil"), "--silent", "--host", "127.0.0.1", "--port", str(port)],
                             stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if chain.poll() is not None:
                raise RuntimeError("local node failed to start")
            try:
                accounts = rpc("eth_accounts", [])
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("local node did not start")
        yield accounts, rpc, cast, transact
    finally:
        chain.terminate()
        chain.wait(timeout=10)


def main():
    receipt = json.loads((ROOT / "generated/receipt.json").read_text())
    if int(receipt["model"]) != MODEL:
        raise ValueError("proof belongs to a different enrolled checkpoint")
    subprocess.run([foundry("forge"), "build"], cwd=ROOT, check=True, stdout=sys.stderr)
    code = json.loads((ROOT / "out/ScorePayout.sol/ScorePayout.json").read_text())["bytecode"]["object"]
    with local_chain() as (accounts, rpc, cast, transact):
        relayer, trainer = accounts[:2]
        args = cast("abi-encode", "constructor(uint256,address)", MODEL, trainer)
        deployed = transact({"from": relayer, "data": code + args[2:]}, 1)
        address = deployed["contractAddress"]
        mean = json.loads((ROOT / "generated/mean.json").read_text())
        exemplars = json.loads((ROOT / "generated/exemplars.json").read_text())
        baseline_call = cast("calldata", "certifyBaselines(bytes,uint256,bytes,uint256)",
                             mean["proof"], mean["score"], exemplars["proof"], exemplars["score"])
        certified = transact({"to": address, "from": relayer, "data": baseline_call}, 1)

        def submit(score, expected):
            data = cast("calldata", "submit(bytes,uint256)", receipt["proof"], score)
            return transact({"to": address, "from": relayer, "data": data}, expected)

        submit(SCORE + 100, 0)
        paid = submit(SCORE, 1)
        submit(SCORE, 0)

        def balance(account):
            data = cast("calldata", "balanceOf(address)", account)
            return int(rpc("eth_call", [{"to": address, "data": data}, "latest"]), 16)
        if balance(trainer) != 405 or balance(relayer) != 0:
            raise ValueError("wrong payout")
        print(json.dumps({"chain": "local Anvil", "tx": paid["transactionHash"],
                          "baselineScores": [mean["score"], exemplars["score"]],
                          "baselineVerificationGas": int(certified["gasUsed"], 16),
                          "score": SCORE, "issuedToTrainer": balance(trainer),
                          "issuedToRelayer": balance(relayer), "settlementGas": int(paid["gasUsed"], 16),
                          "inflatedScoreReverted": True, "duplicateReverted": True}, indent=2))


if __name__ == "__main__":
    main()
