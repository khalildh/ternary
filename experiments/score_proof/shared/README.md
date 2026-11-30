# A paid two-worker training round

Two CPU worker processes start from the same 40-centre handwriting classifier. Worker 0 receives the 1,912 even-indexed training rows and worker 1 receives the 1,911 odd-indexed rows. Together the two disjoint shards cover all 3,823 training examples. Each worker performs one supervised Lloyd update. The coordinator replays each update and averages the two resulting checkpoints coordinate by coordinate, rounding halves up.

The local chain checks five Groth16 proofs. Two prove that the submitted checkpoints follow from the common starting checkpoint and their respective training shards. A third proves the exact rounded mean of those two checkpoints. The existing handwriting evaluation circuit supplies the final two proofs, one for the starting score and one for the score of the merged checkpoint. The contract uses the same 1,797 public test digits for both evaluations.

## Measured results

| Checkpoint | Correct | Local test units earned |
| --- | ---: | ---: |
| Common starting checkpoint | 1,386 | |
| Worker 0 alone | 1,667 | 271 |
| Worker 1 alone | 1,657 | 271 |
| Merged checkpoint | 1,657 | |

The round pays each enrolled worker one unit per additional correct answer by the merged checkpoint, up to 350 units per worker. The 271 additional correct answers triggered 542 units of issuance. Both addresses successfully transferred one unit after settlement. The standalone worker scores come from an independent Python audit that also reproduces all four checkpoint hashes. Both workers earned the agreed share even though worker 0's standalone checkpoint scored ten higher than the merge. This payment rule measures progress against the common parent.

The local transactions used 398,928 gas and 381,940 gas to verify the two shard updates, and 1,080,598 gas for the merge, two evaluations, and combined payout in the recorded fixture. Deployment and the later transfer checks are separate. [Transaction and rejection results](generated/settlement.json) · [Independent score audit](generated/reference.json)

## Run the round

From the parent `experiments/score_proof` directory, use Python 3 and Foundry to replay the included proofs on a fresh loopback Anvil chain.

```sh
python3 shared_round.py
```

To repeat the training, proof generation and settlement from scratch, add Go 1.26.8 or newer. The script downloads the UCI archive by default, or accepts an existing archive as its first argument. It writes to a fresh temporary directory, prints its location, and keeps the keys, checkpoints, worker logs and receipts there. The two worker processes each receive just the common base and their own shard. The coordinator receives both updates for replay and merging.

```sh
go test ./...
shared/reproduce.sh
# With a local copy of the original archive
shared/reproduce.sh /path/to/optdigits.zip
python3 shared/audit.py /path/to/optdigits.zip
```

## How a payout is authorized

At deployment the contract fixes two worker addresses and four verifier addresses from the approved setup. The workers submit from their respective accounts. Each shard verifier binds that shard's full ordered training set, the common starting model and the worker's output. The chain retains both output commitments. It then checks that the merge proof takes those exact two inputs, that the score proof refers to that exact merge, and that the starting score comes from the common parent. Both credits are minted in the same transaction.

The EVM test rejects ten invalid claims, including a missing worker, the other shard's proof, an altered update, a valid score for an unrelated checkpoint, a false starting score, an inflated final score and repeat payment. The arithmetic tests also change a claimed update or mean and recompute its commitment to check the underlying training and rounding constraints.

This experiment uses local single-party trusted setups, one contract, public data and transferable local test units. The result establishes a shared round for this small integer classifier. M5c, hidden test generation, cross-campaign accounting and public deployment remain separate engineering work. The proofs certify the prescribed updates and merge. An assigned address identifies the payee without establishing which physical device performed the computation.

The [hosting lease](../hosting/README.md) uses this same round to test paying an archive host from transfer fees over 30 simulated days.
