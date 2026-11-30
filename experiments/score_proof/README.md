# Proving a model score for a training payout

The [white paper](../../docs/permissionless_training_campaigns.md) describes the payment rules. The [shared training round](shared/README.md) pays both workers for verified improvement. The [hosting experiment](hosting/README.md) pays a fixed amount for each successful daily response. Section 33 of the paper proposes a daily percentage of transfer fees for a future experiment.

A local EVM verifies three Groth16 proofs over BN254 for the same 1,797 handwritten digits. Two proofs establish reference scores of 1,605 and 1,386. The third establishes that the enrolled checkpoint gets 1,686 correct. The contract pays the assigned provider five test units for each of the 81 additional correct answers, subject to a 700-unit budget. Anyone can relay the proof.

## Verify the supplied proofs

Run these commands from this directory with Foundry (`forge`, `cast`, `anvil`) and Python 3. The fixture already contains the setup's Solidity verifier and all three proofs. Verification works without the dataset or a proving key.

```sh
forge test -vv
python3 local_round.py
```

The script starts its own loopback Anvil node, deploys the contract, certifies the baselines, submits an inflated score, settles the genuine claim and attempts to collect again. It checks transaction statuses and both account balances, then shuts the node down. The Solidity tests also exercise a wrong checkpoint, a changed test-set digest, corrupted proof bytes, a false baseline and a valid model that earns zero.

## Reproduce from the original data

Use Go 1.26.8 or newer. With the Go toolchain's normal module downloads enabled, the pinned gnark dependencies are installed automatically. The input checkpoint is the integer classifier from the handwriting training round. The UCI archive supplies the images, labels and the two reference models' training split. Both splits are checked against fixed SHA-256 digests. [Optical Recognition of Handwritten Digits, E. Alpaydin and C. Kaynak](https://doi.org/10.24432/C50P49)

```sh
go test ./...
round=$(mktemp -d)
curl -fL 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip' -o "$round/optdigits.zip"
cp -R contracts test foundry.toml local_round.py "$round/"
GOMAXPROCS=4 go run . -mode setup -data "$round/optdigits.zip" -keys "$round/keys"
GOMAXPROCS=4 go run . -mode prove -data "$round/optdigits.zip" -keys "$round/keys" -out "$round/generated"
cp "$round/keys/Verifier.sol" "$round/generated/"
(cd "$round" && forge test -vv && python3 local_round.py)
```

Setup emits the circuit-specific Solidity verifier and public proving and verification keys. Pin the verifier from the approved setup before accepting provider submissions. The proving process reuses these keys for all three checkpoints and outputs only the receipts. Fresh setups generate different keys and proof bytes. The model commitments, scores and payouts reproduce. The setup and the artifact output each require a fresh destination directory.

To enroll another 40-by-64 integer checkpoint, run `go run . -mode enroll -model PATH -expect-model SHA256`. This computes the field commitment used by the contract after checking the SHA-256 of the supplied JSON with surrounding whitespace trimmed. Pass the same flags to `-mode prove` and use the independently enrolled commitment when deploying the contract. The bundled settlement script tests the original assigned checkpoint.

## What the chain verifies

The public statement binds the model commitment, both 128-bit halves of the test file's SHA-256, and the exact count of correct predictions. The verifier key also binds the circuit and every test pixel and label. For each image the circuit proves which of forty integer centres is closest by squared Euclidean distance. The lowest centre index wins ties. Coordinates are constrained to the range 0 through 16. The model commitment uses BN254 MiMC on a fixed-length, row-major encoding of fifty 5-bit coordinates per field element. The contract chooses the higher of the two verified reference scores and credits its assigned provider once.

On this Mac, the candidate's 384-byte proof took 2.21 s to generate after setup and key loading, and 2.05 ms to verify in Go. All three proofs used the same 343,449-constraint circuit. With the included fixtures, the local EVM used 740,184 gas to certify both baselines and 412,284 gas for the candidate payout. These figures exclude contract deployment. Fresh proofs can differ slightly in calldata gas.

The proof establishes the enrolled model's score on these public examples. Training history, physical authorship and quality on future examples require separate evidence. This example handles one job on one contract using internal test balances. The demonstration trusts its single-party Groth16 setup. A public deployment would need independently authorized setup material, such as a verified multiparty ceremony. The proving cost for M5c remains unmeasured.

## Shared training

The [two-worker round](shared/README.md) adds separate proofs for each shard update and their rounded mean. A local chain verifies the common starting score and merged score before minting units to both workers.
