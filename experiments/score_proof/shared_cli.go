package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/solidity"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

var shardSHA = [2]string{"c1f66f6da535afe489845ac62ff58b0c8ed4c11fc49120eb7c2c10349669a723", "15062b1716d6bad719b9b2905f8b6060af7426e902f0e7dbb5d4cc4018b15777"}

const sharedBase = "15142208762602840172154218172226869703535908475096055012481637961421370038298"

func writeJSON(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0644)
}

func prepareShards(archive, dir string) error {
	rows, err := loadRows(archive, "optdigits.tra", trainingSHA, 3823)
	if err != nil {
		return err
	}
	_, base := referenceModels(rows)
	if commitment(base).String() != sharedBase {
		return errors.New("starting model mismatch")
	}
	if err = os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	if err = writeJSON(filepath.Join(dir, "base.json"), base); err != nil {
		return err
	}
	var split [2][]byte
	for i, r := range rows {
		for _, v := range r {
			split[i%2] = append(split[i%2], byte(v))
		}
	}
	for i, b := range split {
		if fmt.Sprintf("%x", sha256.Sum256(b)) != shardSHA[i] {
			return errors.New("unexpected split")
		}
		if err = os.WriteFile(filepath.Join(dir, fmt.Sprintf("shard%d.bin", i)), b, 0644); err != nil {
			return err
		}
	}
	return nil
}

func shardRows(path string, slot int) ([]row, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(b)) != shardSHA[slot] {
		return nil, errors.New("wrong shard for assigned slot")
	}
	rows := make([]row, len(b)/(dimensions+1))
	for i := range rows {
		for j := range rows[i] {
			rows[i][j] = int(b[i*(dimensions+1)+j])
		}
	}
	return rows, nil
}

func baseModel(path string) (model, error) {
	const exemplarSHA = "05ce5e144aa1b0304646cce9751f1ffe0b0b6d96c1ba2e1f3077bd52bc39221c"
	w, err := loadModel(path, exemplarSHA)
	if err == nil && commitment(w).String() != sharedBase {
		err = errors.New("base commitment mismatch")
	}
	return w, err
}

func compileShared(c frontend.Circuit) (constraint.ConstraintSystem, error) {
	return frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, c)
}

func fixedKeys(dir string) (groth16.ProvingKey, groth16.VerifyingKey, error) {
	pk := groth16.NewProvingKey(ecc.BN254)
	vk := groth16.NewVerifyingKey(ecc.BN254)
	if err := readKey(dir, "proving.key", pk); err != nil {
		return nil, nil, err
	}
	if err := readKey(dir, "verifying.key", vk); err != nil {
		return nil, nil, err
	}
	return pk, vk, nil
}

func proveStatement(cs constraint.ConstraintSystem, a frontend.Circuit, dir string) (string, error) {
	pk, vk, err := fixedKeys(dir)
	if err != nil {
		return "", err
	}
	return proveWithKeys(cs, a, pk, vk)
}

func proveWithKeys(cs constraint.ConstraintSystem, a frontend.Circuit, pk groth16.ProvingKey, vk groth16.VerifyingKey) (string, error) {
	w, err := frontend.NewWitness(a, ecc.BN254.ScalarField())
	if err != nil {
		return "", err
	}
	p, err := groth16.Prove(cs, pk, w, solidity.WithProverTargetSolidityVerifier(backend.GROTH16))
	if err != nil {
		return "", err
	}
	pub, err := w.Public()
	if err != nil {
		return "", err
	}
	if err = groth16.Verify(p, vk, pub, solidity.WithVerifierTargetSolidityVerifier(backend.GROTH16)); err != nil {
		return "", err
	}
	return "0x" + hex.EncodeToString(p.(interface{ MarshalSolidity() []byte }).MarshalSolidity()), nil
}

type workerResult struct {
	Slot      int    `json:"slot"`
	Rows      int    `json:"rows"`
	ShardSHA  string `json:"shardSHA256"`
	Base      string `json:"base"`
	Update    string `json:"update"`
	UpdateSHA string `json:"checkpointSHA256"`
	Proof     string `json:"proof"`
}

func newWorkerReceipt(slot int, rows []row, base model, cs constraint.ConstraintSystem, keys, out string) error {
	update, ranks := localStep(base, rows)
	b, u := commitment(base), commitment(update)
	a := &shardTraining{Before: witnessWeights(base), After: witnessWeights(update), Base: b, Update: u, MinRank: ranks}
	proof, err := proveStatement(cs, a, keys)
	if err != nil {
		return err
	}
	canonical, err := json.Marshal(update)
	if err != nil {
		return err
	}
	r := workerResult{slot, len(rows), shardSHA[slot], b.String(), u.String(), fmt.Sprintf("%x", sha256.Sum256(canonical)), proof}
	if err = writeJSON(filepath.Join(out, "weights.json"), update); err != nil {
		return err
	}
	return writeJSON(filepath.Join(out, "worker.json"), r)
}

func submittedUpdate(dir string, slot int, base model, shard []row) (model, error) {
	var zero model
	b, err := os.ReadFile(filepath.Join(dir, "worker.json"))
	if err != nil {
		return zero, err
	}
	var r workerResult
	if err = json.Unmarshal(b, &r); err != nil {
		return zero, err
	}
	if r.Slot != slot || r.Base != sharedBase || r.ShardSHA != shardSHA[slot] || r.Rows != len(shard) {
		return zero, errors.New("wrong worker receipt")
	}
	w, err := loadModel(filepath.Join(dir, "weights.json"), r.UpdateSHA)
	if err != nil {
		return zero, err
	}
	replayed, _ := localStep(base, shard)
	if w != replayed || commitment(w).String() != r.Update {
		return zero, errors.New("update failed native replay")
	}
	return w, nil
}

func finishShared(inputs, workers, archive, mergeKeys, scoreKeys, out string, cs constraint.ConstraintSystem) error {
	base, err := baseModel(filepath.Join(inputs, "base.json"))
	if err != nil {
		return err
	}
	var w [2]model
	for i := range w {
		rows, err := shardRows(filepath.Join(inputs, fmt.Sprintf("shard%d.bin", i)), i)
		if err != nil {
			return err
		}
		w[i], err = submittedUpdate(filepath.Join(workers, fmt.Sprintf("worker%d", i)), i, base, rows)
		if err != nil {
			return err
		}
	}
	z := mergeUpdates(w[0], w[1])
	l, r, m := commitment(w[0]), commitment(w[1]), commitment(z)
	a := &checkpointMerge{Left: l, Right: r, Result: m, A: witnessWeights(w[0]), B: witnessWeights(w[1]), Merged: witnessWeights(z)}
	p, err := proveStatement(cs, a, mergeKeys)
	if err != nil {
		return err
	}
	rows, err := loadRows(archive, "optdigits.tes", testSHA, samples)
	if err != nil {
		return err
	}
	eval, err := compileShared(&evaluation{rows: rows, MinRank: make([]frontend.Variable, len(rows))})
	if err != nil {
		return err
	}
	pk, vk, err := fixedKeys(scoreKeys)
	if err != nil {
		return err
	}
	if err = prove(eval, pk, vk, rows, base, filepath.Join(out, "base-score.json")); err != nil {
		return err
	}
	if err = prove(eval, pk, vk, rows, z, filepath.Join(out, "merged-score.json")); err != nil {
		return err
	}
	if err = writeJSON(filepath.Join(out, "weights.json"), z); err != nil {
		return err
	}
	return writeJSON(filepath.Join(out, "merge.json"), map[string]string{"left": l.String(), "right": r.String(), "merged": m.String(), "proof": p})
}

func sharedCommand(args []string) error {
	if len(args) == 0 {
		return errors.New("shared requires prepare, setup, worker or merge")
	}
	fs := flag.NewFlagSet("shared "+args[0], flag.ContinueOnError)
	data := fs.String("data", "optdigits.zip", "UCI archive for preparation and scoring")
	inputs := fs.String("inputs", "inputs", "prepared base and shard files")
	slot := fs.Int("slot", -1, "0 or 1 for shard setup or worker, omit for merge setup")
	keys := fs.String("keys", "keys", "keys for this shard or merge circuit")
	scoreKeys := fs.String("score-keys", "", "keys for the approved evaluator")
	workers := fs.String("workers", "workers", "parent of worker0 and worker1 result directories")
	out := fs.String("out", "result", "destination for this invocation")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if args[0] == "prepare" {
		return prepareShards(*data, *out)
	}
	if *slot < -1 || *slot > 1 {
		return errors.New("invalid slot")
	}
	var rows []row
	var circuit frontend.Circuit = &checkpointMerge{}
	if *slot >= 0 {
		var err error
		rows, err = shardRows(filepath.Join(*inputs, fmt.Sprintf("shard%d.bin", *slot)), *slot)
		if err != nil {
			return err
		}
		circuit = &shardTraining{rows: rows, MinRank: make([]frontend.Variable, len(rows))}
	}
	cs, err := compileShared(circuit)
	if err != nil {
		return err
	}
	if args[0] == "setup" {
		return setupKeys(cs, *keys)
	}
	// A failed or concurrent worker cannot publish a partial result directory.
	if _, err = os.Stat(*out); !os.IsNotExist(err) {
		return fmt.Errorf("choose a fresh output directory: %s", *out)
	}
	tmp, err := os.MkdirTemp(filepath.Dir(*out), ".round-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	switch {
	case args[0] == "worker" && *slot >= 0:
		var base model
		base, err = baseModel(filepath.Join(*inputs, "base.json"))
		if err == nil {
			err = newWorkerReceipt(*slot, rows, base, cs, *keys, tmp)
		}
	case args[0] == "merge" && *slot == -1:
		err = finishShared(*inputs, *workers, *data, *keys, *scoreKeys, tmp, cs)
	default:
		return errors.New("use worker with a slot or merge without one")
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp, *out)
}
