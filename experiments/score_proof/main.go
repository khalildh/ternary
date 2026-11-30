package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math/big"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	nativemimc "github.com/consensys/gnark-crypto/ecc/bn254/fr/mimc"
	"github.com/consensys/gnark/backend"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/solidity"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

const trainingSHA = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
const modelSHA = "f4657fc51cba8585e06f0ea5dc20ed979fcea1a190baa6f4c1fbf54da7e3f617"

func loadRows(path, name, digest string, count int) ([]row, error) {
	z, err := zip.OpenReader(path)
	if err != nil {
		return nil, err
	}
	defer z.Close()
	f, err := z.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, 1<<20))
	if err != nil {
		return nil, err
	}
	if fmt.Sprintf("%x", sha256.Sum256(b)) != digest {
		return nil, errors.New("unexpected data file SHA-256 for " + name)
	}
	reader := csv.NewReader(bytes.NewReader(b))
	reader.FieldsPerRecord = dimensions + 1
	records, err := reader.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(records) != count {
		return nil, errors.New("unexpected test size")
	}
	rows := make([]row, len(records))
	for i, record := range records {
		for j, s := range record {
			v, err := strconv.Atoi(s)
			if err != nil || v < 0 || v > 16 || (j == dimensions && v > 9) {
				return nil, errors.New("invalid test coordinate or label")
			}
			rows[i][j] = v
		}
	}
	return rows, nil
}

func loadModel(path, expectedSHA string) (model, error) {
	var w model
	b, err := os.ReadFile(path)
	if err != nil {
		return w, err
	}
	b = bytes.TrimSpace(b)
	if fmt.Sprintf("%x", sha256.Sum256(b)) != expectedSHA {
		return w, errors.New("unexpected reference checkpoint SHA-256")
	}
	var vectors [][]int
	if err = json.Unmarshal(b, &vectors); err != nil {
		return w, err
	}
	if len(vectors) != centres {
		return w, errors.New("expected forty centres")
	}
	for k, vec := range vectors {
		if len(vec) != dimensions {
			return w, errors.New("expected 64 coordinates per centre")
		}
		for j, v := range vec {
			if v < 0 || v > 16 {
				return w, errors.New("coordinate outside [0,16]")
			}
			w[k][j] = v
		}
	}
	return w, nil
}

func commitment(w model) *big.Int {
	h := nativemimc.NewMiMC()
	acc := new(big.Int)
	shift := uint(0)
	for k, vec := range w {
		for j, v := range vec {
			acc.Or(acc, new(big.Int).Lsh(big.NewInt(int64(v)), shift))
			shift += 5
			if shift == 250 || (k == centres-1 && j == dimensions-1) {
				if _, err := h.Write(acc.FillBytes(make([]byte, 32))); err != nil {
					panic(err)
				}
				acc.SetInt64(0)
				shift = 0
			}
		}
	}
	return new(big.Int).SetBytes(h.Sum(nil))
}

func assignment(w model, rows []row) *evaluation {
	hi, lo := dataIdentity()
	a := &evaluation{Model: commitment(w), DataHi: hi, DataLo: lo, MinRank: make([]frontend.Variable, len(rows))}
	for k, vec := range w {
		for j, v := range vec {
			a.Weights[k][j] = v
		}
	}
	count := 0
	for i, x := range rows {
		best := 1 << 30
		for k, vec := range w {
			d := 0
			for j, v := range vec {
				diff := v - x[j]
				d += diff * diff
			}
			rank := d*centres + k
			if rank < best {
				best = rank
			}
		}
		a.MinRank[i] = best
		if (best%centres)/4 == x[dimensions] {
			count++
		}
	}
	a.Correct = count
	return a
}

// Setup and proof production run as separate processes. Setup fixes a key for
// this scorer and dataset. All accepted checkpoints use that same key.
func setupKeys(cs constraint.ConstraintSystem, dir string) error {
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		return fmt.Errorf("choose a fresh setup directory: %s", dir)
	}
	tmp, err := os.MkdirTemp(filepath.Dir(dir), ".score-setup-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	start := time.Now()
	pk, vk, err := groth16.Setup(cs)
	if err != nil {
		return err
	}
	elapsed := time.Since(start)
	for name, key := range map[string]io.WriterTo{"proving.key": pk, "verifying.key": vk} {
		f, err := os.Create(filepath.Join(tmp, name))
		if err != nil {
			return err
		}
		_, writeErr := key.WriteTo(f)
		closeErr := f.Close()
		if err := errors.Join(writeErr, closeErr); err != nil {
			return err
		}
	}
	code, err := os.Create(filepath.Join(tmp, "Verifier.sol"))
	if err != nil {
		return err
	}
	exportErr := vk.ExportSolidity(code)
	closeErr := code.Close()
	if err = errors.Join(exportErr, closeErr); err != nil {
		return err
	}
	if err := os.Rename(tmp, dir); err != nil {
		return err
	}
	log.Printf("local setup completed in %v; reusable keys in %s", elapsed, dir)
	return nil
}

func readKey(dir, name string, key io.ReaderFrom) error {
	f, err := os.Open(filepath.Join(dir, name))
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = key.ReadFrom(f)
	return err
}

// One rounded mean per class is repeated four times so the same 40-centre
// evaluator applies. The other baseline uses the original four exemplars.
func referenceModels(rows []row) (model, model) {
	var means, examples model
	var classes [10][]row
	for _, x := range rows {
		classes[x[dimensions]] = append(classes[x[dimensions]], x)
	}
	for y, group := range classes {
		for j := 0; j < dimensions; j++ {
			sum := 0
			for _, x := range group {
				sum += x[j]
			}
			for k := 0; k < 4; k++ {
				means[4*y+k][j] = (sum + len(group)/2) / len(group)
				examples[4*y+k][j] = group[k*len(group)/4][j]
			}
		}
	}
	return means, examples
}

func prove(cs constraint.ConstraintSystem, pk groth16.ProvingKey, vk groth16.VerifyingKey,
	rows []row, w model, output string) error {
	a := assignment(w, rows)
	full, err := frontend.NewWitness(a, ecc.BN254.ScalarField())
	if err != nil {
		return err
	}
	pub, err := full.Public()
	if err != nil {
		return err
	}
	start := time.Now()
	proof, err := groth16.Prove(cs, pk, full, solidity.WithProverTargetSolidityVerifier(backend.GROTH16))
	if err != nil {
		return err
	}
	proved := time.Now()
	if err = groth16.Verify(proof, vk, pub, solidity.WithVerifierTargetSolidityVerifier(backend.GROTH16)); err != nil {
		return err
	}
	verified := time.Now()
	bin := proof.(interface{ MarshalSolidity() []byte }).MarshalSolidity()
	canonical, err := json.Marshal(w)
	if err != nil {
		return err
	}
	receipt := map[string]any{
		"proof": "0x" + hex.EncodeToString(bin), "model": fmt.Sprint(a.Model),
		"dataHi": fmt.Sprint(a.DataHi), "dataLo": fmt.Sprint(a.DataLo), "score": a.Correct,
		"testSHA256": testSHA, "checkpointSHA256": fmt.Sprintf("%x", sha256.Sum256(canonical)),
		"examples": len(rows), "constraints": cs.GetNbConstraints(), "proofBytes": len(bin),
		"proveSeconds": proved.Sub(start).Seconds(), "nativeVerifySeconds": verified.Sub(proved).Seconds(),
	}
	b, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(output, append(b, '\n'), 0644)
}

func run(mode, archive, modelPath, expectedSHA, keys, out string) error {
	if mode == "enroll" {
		w, err := loadModel(modelPath, expectedSHA)
		if err != nil {
			return err
		}
		fmt.Println(commitment(w))
		return nil
	}
	if mode != "setup" && mode != "prove" {
		return errors.New("expected -mode setup, prove, or enroll")
	}
	rows, err := loadRows(archive, "optdigits.tes", testSHA, samples)
	if err != nil {
		return err
	}
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, &evaluation{rows: rows, MinRank: make([]frontend.Variable, len(rows))})
	if err != nil {
		return err
	}
	if mode == "setup" {
		return setupKeys(cs, keys)
	}
	w, err := loadModel(modelPath, expectedSHA)
	if err != nil {
		return err
	}
	trainRows, err := loadRows(archive, "optdigits.tra", trainingSHA, 3823)
	if err != nil {
		return err
	}
	mean, exemplars := referenceModels(trainRows)
	pk := groth16.NewProvingKey(ecc.BN254)
	vk := groth16.NewVerifyingKey(ecc.BN254)
	if err = readKey(keys, "proving.key", pk); err != nil {
		return err
	}
	if err = readKey(keys, "verifying.key", vk); err != nil {
		return err
	}
	// Publish all three proof receipts together. Verifier.sol comes from setup.
	if _, err = os.Stat(out); !os.IsNotExist(err) {
		return fmt.Errorf("choose a fresh artifact directory: %s", out)
	}
	tmp, err := os.MkdirTemp(filepath.Dir(out), ".score-proof-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	for _, item := range []struct {
		name    string
		weights model
	}{{"receipt", w}, {"mean", mean}, {"exemplars", exemplars}} {
		if err = prove(cs, pk, vk, rows, item.weights, filepath.Join(tmp, item.name+".json")); err != nil {
			return err
		}
	}
	return os.Rename(tmp, out)
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "hosting" {
		if err := hostingCommand(os.Args[2:]); err != nil {
			log.Fatal(err)
		}
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "shared" {
		if err := sharedCommand(os.Args[2:]); err != nil {
			log.Fatal(err)
		}
		return
	}
	mode := flag.String("mode", "prove", "setup, prove, or enroll")
	data := flag.String("data", "optdigits.zip", "UCI zip archive")
	ckpt := flag.String("model", "checkpoint.json", "checkpoint JSON")
	sha := flag.String("expect-model", modelSHA, "externally enrolled SHA-256 of trimmed checkpoint JSON")
	keys := flag.String("keys", "keys", "fixed setup key directory")
	out := flag.String("out", "generated", "fresh artifact directory")
	flag.Parse()
	if err := run(*mode, *data, *ckpt, *sha, *keys, *out); err != nil {
		log.Fatal(err)
	}
}
