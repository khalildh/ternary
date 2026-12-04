package main

import (
	"errors"
	"flag"
	"fmt"
	"math/big"
	"os"
	"path/filepath"

	"github.com/consensys/gnark/frontend"
)

// The checkpoint is served as 2,560 row-major bytes, one per coordinate.
// Each opening reveals one of ten 256-byte chunks as sixteen big-endian limbs.
const hostedChunks = 10
const chunkLimbs = 16
const limbBytes = 16

type chunkOpening struct {
	Model, Index frontend.Variable             `gnark:",public"`
	Payload      [chunkLimbs]frontend.Variable `gnark:",public"`
	Weights      circuitWeights
}

func (c *chunkOpening) Define(api frontend.API) error {
	digest, _, err := circuitModel(api, c.Weights, false)
	if err != nil {
		return err
	}
	api.AssertIsEqual(c.Model, digest)
	var selected [hostedChunks]frontend.Variable
	sum := frontend.Variable(0)
	for i := range selected {
		selected[i] = api.IsZero(api.Sub(c.Index, i))
		sum = api.Add(sum, selected[i])
	}
	api.AssertIsEqual(sum, 1)
	for limb := range c.Payload {
		value := frontend.Variable(0)
		for chunk, flag := range selected {
			start := (chunk*chunkLimbs + limb) * limbBytes
			packed := frontend.Variable(0)
			for j := start; j < start+limbBytes; j++ {
				packed = api.Add(api.Mul(packed, 256), c.Weights[j/dimensions][j%dimensions])
			}
			value = api.Add(value, api.Mul(flag, packed))
		}
		api.AssertIsEqual(c.Payload[limb], value)
	}
	return nil
}

func openingWitness(w model, index int) *chunkOpening {
	a := &chunkOpening{Model: commitment(w), Index: index, Weights: witnessWeights(w)}
	for limb := range a.Payload {
		start := (index*chunkLimbs + limb) * limbBytes
		var raw [limbBytes]byte
		for j := range raw {
			coordinate := start + j
			raw[j] = byte(w[coordinate/dimensions][coordinate%dimensions])
		}
		a.Payload[limb] = new(big.Int).SetBytes(raw[:])
	}
	return a
}

func hostingCommand(args []string) error {
	if len(args) == 0 || (args[0] != "setup" && args[0] != "openings") {
		return errors.New("hosting requires setup or openings")
	}
	fs := flag.NewFlagSet("hosting "+args[0], flag.ContinueOnError)
	keys := fs.String("keys", "hosting-keys", "approved chunk verifier setup")
	modelPath := fs.String("model", "shared/generated/weights.json", "merged checkpoint")
	sha := fs.String("expect-model", "b067078ccea670d190409dbe3826110d1a692e863367465ee13973bc58c08f57", "expected canonical checkpoint SHA-256")
	out := fs.String("out", "openings.json", "destination for the ten opening proofs")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	cs, err := compileShared(&chunkOpening{})
	if err != nil {
		return err
	}
	if args[0] == "setup" {
		return setupKeys(cs, *keys)
	}
	w, err := loadModel(*modelPath, *sha)
	if err != nil {
		return err
	}
	pk, vk, err := fixedKeys(*keys)
	if err != nil {
		return err
	}
	var proofs [hostedChunks]string
	for i := range proofs {
		proofs[i], err = proveWithKeys(cs, openingWitness(w, i), pk, vk)
		if err != nil {
			return fmt.Errorf("chunk %d: %w", i, err)
		}
	}
	f, err := os.CreateTemp(filepath.Dir(*out), ".openings-")
	if err != nil {
		return err
	}
	name := f.Name()
	defer os.Remove(name)
	if err = f.Close(); err != nil {
		return err
	}
	if err = writeJSON(name, proofs); err != nil {
		return err
	}
	return os.Rename(name, *out)
}
