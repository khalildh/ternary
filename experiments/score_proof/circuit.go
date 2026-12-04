package main

import (
	"math/big"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/mimc"
	"github.com/consensys/gnark/std/rangecheck"
)

const samples = 1797
const centres = 40
const dimensions = 64
const testSHA = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"

type row [dimensions + 1]int
type model [centres][dimensions]int

// Ordered public inputs are also the Solidity ABI order. Pixels and labels are
// compiled into the verification key, not supplied as unauthenticated hints.
type evaluation struct {
	Model, DataHi, DataLo, Correct frontend.Variable `gnark:",public"`
	Weights                        [centres][dimensions]frontend.Variable
	MinRank                        []frontend.Variable
	rows                           []row
}

func dataIdentity() (*big.Int, *big.Int) {
	hi, _ := new(big.Int).SetString(testSHA[:32], 16)
	lo, _ := new(big.Int).SetString(testSHA[32:], 16)
	return hi, lo
}

func (c *evaluation) Define(api frontend.API) error {
	hi, lo := dataIdentity()
	api.AssertIsEqual(c.DataHi, hi)
	api.AssertIsEqual(c.DataLo, lo)
	modelHash, norms, err := circuitModel(api, c.Weights, true)
	if err != nil {
		return err
	}
	api.AssertIsEqual(modelHash, c.Model)
	rc := rangecheck.New(api, rangecheck.WithBaseLength(10))
	correct := frontend.Variable(0)
	for i, x := range c.rows {
		norm := 0
		for _, v := range x[:dimensions] {
			norm += v * v
		}
		// Every rank is in [0,655399]. Distinct centre indices break ties
		// in exactly the same order as the reference argmin.
		product := frontend.Variable(1)
		for k, w := range c.Weights {
			terms := []frontend.Variable{norm, norms[k]}
			for j, v := range x[:dimensions] {
				if v != 0 {
					terms = append(terms, api.Mul(-2*v, w[j]))
				}
			}
			distance := api.Add(terms[0], terms[1], terms[2:]...)
			rank := api.Add(api.Mul(distance, centres), k)
			delta := api.Sub(rank, c.MinRank[i])
			rc.Check(delta, 20)
			product = api.Mul(product, delta)
			if k/4 == x[dimensions] {
				correct = api.Add(correct, api.IsZero(delta))
			}
		}
		// At least one delta vanishes. Since each is nonnegative and ranks
		// are distinct, exactly the first nearest centre has delta zero.
		api.AssertIsEqual(product, 0)
	}
	api.AssertIsEqual(correct, c.Correct)
	return nil
}

func circuitModel(api frontend.API, weights [centres][dimensions]frontend.Variable, withNorms bool) (frontend.Variable, [centres]frontend.Variable, error) {
	var norms [centres]frontend.Variable
	h, err := mimc.NewMiMC(api)
	if err != nil {
		return nil, norms, err
	}
	// Fixed length: 50 little-endian base-32 digits per field word, plus a
	// final partial word. Both the circuit and native code use row-major order.
	packed := frontend.Variable(0)
	var shift uint

	for k, vec := range weights {
		norms[k] = 0
		for j, w := range vec {
			bits := api.ToBinary(w, 5)
			api.AssertIsEqual(api.Mul(bits[4], api.Sub(w, 16)), 0) // coordinates in [0,16]
			packed = api.Add(packed, api.Mul(w, new(big.Int).Lsh(big.NewInt(1), shift)))
			shift += 5
			if shift == 250 || (k == centres-1 && j == dimensions-1) {
				h.Write(packed)
				packed = 0
				shift = 0
			}
			if withNorms {
				norms[k] = api.Add(norms[k], api.Mul(w, w))
			}
		}
	}
	return h.Sum(), norms, nil
}
