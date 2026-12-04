package main

import (
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/rangecheck"
)

type circuitWeights = [centres][dimensions]frontend.Variable

// Each slot has a separate approved verification key binding its training rows.
// Both slots use the same rule and input checkpoint.
type shardTraining struct {
	Base, Update  frontend.Variable `gnark:",public"`
	Before, After circuitWeights
	MinRank       []frontend.Variable
	rows          []row
}

func (c *shardTraining) Define(api frontend.API) error {
	base, norms, err := circuitModel(api, c.Before, true)
	if err != nil {
		return err
	}
	api.AssertIsEqual(base, c.Base)
	update, _, err := circuitModel(api, c.After, false)
	if err != nil {
		return err
	}
	api.AssertIsEqual(update, c.Update)
	var counts [centres]frontend.Variable
	var sums circuitWeights
	for k := range counts {
		counts[k] = 0
		for j := range sums[k] {
			sums[k][j] = 0
		}
	}
	rc := rangecheck.New(api)
	for i, x := range c.rows {
		norm := 0
		for _, v := range x[:dimensions] {
			norm += v * v
		}
		matches := frontend.Variable(0)
		for j := 0; j < 4; j++ {
			k := 4*x[dimensions] + j
			terms := []frontend.Variable{norm, norms[k]}
			for d, v := range x[:dimensions] {
				if v != 0 {
					terms = append(terms, api.Mul(-2*v, c.Before[k][d]))
				}
			}
			distance := api.Add(terms[0], terms[1], terms[2:]...)
			gap := api.Sub(api.Add(api.Mul(4, distance), j), c.MinRank[i])
			rc.Check(gap, 17)
			chosen := api.IsZero(gap)
			matches = api.Add(matches, chosen)
			counts[k] = api.Add(counts[k], chosen)
			for d, v := range x[:dimensions] {
				if v != 0 {
					sums[k][d] = api.Add(sums[k][d], api.Mul(v, chosen))
				}
			}
		}
		api.AssertIsEqual(matches, 1)
	}
	for k, n := range counts {
		empty := api.IsZero(n)
		for d, next := range c.After[k] {
			api.AssertIsEqual(api.Mul(empty, api.Sub(next, c.Before[k][d])), 0)
			// round-half-up(S/N) is characterized by 0 <= 2*S+N-2*N*next < 2*N.
			// An empty cluster retains its previous centre and both bounds are zero.
			rem := api.Sub(api.Add(api.Mul(2, sums[k][d]), n), api.Mul(2, n, next))
			rc.Check(rem, 12)
			rc.Check(api.Sub(api.Add(api.Mul(2, n), empty), 1, rem), 12)
		}
	}
	return nil
}

type checkpointMerge struct {
	Left, Right, Result frontend.Variable `gnark:",public"`
	A, B, Merged        circuitWeights
}

func (c *checkpointMerge) Define(api frontend.API) error {
	for _, p := range []struct {
		weights circuitWeights
		digest  frontend.Variable
	}{
		{c.A, c.Left}, {c.B, c.Right}, {c.Merged, c.Result},
	} {
		h, _, err := circuitModel(api, p.weights, false)
		if err != nil {
			return err
		}
		api.AssertIsEqual(h, p.digest)
	}
	for k := range c.Merged {
		for d, x := range c.Merged[k] {
			// 2*x-a-b is zero for an even sum and one for an odd sum.
			api.AssertIsBoolean(api.Sub(api.Mul(2, x), c.A[k][d], c.B[k][d]))
		}
	}
	return nil
}

func witnessWeights(w model) (result circuitWeights) {
	for k, vec := range w {
		for d, x := range vec {
			result[k][d] = x
		}
	}
	return
}

func localStep(base model, rows []row) (model, []frontend.Variable) {
	var sums model
	var count [centres]int
	ranks := make([]frontend.Variable, len(rows))
	for i, x := range rows {
		best := 1 << 30
		for j := 0; j < 4; j++ {
			k := 4*x[dimensions] + j
			distance := 0
			for d, w := range base[k] {
				delta := x[d] - w
				distance += delta * delta
			}
			rank := 4*distance + j
			if rank < best {
				best = rank
			}
		}
		ranks[i] = best
		k := 4*x[dimensions] + best%4
		count[k]++
		for d, v := range x[:dimensions] {
			sums[k][d] += v
		}
	}
	update := base
	for k, n := range count {
		if n > 0 {
			for d, s := range sums[k] {
				update[k][d] = (s + n/2) / n
			}
		}
	}
	return update, ranks
}

func mergeUpdates(a, b model) (z model) {
	for k := range z {
		for d := range z[k] {
			z[k][d] = (a[k][d] + b[k][d] + 1) / 2
		}
	}
	return
}
