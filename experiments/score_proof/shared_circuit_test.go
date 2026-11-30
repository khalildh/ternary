package main

import (
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
)

func checkSharedWitness(t *testing.T, cs constraint.ConstraintSystem, a frontend.Circuit, valid bool) {
	t.Helper()
	w, err := frontend.NewWitness(a, ecc.BN254.ScalarField())
	if err != nil {
		t.Fatal(err)
	}
	if (cs.IsSolved(w) == nil) != valid {
		t.Fatalf("expected valid=%v", valid)
	}
}

func TestProvedShardArithmetic(t *testing.T) {
	var base model
	rows := []row{{0: 1}, {0: 2}}
	update, ranks := localStep(base, rows)
	if update[0][0] != 2 {
		t.Fatal("half-up average or tie breaking differs")
	}
	cs, err := compileShared(&shardTraining{rows: rows, MinRank: make([]frontend.Variable, len(rows))})
	if err != nil {
		t.Fatal(err)
	}
	badRounding, badEmpty := update, update
	badRounding[0][0], badEmpty[1][0] = 1, 1
	for _, tt := range []struct {
		name    string
		weights model
		ranks   []frontend.Variable
		good    bool
	}{
		{"real", update, ranks, true},
		{"wrong nearest centre", update, []frontend.Variable{5, ranks[1]}, false},
		{"false rounding, claimant recommits", badRounding, ranks, false},
		{"changed empty cluster, claimant recommits", badEmpty, ranks, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			a := &shardTraining{Base: commitment(base), Update: commitment(tt.weights), Before: witnessWeights(base), After: witnessWeights(tt.weights), MinRank: tt.ranks}
			checkSharedWitness(t, cs, a, tt.good)
		})
	}
}

func TestProvedMergeArithmetic(t *testing.T) {
	var a, b model
	a[0][0] = 1
	b[0][0] = 2
	b[0][1] = 4
	z := mergeUpdates(a, b)
	if z[0][0] != 2 || z[0][1] != 2 {
		t.Fatal("unexpected rounded merge")
	}
	cs, err := compileShared(&checkpointMerge{})
	if err != nil {
		t.Fatal(err)
	}
	for _, good := range []bool{true, false} {
		if !good {
			z[0][0] = 1
		}
		w := &checkpointMerge{Left: commitment(a), Right: commitment(b), Result: commitment(z), A: witnessWeights(a), B: witnessWeights(b), Merged: witnessWeights(z)}
		checkSharedWitness(t, cs, w, good)
	}
}
