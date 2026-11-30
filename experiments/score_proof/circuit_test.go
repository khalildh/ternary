package main

import (
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// Equal centres force first-index tie handling. Moving one centre also
// exercises a true positive for a different class.
func TestScoreConstraints(t *testing.T) {
	var w model
	w[4][0] = 1
	rows := []row{{}, {}, {}}
	rows[1][dimensions] = 1
	rows[2][0] = 1
	rows[2][dimensions] = 1
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, &evaluation{rows: rows, MinRank: make([]frontend.Variable, len(rows))})
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name   string
		change func(*evaluation)
		valid  bool
	}{
		{"real", func(a *evaluation) {}, true},
		{"fabricated score", func(a *evaluation) { a.Correct = 3 }, false},
		{"unattained lower bound", func(a *evaluation) { a.MinRank[0] = -1 }, false},
		{"later tied centre", func(a *evaluation) { a.MinRank[0] = 1 }, false},
		{"wrong coordinates", func(a *evaluation) { a.Weights[0][0] = 1 }, false},
		{"wrong dataset", func(a *evaluation) { a.DataHi = 0 }, false},
		{"forbidden pixel with matching commitment", func(a *evaluation) { bad := w; bad[0][0] = 17; *a = *assignment(bad, rows) }, false},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			a := assignment(w, rows)
			if a.Correct != 2 {
				t.Fatal("reference tie score", a.Correct)
			}
			tt.change(a)
			v, err := frontend.NewWitness(a, ecc.BN254.ScalarField())
			if err != nil {
				t.Fatal(err)
			}
			if valid := cs.IsSolved(v) == nil; valid != tt.valid {
				t.Fatalf("solves=%v, want %v", valid, tt.valid)
			}
		})
	}
}
