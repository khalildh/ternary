package main

import "testing"

// Deliberately distinct byte coordinates across chunk boundaries exercise
// native big-endian packing, public chunk index binding and the model pin.
func TestChunkOpening(t *testing.T) {
	var weights model
	for k := range weights {
		for d := range weights[k] {
			weights[k][d] = (k*3 + d) % 17
		}
	}
	cs, err := compileShared(&chunkOpening{})
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{0, 4, 9} {
		checkSharedWitness(t, cs, openingWitness(weights, i), true)
	}
	a := openingWitness(weights, 0)
	a.Index = 1
	checkSharedWitness(t, cs, a, false)
	a = openingWitness(weights, 9)
	a.Index = 10
	checkSharedWitness(t, cs, a, false)
	a = openingWitness(weights, 3)
	a.Payload[15] = 0
	checkSharedWitness(t, cs, a, false)
	other := weights
	other[0][0] = 16
	a = openingWitness(other, 9)
	a.Model = commitment(weights)
	checkSharedWitness(t, cs, a, false)
	// A payload from a different checkpoint can honestly open under its own
	// commitment and still fails against the enrolled model.
	bad := openingWitness(other, 0)
	bad.Model = commitment(weights)
	checkSharedWitness(t, cs, bad, false)
}
