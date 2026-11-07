import os, tempfile, unittest, numpy as np
from compile_rule import compile_rule
from circuit import RuleCircuit
import oracle, validate

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.p = os.path.join(cls.d, "c.npz"); compile_rule(cls.p, 5, 0.2, 0.0, 1.0, 0.1, 0.01)
    def test_tied_active_weights_are_one_array(self):
        c = RuleCircuit(self.p); self.assertTrue(c.tied_views_ok())
        c.commit_A(np.arange(5) / 10.0)                   # writing A changes the graph's Vm matrices
        for b, bm in zip(c.blocks, c.man["blocks"]):
            if bm["tied_active_A"]: np.testing.assert_array_equal(b["Vm"].data, np.arange(5) / 10.0)
    def test_one_step_matches_oracle(self):
        c = RuleCircuit(self.p); r = np.random.default_rng(0)
        for _ in range(20):
            A = r.uniform(0, 1, 5); c.commit_A(A); w, x, xv = r.normal(size=5), r.normal(size=5), r.normal(size=5)
            y, yv = r.normal(size=1), r.normal(size=1); prop, dg = c.forward(w, x, y, xv, yv)
            wn, An, _ = oracle.step(w, A, x, y, xv, yv[0], 0.2, 0.01, 0.0, 1.0)
            np.testing.assert_allclose(prop["w"], wn, atol=1e-13); np.testing.assert_allclose(prop["A"], An, atol=1e-13)
            np.testing.assert_array_equal(dg["a_read"], A)    # circuit read its own weights
    def test_rule_change_changes_update_on_identical_probe(self):
        c = RuleCircuit(self.p); w, x, xv = np.ones(5), np.arange(5.0), np.ones(5); y = yv = np.zeros(1)
        d0 = c.forward(w, x, y, xv, yv)[0]["w"] - w; c.commit_A(np.full(5, 0.3)); d1 = c.forward(w, x, y, xv, yv)[0]["w"] - w
        np.testing.assert_allclose(d1, d0 * 3.0, atol=1e-14)
    def test_fixed_protected_invalid_rejected_and_reload(self):
        c = RuleCircuit(self.p); h = c.fixed_hash()
        with self.assertRaises(ValueError): c.blocks[2]["G"].data[0] = 5.0
        a = c.active_hash(); self.assertFalse(c.commit_A(np.array([np.nan] * 5))); self.assertEqual(a, c.active_hash())
        c.commit_A(np.full(5, 0.7)); out = os.path.join(self.d, "s.npz"); c.save(self.p, out)
        f = RuleCircuit(out); self.assertEqual(f.fixed_hash(), h); np.testing.assert_array_equal(f.A, c.A)
        args = (np.ones(5), np.ones(5), np.ones(1), np.ones(5), np.zeros(1))
        np.testing.assert_array_equal(f.forward(*args)[0]["A"], c.forward(*args)[0]["A"])
    def test_audit(self):
        a = validate.audit(); self.assertTrue(all(a["checks"].values()), a)
        self.assertEqual(a["circuit.py"], []); self.assertEqual(a["experiment.py"], [])
if __name__ == "__main__":
    unittest.main(verbosity=2)
