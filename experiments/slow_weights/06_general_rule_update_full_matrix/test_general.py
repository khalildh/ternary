import os, tempfile, unittest, numpy as np
from compile_general import compile_general
from circuit import Circuit
import oracle, validate
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.p = os.path.join(cls.d, "f.npz"); compile_general(cls.p, 4, "full", 0.3, 0.01, 2.0, 0.05 * np.eye(4))
    def test_tied_and_one_step(self):
        c = Circuit(self.p); self.assertTrue(c.tied_views_ok()); r = np.random.default_rng(0); m = np.ones((4, 4), bool)
        for _ in range(20):
            Pm = r.normal(0, .5, (4, 4)); c.commit_P(c.flat_from_matrix(Pm)); w, x, xv = r.normal(size=4), r.normal(size=4), r.normal(size=4); y, yv = r.normal(size=1), r.normal(size=1)
            prop, dg = c.forward(w, x, y, xv, yv); wn, Pn = oracle.step(w, Pm, m, x, y, xv, yv[0], 0.3, 0.01, 2.0)
            np.testing.assert_allclose(prop["w"], wn, atol=1e-13); np.testing.assert_allclose(prop["P"], c.flat_from_matrix(Pn), atol=1e-13)
            np.testing.assert_array_equal(dg["a_read"], c.P)
    def test_offdiag_cross_coordinate_probe(self):
        c = Circuit(self.p); M = 0.05 * np.eye(4); M[2, 0] = 0.3; c.commit_P(c.flat_from_matrix(M))
        dw = c.forward(np.zeros(4), np.eye(4)[0], np.array([-1.0]), np.zeros(4), np.zeros(1))[0]["w"]
        np.testing.assert_allclose(dw, -M[:, 0], atol=1e-15)
    def test_protect_reject_reload(self):
        c = Circuit(self.p); h = c.fixed_hash()
        with self.assertRaises(ValueError): c.blocks[2]["G"].data[0] = 1.0
        a = c.active_hash(); self.assertFalse(c.commit_P(np.full(16, np.nan))); self.assertEqual(a, c.active_hash())
        c.commit_P(np.linspace(-1, 1, 16)); out = os.path.join(self.d, "s.npz"); c.save(self.p, out); f = Circuit(out)
        self.assertEqual(f.fixed_hash(), h); np.testing.assert_array_equal(f.P, c.P)
        args = (np.ones(4), np.ones(4), np.ones(1), np.ones(4), np.zeros(1)); np.testing.assert_array_equal(f.forward(*args)[0]["P"], c.forward(*args)[0]["P"])
    def test_audit(self):
        a = validate.audit(); self.assertTrue(all(a["checks"].values())); self.assertEqual(a["circuit.py"], []); self.assertEqual(a["experiment.py"], [])
if __name__ == "__main__":
    unittest.main(verbosity=2)
