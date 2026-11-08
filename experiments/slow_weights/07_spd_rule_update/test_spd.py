import os, tempfile, unittest, numpy as np
from compile_spd import compile_spd
from circuit import Circuit
import oracle, validate
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.p = os.path.join(cls.d, "s.npz"); compile_spd(cls.p, 4, 0.3, 0.005, 1.0, 0.01, 0.2 * np.eye(4))
    def test_tied_one_step(self):
        c = Circuit(self.p); self.assertTrue(c.tied_views_ok()); self.assertEqual(c.n_tied_blocks(), 4); r = np.random.default_rng(0)
        for _ in range(20):
            Bm = r.normal(0, .5, (4, 4)); c.commit(c.flat(Bm)); w, x, xv = r.normal(size=4), r.normal(size=4), r.normal(size=4); y, yv = r.normal(size=1), r.normal(size=1)
            prop, dg = c.forward(w, x, y, xv, yv); wn, Bn = oracle.spd_step(w, Bm, x, y[0], xv, yv[0], 0.3, 0.005, 1.0, 0.01)
            np.testing.assert_allclose(prop["w"], wn, atol=1e-13); np.testing.assert_allclose(prop["theta"], c.flat(Bn), atol=1e-13); np.testing.assert_array_equal(dg["read"], c.theta)
    def test_spd_and_probe(self):
        c = Circuit(self.p); r = np.random.default_rng(1)
        for _ in range(20):
            Bm = r.normal(0, 1, (4, 4)); c.commit(c.flat(Bm)); P = c.P_matrix()
            self.assertGreaterEqual(np.linalg.eigvalsh(P).min(), 0.01 - 1e-12); np.testing.assert_array_equal(P, P.T)
            dw = c.forward(np.zeros(4), np.eye(4)[1], np.array([-1.0]), np.zeros(4), np.zeros(1))[0]["w"]; np.testing.assert_allclose(dw, -P[:, 1], atol=1e-14)
    def test_protect_reject_reload(self):
        c = Circuit(self.p); h = c.fixed_hash()
        with self.assertRaises(ValueError): c.blocks[2]["G"].data[0] = 1.0
        a = c.active_hash(); self.assertFalse(c.commit(np.full(16, np.nan))); self.assertFalse(c.commit(np.zeros(15))); self.assertEqual(a, c.active_hash())
        c.commit(np.linspace(-1, 1, 16)); self.assertTrue(c.tied_views_ok()); out = os.path.join(self.d, "k.npz"); c.save(self.p, out); f = Circuit(out)
        self.assertEqual(f.fixed_hash(), h); np.testing.assert_array_equal(f.theta, c.theta)
        args = (np.ones(4), np.ones(4), np.ones(1), np.ones(4), np.zeros(1)); np.testing.assert_array_equal(f.forward(*args)[0]["theta"], c.forward(*args)[0]["theta"])
    def test_writes_change_rule_causally(self):
        c = Circuit(self.p); args = (np.zeros(4), np.eye(4)[0], np.array([-1.0]), np.zeros(4), np.zeros(1)); a = c.forward(*args)[0]["w"]
        M = 0.2 * np.eye(4); M[2, 0] = 0.3; c.commit(c.flat(M)); b = c.forward(*args)[0]["w"]; self.assertNotEqual(b[2], 0.0); self.assertEqual(a[2], 0.0)
    def test_audit(self):
        a = validate.audit(); self.assertTrue(all(a["checks"].values()), a)
if __name__ == "__main__":
    unittest.main(verbosity=2)
