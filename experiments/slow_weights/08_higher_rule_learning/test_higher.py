import os, tempfile, unittest, numpy as np
from compile_higher import compile_rule
from circuit import Circuit
import rules_np as rn, validate
R = np.random.default_rng(0); D = 4; H = 3
PHI = {"Wg": R.normal(0, .4, (H, 4)), "bg": R.normal(0, .4, H), "Wv": R.normal(0, .4, (H, 4)), "bv": R.normal(0, .4, H), "u": R.normal(0, .4, H), "c": 0.003}
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.p = os.path.join(cls.d, "l.npz"); compile_rule(cls.p, D, {"kind": "learned", "phi": PHI}, 0.01, 1.0, 0.01, 0.2 * np.eye(D))
        cls.h = os.path.join(cls.d, "h.npz"); compile_rule(cls.h, D, {"kind": "hand", "beta": 0.3}, 0.01, 1.0, 0.01, 0.2 * np.eye(D))
    def test_learned_matches_reference(self):
        c = Circuit(self.p); self.assertTrue(c.tied_views_ok()); self.assertEqual(c.n_tied_blocks(), 4); r = np.random.default_rng(1)
        for _ in range(25):
            Bm = r.normal(0, .5, (D, D)); c.commit(c.flat(Bm)); w, x, xv = r.normal(size=D), r.normal(size=D), r.normal(size=D); y, yv = r.normal(size=1), r.normal(size=1)
            pr, dg = c.forward(w, x, y, xv, yv); wn, Bn = rn.step(w, Bm, x, y[0], xv, yv[0], {"kind": "learned", "phi": PHI}, 0.01, 0.01, 1.0)
            np.testing.assert_allclose(pr["w"], wn, atol=1e-13); np.testing.assert_allclose(pr["theta"], c.flat(Bn), atol=1e-12); np.testing.assert_array_equal(dg["read"], c.theta)
    def test_hand_is_hypergradient(self):
        c = Circuit(self.h); r = np.random.default_rng(2)
        for _ in range(10):
            Bm = r.normal(0, .3, (D, D)); c.commit(c.flat(Bm)); w, x, xv = r.normal(size=D), r.normal(size=D), r.normal(size=D); y, yv = r.normal(size=1), r.normal(size=1)
            wn, Bn = rn.step(w, Bm, x, y[0], xv, yv[0], {"kind": "hand", "beta": 0.3}, 0.01, 0.01, 1.0); np.testing.assert_allclose(c.forward(w, x, y, xv, yv)[0]["theta"], c.flat(Bn), atol=1e-13)
    def test_phi_change_changes_rule_causally(self):
        p2 = os.path.join(self.d, "l2.npz"); phi2 = dict(PHI, u=PHI["u"] * 0.0 + 0.5); compile_rule(p2, D, {"kind": "learned", "phi": phi2}, 0.01, 1.0, 0.01, 0.2 * np.eye(D))
        a, b = Circuit(self.p), Circuit(p2); self.assertNotEqual(a.fixed_hash(), b.fixed_hash()); args = (np.ones(D) * .3, np.ones(D), np.ones(1), np.arange(D) * 1.0, np.zeros(1))
        self.assertFalse(np.array_equal(a.forward(*args)[0]["theta"], b.forward(*args)[0]["theta"])); np.testing.assert_array_equal(a.forward(*args)[0]["w"], b.forward(*args)[0]["w"])
    def test_spd_protect_reject_reload_reset(self):
        c = Circuit(self.p); h = c.fixed_hash(); B0 = c.theta.copy()
        with self.assertRaises(ValueError): c.blocks[-1]["G"].data[0] = 1.0
        a = c.active_hash(); self.assertFalse(c.commit(np.full(D * D, np.nan))); self.assertEqual(a, c.active_hash())
        c.commit(np.linspace(-1, 1, D * D)); P = c.P_matrix(); self.assertGreaterEqual(np.linalg.eigvalsh(P).min(), 0.01 - 1e-12)
        out = os.path.join(self.d, "k.npz"); c.save(self.p, out); f = Circuit(out); self.assertEqual(f.fixed_hash(), h); np.testing.assert_array_equal(f.theta, c.theta)
        c.commit(B0); np.testing.assert_array_equal(c.theta, Circuit(self.p).theta)
    def test_audit(self):
        a = validate.audit(); self.assertTrue(all(a["checks"].values()), a)
if __name__ == "__main__": unittest.main(verbosity=2)
