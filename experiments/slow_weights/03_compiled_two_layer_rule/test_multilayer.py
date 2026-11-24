import os, tempfile, unittest, numpy as np
from compile_graphs import compile_readout, compile_twolayer
from evaluator import load_graph, graph_hash
import runtime as rt, oracle, validate

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.g = 1 / np.sqrt(3 * 6)
        cls.spec = compile_readout(os.path.join(cls.d, "r.npz"), 3, 4, 8, 0.3, 5)
        compile_twolayer(os.path.join(cls.d, "t.npz"), 3, 4, 6, 0.3, cls.g)
        compile_twolayer(os.path.join(cls.d, "t0.npz"), 3, 4, 6, 0.0, cls.g)
        cls.R = load_graph(os.path.join(cls.d, "r.npz")); cls.T = load_graph(os.path.join(cls.d, "t.npz"))
        cls.T0 = load_graph(os.path.join(cls.d, "t0.npz"))
    def test_twolayer_one_step_both_layers(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            L = {"W1": rng.normal(size=(6, 4)), "W2": rng.normal(size=(3, 6))}; x = rng.normal(size=4); y = rng.normal(size=3)
            _, Ln = rt.call(*self.T, L, x, y); Lo = oracle.twolayer_step(L["W1"], L["W2"], x, y, self.g, 0.3)
            for k in L:
                np.testing.assert_allclose(Ln[k], Lo[k], atol=1e-12); self.assertTrue((Ln[k] != L[k]).any())
    def test_twolayer_matches_finite_differences(self):
        rng = np.random.default_rng(1)
        L = {"W1": rng.normal(size=(6, 4)), "W2": rng.normal(size=(3, 6))}; x = rng.normal(size=4); y = rng.normal(size=3)
        _, Ln = rt.call(*self.T, L, x, y)
        fd = validate.fd_grad(lambda P: oracle.twolayer_loss(P["W1"], P["W2"], x, y, self.g), L)
        for k in L: np.testing.assert_allclose((L[k] - Ln[k]) / 0.3, fd[k], atol=1e-6)
    def test_readout_one_step(self):
        rng = np.random.default_rng(2); L = {"W": rng.normal(size=(3, 8))}; x = rng.normal(size=4); y = rng.normal(size=3)
        _, Ln = rt.call(*self.R, L, x, y)
        np.testing.assert_allclose(Ln["W"], oracle.readout_step(L["W"], x, y, self.spec["E"], self.spec["s_f"], 0.3)["W"], atol=1e-12)
    def test_lr0_identity_and_readonly_hash(self):
        rng = np.random.default_rng(3); L = {"W1": rng.normal(size=(6, 4)), "W2": rng.normal(size=(3, 6))}
        _, Ln = rt.call(*self.T0, L, rng.normal(size=4), rng.normal(size=3))
        self.assertTrue(all(np.array_equal(L[k], Ln[k]) for k in L))
        h = graph_hash(self.T[0])
        with self.assertRaises(ValueError): self.T[0][0]["G"].data[0] = 9.0
        self.assertEqual(h, graph_hash(load_graph(os.path.join(self.d, "t.npz"))[0]))
    def test_batched_predict_equals_single_call(self):
        rng = np.random.default_rng(4); L = {"W1": rng.normal(size=(6, 4)), "W2": rng.normal(size=(3, 6))}; X = rng.normal(size=(5, 4))
        P = rt.predict(*self.T, L, X)
        for i in range(5): np.testing.assert_allclose(P[i], rt.call(*self.T, L, X[i], np.zeros(3))[0], atol=1e-14)
    def test_source_audit(self):
        a = validate.audit_sources(); self.assertTrue(a["evaluator.run"]["allowlisted"])
        for f in ("evaluator.py", "runtime.py", "experiment.py"): self.assertEqual(a[f]["forbidden_hits"], [], f)
if __name__ == "__main__":
    unittest.main(verbosity=2)
