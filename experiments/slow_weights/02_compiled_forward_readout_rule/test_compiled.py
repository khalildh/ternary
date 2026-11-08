import os, tempfile, unittest, numpy as np
from compile_graph import compile_graph, save_graph
from evaluator import load_graph, graph_hash
import runtime as rt, oracle, validate

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        b, m, spec = compile_graph(V=3, H=5, D=4, lr=0.3, seed=7)
        save_graph(os.path.join(cls.d, "g.npz"), b, m)
        cls.blocks, cls.man = load_graph(os.path.join(cls.d, "g.npz")); cls.spec = spec

    def test_one_step_matches_oracle_dense_inputs(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            W = rng.normal(0, 2, (3, 5)); c = rng.normal(0, 1, 4); y = rng.normal(0, 2, 3)
            p, Wn = rt.call(self.blocks, self.man, W, c, y)
            x = oracle.features(self.spec["E"], self.spec["scale"], c)
            np.testing.assert_allclose(p, W @ x, atol=1e-12)
            np.testing.assert_allclose(Wn, oracle.sgd_step(W, x, y, 0.3), atol=1e-12)

    def test_weights_read_only_and_hash_stable(self):
        h = graph_hash(self.blocks)
        with self.assertRaises(ValueError): self.blocks[1]["G"][0, 0] = 5.0
        rt.call(self.blocks, self.man, np.ones((3, 5)), np.ones(4), np.zeros(3))
        self.assertEqual(h, graph_hash(load_graph(os.path.join(self.d, "g.npz"))[0]))

    def test_zero_lr_graph_is_identity_on_W(self):
        b, m, _ = compile_graph(V=3, H=5, D=4, lr=0.0, seed=7)
        W = np.random.default_rng(1).normal(size=(3, 5))
        self.assertTrue(np.array_equal(rt.call(b, m, W, np.ones(4), np.ones(3))[1], W))

    def test_evaluator_allowlist(self):
        a = validate.audit_sources()
        self.assertTrue(a["evaluator.run"]["allowlisted"])
        for f in ("evaluator.py", "runtime.py", "experiment.py"):
            self.assertEqual(a[f]["forbidden_identifier_hits"], [], f)

    def test_not_ternary(self):   # lr and encoder constants are not in {-1,0,1}
        allw = np.concatenate([np.ravel(b[k]) for b in self.blocks for k in b])
        self.assertFalse(np.isin(allw, [-1, 0, 1]).all())

if __name__ == "__main__":
    unittest.main(verbosity=2)
