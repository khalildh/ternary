import os, tempfile, unittest, numpy as np
from compile_graphs import compile_twolayer, compile_readout
from module import SelfUpdatingModule
import oracle, validate

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.g = 1 / np.sqrt(18)
        cls.p = os.path.join(cls.d, "u.npz"); compile_twolayer(cls.p, 3, 4, 6, 0.3, cls.g)
        cls.pr = os.path.join(cls.d, "r.npz"); cls.spec = compile_readout(cls.pr, 3, 4, 8, 0.3, 1)
    def mk(self, seed=0):
        r = np.random.default_rng(seed)
        return SelfUpdatingModule("twolayer", self.p, {"W1": r.normal(size=(6, 4)), "W2": r.normal(size=(3, 6))})
    def test_proposal_matches_oracle_and_commit_copies_in_place(self):
        m = self.mk(); x = np.random.default_rng(1).normal(size=4); y = np.random.default_rng(2).normal(size=3)
        ids = {k: id(v) for k, v in m.params.items()}; ref = oracle.twolayer_step(m.params["W1"], m.params["W2"], x, y, self.g, 0.3)
        prop = m.propose(x, y)
        for k in ref: np.testing.assert_allclose(prop[k], ref[k], atol=1e-12)
        self.assertTrue(m.commit(prop))
        for k in ref:
            self.assertTrue(np.array_equal(m.params[k], prop[k])); self.assertEqual(id(m.params[k]), ids[k])
    def test_readout_proposal(self):
        r = np.random.default_rng(3); m = SelfUpdatingModule("readout", self.pr, {"W": r.normal(size=(3, 8))}, {"E": self.spec["E"]})
        x, y = r.normal(size=4), r.normal(size=3)
        ref = oracle.readout_step(m.params["W"], x, y, self.spec["E"], self.spec["s_f"], 0.3)
        np.testing.assert_allclose(m.propose(x, y)["W"], ref["W"], atol=1e-12)
    def test_no_commit_and_invalid_commit_leave_params(self):
        m = self.mk(); x = np.ones(4); y = np.ones(3); h = m.fingerprint()["params"]
        m.sleep_step(x, y, do_commit=False); self.assertEqual(h, m.fingerprint()["params"])
        bad = m.propose(x, y); bad["W2"][0, 0] = np.nan
        self.assertFalse(m.commit(bad)); self.assertEqual(h, m.fingerprint()["params"])  # atomic: W1 untouched too
    def test_checkpoint_fresh_instance(self):
        m = self.mk(); m.sleep_step(np.ones(4), np.ones(3)); ck = os.path.join(self.d, "c.npz"); m.save(ck)
        f = SelfUpdatingModule.load(ck); X = np.random.default_rng(5).normal(size=(7, 4))
        self.assertTrue(np.array_equal(f.predict(X), m.predict(X)))
    def test_updater_and_protected_readonly(self):
        m = self.mk(); h = m.fingerprint()["updater_sha256"]
        with self.assertRaises(ValueError): m.updater[0]["G"].data[0] = 1.0
        m.sleep_step(np.ones(4), np.ones(3)); self.assertEqual(h, m.fingerprint()["updater_sha256"])
    def test_audit(self):
        a = validate.audit(); self.assertTrue(all(a["checks"].values()), a["checks"])
        for f in ("evaluator.py", "module.py", "experiment.py"): self.assertEqual(a[f]["forbidden_hits"], [], f)
if __name__ == "__main__":
    unittest.main(verbosity=2)
