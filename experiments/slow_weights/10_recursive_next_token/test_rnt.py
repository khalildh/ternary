"""Unit tests: hypergradient == finite difference of the real next-token CE; circuit == reference; recursion causal across
generations; discard == frozen bitwise; protect / reject / checkpoint / reset; audit."""
import os, tempfile, unittest, numpy as np
import lm, urule_lm as R, deploy as Dp
from compile_lm import compile_U, compile_reduce
from circuit_lm import Circuit
DM = 1e-3
def P0(): return R.init_phi(np.random.default_rng(3)) + 0.05 * np.random.default_rng(4).normal(size=R.NPHI)
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(); cls.pu = os.path.join(cls.d, "u.npz"); cls.pr = os.path.join(cls.d, "r.npz"); compile_U(cls.pu, P0(), DM); compile_reduce(cls.pr, lm.NW)
        cls.cR = Circuit(cls.pr); D = lm.load(); cls.e = lm.episode(D["austen_train"], 12345, 12345 + lm.EPI_LEN)
    def test_hypergradient_fd_real_ce(self):
        rng = np.random.default_rng(0); phi = P0(); W = rng.normal(0, 0.3, lm.NW); a, b = self.e["steps"][2]; G = lm.grad(W, a)
        L = lambda p: lm.ce_acc(np.clip(W + R.U(p, G, W)[0], -R.WMAX, R.WMAX), b)[0]
        H = R.hyper(phi, G, W, lm.grad(np.clip(W + R.U(phi, G, W)[0], -R.WMAX, R.WMAX), b)); fd = np.array([(L(phi + 1e-6 * q) - L(phi - 1e-6 * q)) / 2e-6 for q in np.eye(20)])
        self.assertLess(np.abs(fd - H).max(), 1e-7)
    def test_circuit_matches_reference(self):
        c = Circuit(self.pu); W = np.zeros(lm.NW); Wr = W.copy(); pr = P0()
        for a, b in self.e["steps"][:20]:
            W, _ = Dp.step(c, self.cR, W, a, b, mode="rec"); Wr, pr, _ = R.step(Wr, pr, a, b, DM)
            self.assertLess(np.abs(W - Wr).max(), 1e-9); self.assertLess(np.abs(c.theta - pr).max(), 1e-11)
    def test_recursive_generations_causal(self):
        c = Circuit(self.pu); c0 = Circuit(self.pu); W = np.zeros(lm.NW); diffs = []
        for n in range(3):
            a, b = self.e["steps"][n]; cl = Circuit(self.pu); cl.commit(c.theta.copy()); Wc, ic = Dp.step(cl, self.cR, W, a, b, mode="discard", cS=c0)
            Wn, info = Dp.step(c, self.cR, W, a, b, mode="rec"); self.assertTrue(np.array_equal(info["H"], ic["H"])); diffs.append(np.abs(info["dphi"] - ic["dphi"]).max()); W = Wn
            self.assertTrue(np.array_equal(c.blocks[1]["Vm"].data, c.theta)); self.assertTrue(c.tied_views_ok())
        self.assertEqual(diffs[0], 0.0); self.assertGreater(diffs[1], 0.0); self.assertGreater(diffs[2], 0.0)
    def test_discard_equals_frozen(self):
        out = []
        for mode in ("discard", "frozen"):
            c = Circuit(self.pu); W = np.zeros(lm.NW); tr = []
            for a, b in self.e["steps"][:15]: W, _ = Dp.step(c, self.cR, W, a, b, mode=mode); tr.append(W)
            out.append(np.array(tr)); self.assertTrue(np.array_equal(c.theta, P0()))
        self.assertTrue(np.array_equal(out[0], out[1]))
    def test_protect_checkpoint_reset(self):
        c = Circuit(self.pu); h = c.fixed_hash(); self.assertFalse(any(a.flags.writeable for a in c._fixed)); self.assertFalse(c.commit(np.full(20, np.nan)))
        W = np.zeros(lm.NW)
        for a, b in self.e["steps"][:10]: W, _ = Dp.step(c, self.cR, W, a, b, mode="rec")
        self.assertFalse(np.array_equal(c.theta, P0())); sp_ = os.path.join(self.d, "ck.npz"); c.save(self.pu, sp_); r = Circuit(sp_)
        self.assertTrue(np.array_equal(r.theta, c.theta)); self.assertEqual(r.fixed_hash(), h); c.commit(P0()); self.assertTrue(np.array_equal(c.theta, Circuit(self.pu).theta))
    def test_audit(self):
        import validate; a = validate.audit(); self.assertTrue(all(a["checks"].values()), a)
if __name__ == "__main__": unittest.main()
