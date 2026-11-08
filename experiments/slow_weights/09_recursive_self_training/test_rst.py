"""Unit tests (box + Mac): circuit == reference; hypergradient == finite difference; recursion is causal across generations;
discard == frozen; protect / NaN-reject / checkpoint / reset; audit."""
import os, tempfile, unittest, numpy as np
import tasks as tk, urule as R
from compile_rst import compile_rst
from circuit_rst import Circuit
D = tk.D; DM, PM = 3e-4, 2.0
def phi_test(): return R.init_phi(np.random.default_rng(3)) + 0.05 * np.random.default_rng(4).normal(size=R.NPHI)
class T(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(); self.p = {m: os.path.join(self.dir, f"{m}.npz") for m in ("rec", "fixed_self", "none")}
        for m, p in self.p.items(): compile_rst(p, D, m, phi_test(), DM, PM)
        self.t = tk.make_task(*tk.train_geometries(0)[0], 11)
    def test_hypergradient_fd(self):
        rng = np.random.default_rng(0); phi = R.random_phi(rng); w, x, xv = rng.normal(size=D), rng.normal(size=D), rng.normal(size=D); y, yv = 0.3, -0.2
        Lv = lambda p: 0.5 * (xv @ (w + R.U(p, (x @ w - y) * x, w)[0]) - yv) ** 2
        H = R.step(w, phi, x, y, xv, yv, 1, 9)[2]["H"]; fd = np.array([(Lv(phi + 1e-6 * e) - Lv(phi - 1e-6 * e)) / 2e-6 for e in np.eye(R.NPHI)])
        self.assertLess(np.abs(fd - H).max(), 1e-7)
    def test_circuit_matches_reference_100_steps(self):
        for m in ("rec", "fixed_self"):
            c = Circuit(self.p[m]); w = np.zeros(D); phi = phi_test(); phis = phi.copy() if m == "fixed_self" else None; t = self.t
            for k in range(100):
                pr, _ = c.forward(w, t["X"][k], t["Y"][k:k+1], t["Xv"][k], t["Yv"][k:k+1]); self.assertTrue(c.commit(pr["theta"]))
                w2, phi, _ = R.step(w, phi, t["X"][k], t["Y"][k], t["Xv"][k], t["Yv"][k], DM, PM, phis=phis)
                self.assertLess(np.abs(pr["w"] - w2).max(), 1e-10); self.assertLess(np.abs(c.theta[:R.NPHI] - phi).max(), 1e-10); w = pr["w"]
    def test_recursive_generations_causal(self):
        c = Circuit(self.p["rec"]); w = np.zeros(D); t = self.t; P0 = phi_test(); diffs = []
        for n in range(3):
            a = (w, t["X"][n], t["Y"][n:n+1], t["Xv"][n], t["Yv"][n:n+1]); prev = c.theta.copy(); pr, rd = c.forward(*a)
            cf = Circuit(self.p["fixed_self"]); cf.commit(np.concatenate([prev, P0])); pc, rc = cf.forward(*a)
            self.assertTrue(np.array_equal(rd["H"], rc["H"])); diffs.append(np.abs(rd["dphi"] - rc["dphi"]).max()); c.commit(pr["theta"]); w = pr["w"]
        self.assertEqual(diffs[0], 0.0); self.assertGreater(diffs[1], 0.0); self.assertGreater(diffs[2], 0.0)
        # the changed phi is the array the next call reads
        self.assertTrue(np.array_equal(c.forward(*a)[1]["phi_read"], c.theta)); self.assertTrue(c.tied_views_ok())
    def test_discard_equals_frozen(self):
        t = self.t; ws = []
        for m in ("rec", "none"):
            c = Circuit(self.p[m]); w = np.zeros(D); tr = []
            for k in range(100): w = c.forward(w, t["X"][k], t["Y"][k:k+1], t["Xv"][k], t["Yv"][k:k+1])[0]["w"]; tr.append(w)
            ws.append(np.array(tr))
        self.assertTrue(np.array_equal(ws[0], ws[1]))
    def test_protect_reject_checkpoint_reset(self):
        c = Circuit(self.p["rec"]); h = c.fixed_hash(); self.assertFalse(any(a.flags.writeable for a in c._fixed))
        self.assertFalse(c.commit(np.full_like(c.theta, np.nan))); self.assertFalse(c.commit(np.zeros(3)))
        t = self.t; w = np.zeros(D)
        for k in range(20): pr, _ = c.forward(w, t["X"][k], t["Y"][k:k+1], t["Xv"][k], t["Yv"][k:k+1]); c.commit(pr["theta"]); w = pr["w"]
        sp_ = os.path.join(self.dir, "ck.npz"); c.save(self.p["rec"], sp_); r = Circuit(sp_); self.assertTrue(np.array_equal(r.theta, c.theta)); self.assertEqual(r.fixed_hash(), h)
        c.commit(phi_test()); self.assertTrue(np.array_equal(c.theta, Circuit(self.p["rec"]).theta))
    def test_audit(self):
        import validate; a = validate.audit(); self.assertTrue(all(a["checks"].values()), a)
if __name__ == "__main__": unittest.main()
