import os, tempfile, unittest
import numpy as np
import slowweights as sw

class T(unittest.TestCase):
    def test_manual_grads_match_finite_differences(self):
        gc = sw.grad_check()
        for kind in ("readout", "mlp"):
            self.assertLess(gc[kind]["max_abs_err"], 1e-7, kind)

    def test_step_is_pure_and_theta_immutable(self):
        th = sw.make_theta(0, n_keys=10, d_in=8, hidden=16, n_values=4)
        h0 = sw.theta_hash(th)
        with self.assertRaises(ValueError):
            th["enc"][0, 0] = 1.0                       # fixed machinery is read-only
        for kind in ("readout", "mlp"):
            st = sw.init_state(kind, th); snap = {k: v.copy() for k, v in st.items()}
            _, new, _ = sw.step(kind, th, st, th["codes"][:4], np.array([0, 1, 2, 3]), 0.5)
            for k in st:
                self.assertTrue(np.array_equal(st[k], snap[k]))
            self.assertTrue(any(not np.array_equal(new[k], st[k]) for k in st))
        self.assertEqual(h0, sw.theta_hash(th))

    def test_fast_store_rejects_unverified(self):
        table = np.array([3, 1, 2]); s = sw.FastStore()
        self.assertFalse(s.offer(0, 2, table)); self.assertTrue(s.offer(0, 3, table))
        self.assertEqual(s.mem, {0: 3}); self.assertEqual(s.rejected, 1)

    def test_checkpoint_roundtrip(self):
        th = sw.make_theta(1, n_keys=10, d_in=8, hidden=16, n_values=4)
        st = sw.init_state("mlp", th)
        _, st, _ = sw.step("mlp", th, st, th["codes"][:5], np.array([0, 1, 2, 3, 0]), 0.5)
        _, st, _ = sw.step("mlp", th, st, th["codes"][:5], np.array([0, 1, 2, 3, 0]), 0.5)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.npz"); np.savez(p, **st)
            with np.load(p) as z: re = {k: z[k] for k in z.files}
        a = sw.forward("mlp", th, st, th["codes"])[0]; b = sw.forward("mlp", th, re, th["codes"])[0]
        self.assertTrue(np.array_equal(a, b))

    def test_mlp_and_readout_identical_at_init(self):
        th = sw.make_theta(2)
        a = sw.forward("readout", th, sw.init_state("readout", th), th["codes"])[0]
        b = sw.forward("mlp", th, sw.init_state("mlp", th), th["codes"])[0]
        self.assertTrue(np.array_equal(a, b))

    def test_deterministic_small_run(self):
        cfg = dict(sw.CFG, wake_steps=50, sleep_steps=20, seeds=[0])
        a = sw.run_seed(0, cfg); b = sw.run_seed(0, cfg)
        self.assertEqual(a["mlp"]["replay"]["new"], b["mlp"]["replay"]["new"])
        self.assertEqual(a["readout"]["no_replay"]["old"], b["readout"]["no_replay"]["old"])
        self.assertTrue(a["theta_unchanged"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
