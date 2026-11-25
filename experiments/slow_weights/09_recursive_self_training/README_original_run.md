# recursive_self_training (synthetic, bounded, standalone)

Question: can a learned coordinatewise updater U_phi update a learner w AND its own parameters phi with the SAME current
function, so the changed phi governs the next learner updates and the next self-updates (closed recursive feedback)?
And does that recursion help versus frozen phi, an external online optimizer of phi, and tuned SGD/NLMS/Adam?

## Mathematical definition (stated before the benchmark)
U_phi(s, p) = sum_{k=1..5} u_k relu(A_k.f) (V_k.f), f = (s, p, 1); A FIXED gates {1, s, -s, p, -p}; phi = (V 5x3, u 5) = 20 numbers.
State at step t: w_t (d=6), phi_t. Data per step: 1 train label (x,y), 1 validation label (xv,yv). Test points: never used by any update.
Step t (everything computed from phi_t, then committed):
1. g = (x.w_t - y) x;  w_{t+1} = clip(w_t + U_phi_t(g_i, w_t,i), +-30)
2. e = (xv.w_{t+1} - yv) xv;  H = dLv/dphi_t, Lv = 0.5 (xv.w_{t+1} - yv)^2   (exact one-step truncated hypergradient; w_t held fixed)
3. dphi_q = U_phi_t(H_q, phi_t,q)  (SAME U, SAME phi_t)
4. phi_{t+1} = clip(phi_t + clip(dphi, +-dmax), +-2)
Recursion: phi_{t+1} is the circuit's active array at call t+1, so it sets step 1 AND step 3 there (generations verified in the circuit).

## Fixed boundaries / external sources (explicit)
- FIXED, compiled in-circuit: gradient g, w update, clip, validation residual, hypergradient formula (derivative machinery written
  by hand and compiled to ReGLU product rows), gates A, clips dmax/pmax/WMAX. Labels (train and validation) are external data.
- External, box only: torch autograd outer PRETRAINING of the INITIAL phi0 (300 iters x 16 tasks, objective = mean over 100 steps of log10
  held-out MSE; kind 'rec' = with recursion on in the episode, kind 'frz' = phi constant). After that, phi0 is the initial value only;
  at test, no external gradient or optimizer touches phi in recursive arms.
- External control arm only: 'external_adam_phi' = NumPy Adam writes phi from the circuit's H read (ordinary online meta-learning).
- Not claimed: unlimited self-improvement; derivative-free self-generated signal; anything beyond this toy task.

## Deployed circuit
Residual ReGLU blocks; one active array theta = phi (CSR data of the tied read blocks, views). run(): matmul/add/mul/np.maximum.
commit(): validate + np.copyto. Modes: rec, fixed_self (self-update weights = frozen phi0 copy: feedback ablation), none.

## Pre-stated protocol
Pilot seeds 900/901; grid rec: lr {3e-3,1e-2} x dmax {3e-4,1e-3}; frz: lr {3e-3,1e-2}. The dmax grid was set after an untrained-init
sanity check on training geometries (init U diverged under recursion at dmax 1e-2 and 3e-3). Main seeds 0-4. Baseline and external-Adam
learning rates tuned on 20 training-geometry tasks per seed. Eval: matched / ood_rotation / ood_spectrum x 30 tasks; lifelong streams of
10 tasks (phi carried, w reset; up to 1000 self-update generations) x 4 streams per condition. No eval tuning.
Run: `sh run.sh` (PY default /opt/homebrew/bin/python3.11).
