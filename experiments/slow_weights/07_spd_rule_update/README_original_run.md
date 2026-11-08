# spd_rule_update (SYNTHETIC; standalone)
Learner w' = w - P g with P = B B^T + eps I. B (d x d) is the circuit's ONLY active weight array: one NumPy buffer that is
Vm.data of 4 tied residual ReGLU blocks (read_B, v=B^T g, z=B^T xv, w-=B v). The fixed meta-rule (one-step greedy validation
hypergradient dLv/dB, step clip dmax, factor clip bmax, all ReLU/product rows) is serialized in the protected (read-only, hashed)
arrays. Runtime: circuit.run (MatMult/Add/Mult/np.maximum only); commit = shape/finite check + np.copyto. External writes per step:
learner w (returned state) and B (copy-only commit). Nothing else is written.
SPD guarantee: P = BB^T + eps I is symmetric with eigenvalues >= eps for ANY finite B (algebra). Factor clip |B_ij|<=bmax only gives
||B||_F^2 <= d^2 bmax^2, hence lambda_max(P) <= eps + d^2 bmax^2 (=36.01 here) - a loose bound, NOT a stability guarantee for SGD.
Objective is unchanged vs general_rule_update (one-step greedy validation loss); only the parametrization changes (plus beta/dmax
from pilot; a hyper-matched unconstrained arm, general_meta_frozen_spdhyper, isolates that).
Equal held-out budget: 200 labels/task for every arm. Frozen and baseline arms train on all 200 (interleaved), online-meta arms use
100 train + 100 validation labels. Checkpoints at 50/100/200 labels consumed. Meta-trained arms additionally used 60 x 200 labels and
6000 circuit calls of meta-training on matched-family tasks (disclosed extra data/compute). Tuning (scalar rate, NLMS mu, Adam lr,
oracle c) on 20 train-split tasks, validation-set MSE at 100 labels; never on held-out tasks. Pilot: seeds 900/901 only.
Files: compile_spd.py compile_general.py circuit.py experiment.py baselines.py(non-neural NLMS/Adam) pilot.py validate.py oracle.py
(validation only) test_spd.py summarize.py run.sh; outputs out/ pilot_out/ summary.json *_output.txt.

## Official Mac result (run 2026-11-06, ~180 s wall incl. tests/pilot/validation)
Pilot (seeds 900/901) selected beta=0.3, dmax=0.002 (same as the prior general arm, so general vs SPD is hyper-matched).
A box (Linux) trial of the pilot picked dmax=0.005 instead: that one grid cell differed (-2.32 box vs -2.11 Mac); cause unestablished.
Matched held-out, log10 test MSE @200 labels (mean over 5 seeds, sd): SPD frozen -2.46+-0.02, general full -2.29+-0.07,
NLMS (strongest tuned ordinary baseline) -2.21+-0.03, scalar -2.15+-0.06, oracle c*Sigma^-1 -2.48+-0.05.
Unseen rotation: SPD -1.99+-0.19 vs NLMS -2.18 / scalar -2.14 / SPD off-diagonals ablated -2.26 (negative transfer).
Unseen spectrum: SPD -2.20+-0.20 vs NLMS -2.25 / scalar -2.16 (no gain). See summary.json.
