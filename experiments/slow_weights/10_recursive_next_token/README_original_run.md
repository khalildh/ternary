# recursive_next_token (bounded, standalone)

Recursive self-application of a learned coordinatewise updater U_phi on REAL next-character cross-entropy.

## Data (public domain, documented)
Project Gutenberg (Project Gutenberg License; public domain in the USA), downloaded once on the box:
- pg1342 Pride and Prejudice (Austen) sha256 3f6bb9d6...9d75 (data_raw/pg1342.txt)
- pg1661 Adventures of Sherlock Holmes (Doyle) sha256 922e2a12...7cd0 (data_raw/pg1661.txt)
prepare_data.py strips the license header/footer, lowercases, maps a-z -> 0..25, whitespace runs -> space (26), everything else -> 27.
Contiguous disjoint splits: Austen train [0,.80) (outer pretraining only), pilot [.80,.85) (pilot + baseline tuning), test [.85,1);
Doyle test [.80,1) (unseen author). Hashes in data_meta.json.

## Model (not a transformer)
Character-level log-linear softmax LM: x = [onehot(prev char), onehot(char before), 1] (57), logits = x W, W 57x28 = 1596 params.
Additive bigram + skip-bigram; no hidden layer, no joint trigram. Loss = mean next-token cross-entropy (nats).

## Updater and exact step order (episode: T=50 steps, each step 32 train + 32 validation tokens = 3200 observed tokens)
U_phi(s,p) = sum_k u_k relu(A_k.f)(V_k.f), f=(s,p,1), fixed gates A = {1, s, -s, p, -p}; phi = 20 numbers.
1 G = dCE_train/dW(W_t)                     EXTERNAL fixed NumPy softmax gradient
2 W' = clip(W_t + U_phi(G,W_t), +-30)       U-circuit on 1596 columns
3 Gv = dCE_val/dW(W')                        EXTERNAL fixed NumPy softmax gradient
4 H = sum_e Gv_e dU_phi(f_e)/dphi           U-circuit per-coordinate terms + reduce circuit (exact one-step hypergradient)
5 dphi = U_phi(H_q, phi_q)                   SAME U-circuit arrays on 20 phi columns (feedback-cut control: phi0 copy supplies weights)
6 phi' = clip(phi + clip(dphi,+-dmax), +-5) U-circuit rows; commit = np.copyto into the active array read by the next call.
Inside the compiled ReGLU evaluator: all U arithmetic, hypergradient terms and sum, clips. Outside: softmax/log/exp CE gradients
(not ReGLU-exact, NOT compiled, no approximation used), layout copies between calls, copy commit. Box only: torch outer
pretraining of the INITIAL phi0 (150 iters x 8 episodes; rec = recursion on in the episode, frz = phi constant).

## Metrics
causal CE: every observed token scored by the state before that token influenced any parameter (train chunk at W_t, validation
chunk at W_{t+1}, which does not depend on it). held-out CE / accuracy: final W on the last 2048 tokens of the test split, never
used for any update. Uniform = ln 28 = 3.332 nats.

## Pre-stated pilot / caps
Seeds 900/901; rec: outer lr {3e-3,1e-2} x dmax {3e-4,1e-3}; frz: lr {3e-3,1e-2}; score = causal CE on 8 pilot episodes.
Baseline grids (SGD, Adam, count alpha, external-Adam lr) tuned on pilot episodes only. Main seeds 0-4; 6 disjoint test episodes per
seed per condition; persistent stream = 10 consecutive episodes with phi carried (500 self-update generations).
Run: sh run.sh (PY default /opt/homebrew/bin/python3.11).
