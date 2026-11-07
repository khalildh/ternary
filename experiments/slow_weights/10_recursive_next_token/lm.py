"""SHARED (box + Mac, NumPy only). Character-level contextual softmax LM and episode definitions.
Model (NOT a transformer): log-linear softmax over V=28 next characters with features
  x = [onehot(prev char), onehot(char before that), 1]  (57 dims);  logits = x W,  W in R^{57x28} (1596 numbers).
This is an additive bigram + skip-bigram log-linear model (no joint trigram, no hidden layer).
Loss: mean next-token cross-entropy (nats). The softmax/log/exp loss-gradient machinery here is FIXED and EXTERNAL to the
compiled circuit (it is not exactly expressible with ReGLU rows)."""
import numpy as np
V = 28; NF = 2 * V + 1; NW = NF * V; B = 32; T = 50; N_HELD = 2048; LN_V = float(np.log(V))
def load(path="tokens.npz"):
    with np.load(path) as z: return {k: z[k].astype(np.int64) for k in z.files}
def chunk(tokens, pos):
    """targets at positions pos (array), context = the two preceding tokens (observed before the target)."""
    return tokens[pos - 1], tokens[pos - 2], tokens[pos]
def logits(W, p1, p2): Wm = W.reshape(NF, V); return Wm[p1] + Wm[V + p2] + Wm[NF - 1]
def ce_acc(W, c):
    p1, p2, y = c; z = logits(W, p1, p2); z = z - z.max(1, keepdims=True); lse = np.log(np.exp(z).sum(1))
    return float(np.mean(lse - z[np.arange(len(y)), y])), float(np.mean(z.argmax(1) == y))
def grad(W, c):
    """EXTERNAL fixed derivative machinery: d mean-CE / dW (softmax)."""
    p1, p2, y = c; z = logits(W, p1, p2); z = z - z.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0; P /= len(y); G = np.zeros((NF, V))
    np.add.at(G, p1, P); np.add.at(G, V + p2, P); G[NF - 1] = P.sum(0); return G.ravel()
def episode(tokens, start, held_start):
    """T steps; step k: train chunk = B targets, then validation chunk = next B targets. held-out window never used for updates."""
    st = []
    for k in range(T):
        a = start + k * 2 * B; st.append((chunk(tokens, np.arange(a, a + B)), chunk(tokens, np.arange(a + B, a + 2 * B))))
    return {"steps": st, "held": chunk(tokens, np.arange(held_start, held_start + N_HELD)), "start": start, "held_start": held_start}
EPI_LEN = T * 2 * B
def layout_split(n, n_epi, seed_offset=0):
    """test split layout: held-out pool = last N_HELD*2 tokens; episodes = disjoint EPI_LEN windows before it."""
    held = n - N_HELD - 2; starts = [2 + k * EPI_LEN for k in range((held - 2) // EPI_LEN)]
    return starts, held
