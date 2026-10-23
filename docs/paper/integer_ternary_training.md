# Integer-Only, Bit-Exact Training of Ternary-Weight Transformer Language Models

*Draft, 2026-10-22. A working paper on the methods of this repository. **Status: a run in progress.** The flagship
run (`runs/next6`) had reached step 123,700 of 317,449 (39 %, 507M of 1.30B tokens) when this was written. Every
result is from a single seed, and the largest model has no matched float baseline yet (Section 13).*

## Abstract

We describe a training stack for transformer language models in which **every value of the training step is an
integer**. That covers the forward pass, the loss, the backward pass, the optimizer and its state. No floating-point
number is computed after initialization. The pieces are: fixed-point formats with round-half-up shifts; an integer
RMSNorm built on an integer square root; an integer softmax made of a polynomial exponential and an exact rounded
division; RoPE / YaRN rotations from Q14 tables; an integer cross-entropy with an integer logarithm; int8
stochastically rounded errors for the weight and input gradients, drawn from a counter-based hash; and an optimizer
rule `srm` (normalized SGD with stochastic rounding, int16 momentum 7/8, and a per-row int128 running mean square).
The tied embedding / output head is trained as ternary weights by a latent-free "trit update". One numpy
specification defines every integer. A tree-walking interpreter, compiled ARM64 code and Metal GPU kernels reproduce
it bit for bit, and the tests check this at small shapes and at the d768 width.

The model is a hybrid. Its attention has two-trit keys, values and queries (levels −4..4), and its feed-forward block
is a **triadic FFN**: the full outer product of the two L2-normalized halves of one projection, read by a dense matrix
(a Tucker-2 bilinear layer with no activation). Its output head is a **two-level softmax** over a 3^11 = 177,147-token
vocabulary (243 groups × 729 tokens), and one set of weights is trained jointly on **next-token prediction and block
diffusion**.

We state and prove the properties that make the stack exact. These are the rounding and split-shift lemmas, the mass
bound of the integer softmax, determinism and schedule independence, the equality of stored and recomputed attention,
the equality of the gathered and dense two-level heads, a certified greedy decode for the two-level head, exact
skipping of masked attention tiles (local / global windows and the block-diffusion mask), exact function-preserving
growth in depth, FFN width and residual width (through a stored base width D0), and exact conversions between a dense
FFN and partitioned or upcycled experts. A companion Lean 4 development machine-checks a subset of the lemmas
(Section 12).

The empirical record is modest. At d192 and d384 on TinyStories (10M tokens) the integer trainer matches its float
twin (2.297 vs 2.293; 2.200 vs 2.226 nats; one seed each). The flagship run (d768, 12 layers, 225M parameters of
which 136M are the ternary embedding) is at 3.583 nats per 3^11-token on its mixed validation set at 39 % of its
schedule, with no clipped forward value at the monitored sites. The novelty is in the combination and the exactness, not in any single
technique (Section 11).

## Contents

1. Introduction
2. Number formats and primitive operations
3. The model
4. The training step
5. Exactness and determinism
6. The two-level head
7. Joint next-token and block-diffusion training
8. Local / global attention and exact block skipping
9. Exact growth and expert conversions
10. Experiments
11. Related work and novelty
12. Verification status of the theorems
13. Limitations

---

## 1. Introduction

Low-precision training of large models has moved fast: INT8 / FP8 / FP4 GEMMs with float master weights (Section 11),
ternary-weight LLMs trained through float latent weights (BitNet b1.58, TriLM), and integer-only inference (I-BERT,
I-LLM). In all of these some part of the training step stays floating point: the master weights, the optimizer state,
the nonlinearities or the loss. Float arithmetic is not associative, so the result of a training step depends on the
reduction order. That order depends on the kernel, the thread count, the device and the batch split. Under ordinary
use, two runs of "the same" float training are not bit-identical (Section 10.2 measures this for MLX).

This paper asks what it takes to make the *whole* step integer, for a transformer LM at a (small) real scale, and what
that buys. Integer sums are associative and commutative as long as they do not overflow. So if every operation is
defined as a function of integers, and every intermediate is proven to stay inside its machine word, then the step is
a deterministic function of (state, data, seed, step index), whatever the schedule. A numpy specification can then be
the definition, and the CPU and GPU implementations can be checked against it for equality rather than closeness.

**Contributions.**

1. A complete set of integer formats and operations for a transformer LM training step (Sections 2-4), with the
   bounds that keep every intermediate inside int64 (or exact int128 / split sums where it does not fit).
2. Proofs of the exactness properties the implementation relies on (Sections 5-9). A subset is machine-checked in Lean
   4 (Section 12).
3. Three architectural pieces that the integer setting makes exactly analyzable: the triadic FFN (Section 3.5), the
   two-level 3^11 head with a certified greedy decode (Section 6), and joint AR / block-diffusion training with exact
   tile skipping (Sections 7-8).
4. Exact transformations of trained checkpoints: growth in depth, FFN width and residual width, and dense ↔ expert
   conversions (Section 9). Equality holds integer for integer, and it was checked on a real d768 checkpoint.
5. Measurements (Section 10): matched-float parity at d192 / d384, bit-identity across devices and configurations
   (and its absence in float), and the flagship run in progress.

**What we do not claim.** We do not claim speed: the integer trainer is slower than MLX on the same Mac (68k vs
115-121k tokens/s at d192). We do not claim quality parity at d768: there is no matched float run at that scale.
We do not claim a new optimizer: `srm` is normalized SGD with momentum and stochastic rounding, all known components.
We do not claim new growth or expert methods: the zero-output and partition tricks are known, and the integer setting
only makes "function-preserving" an exactly testable property.

---

## 2. Number formats and primitive operations

Throughout, $\mathbb{Z}$ is the integers and $\lfloor\cdot\rfloor$ is the floor. A *machine integer of width w* is an
element of $[-2^{w-1}, 2^{w-1})$. A value in format $Q_f$ is an integer $v$ standing for the real $v/2^f$.

### 2.1 Shifts, saturation, division

**Definition 2.1 (round-half-up shift).** For $v\in\mathbb{Z}$ and $s\ge 1$,
$$\mathrm{rshr}(v,s)=\left\lfloor \frac{v+2^{s-1}}{2^s}\right\rfloor ,\qquad \mathrm{rshr}(v,0)=v .$$
Arithmetic right shift is $v \gg s = \lfloor v/2^s\rfloor$, so $\mathrm{rshr}(v,s) = (v + 2^{s-1}) \gg s$.

**Lemma 2.2 (rounding).** *[Lean-verified (TernaryProofs: `rshr_eq_round`, `rshr_abs_err_real`, `rshr_err`, `rshr_mono`)]*  $\mathrm{rshr}(v,s)=\lfloor v/2^s+\tfrac12\rfloor$. Hence
$|\mathrm{rshr}(v,s)-v/2^s|\le \tfrac12$, ties round up, and $\mathrm{rshr}(\cdot,s)$ is monotone non-decreasing.

*Proof.* $\lfloor (v+2^{s-1})/2^s\rfloor=\lfloor v/2^s+1/2\rfloor$. For any real $x$, $x-\tfrac12<\lfloor
x+\tfrac12\rfloor\le x+\tfrac12$. Monotonicity is that of the floor. ∎

**Definition 2.3 (saturation).** $\mathrm{satc}(v)=\max(-(2^{31}-1),\min(2^{31}-1,v))$, symmetric so that
$-\mathrm{satc}(v)=\mathrm{satc}(-v)$. $\mathrm{clamp}_L(v)=\max(-L,\min(L,v))$. The implementation counts every
element a saturation changes, and reports the count in the training log. Saturation is part of the specification,
not an error.

**Definition 2.4 (rounded division).** For $S>0$, $f\ge0$ and $0\le e$:
$$\mathrm{rdiv}_f(e,S)=\left\lfloor\frac{2^f e+\lfloor S/2\rfloor}{S}\right\rfloor .$$

**Lemma 2.5 (rounded division).** *[Lean-verified (TernaryProofs: `rdivp_nonneg`, `rdivp_le`, `rdivp_err`; Lean's lower bound is $Sp-2^fe\ge-\lfloor S/2\rfloor-1$, one unit weaker than stated here)]*  If $0\le e\le S$ then $0\le \mathrm{rdiv}_f(e,S)\le 2^f$ and
$|S\cdot \mathrm{rdiv}_f(e,S)-2^f e|\le S/2$, i.e. $|\mathrm{rdiv}_f(e,S)-2^fe/S|\le\tfrac12$.

*Proof.* Let $p=\mathrm{rdiv}_f(e,S)$. By the definition of the floor, $pS\le 2^fe+\lfloor S/2\rfloor<(p+1)S$. So
$pS-2^fe\le \lfloor S/2\rfloor\le S/2$, and $2^fe - pS < S-\lfloor S/2\rfloor$. The second gives $2^fe-pS\le S - 1
- \lfloor S/2\rfloor \le S/2$ for integers. With $e\le S$, $2^fe+\lfloor S/2\rfloor<(2^f+1)S$, so $p\le 2^f$; and
$p\ge0$ since the numerator is non-negative. ∎

**Corollary 2.6 (mass of an integer softmax).** *[Lean-verified (TernaryProofs: `softmax_mass`, with no sign condition on the $e_j$)]*  Let $e_1,\dots,e_n\ge0$ with $S=\sum_j e_j>0$ and
$p_j=\mathrm{rdiv}_f(e_j,S)$. Then $\left|\sum_j p_j-2^f\right|\le n/2$.

*Proof.* $\sum_j 2^fe_j/S=2^f$ and each term errs by at most $\tfrac12$ (Lemma 2.5). ∎

At $f=15$ and a window of $T=1024$ keys, a row's probability mass is $2^{15}\pm512$ (±1.6 %) in the worst case. The
error is that large only when all $T$ roundings go the same way. The format was kept because the decoder computes the
same integers at any length (Section 10.5).

**Lemma 2.7 (split shift).** *[Lean-verified (TernaryProofs: `rshr_sum`)]*  For integers $P_1,\dots,P_m$ and $s\ge1$,
$$\mathrm{rshr}\Big(\sum_b P_b,\ s\Big)=\sum_b (P_b\gg s)+\Big(\big(\textstyle\sum_b (P_b \bmod 2^s)\big)+2^{s-1}\Big)\gg s .$$

*Proof.* Write $P_b=2^s(P_b\gg s)+(P_b\bmod 2^s)$ with $0\le P_b\bmod 2^s<2^s$. Then $\sum_bP_b+2^{s-1}=2^sA+B$ with
$A=\sum_b(P_b\gg s)$ and $B=\sum_b(P_b\bmod 2^s)+2^{s-1}$, and $\lfloor(2^sA+B)/2^s\rfloor=A+\lfloor B/2^s\rfloor$.
∎

Lemma 2.7 lets a column sum that exceeds int64 be computed exactly from int64 partials. Each block's high part and
low part fit, and only the final combination is wide. The attention backward's $d\hat K$ uses it past $T=1024$
(Section 5.3).

### 2.2 Integer square root and bit length

**Definition 2.8.** $\mathrm{bitlen}(a)$ for $a\ge0$ is the number of binary digits of $a$ (0 for 0).
$\mathrm{isqrt}(a)$ is computed by Newton's iteration from above: $x_0=2^{\lceil \mathrm{bitlen}(a)/2\rceil}$,
$x_{k+1}=\lfloor(x_k+\lfloor a/x_k\rfloor)/2\rfloor$, stopping at the first $k$ with $x_{k+1}\ge x_k$.

**Lemma 2.9 (isqrt).** *[Lean-verified (TernaryProofs: `isqrtSpec_eq`, `isqrtSpec_spec`, `nloop_eq_sqrt`)]*  For $0\le a<2^{62}$ the iteration returns $r$ with $r^2\le a<(r+1)^2$.

*Proof sketch.* The start satisfies $x_0^2\ge a$. For $x>\sqrt a$, AM-GM gives $(x+a/x)/2\ge\sqrt a$, so with the
floors $x_{k+1}\ge\lfloor\sqrt a\rfloor$, and $x_{k+1}<x_k$ while $x_k>\lfloor\sqrt a\rfloor$. The sequence strictly
decreases to $\lfloor\sqrt a\rfloor$ and then stops. This is the classical integer Newton argument. The implementation
also checks it by exhaustion on small values and on boundary values near $2^{62}$, and the GPU helper fails loudly
(`gpu_fail`) if a result is not the floor. ∎

### 2.3 Exponential and logarithm

**Definition 2.10 (iexp).** For a Q16 argument $d\le0$, let $L=45426=\mathrm{round}(2^{16}\ln2)$,
$z=\lfloor -d/L\rfloor$ and $r=d+zL\in(-L,0]$. Evaluate the cubic $y=\mathrm{poly}(r)$ by Horner's rule with Q30
coefficients $(127494503, 515997870, 1070942615, 1073682383)$, each step $y\leftarrow\mathrm{rshr}(y\,r,16)+c$. Then
$\mathrm{iexp}(d)=\mathrm{rshr}(y,z)$ for $z\le40$ and 0 otherwise. The result is $\approx 2^{30}e^{d/2^{16}}$.

**Proposition 2.11 (iexp, by exhaustion).** *[the accuracy: computed by exhaustion, not machine-checked; $\mathrm{iexp}(0)$, the range $0\le\mathrm{iexp}\le\mathrm{iexp}(0)$, $\mathrm{iexp}(d)=0$ for $d\le-1408206$ and the GPU's 32-bit iexp = the spec: Lean-verified (TernaryProofs: `iexp_zero`, `iexp_range`, `iexp_eq_zero`, `iexpGpu_eq`)]*  Over every Q16 argument $d\in[-12L,0]$:

- $|\mathrm{iexp}(d)/2^{30}-e^{d/2^{16}}|\le5.6\cdot10^{-5}$, with relative error $\le1.2\cdot10^{-4}$;
- $\mathrm{iexp}(0)=1073682383=2^{30}-59441$, so every softmax sum is at least $2^{30}-59441>0$;
- $\mathrm{iexp}(d)=0$ for $d<-1408199$ (about $-21.5$ nats).

$\mathrm{iexp}$ is **not monotone**. At each octave boundary ($d\equiv -L+1 \pmod L$) it steps down by a relative
$3.1\cdot10^{-5}$. On $[-40L,0]$ there are 16 such steps, between $d=-kL$ and $d=-kL+1$ (the largest is 16743 units at
$k=1$). The cause is that twice the cubic's value at $r=-L+1$ is below its value at $r=0$ ($2\cdot536824449<
1073682383$).

*Proof.* Exhaustive evaluation of the specification (`tern/intref.py`) on every integer of the range, against float64
`exp`. This is a computed fact about a fixed finite function, not an asymptotic bound. ∎

None of the softmax's properties (Corollary 2.6, the order independence, Theorem 5.4) needs monotonicity. The step
only means that a key scoring $2^{-16}$ nats lower can get a probability larger by one part in 32,000.

**iln.** The cross-entropy needs $\ln$ of a Q30 sum $S\in(0,2^{62})$. Write $S=f\cdot2^{k-30}$ with
$k=\mathrm{bitlen}(S)-1$ and the mantissa $f\in[2^{30},2^{31})$. Then
$\mathrm{iln}(S)=\mathrm{rshr}((k-30)\cdot744261118+\mathrm{poly}_6(f-2^{30}),14)$ in Q16, with a pinned degree-6
polynomial for $\ln(1+u)$ in Q30. Its error is at most $1.5\cdot10^{-6}$ nats from the polynomial plus $2^{-17}$ from
rounding (`docs/integer_training.md`). A row dominated by one logit has sum $\mathrm{iexp}(0)<2^{30}$, so its loss can
be $-5.6\cdot10^{-5}$ nats rather than 0. That is a documented artifact of the format.

### 2.4 Counter-based randomness and stochastic rounding

**Definition 2.12 (PRNG).** $\mathrm{lowbias32}$ is Wellons' 32-bit integer hash (xor-shift-multiply, a bijection of
$\{0,\dots,2^{32}-1\}$). A stream is keyed by $\kappa(\sigma,c)=\mathrm{lowbias32}(\sigma_{\rm lo}\oplus
\mathrm{lowbias32}(c_{\rm lo}))\oplus\sigma_{\rm hi}$ for a 64-bit seed $\sigma$ and counter $c$. The draw for element
$i$ is $h_i=\mathrm{lowbias32}((i+\kappa)\bmod2^{32})$. Each use has its own stream: the dX and dW quantizers of each
site are keyed by $(\sigma+2^{32},\,256t+2j+w)$, the rule of tensor $k$ by $(\sigma+(1000+k)2^{32}, t_k)$, and so on
(`docs/integer_hybrid.md` "PRNG streams").

Every draw is a function of (seed, counter, flat element index) only, not of the visiting order. This is what makes
a randomized step deterministic (Theorem 5.2). The hash is not a cryptographic or statistically certified generator.
The unbiasedness statements below are about the idealized case $h_i\sim U\{0,\dots,2^{32}-1\}$ independently.

**Definition 2.13 (stochastic rounding).** $\mathrm{SR}_k(v;u)=\lfloor (v+u)/2^k\rfloor$ for $u\in\{0,\dots,2^k-1\}$
(the low $k$ bits of a draw).

**Lemma 2.14 (SR is unbiased).** *[Lean-verified (TernaryProofs: `sr_unbiased`, `sr_expectation`)]*  If $u\sim U\{0,\dots,2^k-1\}$ then $\mathbb E[\mathrm{SR}_k(v;u)]=v/2^k$ exactly.

*Proof.* Write $v=2^kq+\rho$ with $0\le\rho<2^k$. Then $\mathrm{SR}_k=q+[u\ge 2^k-\rho]$, which equals $q+1$ for
exactly $\rho$ of the $2^k$ values of $u$. So the expectation is $q+\rho/2^k=v/2^k$. ∎

**Definition 2.15 (int8 stochastic error quantizer).** For a row $w$ with $m=\max_j|w_j|>0$ and $r_j\in[0,2^{32})$:
$q_j=\mathrm{sign}(w_j)\big(\lfloor127|w_j|/m\rfloor+[\,r_jm<\rho_j2^{32}\,]\big)$ with $\rho_j=127|w_j|-m\lfloor
127|w_j|/m\rfloor$. Its value is $q_jm/127$.

**Lemma 2.16 (near-unbiased quantizer).** *[Lean-verified (TernaryProofs: `quantizer_count`, `quantizer_bias`)]*  With $r_j\sim U[0,2^{32})$,
$\mathbb E[|q_j|]=127|w_j|/m+\delta_j$ with $0\le\delta_j<2^{-32}$.

*Proof.* The number of $r\in[0,2^{32})$ with $rm<\rho 2^{32}$ is $\lceil\rho2^{32}/m\rceil$, which lies in
$[\rho2^{32}/m,\ \rho2^{32}/m+1)$. Divide by $2^{32}$. ∎

---

## 3. The model

Shapes: vocabulary $V$, width $D$, $N_L$ layers, $H$ heads of size $D_H=D/H$, code width $F$, $B\times T$ tokens per
step ($N=BT$ rows). The flagship: $V=3^{11}$, $D=768$, $N_L=12$, $H=8$ ($D_H=96$), $F=80$, $B\times T=4\times1024$.

### 3.1 Parameters

Every matrix $W$ (the embedding $E$ ($V\times D$), and per layer $W_{qkv}$ ($3D\times D$), $W_o$ ($D\times D$),
$W_{xy}$ ($2F\times D$), $C^\top$ ($D\times F^2$), the group scorer $G$ ($N_G\times D$)) is stored as:

- an **int16 master** $P$ with $|P|\le32512=127\cdot256$, and a **per-row scale** $e_r$ in Q32 ($e_r<2^{29}$), with
  real value $P_{rc}e_r/2^{40}$;
- the **int8 copy** $W_8=\mathrm{rshr}(P,8)$ ($|W_8|\le127$, real value $W_8e/2^{32}$), which every product reads.

Gains (attention norm, FFN norm, final norm) are int32 Q16. A **trit E** keeps $P=t\ll8$ with $t\in\{-1,0,1\}$, so
its int8 copy is $t$ itself and its real row is $t\cdot e_r/2^{32}$.

### 3.2 Embedding and the integer RMSNorm

The residual stream is int32 Q16. The embedding is $x_0=\mathrm{clamp}(\mathrm{rshr}(E_8[\mathrm{tok}]\cdot
e_{\mathrm{tok}},16))$.

**Definition 3.1 (inorm).** For a row $x\in\mathbb Z^D$ (Q16) with gains $g$ (Q16) and base width $D_0$
($1\le D_0\le D$, Section 9.3):

1. $v=\mathrm{sat}_{32}(\mathrm{rshr}(x\odot g,16))$, $m=\max|v|$;
2. $s=\max(\mathrm{bitlen}(\max|x|)-24,0)$, $z=\mathrm{rshr}(x,s)$ (so $|z|<2^{24}$);
3. $\mu=\lfloor\sum z^2/D_0\rfloor+\lfloor\epsilon_2/4^s\rfloor$ with $\epsilon_2=\mathrm{round}(10^{-5}2^{32})$;
   $r=\mathrm{isqrt}(\mu\cdot2^{14})$ (the RMS times $2^7$, in units of $2^{s-16}$);
4. the int8 output $q=\mathrm{sign}(v)\lfloor(|v|\lfloor127\cdot2^{32}/m\rfloor+2^{31})/2^{32}\rfloor$ and the
   Q24 unit $a=\lfloor m\,2^{31}/(127\,r\,2^s)\rfloor$.

So $q\cdot a/2^{24}\approx g\odot x/\mathrm{rms}(x)$. The $1/\mathrm{rms}$ factor is a scale only and enters through
$a$ alone. The int8 vector depends on $v=x\odot g$, not on the RMS.

### 3.3 Linear maps

$\mathrm{lin}(q,a,W_8,e;s_2)=\mathrm{clamp}\big(\mathrm{rshr}(\mathrm{acc}\cdot\mathrm{rshr}(a\,e^\top,24),s_2)\big)$
with $\mathrm{acc}=qW_8^\top$, an exact int8 × int8 product. q, k, v are Q12 ($s_2=20$, clamped to $\pm(2^{20}-1)$),
the code projections Q16 ($s_2=16$, clamped to $\pm(2^{24}-1)$), the logits Q16.

### 3.4 Attention

1. **RoPE / YaRN.** $(x_1,x_2)\mapsto(\mathrm{rshr}(x_1c-x_2s,14),\mathrm{rshr}(x_1s+x_2c,14))$ with Q14 tables
   $(c,s)$ per (position, frequency), clamped to $\pm(2^{20}-1)$. YaRN tables (Peng et al. 2023) are tables like any
   other. Because $k$ is re-quantized per head vector, the YaRN temperature $(0.1\ln s+1)^2$ is folded into $q$'s
   table only.
2. **Quantized K, V and Q.** Per head vector $z$ with $M=\max|z|$ and $L$ levels ($L=4$: two balanced trits), the
   integer level is $n=\mathrm{sign}(z)\lfloor(2L|z|+M)/(2M)\rfloor\in[-L,L]$ and the scale is
   $s=\lfloor(2M+L)/(2L)\rfloor$, so $\hat z=ns$. The flagship quantizes K, V and Q this way (`qlevels=4`), with a
   straight-through backward.
3. **Scores.** $S_{ij}=\mathrm{rshr}((\hat q_i\cdot\hat k_j)\,\iota,23)$ in Q16 with
   $\iota=\mathrm{isqrt}(\lfloor2^{30}/D_H\rfloor)\approx2^{15}/\sqrt{D_H}$.
4. **Integer softmax** over the allowed keys $\mathcal A_i$ (the mask: Sections 7-8):
   $m_i=\max_{j\in\mathcal A_i}S_{ij}$, $e_{ij}=\mathrm{iexp}(S_{ij}-m_i)$, $\Sigma_i=\sum_{j\in\mathcal A_i}e_{ij}$,
   $p_{ij}=\mathrm{rdiv}_{15}(e_{ij},\Sigma_i)$ for $j\in\mathcal A_i$ and 0 otherwise.
5. **Output.** $O_i=\mathrm{satc}(\mathrm{rshr}(\sum_jp_{ij}\hat v_j,11))$ (Q16), then $\mathrm{quant}$ (absmax int8
   + unit) into $W_o$, added to the residual with saturation.

### 3.5 The triadic FFN

**Definition 3.2 (codes).** Let $p=\mathrm{lin}(h_m,W_{xy})\in\mathbb Z^{2F}$ (Q16) and split it into halves
$p^x,p^y\in\mathbb Z^F$. For each half with $M=\max|p|$ and $C_Q$ levels (flagship $C_Q=45$):
$$c_8=\mathrm{sign}(p)\Big\lfloor\frac{|p|\lfloor C_Q2^{32}/M\rfloor+2^{31}}{2^{32}}\Big\rfloor\in[-C_Q,C_Q],\quad
n=\mathrm{isqrt}\big(\textstyle\sum p^2+4295\big),\quad a_c=\Big\lfloor\frac{M\,2^{32}}{C_Q\,n}\Big\rfloor .$$
The code's real value is $c_8a_c/2^{32}\approx p/\|p\|$. The **pair code** is
$\pi=c_8^x\otimes c_8^y\in\mathbb Z^{F^2}$ ($|\pi_{ij}|\le C_Q^2=2025$, exact in half precision) with unit
$a_\pi=\mathrm{rshr}(a_c^xa_c^y,24)$.

**Definition 3.3 (triadic FFN).** $y=\mathrm{clamp}\big(x_m+\mathrm{rshr}(\pi C_8^\top\cdot
\mathrm{rshr}(\mathrm{rshr}(a_\pi\sigma_{D_0},14)\,e_C,34),22)\big)$ with $\sigma_{D_0}=\mathrm{isqrt}(D_0\ll28)
\approx2^{14}\sqrt{D_0}$.

In real numbers (all roundings removed) it is the map
$$\mathrm{FFN}(h)=\sqrt{D_0}\;C\,\big(\hat x\otimes\hat y\big),\qquad \hat x=\frac{W_xh}{\|W_xh\|},\ \hat
y=\frac{W_yh}{\|W_yh\|},$$
with $C\in\mathbb R^{D\times F^2}$. There is no activation function. It comes from Overmann's triadic memory.

**Proposition 3.4 (the real triadic FFN).** *[proof in this paper, not machine-checked]* 

1. *Bilinear form.* For any direction $u$, $u^\top\mathrm{FFN}(h)=\sqrt{D_0}\,\hat x^\top M_u\hat y$ with
   $M_u=\mathrm{reshape}_{F\times F}(u^\top C)$, a matrix that does not depend on the input.
2. *Scale invariance.* $\mathrm{FFN}(\lambda h)=\mathrm{FFN}(h)$ for every $\lambda>0$, and $\mathrm{FFN}(-h)=\mathrm{FFN}(h)$.
3. *Boundedness.* $\|\mathrm{FFN}(h)\|\le\sqrt{D_0}\,\|C\|_2$, whatever $h$.
4. *Tucker-2 form.* As a function of the unnormalized $(W_xh,W_yh)$ it is the third-order tensor
   $\mathcal B=C\times_2W_x^\top\times_3W_y^\top$ applied after normalizing each factor. The "elementwise" bilinear
   GLU $(W_1h\odot W_2h)W_3$ is the diagonal (CP-like) special case.

*Proof.* (1) $u^\top C(\hat x\otimes\hat y)=\sum_{ij}(u^\top C)_{(ij)}\hat x_i\hat y_j$. (2) Normalization removes
$\lambda>0$; for $\lambda=-1$ both halves change sign and the product does not. (3)
$\|\hat x\otimes\hat y\|_2=\|\hat x\|\|\hat y\|=1$. (4) Expand $\hat x\otimes\hat y$. ∎

In integers, (2) holds only up to rounding, because $c_8$ and $a_c$ are computed from $p$. Section 9.2 shows that the
coupling through $\|p\|$ and $\max|p|$ is exactly what makes the FFN-widening construction delicate.

### 3.6 Heads and loss

**Flat head.** Logits $\ell=\mathrm{lin}(h_f,E)$ (Q16, tied). Loss per position: $m=\max\ell$,
$\Sigma=\sum_v\mathrm{iexp}(\ell_v-m)$, $\mathcal L=\mathrm{iln}(\Sigma)-(\ell_y-m)$ (Q16 nats), and
$d\ell_v=\mathrm{rdiv}_{24}(\mathrm{iexp}(\ell_v-m),\Sigma)-2^{24}[v=y]$ (Q24). Masked targets (SFT) give loss 0 and
$d\ell=0$.

**Two-level head.** Section 6.

---

## 4. The training step

### 4.1 Backward

The backward pass is the exact derivative of the real-valued model, evaluated in integers, with straight-through
estimators for the K / V / Q quantizers and the int8 norm outputs. Activation gradients are int32 Q24 with counted
saturation. The two products through every weight are:

- **dX** (input gradient). The row $w=dY\odot e$ is quantized per **row** (token) to int8 by Definition 2.15, after a
  pre-shift to 30 bits, multiplied exactly by $W_8$, and rescaled: $dX=\mathrm{satc}(\mathrm{rshr}(qW_8\cdot
  c,40-k))$ with $c=\lfloor(m'2^8+63)/127\rfloor$.
- **dW** (the rule's input). The errors $u=dY\odot a$ are quantized with one scale per **output channel** (a 22-bit
  pre-shift), the exact product $G=q^\top X_8$ is formed, and it is rescaled per row to int32 Q20.

The diagnosis that led to per-channel dW scales (`docs/integer_hybrid.md` "Diagnosis") is in Section 10.1. With a
single scale per call, the q / k gradients (30× smaller than v's inside the same $W_{qkv}$) had cosine 0.973-0.991 to
their expectation, and 5100 of 8192 embedding rows got no gradient at all in a step. One scale per channel gives
cosine ≥ 0.998 for every tensor.

The attention backward in Q24 / Q15 is: $dP=\mathrm{rshr}(dO\,\hat v^\top,12)$,
$\rho_i=\mathrm{rshr}(\sum_jp_{ij}dP_{ij},15)$, $dS=\mathrm{rshr}(p(dP-\rho),15)$, $dS'=\mathrm{rshr}(dS\,\iota,15)$,
$dQ=\mathrm{rshr}(dS'\hat K,12)$, $d\hat K=\mathrm{rshr}(dS'^\top Q,12)$ (in exact column blocks, Lemma 2.7), and
$d\hat V=\mathrm{rshr}(p^\top dO,15)$. The codes' backward goes through the L2 norm with the reciprocal
$\lfloor2^{62}/n\rfloor$ and dynamic shifts.

### 4.2 Global clipping

$S_2=\sum_{\rm mats}(\sum G^2)\gg24+\sum_{\rm gains}(\sum G^2)\gg32$ (exact, int128), and when $S_2>(N2^8)^2$ the step
multiplies every gradient by $g_{\rm mul}=\lfloor N2^{24}/\mathrm{isqrt}(S_2)\rfloor$ (Q16). This is the integer
counterpart of `clip_grad_norm(1.0)` on the mean loss.

### 4.3 The rule `srm`

For a tensor (per row for matrices, per tensor for gains), with integer gradient $G$:

1. $g=\mathrm{rshr}(Gg_{\rm mul},16)$; the running mean square (int128, Q8) and the bias weight $c$ (Q32) are
   updated **before** use (no lag): $r_2\leftarrow r_2-(r_2\gg7)+(\overline{g^2}\gg7)$,
   $c\leftarrow c-(c\gg7)+2^{25}$, i.e. $\beta=1-2^{-7}$.
2. $\hat r=\mathrm{isqrt}((r_2\,2^{32}/c)\,2^8)$, and $(K,S)$ is the largest-$S$ pair with
   $K=\lfloor 2^{16+S+8}/\hat r\rfloor<2^{31}$, so that $z=\mathrm{sat}_{32}((gK)\gg S)\approx2^{16}g/\mathrm{rms}$.
3. Momentum (int16 Q11): $M'=\mathrm{clamp}_{32767}\big(M+\lfloor(\mathrm{clamp}(\mathrm{rshr}(z,5))-M+(h\gg16)\bmod
   8)/8\rfloor\big)$.
4. Step: $v=2^{16}P-\lfloor M'L/2^{11}\rfloor-\lfloor P\lambda_{wd}/2^{16}\rfloor$ with
   $L=\min(\lfloor\mathrm{lr}\,2^{24}/e\rfloor,2^{31}-1)$, then $P'=\mathrm{SR}_{16}(v;h\bmod2^{16})$. A row whose
   values would exceed 32512 is halved, and $e$ doubled. A row whose maximum falls below 8129 is doubled, and $e$
   halved (powers of two, so the real value is kept up to the rounding).

Decoupled weight decay ($\lambda_{wd}=\mathrm{lr}/10$) applies to matrices, not gains. State per matrix entry: int16
master + int8 copy + int16 momentum = 5 bytes (AdamW in fp32: 12), plus 16 bytes of normalizer and 8 of scale per
row.

**Proposition 4.1 (properties of `srm`).** *[(1), (2): instances of Lemma 2.14 (Lean-verified); (3): proof in this paper, not machine-checked]*  In the idealized model where the hash draws are uniform:

1. *(Momentum.)* Before its clamps, $\mathbb E[M'\mid M,z]=\tfrac78M+\tfrac18\mathrm{rshr}(z,5)$ exactly: an
   unbiased stochastically rounded EMA with coefficient 7/8. $|M'|\le32767$ always.
2. *(Step.)* Before the row renormalization, $\mathbb E[P'\mid v]=v/2^{16}$ (Lemma 2.14).
3. *(Normalizer, real idealization.)* Ignore roundings and take $c_t=1-\beta^t$ (bias correction). With the current
   step folded in, the group RMS of $\hat g=g/\sqrt{r_2/c}$ satisfies $\mathrm{rms}(\hat g)\le
   \sqrt{c_t/(1-\beta)}\le(1-\beta)^{-1/2}=\sqrt{128}\approx11.3$, however large the gradient.

*Proof.* (1) Write $x=\mathrm{rshr}(z,5)-M$ and $u=(h\gg16)\bmod8$, uniform on $\{0..7\}$. Then
$\mathbb E\lfloor(x+u)/8\rfloor=x/8$ by Lemma 2.14 with $k=3$. (2) Lemma 2.14 with $k=16$. (3)
$r_2\ge(1-\beta)\overline{g^2}$, since the other terms are non-negative. So
$\overline{\hat g^2}=\overline{g^2}c_t/r_2\le c_t/(1-\beta)$. ∎

Item 3 is why the normalizer runs without lag. With the trit rule's one-step lag, a gradient spike after quiet steps
passes through unnormalized, and on a smoke run it collapsed one-element scales to the 1-LSB clamp within 40 steps
(`docs/integer_params.md`).

### 4.4 The trit update (the ternary embedding)

$E$'s trits $t\in\{-1,0,1\}$ carry int8 accumulators $A$ with $F_a=5$ fraction bits (units of $2^{-5}$ of a level).
Per step, with a per-tensor normalizer $(K,S)$ as above (lagged one step), pressure gain $\eta=2\gamma/\tau$ and
decay $\gamma$ (both scaled by the lr schedule):
$$\delta=\mathrm{sat}_{32}((gK)\gg S),\quad u=\mathrm{sat}_{32}\big(\lfloor A(2^{16}-\gamma)/2^{F_a}\rfloor+\delta\big),\quad
d=[u>2^{17}]-[u<-2^{17}],$$
$$t'=\mathrm{clamp}_1(t-d),\quad u\leftarrow0\text{ where }t'\neq t,\quad
A'=\mathrm{clamp}\big(\lfloor(u+(h\gg(16+F_a)))/2^{16-F_a}\rfloor,\,-4\cdot2^{F_a},\,\min(4\cdot2^{F_a},127)\big).$$

**Proposition 4.2 (trit-update invariants).** *[Lean-verified (TernaryProofs: `trit_acc_int8`, `trit_flip_iff`, `trit_flip_resets`, `trit_noclip`, `trit_nosat_eq`)]*  For every input: $t'\in\{-1,0,1\}$; $|t'-t|\le1$ (one notch per step);
a trit moves only when the decayed pressure exceeds two levels; a moved trit's accumulator restarts at exactly 0 (with $u=0$ the draw $h\gg(16+F_a)<2^{16-F_a}$ rounds
down to 0); $A'\in[-128,127]$ fits int8. *Proof:* read off the definition (clamps and indicator values). ∎

This is Helwegen et al.'s Bop idea (a binary weight flips when an accumulated gradient signal passes a threshold) in
a ternary, integer, stochastically rounded form. No float latent weight exists.

### 4.5 Schedules

Warmup-stable-decay (`sched=wsd`): linear warmup over the first 10 % of the steps, a constant lr, then a linear decay
to $0.1\times$ over the last 20 % (flagship). The lr is an integer per step (Q32). The trit update's $\eta,\gamma$ are
scaled by $\lfloor\mathrm{lr}_t/\mathrm{lr}_{\rm peak}\rfloor$ in fixed point.

---

## 5. Exactness and determinism

### 5.1 The step as an integer function

Let $\Theta$ be the full training state: every master, scale, gain, momentum, normalizer ($r_2$ as two int64 limbs,
$c$, $t$), trit accumulator and step counter. Let $X_t$ be the step's token windows (and loss masks). Sections 2-4
define a map
$$\Theta_{t+1}=\Phi(\Theta_t,X_t,\sigma,t)$$
as a composition of the operations of Section 2 on integers.

**Assumption 5.1 (bounds).** Every intermediate of $\Phi$ is either (a) inside the machine word that holds it, as
proven by the bounds below and asserted in `Cfg` (the spec refuses other shapes), or (b) saturated by an explicit
`satc` / `clamp` of the specification (counted).

**Theorem 5.2 (determinism and schedule independence).** *[steps (i)-(ii) Lean-verified (TernaryProofs: `wsum_perm`, `wrapping_sum`, `wrapping_sum_exact`); the induction over the operation graph: proof in this paper, not machine-checked]*  Under Assumption 5.1, any implementation that evaluates
each operation of $\Phi$ (each integer sum by any order and bracketing of its terms, each draw by its
(seed, counter, index) formula) produces the same $\Theta_{t+1}$ bit for bit. In particular the result does not
depend on thread count, GPU tile schedule, reduction trees, the number of devices a sum is split over, or the device.

*Proof.* (i) $(\mathbb Z,+)$ is a commutative monoid. A finite sum's value does not depend on the order or the
bracketing of its terms (induction on the number of terms). (ii) Two's-complement int64 addition is addition in
$\mathbb Z/2^{64}$, so a wrapping sum equals the true sum reduced into $[-2^{63},2^{63})$, in any order. If the
true sum lies in that range, the int64 result equals it, even if partial sums wrapped (this is the formalized
statement `wrapping_sum_exact`). The bounds of Section 5.3 bound the sum of absolute values, which covers every
order and every partial sum. (iii) Every other operation (rshr, floor division, isqrt, iexp, max) is a
function of its integer arguments. (iv) Every random draw depends only on (seed, counter, index) (Definition 2.12).
By induction over the operation graph of $\Phi$, every value is determined. ∎

Theorem 5.2 is a statement about the specification. That a given binary (the compiled CPU trainer, the Metal kernels)
*implements* the specification is established by testing, not by proof (Section 10.2). The Metal kernels use float
accumulators inside the matrix units. They are exact because every partial sum is an integer below $2^{24}$ (int8 ×
int8 products, flushed into int32 every 1024 terms, or every 64 terms for the 45-level pair code), and every integer
of magnitude below $2^{24}$ is exactly representable in fp32. The interpreter's simulation of the kernels checks this
bound on every launch it simulates.

**Corollary 5.3 (replay).** A run's state at step $t$ is a function of (initial state, data order, seed, $t$). A
stopped and resumed run equals an unstopped one. A crash replays to the same failure. A checkpoint can be reproduced
from its predecessor by anyone with the spec.

### 5.2 Recomputed attention

**Theorem 5.4 (stored = recomputed).** *[the blockwise sum / max lemmas Lean-verified (TernaryProofs: `blocks_sum`, `blocks_max`, `rshr_sum`); the assembly: proof in this paper, not machine-checked]*  The attention computed in three passes over key blocks (the maximum, then the
sum of $\mathrm{iexp}(S-m)$, then $p$ and $\sum p\hat v$), with nothing stored but each row's $(m_i,\Sigma_i)$, gives
the same $p$, $O$, $dQ$, $d\hat K$, $d\hat V$ as the stored attention. The same holds for any chunking of query rows in
the backward.

*Proof.* $m_i$ is a max, which is order-free. $\Sigma_i$ is an integer sum (Theorem 5.2). $p_{ij}$ is the same
function $\mathrm{rdiv}_{15}(\mathrm{iexp}(S_{ij}-m_i),\Sigma_i)$ of the same integers. The backward's column sums
over query chunks are integer sums of the same terms, combined by Lemma 2.7. ∎

The usual single-pass "online softmax" (FlashAttention) rescales the running sum by $e^{m_{\rm old}-m_{\rm new}}$.
With iexp that rescale is not exact: $\mathrm{iexp}(a)\mathrm{iexp}(b)\ne\mathrm{iexp}(a+b)$ after rounding. A base-2
exponent with integer scores makes the rescale a shift, but a shift drops low bits in an order-dependent way, so it
is deterministic for one order and still not order-independent (`docs/next_pretraining.md`). Hence the three passes.

### 5.3 Bounds

`tern/intref_hybrid.py` `Cfg` states and asserts the bounds. Representative ones, with $|q|,|\hat k|,|\hat v|\le2^{20}$,
$e<2^{29}$ and $|g|<2^4$:

| integer | bound | why |
|---|---|---|
| a lin product $\mathrm{acc}\cdot\mathrm{rshr}(ae,24)$ | $\le2^{55}$ at $D=1024$ | $m/\mathrm{rms}\le\sqrt D|g|$ |
| the cube's $\mathrm{acc}$ | $\le127^3F^2<2^{34}$ | $F\le90$ |
| softmax sum $\Sigma_i$ | $\le2^{30}T\le2^{43}$ | $\mathrm{iexp}\le2^{30}$ |
| $O=\sum_jp_{ij}\hat v_j$ | $\le(2^{15}+T/2)2^{20}<2^{36}$ | Corollary 2.6 |
| $dQ$ | $<2^{53}$ | the row's mass again |
| $d\hat V$ (a column) | $\le2^{15}2^{31}T\le2^{59}$ | no mass bound on columns |
| $d\hat K$ (a column) | $\le2^{52.1}T/\sqrt{D_H}$: $2^{62}$ at $T=1024$, **past $2^{63}$** at $T=8192$, $D_H<19$ | summed in blocks of 1024 rows, Lemma 2.7 |
| int8 × int8 GEMM partials on the matrix units | $127^2\cdot1024<2^{24}$ | exact in fp32 |
| pair-code GEMM partials ($C_Q=45$) | $64\cdot2025\cdot127<2^{24}$ | flushed every 64 terms; 72 terms could exceed it |
| the cube's row factor $a'e$ | $<2^{63}$ | requires $C_Q\ge43$ at $D=768$ |

The last row is a *design constraint the bounds imposed*: $C_Q=45$ is legal at d768 but not at d1024 ($C_Q\ge46$).
The bounds also cap the shapes: $D\le1024$, $F\le90$, $T\le8192$, $N\le2^{14}$, $N_L\le31$, $V\le2^{20}$ with the
two-level head.

### 5.4 Fail-stop preconditions

Some GPU helpers are exact only under a precondition: a float estimate of a quotient corrected by a bounded loop, or
a quotient that must fit 32 bits. Such a helper raises `gpu_fail(code)` when its input breaks the precondition,
rather than return a value. This guarantees *no silent inexactness*: a step either computes the specification's
integers or stops before any checkpoint is written. The Lean development proves the converse for several helpers:
inside their preconditions they return the exact floor quotient or root, and the `gpu_fail` path is unreachable.
`div127` equals $\lfloor a/127\rfloor$ for $0\le a<2^{63}$. `udiv` terminates within 5 rounds when the float estimate
is within a relative $2^{-21}$, $|a|<2^{62}$ and $b\ge1$. The reciprocal division and the K / V level estimate are
exact after one correction. One Newton step of `isqrt64` from a good estimate gives the root (Section 12). One real bug was found this way: a buffer overrun in the
diffusion context at d768, where a GPU hang had been the only symptom (`docs/diffusion.md`).

---

## 6. The two-level head

Tokens are split by a fixed map into $N_G$ groups of $S=V/N_G$ (flagship: $243\times729=3^{11}$; ids are 5 group
trits + 6 in-group trits after a permutation). Group scores $\gamma=\mathrm{lin}(h_f,G)$; token scores are the tied
$E$'s logits restricted to a group.
$$p(v)=p(g\mid h)\,p(v\mid g,h),\qquad g=\mathrm{grp}(v).$$

**Training loss.** For target $y$ in group $g$:
$\mathcal L=[\mathrm{iln}(\Sigma_\gamma)-(\gamma_g-m_\gamma)]+[\mathrm{iln}(\Sigma_g)-(\ell_y-m_g)]$, with each bracket
the flat loss over its own set. Gradients: $d\gamma=p_\gamma-\mathbb 1_g$ over all groups, and $d\ell_v=p_{v\mid
g}-\mathbb1_y$ for the $S$ tokens of $g$, 0 elsewhere.

**Theorem 6.1 (gathered head = dense head).** *[proof in this paper, not machine-checked]*  Computing only the $N_G$ group scores and the target group's $S$ token
scores per position (cost $NSD$ instead of $NVD$), together with only their backward, gives the same integers as the
dense computation of all $V$ logits followed by the same loss and backward.

*Proof.* (a) Forward: the loss reads only $\gamma$ and $\ell_{|g}$. (b) $d\ell$ is exactly 0 off the target group.
The dX quantizer's row maximum $m=\max_v|d\ell_ve_v|$ is unchanged by zeros. A zero entry quantizes to
$q=\mathrm{sign}(0)\cdot(\dots)=0$, and the rounding draw of entry $(n,v)$ is indexed by the dense stream's flat index
$nV+v$ in both computations, so the nonzero entries get the same draws. (c) In dW, a token's channel scale sees only
its own nonzero rows. Zero products add nothing to the exact sums. The one documented difference is diagnostic: the
dense path also *counted* clamps of logits the loss never reads. ∎

**Proposition 6.2 (normalization of the integer two-level distribution).** *[$p(v)\le p_\gamma$: Lean-verified (TernaryProofs: `head2_prod_le_group`, `head2_prod_fits`); the real-valued normalization and log decomposition: Lean-verified (`head2_normalized`, `head2_log`, `head2_flat`); the integer sum bound: proof in this paper, not machine-checked]*  At inference both levels are Q30:
$p_\gamma(g)=\mathrm{rdiv}_{30}(\cdot)$, $p_t(v)=\mathrm{rdiv}_{30}(\cdot)$, and $p(v)=\mathrm{rshr}(p_\gamma(g)p_t(v),30)$.
Then $0\le p(v)\le p_\gamma(\mathrm{grp}(v))$ and
$$\Big|\sum_vp(v)-2^{30}\Big|\le\frac{N_G}{2}+\frac{S}{2}\cdot\frac{\sum_gp_\gamma(g)}{2^{30}}+\frac V2\
\le\ \frac{N_G+S+V}{2}+\frac{N_GS}{2^{32}} .$$
For $3^{11}$ ($N_G=243$, $S=729$) that is $\le89{,}060$ units of $2^{-30}$, a relative $8.3\cdot10^{-5}$. No softmax spans the vocabulary:
each of the $1+N_G$ softmaxes is exact in one block, in any order.

*Proof.* $0\le p_t\le2^{30}$ (Lemma 2.5), so $p_\gamma p_t\le2^{30}p_\gamma$, and monotonicity of rshr gives
$p(v)\le p_\gamma$. For the sum: $\sum_{v\in g}p_\gamma p_t/2^{30}=p_\gamma\sum_{v\in g}p_t/2^{30}$, which differs
from $p_\gamma$ by at most $p_\gamma(S/2)/2^{30}$ (Corollary 2.6). Summing over groups and using
$|\sum_gp_\gamma-2^{30}|\le N_G/2$, plus at most $\tfrac12$ per token for the final rshr, gives the bound. ∎

**Theorem 6.3 (certified greedy decoding).** *[Lean-verified (TernaryProofs: `greedy_certified`, with `head2_prod_le_group`)]*  Scan the groups in decreasing $p_\gamma$ (ties: lower id). Score each
scanned group in full, and keep the best $(p(v),-v)$. Stop before the first group with $p_\gamma(g)<p^\ast$, the best
probability found so far. The result is $\arg\max_vp(v)$ over all $V$ tokens of the integer distribution of
Proposition 6.2, with ties broken toward the lower id.

*Proof.* Every unscanned group $g'$ comes after $g$ in the order, so $p_\gamma(g')\le p_\gamma(g)<p^\ast$. By
Proposition 6.2, every token $v'$ of $g'$ has $p(v')\le p_\gamma(g')<p^\ast$, so none can be the maximum or tie it.
Groups with $p_\gamma(g)=p^\ast$ are still scanned, which keeps the tie rule exact. ∎

The same bound gives exact top-k. On a 3^9 proxy the certified argmax needed 2.0-2.6 groups on average (exact top-10:
7-13). Sampling is exact level by level (group, then token).

**Remark 6.4 (why not a flat head plus a group scorer).** A flat softmax is exactly a two-level one with $p(g)$ =
the sum of its tokens' flat probabilities. But two-level training alone leaves each group's additive offset free (the
in-group softmax is invariant to it), so a model trained two-level has no calibrated flat mode. In the byte-level
proxy, mixed flat / two-level training kept the fast mode but the exact (flat) mode drifted by +0.04 to +0.69 bits
per byte. The project trains two-level only and uses the product as the full distribution.

---

## 7. Joint next-token and block-diffusion training

One set of weights is trained on two objectives. Every $M$-th step (flagship $M=2$) is a **block-diffusion** step in
the BD3-LM layout (Arriola et al. 2025), and the others are ordinary next-token steps.

**The doubled window.** A diffusion step takes clean windows of length $L$ ($d_{\rm len}=1024$) and forms $2L$ rows:
rows $0..L-1$ the clean tokens, rows $L..2L-1$ a noisy copy. Blocks have size $b=16$. In block $g$ with $n_g$
eligible positions, $k_g=1+\lfloor r_gn_g/2^{32}\rfloor\sim U\{1..n_g\}$ positions are replaced by a MASK id. The
masked positions are trained with weight $w=\min(n_g/k_g,8)$ (in Q16), and a noisy row sits at its clean twin's RoPE
position.

**Definition 7.1 (bd3 mask).** A clean $i<L$ attends to clean $j\le i$. A noisy $i\ge L$ attends to the noisy $j$ of
its own block ($\lfloor(j-L)/b\rfloor=\lfloor(i-L)/b\rfloor$) and to the clean $j$ of the earlier blocks
($\lfloor j/b\rfloor<\lfloor(i-L)/b\rfloor$).

**Theorem 7.2 (the clean half is the AR model).** *[proof in this paper, not machine-checked]*  In the doubled window, the activations of the clean rows (every
layer, hence their logits) equal those of a causal forward of the clean window alone, integer for integer. A noisy
block's rows depend only on the clean tokens of earlier blocks and on the noisy block itself.

*Proof.* By induction over layers. Every per-row operation (norms, lin, codes, cube, RoPE at the twin's position)
depends only on the row. In attention, a clean query's allowed set $\mathcal A_i=\{j\le i\}$ contains only clean
keys. Masked keys contribute $e_{ij}=0$ and are excluded from the max (Section 3.4), so $m_i,\Sigma_i,p_{ij},O_i$
equal the causal window's (Lemma 8.1 below). The noisy statement is the same argument with Definition 7.1's allowed
set. ∎

So at inference a block's context is exactly the AR decoder's KV cache of the prefix. One model serves both decoders.
Theorem 7.2 is also tested as an integer equality (`tests/test_hybrid_bd3.py`).

**Proposition 7.3 (the reported diffusion number is an upper bound).** *[proof in this paper, not machine-checked]*  For a block $x$ of $n$ positions with clean
context $c$, let $q_\theta(x_i\mid x_U,c)$ be the model's prediction of position $i$ from the unmasked set $U$.
Then
$$\mathbb E_{k\sim U\{1..n\}}\,\mathbb E_{|M|=k}\Big[\frac nk\sum_{i\in M}-\log q_\theta(x_i\mid x_{\bar M},c)\Big]
=\mathbb E_{\sigma}\Big[\sum_{t=1}^n-\log q_\theta(x_{\sigma(t)}\mid x_{\sigma(<t)},c)\Big]\ \ge\
-\log\,\mathbb E_\sigma\prod_tq_\theta(x_{\sigma(t)}\mid x_{\sigma(<t)},c),$$
with $\sigma$ a uniformly random order. The left side is the uncapped weighted masked loss. The middle is the
expected any-order autoregressive NLL. The right side is the NLL of the order-mixture model.

*Proof.* Under a uniform order, at step $t$ the set of still-masked positions is a uniform $k$-subset with
$k=n-t+1$, and the predicted position is uniform in it. So $\mathbb E[-\log q(x_{\sigma(t)}\mid\cdot)]=\mathbb
E_{|M|=k}[\tfrac1k\sum_{i\in M}-\log q(x_i\mid x_{\bar M})]$. Sum over $t$ (that is, over $k=1..n$, each once) and
write the sum as $n\,\mathbb E_{k\sim U}$. The inequality is Jensen's for $-\log$. ∎

The trainer's `vald` is the left side, estimated with one sampled mask per block and **no cap**, per eligible token.
The training loss caps the weight at 8, which lowers the weight of blocks with one or two masks. So the training
objective is not exactly this bound. The bound is the any-order ARM / masked-diffusion bound of the literature
(Section 11). The proposition only records it for this estimator.

---

## 8. Local / global attention and exact block skipping

Each (layer, head) has a window $W$ ($W=0$: global). A local query $i$ attends to the keys $j$ of its mask with
$|\mathrm{pos}(i)-\mathrm{pos}(j)|<W$, plus the sinks $\mathrm{pos}(j)<S_{\rm k}$ (StreamingLLM). The window is only a
further mask on the keys.

**Lemma 8.1 (masked keys are absent).** *[Lean-verified (TernaryProofs: `masked_sum`, `zero_terms_sum`, `dead_key_prob`, `attn_bwd_zero`)]*  Let $\mathcal A_i\subseteq\mathcal K$ and set $e_{ij}=0$ for
$j\notin\mathcal A_i$, with $m_i$ taken over $\mathcal A_i$ only. Then $\Sigma_i$, $p_{i\cdot}$, $O_i$ and the row's
backward terms ($dP_{ij}$ masked to 0, $\rho_i$, $dS$, $dQ_i$, and its contributions to the $d\hat K,d\hat V$ column
sums) are those of the attention restricted to $\mathcal A_i$.

*Proof.* Every one of them is a sum over $j$ of terms with a factor $e_{ij}$, $p_{ij}$ or $dS_{ij}$, all 0 for
$j\notin\mathcal A_i$. A zero term does not change an integer sum, and the max excludes them by definition. ∎

**Theorem 8.2 (exact tile skipping).** *[Lean-verified (TernaryProofs: `tile_skip`, with `wsum_perm` for the re-tiling)]*  Partition the $(i,j)$ plane into tiles (32 × 32 in the kernels). Every kernel
may skip any tile, or any 32-key slice, that contains no allowed pair, and may size its grid to the tiles that remain.
The result is identical to the full computation, under the causal, block-causal and bd3 masks and any per-head
windows with sinks.

*Proof.* A skipped tile's terms are all zero (Lemma 8.1), so skipping removes only zero summands from exact integer
sums (Theorem 5.2). Which threadgroup computes which tile changes only the summation order. ∎

**Corollary 8.3.** (a) With every head global the windowed trainer computes the unwindowed integers bit for bit. (b)
A local head never sees a relative distance $\ge W$ (apart from the sinks), so its integers at any context length
equal those at length $W$. It needs no positional extrapolation.

Measured on next6 checkpoints without training (Section 10.5), the per-head layout with $W=512$ (60 of 96 heads local)
costs $\le0.002$ nats at 4k. Training speedups of 1.15-1.68× at 4-8k on a 4-layer model come from the skipped tiles.

---

## 9. Exact growth and expert conversions

All statements in this section are integer equalities of the forward (the logits) for every input.

### 9.1 Depth

**Theorem 9.1 (zero-output layers).** *[Lean-verified (TernaryProofs: `zero_layer_identity`)]*  Insert a layer whose $W_o$ and $C$ masters are 0, with any other parameters.
For every input the layer is the identity on the residual stream. So any insertion of such layers preserves every
logit.

*Proof.* The int8 copies are $\mathrm{rshr}(0,8)=0$, so $\mathrm{acc}=0$, and
$\mathrm{rshr}(0\cdot\mu,s)=0$ for every multiplier $\mu$. Then $x_m=\mathrm{satc}(x+0)=x$, since $|x|\le2^{31}-1$
already, and likewise $x'=x_m$. Nothing else of the layer reaches the residual stream. ∎

The new layer is not dead: $dW_o=dY\,a_o\otimes o_8$ and $dC=dY\,a_\pi\otimes\pi$ are nonzero at the first step, and
the input side receives gradient once those int8 copies leave 0. This is the zero-initialized-output growth of
LLaMA Pro (Wu et al. 2024) and ReZero-style initializations. The integer setting makes the claim exactly testable.

### 9.2 FFN width

**Theorem 9.2 (zero code rows).** *[the per-layer step Lean-verified (TernaryProofs: `codes_pad`, `absmax_append_le`); the composition through the cube: proof in this paper, not machine-checked]*  Widen $F\to F_2$ by appending rows of $W_{xy}$ that are **zero** (and arbitrary
new columns of $C$). Then every logit is preserved.

*Proof.* A zero row gives $p_{\rm new}=0$. So per half $\max|p|$ and $\sum p^2$ are the same integers, $c_8$, $n$,
$a_c$ and $a_\pi$ of the old units are unchanged, and the new codes are 0. Every pair reading a new code is 0, and
$\pi C_8^\top$ adds only zero terms. ∎

**Proposition 9.3 (the other wiring is not exact).** *[a measured counterexample, not machine-checked]*  Nonzero new $W_{xy}$ rows with zero new $C$ columns change the
function in general, because the code of every unit of a half depends on the whole half through $n=\mathrm{isqrt}(\sum
p^2+\epsilon)$ and the shared absmax. On a small model (d32, $F$ 6 → 8), $n$ changed in 80 of 80 halves and every
logit changed.

*Proof.* One counterexample suffices; the measured one is in `docs/grow.md`. ∎

### 9.3 Residual width and the base width $D_0$

**Theorem 9.4 (zero-padded residual).** *[the norm step Lean-verified (TernaryProofs: `inorm_pad`); the induction over layers: proof in this paper, not machine-checked]*  Widen $D\to D_2$ (more heads at fixed $D_H$). Make zero: $E$'s new columns,
every row writing a new residual dimension ($W_o$, $C$, the projector), and the new heads' $W_v$ rows. Keep the
divisor $D_0$ (the source's $D$) in every RMSNorm mean and in the cube's $\sqrt{D_0}$. Then every logit is preserved,
and the new dimensions stay exactly 0 through every layer.

*Proof.* Induction over layers. Suppose the new residual dims are 0 on entry. Then in inorm $\max|x|$, $s$,
$\sum z^2$ and hence $\mu$ (divided by $D_0$, not $D_2$) are unchanged. So $r$, $m$ and $a$ are unchanged and the
new int8 entries are 0. The old rows' products add zero terms from the new columns. The new heads have $\hat v=0$, so
their output is 0, and the absmax and unit of $o_8$ are unchanged. Every row writing a new dim is 0, so the new dims
stay 0. The cube's $\sigma_{D_0}$ is unchanged by construction. ∎

Without $D_0$ the norms' units change by the integer roundings of $\lfloor\sum/n\rfloor$ and isqrt, which no gain can
absorb. More heads at a *fixed* $D$ change $D_H$, and with it $\iota$, the RoPE frequencies and the K / V
quantization groups, so that growth is not exact.

**Remark 9.5 (optimizer state and training dynamics).** Growth preserves the function, not the training trajectory.
Source tensors keep their momentum and normalizer state. New tensors start fresh, and new $W_{xy}$ rows get their
half's mean $r_2$: a zero $r_2$ next to a converged bias weight would make their first steps about 11× too large. The
PRNG streams are keyed by layer index, so a moved layer draws different numbers. "Grown by nothing" reproduces the
source's next two steps bit for bit (tested). A 2026 depth-growth study argues for *resetting* optimizer state after
growth (Section 11); our default keeps it, and which is better here is untested.

### 9.4 Dense ↔ experts

The cube's output is a sum over pairs: $\pi C_8^\top=\sum_{(i,j)}\pi_{ij}C_{8,(ij)}$.

**Theorem 9.6 (partition into experts).** *[Lean-verified (TernaryProofs: `partition_sum`, `experts_exact`; per-expert rounding is not exact: `experts_round_each_ne`)]*  For any partition $\{P_1,\dots,P_E\}$ of the $F^2$ pairs, let expert $e$
return its partial int64 sum $A_e=\sum_{(ij)\in P_e}\pi_{ij}C_{8,(ij)}$, and apply the scale, rounding and residual
once to $\sum_eA_e$. The result equals the dense FFN bit for bit. Rounding each expert's output separately is not
exact.

*Proof.* $\sum_eA_e=\pi C_8^\top$ as integer sums (Theorem 5.2). The epilogue is the same function of the same
integer. Measured: per-expert rounding differs by 2-5 units per layer (pile5, 12 layers). ∎

**Corollary 9.7 (exact conditional computation).** *[follows from `zero_terms_sum` (Lean-verified); the measurement is not]*  An expert whose pairs all have a zero code factor for a token
contributes $A_e=0$ and may be skipped exactly. "Which experts have a nonzero code" is an exact integer router. On
the trained pile5 model 2.3-2.5 % of codes are exactly 0 (the rounding floor at $C_Q=45$), and about 0 % of
(token, group) pairs are entirely zero for 4-40 groups. So this exact skipping saves nothing on current models.

**Theorem 9.8 (upcycling with gates summing to one).** *[Lean-verified (TernaryProofs: `upcycle_exact`)]*  Let every expert be an exact copy of the FFN (so $y_e=y$), and
combine $\mathrm{rshr}(\sum_eg_ey_e,f)$ with non-negative integer gates satisfying $\sum_eg_e=2^f$ exactly (top-1
0/1 gating: $f=0$). The output is $y$ for every routing.

*Proof.* $\sum_eg_ey=2^fy$ and $\mathrm{rshr}(2^fy,f)=y$. ∎

**Lemma 9.9 (exact 0/1 gating by ReLUs).** *[Lean-verified (TernaryProofs: `relu_gate`)]*  For $g\in\{0,1\}$ and $|y|\le B$:
$gy=\mathrm{relu}(y+B(g-1))-\mathrm{relu}(-y+B(g-1))$.

*Proof.* $g=1$: $\mathrm{relu}(y)-\mathrm{relu}(-y)=y$. $g=0$: both arguments are $\le0$ since $|y|\le B$. ∎

With integer router scores, a top-1 choice is a chain of $\max(a,b)=b+\mathrm{relu}(a-b)$ and clamped steps of
integer differences. Lemma 9.9 then compiles an MoE into a larger dense network that equals it exactly (it computes
every expert). The converse, MoE → a smaller dense model, is not exact.

---

## 10. Experiments

Hardware: one Apple M4 Pro (24 GB), shared with other jobs throughout. Every timing is noisy. Every result is a
single seed unless stated.

### 10.1 Matched-float parity (small scale)

TinyStories, batch 8 × 256, the same initialization (MLX's seed 0, quantized at load) and the same windows for all
three trainers (`docs/integer_hybrid.md` "Results"):

| run | integer (this paper) | float twin (tern, f32) | MLX (AdamW) |
|---|---:|---:|---:|
| d192, 2M tokens | **2.890** | 2.892 | 2.909 |
| d192, 10M tokens | **2.297** | 2.293 | 2.297 |
| d384 (F 56), 10M tokens | **2.200** | 2.226 | 2.227 |

The differences (≤ 0.026 nats) are within the seed spread seen elsewhere in the repository (0.05-0.3 nats at 1M
tokens on another preset), so the honest reading is "no measured cost at these scales". The integer gap was closed by
a sequence of fixes that are themselves informative:

1. a units bug in the codes' backward, found by comparing every activation gradient with MLX autodiff (after the fix,
   cosine ≥ 0.9996 everywhere);
2. evaluating the trained integer weights in the float model gives the same loss (2.3505 vs 2.3511): forward
   quantization costs nothing;
3. SR without momentum trails AdamW by 0.15 nats at 2M tokens *in float too*, and momentum 7/8 closes it;
4. per-channel dW error scales (Section 4.1).

### 10.2 Bit-exactness

**Across implementations (tests).** Reference (numpy) == interpreter (tensor code) == interpreter (simulated GPU
kernels) == compiled CPU == compiled Metal == `auto`, on every per-step log line and every state array (79 arrays,
3 steps, small shapes). Further checks: one step at the full d192 shape (147 arrays), d768 / $F$ 80 rows, $T$ up to 1100
past the 1024-row column blocks, the two-level head at 3^11, trit E, two-trit queries, windows, mixed AR / diffusion,
and growth. On a d768 checkpoint, stored vs recomputed attention gives all 419 checkpoint files byte for byte after 2
steps. At the flagship's options (2 layers), kernel changes left the log and the checkpoints byte for byte after
40 steps. A first checkpoint of the d192 10M run was reproduced byte for byte by a later binary that had moved the
rule from CPU tensor code to GPU kernels.

**The tests caught real divergence.** One early d768 run (`runs/hybrid-int-d768-l12-120m`) trained with GPU writes
past per-thread arrays: rows of more than 4096 values (F 80: $F^2=6400$) in the rule kernel. Its checkpoints are not
reproducible by the spec. It was found by comparing the CPU and GPU paths. This is what an exact spec buys: a
divergence is a bug, not noise.

**Against float (`docs/reproducibility.md`).** Smoke preset (dim 128, 2 layers), 100 steps, same data and seed, on
an earlier integer BitLinear trainer that uses the same formats and rule family:

| condition pair | MLX latent-free ternary | MLX float | tern integer |
|---|---|---|---|
| CPU vs GPU | loss Δ up to 0.129; 16 % of trits differ | loss Δ 4e-3; nearly all floats differ | 0 of 1,558,124 values differ |
| 1 vs 2 / 4 micro-batches | loss Δ 0.14-0.32; 13-14 % of trits | rel 2-4e-6 | data-parallel 1/2/4/8 workers (+GPU): identical |
| same run twice (GPU) | loss Δ 0.28; 16 % of trits | rel 1e-6 | identical |
| thread count | — | — | 1 vs 10 threads identical |

For ternary weights the float nondeterminism is not cosmetic: a rounding difference near a flip threshold moves a
trit, and the trajectories separate (16 % of trits after 100 steps). Caveat: this was measured at smoke scale on the
earlier trainer. The flagship trainer's bit-exactness rests on the tests above, not on a long-run cross-device
comparison.

### 10.3 Growth on a real checkpoint

`runs/mix-d768-l12-v3-decay15m/step_247804` (d768, 12 layers, $V$ 32768) was grown to 24 layers; to 24 layers with
$F$ 90; to d960 / 10 heads ($D_0=768$); and all three at once. For each, 3 × 32 random tokens (3,145,728 logits)
and, where run, 3 × 64 FineWeb-Edu tokens (6,291,456 logits) were compared: **every logit was equal**. Whether
continued training of a grown model saves compute (the point of LiGO / MSG / stacking) has **not** been measured;
continued training has been run only in a CPU test.

### 10.4 Dense → experts, measured

On pile5 (d768, 12 layers), splitting every cube's 6400 pairs into 8 random, 16 contiguous or 5 by-x-code groups,
with one rounding after the sum, gave every layer's output and the logits identical to the dense model (256 held-out
tokens). Per-expert rounding differed by 2-5 units per layer.

### 10.5 The flagship run (`runs/next6`)

**Configuration** (from `runs/next6/cfg.npy`, `sched.npy`, the docs): $V=3^{11}$ with the two-level head ($N_G=243$
groups of 729, groups from context vectors of an earlier model), $D=768$, 12 layers, 8 heads ($D_H=96$), $F=80$, two-
trit K / V ($L=4$) and two-trit queries (`qlevels=4`), codes at $C_Q=45$, a **ternary embedding / tied head**
trained by the trit update ($\gamma=5\cdot10^{-4}$, $\tau=0.05$, $F_a=5$, frozen row scales), YaRN tables for 4096
over 1024 from step 1, `mixed=2` (every other step block diffusion, $d_{\rm len}=1024$, $b=16$), $B\times T=4\times
1024$, all heads global (the local / global layout is planned for the long-context phase). Schedule: wsd, warmup
31,744 steps (10 %), peak lr $268435\cdot2^{-32}\approx6.25\cdot10^{-5}$, linear decay to 0.1× over the last 63,490
steps, 317,449 steps = 1,300,269,765 tokens. Data: `data/next-pile` (web 41 %, code 14.2 %, math 13 %, books 6.5 %,
multilingual 7 %, chat 5 %, replay 6 %, synthetic reasoning / self-correction / search / recall 7.3 %).

Parameters: 225.0M (excluding a 0.59M image projector not used for text). Of these, 136.0M are the ternary $E$
($177147\times768$) and 88.8M are the layers ($7.40$M per layer, 4.9M of it the cube $C$).

**Training curve** (the run's own validation, two-level AR loss in nats per 3^11-token; `vald` the block-diffusion
bound of Proposition 7.3; `runs/next6/log.txt`):

| step | tokens | val (AR) | vald (diffusion bound) |
|---:|---:|---:|---:|
| 15,872 | 65.0M | 3.861 | 4.675 |
| 31,744 | 130.0M | 3.897 | 4.613 |
| 39,680 | 162.5M | 3.740 | 4.400 |
| 47,616 | 195.0M | 3.703 | 4.365 |
| 63,488 | 260.0M | 3.650 | 4.289 |
| 79,360 | 325.1M | 3.627 | 4.247 |
| 95,232 | 390.1M | 3.603 | 4.210 |
| 111,104 | 455.1M | 3.587 | 4.175 |
| 119,040 | 487.6M | **3.583** | **4.173** |

The rise at 31,744 is the end of warmup (peak lr). The run was resumed twice (at 10 % and 12 %; earlier logs kept).
Throughput over the last 10k steps: ~1.05 s per step, ~3.9k tokens/s on a shared GPU. At step 123,700 the run had
logged 143,509 s (39.9 h). Mean training loss over steps 113,700-123,700: 3.49 (AR), 4.68 (diffusion steps,
unweighted masked CE).

The nats-per-token numbers are on the 3^11 tokenizer, which spends 6-13 % fewer tokens than the earlier 32k tokenizer
on English and code and 46-81 % fewer on the other European languages. They are not comparable with earlier runs'
per-token losses. A bytes-normalized comparison has not been made.

**Per-source validation at step 119,040** (24,576 tokens each; `runs/next6/inspect/step_119040.md`): selfcorrect
0.074, cot 0.087, search 0.209, wiki_fr 0.645 (its data repeats), pile 2.25, tinystories 2.27, chat 2.49, python
2.68, tern 3.01, math 3.27, cosmopedia 3.61, mqar 3.86, wikipedia 4.30, fineweb-edu 4.33, passkey 4.36, wiki_es
4.45, bookqa 4.56, gutenberg 4.57, wiki_de 4.99, wiki_pt 5.11, europarl 5.24, wiki_it 5.45. The synthetic sources
with deterministic structure (self-correction traces, chain of thought, search) are nearly solved. The recall
sources (passkey, mqar, bookqa) are not: at $T=1024$ their contexts are mostly cut, and long-context training is still
to come.

**Probes** (step 119,040, the lens's exact forward): " Paris" for the capital of France ranks 1 (log p −2.92);
Germany's " Berlin" ranks 50 and Japan's " Tokyo" 16. One-digit addition ranks the right digit 0-1. These are
anecdotes, not a benchmark.

**Numerics.** At every inspected checkpoint (15 % to 37 %) no forward value at the monitored sites was clipped. The
worst headroom below a format's clamp is 3.06-3.30 bits, at layer 1's keys early and at layer 8's rotated queries
later. 6-8 % of softmax probabilities round to 0 in Q15.

**Local / global, measured on next6 checkpoints without training** (`docs/next_pretraining.md`): at $T=1024$, $W=512$
costs nothing measurable (−0.0004 ± 0.0006 nats per head; +0.0006 ± 0.0008 by layers). At $T=4096$, against each
layout's $W=1024$ twin, the per-head $W=512$ layout costs +0.0020 ± 0.0012, while 8 whole local layers cost +0.011 ±
0.002. Long-range heads are many in next6: 70 of 96 heads have > 10 % of their mass beyond 256 keys.

**What next6 does not yet show.** (i) Whether the integer constraint costs quality at d768: no float twin. (ii)
Whether joint diffusion helps or hurts the AR mode at this scale: no AR-only control (at d64 the AR mode cost 0.17
nats at equal AR steps, and the diffusion mode gained from sharing). (iii) Downstream benchmarks: not yet run on this
model. (iv) The long-context phase: planned, not run.

### 10.6 The earlier d768 model, for context

The previous d768 hybrid (32k vocabulary, int8 E, 1.1B tokens, 114M parameters) scored HellaSwag 27.8, ARC-E 43.0,
ARC-C 18.4, PIQA 58.1, WinoGrande 51.7, LAMBADA 22.6 (`docs/modelbench.md`). That is level with GPT-3 Small on ARC-E
at ~270× fewer tokens and below it elsewhere. Protocols differ between rows, and there is no matched float run.

---

## 11. Related work and novelty

This section builds on the repository's survey ([docs/prior_art.md](../prior_art.md), 2026-10-19) and a second
search for this paper (2026-10-22). **[V]** means the page was opened and its title, authors and date checked.
**[S]** means it was seen only in search results. "We found nothing" means a targeted search turned up nothing. It is
not proof of absence.

### 11.1 Integer and low-precision training

*Foundations.* Jacob et al. (2018) **[V]** define integer-arithmetic-only *inference* with dyadic rescaling, and the
fake-quantization QAT that most later work uses. WAGE (Wu et al., ICLR 2018) **[V]** quantizes weights, activations,
gradients and errors to low-bit integers. WAGEUBN (Yang et al. 2019) **[V]** extends it to batch norm and momentum.
NITI (Wang et al. 2020) **[V]** trains CNNs with integer parameters and intermediates and an integer cross-entropy
backward. DoReFa-Net (Zhou et al. 2016) **[V]** uses stochastically quantized low-bit gradients. Gupta et al. (2015)
**[V]** showed that 16-bit fixed-point training works with stochastic rounding.

*8-bit and FP8 training with float elsewhere.* Banner et al. (2018) **[V]**, Wang et al. (FP8, NeurIPS 2018)
**[V]**, HFP8 (Sun et al. 2019) **[V]**, 4-bit training (Sun et al. 2020) **[V]**, unified INT8 training (Zhu et al.
2019) **[V]**, distribution-adaptive INT8 (Zhao et al. 2021) **[V]**, Xi et al.'s INT4 transformers (2023) **[V]**
and Jetfire (2024) **[V]**, FP8-LM (2023) **[V]**, and NVFP4 pretraining (2025) **[V]**. These are far larger and
faster than this work. They keep float master weights, optimizer state or nonlinearities. Ozkara et al. (AISTATS
2025) **[V]** analyze stochastic rounding for BF16 LLM training.

*Integer-only training, recent.* Ghaffari et al. (NeurIPS 2022) **[V]** run a fully integer pipeline including
ViTs. NITRO-D (2024) **[V]** trains integer-only CNNs with local losses. PocketNN (2022) **[V]** trains pure-integer
MLPs with direct feedback alignment. PRIOT (2025) **[V]** does integer-only transfer learning by pruning. Guo et al.
(2024) **[V]** train sub-8-bit integer transformers. **Shalby, Pittorino & Roveri, "Memory-Efficient Integer-Only
Training of Deep Neural Networks" (arXiv 2610.16298, 12 Oct 2026) [V]** is the closest new work. Every tensor is INT8
with power-of-two exponents, and every operation (forward, backward, update) is integer, including integer softmax and
LayerNorm. It trains ResNets and ViT-Ti/B on ImageNet. It trains no language models, and its abstract makes no claim
of bit-exactness across implementations. On the LM side: Tayaranian et al. (2022) **[V]** do integer BERT
fine-tuning, GSQ-Tuning (2025) **[V]** does float-free LoRA fine-tuning, QFT (Li et al. 2023) **[V]** stores LLM
fine-tuning state in INT8, EGGROLL (2025) **[V]** pretrains integer recurrent LMs by evolution strategies (no
backprop), and int-llm (2026) **[V]** trains a toy character GPT in Q16.48, bit-identical across CPUs.

*Integer nonlinearities (inference).* I-BERT (2021) **[V]**, Lin et al.'s fully 8-bit transformer (IJCAI 2020)
**[V]**, FQ-ViT (2022) **[V]**, I-ViT (ICCV 2023; base-2 "Shiftmax") **[V]**, I-LLM (2024) **[V]**, SwiftTron (2023)
**[V]**, Softermax (DAC 2021; base-2 softmax with online normalization) **[V]**, ConSmax (2024) **[V]**, IntAttention
(2025) **[V]** and HCCS (2026) **[V]**. Our softmax is in this family: a range-reduced polynomial exponential (I-BERT also
uses a polynomial after range reduction, as opposed to the base-2 forms) and an exact rounded division. What differs is that it
runs inside *training*, forward and backward, with the bounds proven.

### 11.2 Ternary and latent-free training

BitNet (2023) **[V]**, BitNet b1.58 (2024) **[V]**, b1.58 2B4T (2025) **[V]**, a4.8 (2024) **[V]**, v2 (2025)
**[V]**, bitnet.cpp (2024) **[V]**, Spectra / TriLM (2024) **[V]** and Spectra 1.1 (2025) **[V]**, ParetoQ (2025)
**[V]**, continual 16 → 1.58-bit pretraining (Nielsen et al. 2025) **[V]**, TernaryLLM (2024) **[V]**, Tequila (2025)
**[V]**, Sherry (2026) **[V]**, QuEST (2025) **[V]**, TernaryBERT (2020) **[V]**, BinaryBERT (2020) **[V]**, and
MatMul-free LMs (2024) **[V]**. All of these train ternary or binary weights through float latent weights and float
optimizers, or quantize after training. Our ternary *matrices* in this paper are the embedding only; the other
matrices are int16 masters read as int8.

*Latent-free.* Bop (Helwegen et al. 2019) **[V]** argued that latent weights act as inertia and flipped binary
weights by thresholding a gradient EMA. Bop and Beyond (2021) **[V]** adds second-moment normalization before the
threshold, which is closest to our normalized trit update. GXNOR-Net (Deng et al. 2018) **[V]** trained ternary
weights by discrete state transitions with no full-precision copy, which is earlier prior art for latent-free ternary
training. Quist et al. (ICLR 2023) **[V]** reinterpret latent-weight hyperparameters. B⊕LD (NeurIPS 2024) **[V]** does
native Boolean training. Two concurrent items are close to the trit update. Σ∆-Sampler (Chen et al., arXiv
2610.22621, 15 Oct 2026) **[V]** updates binary / ternary weights discretely through a noise-shaping loop, up to 2.7B
MatMul-free LMs. TTF "two-timescale threshold flips" (Eldeliği, a repository, Oct 2026, no paper yet) **[V]** flips
ternary weights one level when an accumulator of Adam-normalized gradients crosses a threshold, at ~1 byte of state
per weight, claimed up to 23B. TTF is the same mechanism as the trit update in float. Neither is integer-only.

*Low-bit optimizer state.* 8-bit optimizers (Dettmers et al. 2022) **[V]** and 4-bit states (Li et al. 2023) **[V]**
quantize Adam's moments with block or row scales. The `srm` state (int16 momentum, one int128 mean square per row)
is in the same spirit, with integer arithmetic.

### 11.3 Determinism and reproducibility

Nondeterminism in DL training is well documented: Pham et al. (ASE 2020) **[V]**, Zhuang et al. (2021) **[V]**,
Nagarajan et al. (2018) **[V]**. The float remedies fix the operation order or use correctly rounded, order-invariant
operations: ReproBLAS (Demmel & Nguyen 2013 **[S]**; Demmel, Ahrens & Nguyen 2016 **[V]**), RepOps / Verde (Arun et
al. 2025) **[V]**, RepDL (Xie et al. 2025) **[V]**, DASH (deterministic attention backward, ICLR 2026) **[V]**,
batch-invariant inference kernels (He 2025 **[V]**; Zhang et al. 2025 **[V]**; Yuan et al. 2025 **[V]**; Cooper et
al. 2026 **[V]**), and GPU rounding reproduced on CPU (Hawkeye, 2026) **[V]**. Verifiable training: Proof-of-Learning
(Jia et al. 2021) **[V]** tolerates nondeterminism, and Srivastava, Arora & Boneh (NeurIPS 2024) **[V]** log rounding
decisions to replicate FP32 training across GPUs. **OPEN-1B (Donaghy et al., arXiv 2609.17380, 15 Sep 2026) [V]**
trains a 1B LM that is bitwise reproducible on heterogeneous commodity hardware, by controlling reductions, batch
order and collectives, in floating point. It is the main prior art for bit-exact LM training at scale. It is larger
than our run by an order of magnitude, and it releases auditor tooling.

The difference in approach is this. Those works make *float* computation reproducible by fixing its order. We make
the arithmetic integer, so order does not matter (Theorem 5.2), and one specification defines every implementation.
Our scale is smaller, and integer arithmetic costs speed on current hardware.

### 11.4 Bilinear and outer-product FFNs

Bilinear layers (Mnih & Hinton 2007 **[S]**, via Shazeer 2020 **[V]**), bilinear MLPs read from their weights
(Sharkey 2023 **[V]**; Pearce et al. 2024 **[V]**), MUTAN's Tucker-factored bilinear fusion (2017) **[V]**, product
keys (2019) **[V]** and nGPT's unit-norm representations (2024) **[V]**. The triadic FFN is a Tucker-2 bilinear layer
over L2-normalized halves (Proposition 3.4). We found no paper using exactly this layer as the transformer FFN.
It is a short step from these known forms.

### 11.5 Diffusion LMs and hybrid objectives

Discrete diffusion: D3PM (2021) **[V]**, SEDD (2023/24) **[V]**, MDLM (2024) **[V]**, MD4 (2024) **[V]** and RADD
(2024) **[V]**. At scale: LLaDA (2025) **[V]**, Dream 7B (2025) **[V]**, DiffuLLaMA (adaptation from AR, ICLR 2025)
**[V]**, Fast-dLLM (2025) **[V]**. BD3-LM (Arriola et al., ICLR 2025) **[V]** is the block-diffusion layout we use
(AR over blocks, diffusion within, the doubled window). Esoteric LMs (2025) **[V]**, SDAR (2025) **[V]**, CtrlDiff
(2025) **[V]**, AR masked diffusion (Karami & Ghodsi 2026) **[V]** and Diffusion Forcing (2024) **[V]** interpolate
between the two regimes. MaskGIT (2022) **[V]** introduced confidence-ordered parallel decoding.

*One model, both objectives.* **Dual-objective LMs (Samuel & Charpentier, ICLR 2026) [V]** train one transformer on
AR and masked-diffusion losses, with only the input and the attention mask changing, over 50 models. **TiDAR (Liu et
al. 2025) [V]** trains AR and diffusion losses jointly in one forward pass. These are direct precedents for our
`mixed=` training. Older hybrids: UL2 (2022) **[V]**, GLM (2021) **[V]**, XLNet (2019) **[V]**, T5 span corruption
(2019) **[V]**, FIM (2022) **[V]**, CM3 (2022) **[V]**, MASS (2019) **[V]**. The bound of Proposition 7.3 is the
standard any-order / masked-diffusion bound of this literature, which goes back to orderless NADE (Uria et al. 2014
**[S]**). So our joint training is not new. What is new is that it runs in integers, with Theorem 7.2's exact clean /
noisy separation and exact tile skipping.

### 11.6 Local / global attention and tile skipping

Sparse Transformer (2019) **[V]**, Longformer (2020) **[V]**, BigBird (2020) **[V]**, Mistral 7B (2023) **[V]**,
Gemma 2 (2024) **[V]** and Gemma 3 (2025) **[V]** use windows and interleaved local / global layers. StreamingLLM's
sinks are cited in the repository's docs (not re-opened here). FlashAttention (2022) **[V]** and FlashAttention-2
(2023) **[V]** skip tiles above the causal diagonal, and FlexAttention (2024) **[V]** compiles masks into block masks
that skip fully masked tiles. Theorem 8.2 is the integer counterpart of what FlexAttention does in float. In float,
skipping a fully masked tile is also exact, because the masked terms are exact zeros. The integer setting adds that
*any* re-tiling of the remaining work is exact too.

### 11.7 Growth and expert conversion

Function-preserving growth: Net2Net (2016) **[V]**, Network Morphism (Wei et al. 2016) **[V]**, **Gesmundo & Maile,
"Composable Function-preserving Expansions for Transformer Architectures" (2023) [V]**, MSG (2023) **[V]**, LLaMA Pro
(2024) **[V]**, and HyperCloning (Samragh et al. 2024) **[V]**. Gesmundo & Maile give six exact transformations
(MLP width, heads, head size, key size, hidden size, layers) with zero-initialization constraints. For hidden-size
growth they rescale the norm's parameters by $\sqrt h/\sqrt{\hat h}$. That is the real-arithmetic version of our base
width $D_0$, which keeps the divisor instead, because a rescaled gain would not reproduce the integer roundings.
HyperCloning preserves logits by duplicating the hidden state. Growth for speed: progressive stacking (Gong et al.
2019) **[V]**, bert2BERT **[V]**, LiGO **[V]**, Staged Training **[V]**, Reddi et al. (2023) **[V]**, Apollo (2024)
**[V]**, and stacking (Du et al. 2024) **[V]**.

On the optimizer state: Ren et al., "Post-Norm under Curriculum Depth Growing" (arXiv 2608.13156, Aug 2026) **[V]**,
grow by appending *randomly initialized* blocks (not function-preserving, by design), *reset* the optimizer state and
restart warmup at every phase, and find post-norm better than pre-norm under growth. Unlu (2026, "Preservation Is Not
Enough for Width Growth") **[V]** treats growth as an operation on the whole training state, including Adam moments.

**We found no function-preserving growth of quantized, binary, ternary or integer networks.** Queries:
"function-preserving growth quantized binary ternary", "network morphism binary neural networks", "progressive growing
BitNet ternary depth expansion", "growth low-bit quantized init larger from smaller exact". The only ternary-plus-
expansion item is MoTE (2025) **[V]**, which adds new ternary experts and is not function-preserving.

Experts: Sparse Upcycling (Komatsuzaki et al. 2022) **[V]** (copies, exact under normalized routing), MoEfication
(Zhang et al. 2022) **[V]**, which states that the dense FFN equals the sum of all its experts, LLaMA-MoE (2024)
**[V]** (its N/k output scaling is not dense-equivalent), Drop-Upcycling (2025) **[V]** (deliberately not exact), BTX
(2024) **[V]**, Mixtral (2024) **[V]**, and analytic FFN → MoE restructuring (Pei et al. 2026) **[V]**. Theorems
9.6-9.8 are MoEfication's and upcycling's identities, made bit-exact by integer arithmetic. The one integer-specific
observation is that the rounding must come after the sum of the experts' partials (Theorem 9.6).

### 11.8 Class-based and factored output layers

Goodman (2001, class-based maxent) **[V]**, Morin & Bengio (2005, hierarchical softmax) **[V]**, Mnih & Hinton
(2008, HLBL) **[V]**, Mikolov et al. (2011, class-factored RNNLM output) **[V]**, adaptive softmax (Grave et al. 2017)
**[V]**, differentiated softmax (Chen et al. 2015) **[V]**, mixture of softmaxes (Yang et al. 2018) **[V]**, binary
code prediction (Oda et al. 2017) **[V]**, and a √V × √V two-level head for small LLMs (Vennam et al., NeurIPS 2024
workshop) **[V]**. The two-level head is Goodman's. The certified greedy search (Theorem 6.3) is a branch-and-bound
argument that follows from $p(v)\le p(g)$. We did not search for earlier statements of it, and expect they exist.
We found no work with a base-3 coded vocabulary, which is a cosmetic choice here anyway.

### 11.9 Novelty, stated conservatively

| component | closest prior work | our reading |
|---|---|---|
| float-free backprop pretraining of a transformer LM, every value integer | Shalby et al. 2026 (integer-only ViT / CNN training, no LMs); Ghaffari 2022; NITI / WAGEUBN; EGGROLL (integer LMs, no backprop); int-llm (toy GPT) | **we found no** integer-only backprop pretraining of a transformer LM at ~10^8 parameters / 10^9 tokens. The parts all exist. The combination at this scale is the contribution, with the risk that a reviewer knows a paper we missed |
| bit-exact across interpreter, CPU and GPU from one spec | OPEN-1B, RepOps, RepDL (float, fixed order) | a different mechanism (integer, order-free) at a smaller scale. OPEN-1B is the bigger reproducibility result |
| formats, bounds, `srm` | WAGE lineage; Bop / Bop-and-Beyond; 8-/4-bit optimizer states; SR theory | a systems result: known components, proven bounds |
| trit update for the embedding | Bop, GXNOR-Net, TTF (concurrent, float), Σ∆-Sampler (concurrent) | an integer instance of a known idea |
| triadic FFN | bilinear / Tucker layers, MUTAN | low-medium: no exact match found, a short step from known forms |
| two-level 3^11 head, certified greedy | Goodman 2001; Vennam 2024 | low: known head; the integer certificate is a small observation |
| joint AR + block diffusion | Dual-objective LMs; TiDAR; BD3-LM | not new as an objective; integer exactness and the clean-half theorem are what we add |
| local / global with exact block skipping | Gemma 2/3; FlexAttention | not new; the exactness of any re-tiling is a one-line consequence of integer sums |
| exact growth (depth, FFN width, residual width with D0) | Net2Net, Network Morphism, Gesmundo & Maile, MSG, LLaMA Pro, HyperCloning | **a systems result, not a new technique.** The integer setting makes function preservation a bit-exact, testable property. D0 is the integer counterpart of Gesmundo & Maile's norm rescale. We found no prior *quantized* or integer growth, which is weak evidence |
| exact dense ↔ experts | MoEfication; sparse upcycling | not new; the round-after-sum condition is the only integer-specific point |

The defensible claim is the one prior_art.md proposed: **float-free and reproducible, at no measured loss in quality
at small scale**, with exactness properties proven for the specification. Neither speed nor quality parity at d768
is claimed.

---

## 12. Verification status of the theorems

A companion Lean 4 development (the `lean/` directory on branch `lean-proofs`, PR #142, library `TernaryProofs`, namespace
`Ternary`, written by a separate agent) formalizes the integer lemmas. Its author reports 173 theorems with no
`sorry` and a clean rebuild, using only the standard axioms (`propext`, `Classical.choice`, `Quot.sound`; `lean/Axioms.lean` prints
them). For this paper the theorem names below were checked to exist in the sources, and the sources contain no
`sorry` or `admit`. The build itself was not re-run here: a production training run was using the machine. The Lean
definitions mirror the specification: `rshr v s` is $v$ for $s=0$ and $(v+2^{s-1})/2^s$ (floor) otherwise,
`rdivp e S f` is $(e2^f+\lfloor S/2\rfloor)/S$, and `iexp` / `isqrtSpec` transcribe `tern/intref.py`.

| result | status | Lean names (files) |
|---|---|---|
| Lemma 2.2 rounding of rshr | **Lean-verified** | `rshr_eq_round`, `rshr_abs_err_real`, `rshr_err`, `rshr_mono` (Rshr) |
| Lemma 2.5 rounded division | **Lean-verified**, lower error bound one unit weaker | `rdivp_nonneg`, `rdivp_le`, `rdivp_err`, `rdivp_eq_zero_iff` (Softmax) |
| Corollary 2.6 softmax mass | **Lean-verified** | `softmax_mass`, `row_sum_bounds` (Softmax) |
| Lemma 2.7 split shift | **Lean-verified** | `rshr_sum`, `rshr_sum_parts_bound` (Rshr) |
| Lemma 2.9 isqrt | **Lean-verified** | `isqrtSpec_eq`, `isqrtSpec_spec`, `nloop_eq_sqrt` (Isqrt) |
| Proposition 2.11 iexp | range, zero cutoff and GPU = spec **Lean-verified**; the accuracy numbers by exhaustive computation | `iexp_zero`, `iexp_range`, `iexp_eq_zero`, `iexp_pos`, `iexpGpu_eq` (Exp) |
| Lemmas 2.14, 2.16 SR, quantizer | **Lean-verified** | `sr_unbiased`, `sr_expectation`, `quantizer_count`, `quantizer_bias` (Stochastic) |
| Proposition 3.4 real triadic FFN | proof in this paper, not machine-checked | — |
| Proposition 4.1 `srm` | (1)-(2) via Lemma 2.14 **Lean-verified**; (3) not machine-checked | — |
| Proposition 4.2 trit update | **Lean-verified** | `trit_acc_int8`, `trit_flip_iff`, `trit_flip_resets`, `trit_noclip`, `trit_nosat_eq`; the GPU kernel's single ±2^30 clamp equals the spec's two: `trit_clamp30_eq`, `trit_A_decay_int32` (TritUpdate) |
| Theorem 5.2 determinism | core steps **Lean-verified**; the induction over the step: not machine-checked | `wsum_perm`, `wrapping_sum`, `wrapping_sum_exact` (Accum) |
| Theorem 5.4 stored = recomputed | blockwise lemmas **Lean-verified**; assembly not machine-checked | `blocks_sum`, `blocks_max` (Softmax) |
| Section 5.3 bounds | three bounds **Lean-verified**: $\lvert dS'\rvert\le2040774656<2^{31}$ for $T\le8192$, $D_H\ge5$; the one-pass pair-code dW sums $127\cdot2025\cdot8192<2^{31}$; the clipping rescale $\lvert\mathrm{rshr}(Gg_{\rm mul},16)\rvert\le2^{31}-1$. The rest asserted in the spec, not machine-checked | `dS_prime_int32` (AttnBwd), `dw_G_int32` (Accum), `gmul_rescale_int32` (TritUpdate) |
| Section 5.4 fail-stop helpers | **Lean-verified**: under the preconditions the exact helpers return the floor quotient / root and the `gpu_fail` paths are unreachable | `div127_eq`, `udiv_rounds`, `udiv_eq`, `divr_exact`, `levq_exact`, `isqrt64_straight` (Div127, Udiv, Isqrt) |
| Theorem 6.1 gathered = dense head | proof in this paper, not machine-checked (tested) | — |
| Proposition 6.2 two-level normalization | $p(v)\le p_\gamma$ and the real-valued normalization **Lean-verified**; the integer sum bound not machine-checked | `head2_prod_le_group`, `head2_prod_fits` (Softmax); `head2_normalized`, `head2_log`, `head2_flat` (Head2, over ℝ) |
| Theorem 6.3 certified greedy | **Lean-verified** | `greedy_certified` (Head2) |
| Theorem 7.2 bd3 clean half | proof in this paper, **not machine-checked** (tested as an integer equality) | — |
| Proposition 7.3 any-order bound | proof in this paper, not machine-checked | — |
| Lemma 8.1, Theorem 8.2 tile skipping | **Lean-verified** | `masked_sum`, `zero_terms_sum`, `tile_skip`, `dead_key_prob`, `attn_bwd_zero` (Softmax) |
| Theorem 9.1 zero-output layers | **Lean-verified** | `zero_layer_identity` (Grow) |
| Theorem 9.2 FFN width | per-half step **Lean-verified**; composition not machine-checked | `codes_pad`, `absmax_perm`, `absmax_append_le` (Grow) |
| Proposition 9.3 | a measured counterexample | — |
| Theorem 9.4 residual width with $D_0$ | norm step **Lean-verified**; induction over layers not machine-checked | `inorm_pad` (Grow) |
| Theorem 9.6 partition into experts | **Lean-verified**, including the counterexample for per-expert rounding | `partition_sum`, `experts_exact`, `experts_round_each_ne` (Experts) |
| Theorem 9.8 upcycling | **Lean-verified** | `upcycle_exact` (Experts) |
| Lemma 9.9 ReLU gate | **Lean-verified** | `relu_gate` (Stochastic) |

Two results came out of the formalization rather than going into it:

1. The rounded division's lower error bound as formalized is $-\lfloor S/2\rfloor-1$. The paper's Lemma 2.5 gives the
   tighter $-(\lceil S/2\rceil-1)$; both give Corollary 2.6.
2. Theorem 5.2's int64 step holds under a weaker hypothesis than the paper states. `wrapping_sum_exact` needs only the
   *final* sum to fit the word. Partial sums may wrap, because addition modulo $2^{64}$ is a ring homomorphism.

What the Lean development does **not** cover: the model as a whole (no end-to-end statement that $\Phi$ is computed
correctly), any claim about the tern interpreter, the compiled code or the Metal kernels, and the probabilistic and
real-valued statements beyond those listed. The implementations' agreement with the specification remains a tested
property (Section 10.2).

---

## 13. Limitations

- **Single seeds, small scale, a run in progress.** The parity results are at d192 / d384 and 10M tokens. The
  flagship is at 39 % of its schedule. Every number above can move.
- **No matched float baseline at d768.** Without one, the headline at scale is "it trains", not "it trains as well".
- **Implementation correctness is tested, not proven.** The theorems are about the specification. The compiled
  trainer and the GPU kernels match it on the tested shapes and runs. One real divergence (Section 10.2) shows that
  tests are necessary, and that they are not a proof.
- **The PRNG is a hash.** The unbiasedness statements (Lemmas 2.14, 2.16, Proposition 4.1) hold for uniform draws.
  lowbias32 is a good mixing function, not a certified generator.
- **Speed.** Integer training on this hardware is slower than MLX's float training (Section 1). The case for it is
  reproducibility (exact replay, bisectable training, verifiable checkpoints, schedule-free distribution), integer-only
  hardware, and analyzability. We have not measured energy.
- **The formats are tuned to the shapes.** The bounds constrain $D\le1024$, $F\le90$, $T\le8192$, and $C_Q\ge43$ at
  d768. Scaling up needs re-proved bounds and wider accumulators in places.
- **Q15 attention probabilities at long context.** A uniform row's rounding is ~0.9 % of $|O|$ at 1024 keys and ~7 % at
  8192. Trained heads are peaked and lose far less, but the format was chosen for decoder compatibility, not optimality.
