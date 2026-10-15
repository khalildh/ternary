//! The AIR for one evaluation of a wire net (docs/wire_stark.md).
//!
//! One row per (operation, source wire) term, operations one after the other, padding at the end.
//! Preprocessed columns (fixed by the net, committed by the verifier's setup):
//!   FIRST LAST QREAD SRC WL WG DST MULT
//! Main columns (the witness):
//!   X (the value of SRC), L G (running sums of WL*X, WG*X within an operation), OUT, S (sign bit
//!   of G), R (relu(G) = S * |G|), SL (sign bit of L), |G| in B bits, |L| in B bits.
//! Aux column (extension field): the LogUp running sum Z that ties every read (SRC, X) to the
//! one write (DST, OUT) of that wire, with MULT reads. Inputs, constant cells and the claimed
//! outputs are public table entries / reads the verifier adds itself (`public_delta`).

use crate::field::{batch_inv_e, E, F};
use crate::net::{evaluate, merged_terms, Net, Run};
use std::ops::{Add, Mul, Neg, Sub};

pub const FIRST: usize = 0;
pub const LAST: usize = 1;
pub const QREAD: usize = 2;
pub const SRC: usize = 3;
pub const WL: usize = 4;
pub const WG: usize = 5;
pub const DST: usize = 6;
pub const MULT: usize = 7;
pub const N_PRE: usize = 8;

pub const X: usize = 0;
pub const L: usize = 1;
pub const G: usize = 2;
pub const OUT: usize = 3;
pub const S: usize = 4;
pub const R: usize = 5;
pub const SL: usize = 6;
pub const ABITS: usize = 7;

pub fn n_main(bits: usize) -> usize {
    ABITS + 2 * bits
}

/// Base-field constraints: 6 gated / transition ones plus 2 + 2B booleanity checks.
pub fn n_base_constraints(bits: usize) -> usize {
    8 + 2 * bits
}

pub const MAX_DEGREE: usize = 3;

pub trait Fe: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self> {
    fn c(v: u64) -> Self;
}
impl Fe for F {
    #[inline]
    fn c(v: u64) -> F {
        F(v)
    }
}
impl Fe for E {
    #[inline]
    fn c(v: u64) -> E {
        E::from_f(F(v))
    }
}

/// The base constraints on one row (cur) and the previous row (prev, cyclically), into out.
#[inline]
pub fn base_constraints<T: Fe>(pre: &[T], cur: &[T], prev: &[T], bits: usize, out: &mut Vec<T>) {
    let one = T::c(1);
    let two = T::c(2);
    let first = pre[FIRST];
    let last = pre[LAST];
    let keep = one - first;
    out.push(cur[L] - keep * prev[L] - pre[WL] * cur[X]);
    out.push(cur[G] - keep * prev[G] - pre[WG] * cur[X]);
    let mut a = T::c(0);
    let mut la = T::c(0);
    let mut p = one;
    for k in 0..bits {
        a = a + cur[ABITS + k] * p;
        la = la + cur[ABITS + bits + k] * p;
        p = p * two;
    }
    let s = cur[S];
    let sl = cur[SL];
    out.push(last * (cur[G] - (two * s - one) * a));
    out.push(last * (cur[R] - s * a));
    out.push(last * (cur[L] - (two * sl - one) * la));
    out.push(last * (cur[OUT] - cur[L] * cur[R]));
    out.push(s * s - s);
    out.push(sl * sl - sl);
    for k in 0..2 * bits {
        let b = cur[ABITS + k];
        out.push(b * b - b);
    }
}

/// The LogUp constraint: (Z - Zprev + delta/n) * dr * dw = QREAD * dw - MULT * dr,
/// dr = alpha - (SRC + beta X), dw = alpha - (DST + beta OUT).
#[inline]
pub fn logup_constraint(pre: &[E], cur: &[E], z: E, zp: E, ch: &Challenges) -> E {
    let dr = ch.alpha - (pre[SRC] + ch.beta * cur[X]);
    let dw = ch.alpha - (pre[DST] + ch.beta * cur[OUT]);
    (z - zp + ch.delta_n) * dr * dw - (pre[QREAD] * dw - pre[MULT] * dr)
}

#[derive(Clone, Copy, Debug)]
pub struct Challenges {
    pub alpha: E,
    pub beta: E,
    /// public_delta / n
    pub delta_n: E,
}

/// Layout of a net: the preprocessed columns (as signed integers) and where each wire is written.
pub struct Layout {
    pub n: usize,
    pub rows: usize,
    pub pre: Vec<Vec<i64>>,
    /// total reads of every wire (by operations and by the claimed outputs)
    pub reads: Vec<u64>,
}

pub fn layout(net: &Net, min_rows: usize) -> Layout {
    let mut reads = vec![0u64; net.n_wires];
    let mut rows = 0;
    let mut merged = Vec::with_capacity(net.ops.len());
    for op in &net.ops {
        let mut t = merged_terms(op);
        if t.is_empty() {
            t.push((0, 0, 0)); // reads wire 0 with weight 0: keeps one row per operation
        }
        for &(w, _, _) in &t {
            reads[w] += 1;
        }
        rows += t.len();
        merged.push(t);
    }
    for &o in &net.outputs {
        reads[o] += 1;
    }
    let n = rows.max(min_rows).next_power_of_two();
    let mut pre = vec![vec![0i64; n]; N_PRE];
    let mut i = 0;
    for (op, t) in net.ops.iter().zip(&merged) {
        for (k, &(w, l, g)) in t.iter().enumerate() {
            pre[FIRST][i] = (k == 0) as i64;
            pre[QREAD][i] = 1;
            pre[SRC][i] = w as i64;
            pre[WL][i] = l as i64;
            pre[WG][i] = g as i64;
            if k + 1 == t.len() {
                pre[LAST][i] = 1;
                pre[DST][i] = op.dst as i64;
                pre[MULT][i] = reads[op.dst] as i64;
            }
            i += 1;
        }
    }
    for r in i..n {
        pre[FIRST][r] = 1;
    }
    Layout { n, rows, pre, reads }
}

pub fn pre_columns(lay: &Layout) -> Vec<Vec<F>> {
    lay.pre.iter().map(|c| c.iter().map(|&v| F::from_i64(v)).collect()).collect()
}

/// The public part of the LogUp sum: sum over inputs and constant cells of reads/(alpha - (w + beta v))
/// minus sum over the claimed outputs of 1/(alpha - (o + beta y)). The trace's rows must add up to it.
pub fn public_delta(net: &Net, lay: &Layout, inputs: &[i64], outputs: &[i64], alpha: E, beta: E) -> E {
    let mut dens = vec![];
    let mut nums = vec![];
    for (k, &w) in net.inputs.iter().enumerate() {
        dens.push(alpha - (E::from_f(F(w as u64)) + beta.mulf(F::from_i64(inputs[k]))));
        nums.push(F(lay.reads[w]));
    }
    for &(w, v) in &net.consts {
        dens.push(alpha - (E::from_f(F(w as u64)) + beta.mulf(F::from_i64(v))));
        nums.push(F(lay.reads[w]));
    }
    for (k, &o) in net.outputs.iter().enumerate() {
        dens.push(alpha - (E::from_f(F(o as u64)) + beta.mulf(F::from_i64(outputs[k]))));
        nums.push(-F::ONE);
    }
    let inv = batch_inv_e(&dens);
    inv.iter().zip(&nums).fold(E::ZERO, |acc, (i, &m)| acc + i.mulf(m))
}

/// The witness: main columns from the wire values. Fails if a value needs more than `bits` bits.
pub fn main_trace(net: &Net, lay: &Layout, values: &[i64], bits: usize) -> Result<Vec<Vec<F>>, String> {
    let n = lay.n;
    let mut cols = vec![vec![F::ZERO; n]; n_main(bits)];
    let (mut l, mut g) = (0i128, 0i128);
    let lim = 1i128 << bits;
    for i in 0..n {
        if lay.pre[FIRST][i] == 1 {
            l = 0;
            g = 0;
        }
        if lay.pre[QREAD][i] == 0 {
            continue;
        }
        let x = values[lay.pre[SRC][i] as usize] as i128;
        l += lay.pre[WL][i] as i128 * x;
        g += lay.pre[WG][i] as i128 * x;
        cols[X][i] = F::from_i64(x as i64);
        cols[L][i] = F::from_i64(l as i64);
        cols[G][i] = F::from_i64(g as i64);
        if lay.pre[LAST][i] == 1 {
            let dst = lay.pre[DST][i] as usize;
            if g.abs() >= lim || l.abs() >= lim {
                return Err(format!(
                    "wire {}: |sum| {} needs more than {} bits (use --bits)",
                    dst,
                    g.abs().max(l.abs()),
                    bits
                ));
            }
            let s = (g > 0) as i128;
            let a = g.abs();
            let sl = (l > 0) as i128;
            let la = l.abs();
            cols[S][i] = F(s as u64);
            cols[SL][i] = F(sl as u64);
            cols[R][i] = F((s * a) as u64);
            cols[OUT][i] = F::from_i64(values[dst]);
            for k in 0..bits {
                cols[ABITS + k][i] = F(((a >> k) & 1) as u64);
                cols[ABITS + bits + k][i] = F(((la >> k) & 1) as u64);
            }
        }
    }
    let _ = net;
    Ok(cols)
}

/// The smallest B with every |L|, |G| < 2^B on this run.
pub fn needed_bits(net: &Net, lay: &Layout, values: &[i64]) -> usize {
    let _ = net;
    let mut m: i128 = 1;
    let (mut l, mut g) = (0i128, 0i128);
    for i in 0..lay.n {
        if lay.pre[FIRST][i] == 1 {
            l = 0;
            g = 0;
        }
        if lay.pre[QREAD][i] == 0 {
            continue;
        }
        let x = values[lay.pre[SRC][i] as usize] as i128;
        l += lay.pre[WL][i] as i128 * x;
        g += lay.pre[WG][i] as i128 * x;
        if lay.pre[LAST][i] == 1 {
            m = m.max(l.abs()).max(g.abs());
        }
    }
    (128 - m.leading_zeros()) as usize
}

/// The soundness condition on B: every wire value is < 2^(2B) in magnitude (outputs are
/// L * R with |L|, R < 2^B; public values are checked), so an affine form of at most `fanin`
/// terms is below fanin * 2^(2B), which must stay below p/2 for the field sums to be the
/// integer sums the range checks talk about.
pub fn bits_sound(bits: usize, fanin: usize, public: &[i64]) -> Result<(), String> {
    let lim = 1i128 << (2 * bits);
    let p_half = (crate::field::P / 2) as i128;
    if bits == 0 || (fanin.max(1) as i128) * lim >= p_half {
        return Err(format!("B = {} is unsound for fan-in {} (need fan-in * 2^(2B) < p/2)", bits, fanin));
    }
    for &v in public {
        if (v as i128).abs() >= lim {
            return Err(format!("public value {} exceeds 2^(2B)", v));
        }
    }
    Ok(())
}

/// Values from the run, checked against the prover's own evaluation of the net.
pub fn run_values(net: &Net, run: &Run) -> Result<(Vec<i64>, Vec<usize>), String> {
    let mine = evaluate(net, &run.inputs)?;
    if run.values.len() != net.n_wires {
        return Err("trace has the wrong number of values".into());
    }
    let diff: Vec<usize> = (0..net.n_wires).filter(|&w| mine[w] != run.values[w]).collect();
    Ok((run.values.clone(), diff))
}
