//! The AIR of one microtick of the recurrent ReGLU program, as segments of seg.rs (docs/wire_stark.md,
//! "Per-tick proofs of the recurrent ReGLU toy").
//!
//! * Only the gates in the cone of the next state (yw[..n_state]) are proved; observer-only gates are not part of
//!   the statement.
//! * Reads of constant cells (and of never-written wires, which hold 0) are folded into per-gate constant offsets
//!   LC, GC; a gate whose gate form has no dynamic term has the static R = relu(GC).
//! * Range checks have a width code c per checked value: c <= 62 proves |x| < 2^c, c = 63 proves |x| <= 2^62 + 2^48 − 1
//!   (honest values never exceed 2^62 in magnitude on the measured runs). Every dynamic gate sum G is checked (that
//!   is relu's sign); L sums and gate outputs only where the static bound analysis below needs it.
//!
//! Soundness over Goldilocks rests on static bounds B(w) for every wire, checked by `analyze` from the program and
//! the widths alone (the verifier runs it): with A = Σ |coeff|·B(src) + |const| the bound of a sum's true integer,
//!   (C1) a checked sum or output: A + bound(c) < p, so the field value's sign/magnitude decomposition is the integer;
//!   (C2) every gate: B(L)·B(R) <= (p − 1)/2, so OUT = L·R in the field is the integer product;
//!   (C5) every proper prefix of a form, in the C executor's edge order, has a bound < 2^63, and every full L sum
//!        is checked or has A < 2^63 (full G sums are always checked), so the checked int64 executor (which fails
//!        on any overflowing partial sum) would not have failed.
//! Then every proved wire equals the exact integer the program computes and the checked int64 executor would not
//! have failed. The widths are the prover's choice (calibrated on real runs); any widths passing `analyze` are sound,
//! wrong ones only make an honest run unprovable.

use crate::field::{E, F, P};
use crate::reglu::Program;
use crate::seg::{self, g, r, Kind, OFF_G, OFF_L};
use crate::sha256::{Digest, Sha256};

pub const NONE: u8 = 255;

/// The bound a width code proves on a magnitude.
pub fn bound_of(code: u8) -> u128 {
    if code <= 62 {
        (1u128 << code) - 1
    } else {
        (1u128 << 62) + (1u128 << 48) - 1
    }
}

/// Limb classes of a width code: class k <= 16 means limb < 2^k, class 17 means limb <= 2^14.
pub fn classes(code: u8) -> [u64; 4] {
    if code <= 62 {
        let mut k = [0u64; 4];
        for j in 0..4 {
            k[j] = (code as i64 - 16 * j as i64).clamp(0, 16) as u64;
        }
        k
    } else {
        [16, 16, 16, 17]
    }
}

fn class_size(k: u64) -> u64 {
    if k <= 16 {
        1 << k
    } else {
        (1 << 14) + 1
    }
}

/// Table row of a key (class, value), and the table's keys in order.
pub struct Table {
    pub offset: [u64; 18],
    pub keys: Vec<(u64, u64)>,
}

impl Table {
    pub fn new() -> Table {
        let mut offset = [0u64; 18];
        let mut keys = vec![];
        for k in 0..18u64 {
            offset[k as usize] = keys.len() as u64;
            for v in 0..class_size(k) {
                keys.push((k, v));
            }
        }
        Table { offset, keys }
    }
}

pub fn code_of(max_abs: u64) -> u8 {
    let b = 64 - max_abs.leading_zeros();
    if b <= 62 {
        b as u8
    } else if max_abs <= 1 << 62 {
        63
    } else {
        NONE // not provable
    }
}

pub fn port_code(dtype: u8) -> u8 {
    match dtype {
        0 => 1,
        1 => 8,
        2 => 32,
        _ => 63,
    }
}

/// Per-gate range-check widths (NONE = not checked), indexed by the program's gate index, and the width of every
/// state element (each tick checks S_t against them; at most its port dtype's).
#[derive(Clone)]
pub struct Widths {
    pub cl: Vec<u8>,
    pub cg: Vec<u8>,
    pub co: Vec<u8>,
    pub cs: Vec<u8>,
}

impl Widths {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = b"RGLUWID2".to_vec();
        b.extend_from_slice(&(self.cl.len() as u64).to_le_bytes());
        b.extend_from_slice(&(self.cs.len() as u64).to_le_bytes());
        for a in [&self.cl, &self.cg, &self.co, &self.cs] {
            b.extend_from_slice(a);
        }
        b
    }
    pub fn from_bytes(b: &[u8]) -> Result<Widths, String> {
        if b.len() < 24 || &b[..8] != b"RGLUWID2" {
            return Err("not a widths file".into());
        }
        let n = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let k = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
        if b.len() != 24 + 3 * n + k {
            return Err("widths file size".into());
        }
        let p = &b[24..];
        let w = Widths { cl: p[..n].to_vec(), cg: p[n..2 * n].to_vec(), co: p[2 * n..3 * n].to_vec(), cs: p[3 * n..].to_vec() };
        if w.cl.iter().chain(&w.cg).chain(&w.co).any(|&c| c > 63 && c != NONE) || w.cs.iter().any(|&c| c > 63) {
            return Err("width code out of range".into());
        }
        Ok(w)
    }
    pub fn hash(&self) -> Digest {
        let mut h = Sha256::new();
        h.update(&self.to_bytes());
        h.finish()
    }
}

/// The program's static structure for the AIR: the proved cone, constant folding, read counts.
pub struct Plan {
    pub n_state: usize,
    /// gates in the cone of the next state, ascending
    pub gates: Vec<u32>,
    /// per gate: merged dynamic terms (wire, cl, cg), as a CSR
    pub tp: Vec<u32>,
    pub terms: Vec<(u32, i64, i64)>,
    /// per gate (index into `gates`): constant offsets
    pub lc: Vec<i128>,
    pub gc: Vec<i128>,
    /// wire -> gate index + 1 (0: not a gate output)
    pub gate_of: Vec<u32>,
    pub is_dyn: Vec<bool>,
    pub const_val: Vec<i64>,
}

pub fn plan(p: &Program) -> Plan {
    let nw = p.n_wires;
    let ns = p.n_state();
    let mut is_dyn = vec![false; nw];
    for &w in &p.fw {
        is_dyn[w as usize] = true;
    }
    let mut gate_of = vec![0u32; nw];
    for (i, &w) in p.ow.iter().enumerate() {
        is_dyn[w as usize] = true;
        gate_of[w as usize] = i as u32 + 1;
    }
    let mut const_val = vec![0i64; nw];
    for (&i, &c) in p.const_index.iter().zip(&p.const_value) {
        const_val[i as usize] = c;
    }
    // cone of the next state
    let mut need = vec![false; p.ow.len()];
    for &w in &p.yw[..ns] {
        let gi = gate_of[w as usize];
        if gi > 0 {
            need[gi as usize - 1] = true;
        }
    }
    for i in (0..p.ow.len()).rev() {
        if !need[i] {
            continue;
        }
        for j in p.lp[i] as usize..p.lp[i + 1] as usize {
            let gi = gate_of[p.li[j] as usize];
            if gi > 0 {
                need[gi as usize - 1] = true;
            }
        }
        for j in p.gp[i] as usize..p.gp[i + 1] as usize {
            let gi = gate_of[p.gi[j] as usize];
            if gi > 0 {
                need[gi as usize - 1] = true;
            }
        }
    }
    let gates: Vec<u32> = (0..p.ow.len() as u32).filter(|&i| need[i as usize]).collect();
    let mut tp = vec![0u32];
    let mut terms = vec![];
    let mut lc = vec![];
    let mut gc = vec![];
    let mut buf: Vec<(u32, i64, i64)> = vec![];
    for &i in &gates {
        let i = i as usize;
        buf.clear();
        let (mut l0, mut g0) = (0i128, 0i128);
        for j in p.lp[i] as usize..p.lp[i + 1] as usize {
            let (w, c) = (p.li[j], if p.lneg[j] == 1 { -1 } else { 1 });
            if is_dyn[w as usize] {
                buf.push((w, c, 0));
            } else {
                l0 += c as i128 * const_val[w as usize] as i128;
            }
        }
        for j in p.gp[i] as usize..p.gp[i + 1] as usize {
            let (w, c) = (p.gi[j], if p.gneg[j] == 1 { -1 } else { 1 });
            if is_dyn[w as usize] {
                buf.push((w, 0, c));
            } else {
                g0 += c as i128 * const_val[w as usize] as i128;
            }
        }
        buf.sort_by_key(|t| t.0);
        let start = terms.len();
        for &(w, a, b) in &buf {
            if terms.len() > start {
                let last: &mut (u32, i64, i64) = terms.last_mut().unwrap();
                if last.0 == w {
                    last.1 += a;
                    last.2 += b;
                    continue;
                }
            }
            terms.push((w, a, b));
        }
        tp.push(terms.len() as u32);
        lc.push(l0);
        gc.push(g0);
    }
    Plan { n_state: ns, gates, tp, terms, lc, gc, gate_of, is_dyn, const_val }
}

impl Plan {
    pub fn terms_of(&self, k: usize) -> &[(u32, i64, i64)] {
        &self.terms[self.tp[k] as usize..self.tp[k + 1] as usize]
    }
    pub fn l_dynamic(&self, k: usize) -> bool {
        self.terms_of(k).iter().any(|t| t.1 != 0)
    }
    pub fn g_dynamic(&self, k: usize) -> bool {
        self.terms_of(k).iter().any(|t| t.2 != 0)
    }
    pub fn rows_of(&self, k: usize) -> usize {
        ((self.tp[k + 1] - self.tp[k]) as usize + 1).max(2) / 2
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fail {
    /// a checked sum's A + bound(c) >= p (form 0 = L, 1 = G, 2 = OUT)
    C1(u8),
    /// B(L)·B(R) > (p − 1)/2
    C2,
    /// a sum's A >= 2^63 (form)
    C5(u8),
    /// a dynamic G without a width
    NoG,
    /// a state element wider than its port dtype
    State(usize),
}

pub struct Bounds {
    /// per wire (dynamic): the static bound of its integer value
    #[allow(dead_code)]
    pub b: Vec<u128>,
    pub fails: Vec<(usize, Fail)>,
}

/// Per-gate maxima of |L|, |G|, |OUT| and per-state-element maxima over runs (for calibration).
pub struct Maxima {
    pub l: Vec<u64>,
    pub g: Vec<u64>,
    pub o: Vec<u64>,
    pub s: Vec<u64>,
}

impl Maxima {
    pub fn new(n: usize, ns: usize) -> Maxima {
        Maxima { l: vec![0; n], g: vec![0; n], o: vec![0; n], s: vec![0; ns] }
    }
    pub fn add(&mut self, p: &Program, state: &[i64], v: &[i64]) {
        for i in 0..p.ow.len() {
            let (l, g) = p.sums(v, i).unwrap();
            self.l[i] = self.l[i].max(l.unsigned_abs());
            self.g[i] = self.g[i].max(g.unsigned_abs());
            self.o[i] = self.o[i].max(v[p.ow[i] as usize].unsigned_abs());
        }
        for (k, &x) in state.iter().enumerate() {
            self.s[k] = self.s[k].max(x.unsigned_abs());
        }
    }
}

/// How `analyze` may add checks as it goes (calibration): the run maxima, and the slack in bits above a gate's
/// measured output width beyond which its output is checked (so that its readers' sums stay tight).
pub struct Policy<'a> {
    pub m: &'a Maxima,
    pub slack: u32,
}

/// The static bound analysis (the module docs' C1, C2, C5). Gates are indexed by position in plan.gates. With a
/// policy, the widths are filled in on the way (G at its measured width; L where the product bound needs it; outputs
/// whose static bound is looser than measured + slack).
pub fn analyze_with(p: &Program, pl: &Plan, w: &mut Widths, pol: Option<&Policy>) -> Bounds {
    let mut b = vec![0u128; p.n_wires];
    for port in &p.ports {
        for i in port.start..port.stop {
            if w.cs[i] > port_code(port.dtype) {
                return Bounds { b, fails: vec![(usize::MAX, Fail::State(i))] };
            }
            b[p.fw[i] as usize] = bound_of(w.cs[i]);
        }
    }
    let half = ((P - 1) / 2) as u128;
    let pp = P as u128;
    let lim63 = 1u128 << 63;
    let mut fails = vec![];
    for (k, &gi) in pl.gates.iter().enumerate() {
        let gi = gi as usize;
        let t = pl.terms_of(k);
        let mut al = pl.lc[k].unsigned_abs();
        let mut ag = pl.gc[k].unsigned_abs();
        for &(src, a, c) in t {
            al = al.saturating_add(a.unsigned_abs() as u128 * b[src as usize]);
            ag = ag.saturating_add(c.unsigned_abs() as u128 * b[src as usize]);
        }
        // C5 on the proper prefixes of each form, in the C executor's edge order (constants exact)
        for (form, ptr, idx, neg) in [(0u8, &p.lp, &p.li, &p.lneg), (1u8, &p.gp, &p.gi, &p.gneg)] {
            let (j0, j1) = (ptr[gi] as usize, ptr[gi + 1] as usize);
            let (mut cst, mut dynb) = (0i128, 0u128);
            for j in j0..j1.saturating_sub(1) {
                let wv = idx[j] as usize;
                if pl.is_dyn[wv] {
                    dynb = dynb.saturating_add(b[wv]);
                } else {
                    cst += if neg[j] == 1 { -(pl.const_val[wv] as i128) } else { pl.const_val[wv] as i128 };
                }
                if cst.unsigned_abs().saturating_add(dynb) >= lim63 {
                    fails.push((k, Fail::C5(form)));
                    break;
                }
            }
        }
        let br = if pl.g_dynamic(k) {
            if let (Some(pc), NONE) = (pol, w.cg[gi]) {
                w.cg[gi] = code_of(pc.m.g[gi]);
            }
            let c = w.cg[gi];
            if c == NONE {
                fails.push((k, Fail::NoG));
                ag
            } else {
                if ag.saturating_add(bound_of(c)) >= pp {
                    fails.push((k, Fail::C1(1)));
                }
                ag.min(bound_of(c))
            }
        } else {
            pl.gc[k].max(0) as u128
        };
        if let Some(pc) = pol {
            if pl.l_dynamic(k) && w.cl[gi] == NONE && (al.saturating_mul(br) > half || al >= lim63) {
                w.cl[gi] = code_of(pc.m.l[gi]);
            }
        }
        let bl = if pl.l_dynamic(k) && w.cl[gi] != NONE {
            if al.saturating_add(bound_of(w.cl[gi])) >= pp {
                fails.push((k, Fail::C1(0)));
            }
            al.min(bound_of(w.cl[gi]))
        } else {
            al
        };
        if pl.l_dynamic(k) && w.cl[gi] == NONE && al >= lim63 {
            fails.push((k, Fail::C5(2)));
        }
        let mut bo = bl.saturating_mul(br);
        if bo > half {
            fails.push((k, Fail::C2));
        }
        if let Some(pc) = pol {
            let lim = bound_of(code_of(pc.m.o[gi]).min(63)).saturating_mul(1u128 << pc.slack);
            if w.co[gi] == NONE && bo > lim {
                w.co[gi] = code_of(pc.m.o[gi]);
            }
        }
        if w.co[gi] != NONE {
            if bo.min(half).saturating_add(bound_of(w.co[gi])) >= pp {
                fails.push((k, Fail::C1(2)));
            }
            bo = bo.min(bound_of(w.co[gi]));
        }
        b[p.ow[gi] as usize] = bo;
    }
    Bounds { b, fails }
}

pub fn analyze(p: &Program, pl: &Plan, w: &Widths) -> Bounds {
    let mut w = w.clone();
    analyze_with(p, pl, &mut w, None)
}

/// Choose widths: one forward pass with the policy, then output checks on the sources of any gate still failing,
/// until `analyze` passes.
pub fn calibrate(p: &Program, pl: &Plan, m: &Maxima, slack: u32) -> (Widths, Bounds) {
    let n = p.ow.len();
    let cs: Vec<u8> = m.s.iter().map(|&x| code_of(x).min(63)).collect();
    let mut w = Widths { cl: vec![NONE; n], cg: vec![NONE; n], co: vec![NONE; n], cs };
    for port in &p.ports {
        for i in port.start..port.stop {
            w.cs[i] = w.cs[i].min(port_code(port.dtype));
        }
    }
    let pol = Policy { m, slack };
    analyze_with(p, pl, &mut w, Some(&pol));
    for round in 0..64 {
        let bd = analyze(p, pl, &w);
        if bd.fails.is_empty() {
            return (w, bd);
        }
        let mut changed = false;
        for &(k, f) in &bd.fails {
            if k == usize::MAX {
                continue;
            }
            let gi = pl.gates[k] as usize;
            if matches!(f, Fail::C2 | Fail::C5(2)) && pl.l_dynamic(k) && w.cl[gi] == NONE {
                w.cl[gi] = code_of(m.l[gi]);
                changed = true;
                continue;
            }
            let form_l = matches!(f, Fail::C2 | Fail::C5(0) | Fail::C1(0));
            for &(src, a, c) in pl.terms_of(k) {
                let used = if form_l { a != 0 } else { c != 0 } || matches!(f, Fail::C2);
                let sg = pl.gate_of[src as usize];
                if used && sg > 0 && w.co[sg as usize - 1] == NONE {
                    w.co[sg as usize - 1] = code_of(m.o[sg as usize - 1]);
                    changed = true;
                }
            }
        }
        if !changed {
            eprintln!("calibrate: {} failures remain after {} rounds", bd.fails.len(), round);
            return (w, bd);
        }
    }
    let bd = analyze(p, pl, &w);
    (w, bd)
}

/// One range-check row: the id read (a wire, or DST + OFF_G / OFF_L), whether it writes R, its width code.
#[derive(Clone, Copy)]
pub struct RangeRow {
    pub id: u64,
    pub wr: bool,
    pub code: u8,
}

/// The full layout of a tick: segments and the counts the verifier needs.
pub struct Layout {
    pub seg_log: u32,
    /// gate segments: ranges of plan.gates indices, and their log sizes
    pub gate_segs: Vec<(usize, usize, u32)>,
    pub ranges: Vec<RangeRow>,
    pub range_segs: Vec<(usize, usize, u32)>,
    pub state_log: u32,
    pub table_log: u32,
    /// read counts of every wire by gates, range rows and the next state
    pub mult: Vec<u32>,
    /// constant (or never-written) wires read by the next state: (wire, value, count)
    pub public: Vec<(u32, i64, u32)>,
    pub widths: Widths,
}

fn log2_ceil(n: usize, min: u32) -> u32 {
    (n.max(1).next_power_of_two().trailing_zeros()).max(min)
}

pub fn layout(p: &Program, pl: &Plan, w: &Widths, seg_log: u32) -> Layout {
    let seg_max = 1usize << seg_log;
    let mut gate_segs = vec![];
    let (mut start, mut rows) = (0usize, 0usize);
    for k in 0..pl.gates.len() {
        let rk = pl.rows_of(k);
        if rows + rk > seg_max {
            gate_segs.push((start, k, log2_ceil(rows, 4)));
            start = k;
            rows = 0;
        }
        rows += rk;
    }
    gate_segs.push((start, pl.gates.len(), log2_ceil(rows, 4)));
    let mut ranges = vec![];
    for (k, &gi) in pl.gates.iter().enumerate() {
        let gi = gi as usize;
        let dst = p.ow[gi] as u64;
        if pl.g_dynamic(k) {
            ranges.push(RangeRow { id: dst + OFF_G, wr: true, code: w.cg[gi] });
        }
        if pl.l_dynamic(k) && w.cl[gi] != NONE {
            ranges.push(RangeRow { id: dst + OFF_L, wr: false, code: w.cl[gi] });
        }
        if w.co[gi] != NONE {
            ranges.push(RangeRow { id: dst, wr: false, code: w.co[gi] });
        }
    }
    for port in &p.ports {
        for i in port.start..port.stop {
            ranges.push(RangeRow { id: p.fw[i] as u64, wr: false, code: w.cs[i] });
        }
    }
    let mut range_segs = vec![];
    let mut s = 0;
    while s < ranges.len() {
        let e = (s + seg_max).min(ranges.len());
        range_segs.push((s, e, log2_ceil(e - s, 4)));
        s = e;
    }
    let mut mult = vec![0u32; p.n_wires];
    for &(src, _, _) in &pl.terms {
        mult[src as usize] += 1;
    }
    for rr in &ranges {
        if rr.id < 1 << 32 {
            mult[rr.id as usize] += 1;
        }
    }
    let mut pubc: std::collections::BTreeMap<u32, u32> = Default::default();
    for &yw in &p.yw[..pl.n_state] {
        if pl.is_dyn[yw as usize] {
            mult[yw as usize] += 1;
        } else {
            *pubc.entry(yw).or_default() += 1;
        }
    }
    let public = pubc.into_iter().map(|(wi, c)| (wi, pl.const_val[wi as usize], c)).collect();
    Layout {
        seg_log,
        gate_segs,
        ranges,
        range_segs,
        state_log: log2_ceil(pl.n_state, 4),
        table_log: log2_ceil(Table::new().keys.len(), 4),
        mult,
        public,
        widths: w.clone(),
    }
}

impl Layout {
    /// Segment order: gates, ranges, table, state in, state out.
    pub fn shapes(&self) -> Vec<(Kind, u32)> {
        let mut s: Vec<(Kind, u32)> = self.gate_segs.iter().map(|x| (Kind::Gate, x.2)).collect();
        s.extend(self.range_segs.iter().map(|x| (Kind::Range, x.2)));
        s.push((Kind::Table, self.table_log));
        s.push((Kind::StateIn, self.state_log));
        s.push((Kind::StateOut, self.state_log));
        s
    }
    pub fn delta_public(&self, alpha: E, beta: E) -> E {
        let mut acc = E::ZERO;
        for &(w, v, c) in &self.public {
            let d = alpha - (E::from_f(F(w as u64)) + beta.mulf(F::from_i64(v)));
            acc = acc + d.inv().mulf(F(c as u64));
        }
        acc
    }
}

fn fi(v: i128) -> F {
    let m = v.rem_euclid(P as i128);
    F(m as u64)
}

/// The columns of a tick. `values` (all wires of the run, from Program::eval) is None for the setup (pre only).
pub struct TickSource<'a> {
    pub p: &'a Program,
    pub pl: &'a Plan,
    pub lay: &'a Layout,
    pub values: Option<&'a [i64]>,
    pub state_in: Option<&'a [i64]>,
    /// what the prover claims as S_t+1 (normally the evaluation's; a tamper test changes it)
    pub state_out: Option<Vec<i64>>,
}

impl<'a> TickSource<'a> {
    fn gate_rows(&self, seg: usize, with_main: bool) -> (Vec<Vec<F>>, Vec<Vec<F>>) {
        let (k0, k1, lg) = self.lay.gate_segs[seg];
        let n = 1usize << lg;
        let mut pre = vec![vec![F::ZERO; n]; g::NP];
        let mut main = if with_main { vec![vec![F::ZERO; n]; g::NM] } else { vec![] };
        let p = self.p;
        let mut row = 0;
        for k in k0..k1 {
            let gi = self.pl.gates[k] as usize;
            let t = self.pl.terms_of(k);
            let nr = self.pl.rows_of(k);
            let dst = p.ow[gi];
            let gdyn = self.pl.g_dynamic(k);
            let wl = self.pl.l_dynamic(k) && self.lay.widths.cl[gi] != NONE;
            let rs = if gdyn { 0 } else { self.pl.gc[k].max(0) };
            let (mut l, mut gg) = (self.pl.lc[k], self.pl.gc[k]);
            for q in 0..nr {
                let i = row + q;
                pre[g::FIRST][i] = F((q == 0) as u64);
                if q == 0 {
                    pre[g::LC][i] = fi(self.pl.lc[k]);
                    pre[g::GC][i] = fi(self.pl.gc[k]);
                }
                for s in 0..2 {
                    if let Some(&(src, a, c)) = t.get(2 * q + s) {
                        pre[g::SRC0 + s][i] = F(src as u64);
                        pre[g::Q0 + s][i] = F::ONE;
                        pre[g::CL0 + s][i] = F::from_i64(a);
                        pre[g::CG0 + s][i] = F::from_i64(c);
                        if let (true, Some(v)) = (with_main, self.values) {
                            let x = v[src as usize];
                            l += a as i128 * x as i128;
                            gg += c as i128 * x as i128;
                            main[g::X0 + s][i] = F::from_i64(x);
                        }
                    }
                }
                if with_main {
                    main[g::L][i] = fi(l);
                    main[g::G][i] = fi(gg);
                }
                if q + 1 == nr {
                    pre[g::LAST][i] = F::ONE;
                    pre[g::WG][i] = F(gdyn as u64);
                    pre[g::RS][i] = fi(rs as i128);
                    pre[g::DST][i] = F(dst as u64);
                    pre[g::MULT][i] = F(self.lay.mult[dst as usize] as u64);
                    pre[g::WL][i] = F(wl as u64);
                    if let (true, Some(v)) = (with_main, self.values) {
                        let rr = if gdyn { gg.max(0) } else { rs as i128 };
                        main[g::R][i] = fi(rr);
                        main[g::OUT][i] = F::from_i64(v[dst as usize]);
                    }
                } else if with_main {
                    // R and OUT are only constrained on the last row
                }
            }
            row += nr;
        }
        for i in row..n {
            pre[g::FIRST][i] = F::ONE;
        }
        (pre, main)
    }

    /// The value a range row checks: a wire, or a gate's L or G sum.
    fn range_value(&self, id: u64) -> i64 {
        let v = self.values.unwrap();
        if id < 1 << 32 {
            return v[id as usize];
        }
        let wire = (id & 0xffff_ffff) as usize;
        let gi = self.pl.gate_of[wire] as usize - 1;
        let (l, g) = self.p.sums(v, gi).unwrap();
        if id >> 32 == 1 {
            g
        } else {
            l
        }
    }

    fn range_rows(&self, seg: usize, with_main: bool) -> Result<(Vec<Vec<F>>, Vec<Vec<F>>), String> {
        let (s0, s1, lg) = self.lay.range_segs[seg];
        let n = 1usize << lg;
        let mut pre = vec![vec![F::ZERO; n]; r::NP];
        let mut main = if with_main { vec![vec![F::ZERO; n]; r::NM] } else { vec![] };
        for (i, rr) in self.lay.ranges[s0..s1].iter().enumerate() {
            pre[r::ID][i] = F(rr.id);
            pre[r::QR][i] = F::ONE;
            pre[r::WR][i] = F(rr.wr as u64);
            let ks = classes(rr.code);
            for j in 0..4 {
                pre[r::K0 + j][i] = F(ks[j]);
            }
            if with_main {
                let x = self.range_value(rr.id);
                let m = x.unsigned_abs();
                if m as u128 > bound_of(rr.code) {
                    // an honest run outside the calibrated widths cannot be proved; the proof is still produced
                    // (its limb lookups miss the table), so tamper tests can show the verifier rejecting it
                    eprintln!("warning: range row {}: |{}| exceeds the certified width code {}: the proof will not verify (recalibrate)", s0 + i, x, rr.code);
                }
                let s = (x > 0) as u64;
                main[r::V][i] = F::from_i64(x);
                main[r::S][i] = F(s);
                for j in 0..4 {
                    main[r::C0 + j][i] = F((m >> (16 * j)) & 0xffff);
                }
                main[r::R][i] = F(s * m);
            }
        }
        Ok((pre, main))
    }

    fn table(&self, with_main: bool) -> (Vec<Vec<F>>, Vec<Vec<F>>) {
        let tb = Table::new();
        let n = 1usize << self.lay.table_log;
        // (class, value) per row; padding rows repeat the entry (0, 0) with multiplicity 0
        let mut pre = vec![vec![F::ZERO; n]; 2];
        for (i, &(k, v)) in tb.keys.iter().enumerate() {
            pre[0][i] = F(k);
            pre[1][i] = F(v);
        }
        if !with_main {
            return (pre, vec![]);
        }
        let mut cnt = vec![0u64; n];
        for rr in &self.lay.ranges {
            let m = self.range_value(rr.id).unsigned_abs();
            let ks = classes(rr.code);
            for j in 0..4 {
                let limb = (m >> (16 * j)) & 0xffff;
                let idx = tb.offset[ks[j] as usize] + limb.min(class_size(ks[j]) - 1);
                cnt[idx as usize] += 1;
            }
        }
        (pre, vec![cnt.into_iter().map(F).collect()])
    }

    fn state(&self, out: bool) -> (Vec<Vec<F>>, Vec<Vec<F>>) {
        let n = 1usize << self.lay.state_log;
        let ns = self.pl.n_state;
        let np = if out { 2 } else { 3 };
        let mut pre = vec![vec![F::ZERO; n]; np];
        for i in 0..ns {
            let w = if out { self.p.yw[i] } else { self.p.fw[i] };
            pre[0][i] = F(w as u64);
            pre[1][i] = F::ONE;
            if !out {
                pre[2][i] = F(self.lay.mult[w as usize] as u64);
            }
        }
        let vals: Option<Vec<i64>> = if out { self.state_out.clone() } else { self.state_in.map(|s| s.to_vec()) };
        let main = match vals {
            Some(s) => vec![state_column(&s, self.lay.state_log)],
            None => vec![],
        };
        (pre, main)
    }

    pub fn build(&self, s: usize, with_main: bool) -> Result<(Vec<Vec<F>>, Vec<Vec<F>>), String> {
        let ng = self.lay.gate_segs.len();
        let nr = self.lay.range_segs.len();
        if s < ng {
            Ok(self.gate_rows(s, with_main))
        } else if s < ng + nr {
            self.range_rows(s - ng, with_main)
        } else if s == ng + nr {
            Ok(self.table(with_main))
        } else {
            Ok(self.state(s == ng + nr + 2))
        }
    }
}

/// A state as the VAL column of a state segment (zero padding).
pub fn state_column(s: &[i64], log_n: u32) -> Vec<F> {
    let mut c = vec![F::ZERO; 1 << log_n];
    for (i, &v) in s.iter().enumerate() {
        c[i] = F::from_i64(v);
    }
    c
}

impl<'a> seg::Source for TickSource<'a> {
    fn n_segments(&self) -> usize {
        self.lay.shapes().len()
    }
    fn shape(&self, s: usize) -> (Kind, u32) {
        self.lay.shapes()[s]
    }
    fn pre(&self, s: usize) -> Vec<Vec<F>> {
        self.build(s, false).unwrap().0
    }
    fn main(&self, s: usize) -> Vec<Vec<F>> {
        self.build(s, true).unwrap_or_else(|e| panic!("{}", e)).1
    }
}

