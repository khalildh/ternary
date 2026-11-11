//! A segmented STARK: one statement proved as several traces ("segments") of different shapes, tied together by one
//! LogUp argument whose challenges are drawn after every segment's main trace is committed
//! (docs/wire_stark.md, "Per-tick proofs of the recurrent ReGLU toy").
//!
//! Each segment is an ordinary DEEP-ALI + FRI STARK (the protocol of stark.rs: blowup b, coset 7, SHA-256 Merkle
//! leaves pairing j and j + N/2) over its own preprocessed, main and aux columns. A segment's rows contribute LogUp
//! fractions num / (α − (w + β·v)): writes of a (key w, value v) with a multiplicity, reads with −1. The prover sends
//! each segment's sum Δ_s; the verifier checks Σ_s Δ_s + Δ_public = 0, which (with α, β random after all main
//! commitments) says every read hits a write with the same value.
//!
//! Segment kinds (the AIR of the ReGLU program, reglu_air.rs builds their columns):
//!   Gate      one row per two read terms of a gate: L, G accumulate ±X over the gate's rows; on its last row
//!             OUT = L·R, R either the static relu(G) or read back from the range row that checked G
//!   Range     one checked value V = (2S − 1)·Σ C_j 2^16j, limbs C_j looked up in classes K_j; writes R = S·M
//!   Table     the limb table: every (class, value) entry once (class in the key slot, value in the value slot),
//!             with the prover's multiplicities
//!   StateIn   the state S_t: writes (fw[i], VAL[i]) with the program's read counts (pre: FW, ACT, MULT)
//!   StateOut  the state S_t+1: reads (yw[i], VAL[i]) (pre: YW, ACT); padding rows (ACT = 0) hold VAL = 0
//! The main trace of StateIn / StateOut is the one column VAL, so its Merkle root is a commitment to the state alone:
//! tick t's StateOut root equals tick t+1's StateIn root exactly when the states are equal (same LDE).

use crate::air::Fe;
use crate::field::{batch_inv, batch_inv_e, E, F};
use crate::merkle::{leaf_hash, verify_path, Transcript, Tree};
use crate::ntt::{coset_eval_e, coset_interp_e, eval_at, eval_at_e};
use crate::sha256::Digest;
use crate::stark::{fri_folds, interp_and_extend, open, pair_tree, par_range, Opening, Params, QueryProof};

pub const OFF_G: u64 = 1 << 32;
pub const OFF_R: u64 = 2 << 32;
pub const OFF_L: u64 = 3 << 32;
pub const RT: u64 = 4 << 32;
pub const D_RG: u64 = OFF_R - OFF_G;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Gate = 0,
    Range = 1,
    Table = 2,
    StateIn = 3,
    StateOut = 4,
}

pub mod g {
    pub const FIRST: usize = 0;
    pub const LAST: usize = 1;
    pub const SRC0: usize = 2;
    pub const SRC1: usize = 3;
    pub const Q0: usize = 4;
    pub const Q1: usize = 5;
    pub const CL0: usize = 6;
    pub const CL1: usize = 7;
    pub const CG0: usize = 8;
    pub const CG1: usize = 9;
    pub const LC: usize = 10;
    pub const GC: usize = 11;
    pub const WG: usize = 12;
    pub const RS: usize = 13;
    pub const DST: usize = 14;
    pub const MULT: usize = 15;
    pub const WL: usize = 16;
    pub const NP: usize = 17;
    pub const X0: usize = 0;
    pub const X1: usize = 1;
    pub const L: usize = 2;
    pub const G: usize = 3;
    pub const R: usize = 4;
    pub const OUT: usize = 5;
    pub const NM: usize = 6;
}

pub mod r {
    pub const ID: usize = 0;
    pub const QR: usize = 1;
    pub const WR: usize = 2;
    pub const K0: usize = 3;
    pub const NP: usize = 7;
    pub const V: usize = 0;
    pub const S: usize = 1;
    pub const C0: usize = 2;
    pub const R: usize = 6;
    pub const NM: usize = 7;
}

impl Kind {
    pub fn from_u8(k: u8) -> Option<Kind> {
        Some(match k {
            0 => Kind::Gate,
            1 => Kind::Range,
            2 => Kind::Table,
            3 => Kind::StateIn,
            4 => Kind::StateOut,
            _ => return None,
        })
    }
    pub fn n_pre(self) -> usize {
        match self {
            Kind::Gate => g::NP,
            Kind::Range => r::NP,
            Kind::Table => 2,
            Kind::StateIn => 3,
            Kind::StateOut => 2,
        }
    }
    pub fn n_main(self) -> usize {
        match self {
            Kind::Gate => g::NM,
            Kind::Range => r::NM,
            _ => 1,
        }
    }
    pub fn n_frac(self) -> usize {
        match self {
            Kind::Gate | Kind::Range => 6,
            _ => 1,
        }
    }
    pub fn n_helpers(self) -> usize {
        (self.n_frac() + 1) / 2
    }
    /// aux columns in E: the helpers and the running sum Z
    pub fn n_aux(self) -> usize {
        self.n_helpers() + 1
    }
    pub fn n_base(self) -> usize {
        match self {
            Kind::Gate => 4,
            Kind::Range => 3,
            Kind::Table => 0,
            Kind::StateIn | Kind::StateOut => 1,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Gate => "gate",
            Kind::Range => "range",
            Kind::Table => "table",
            Kind::StateIn => "state-in",
            Kind::StateOut => "state-out",
        }
    }
}

/// The base constraints of a row (cur) and the previous row (prev, cyclic); all of degree <= 3.
pub fn base_constraints<T: Fe>(k: Kind, pre: &[T], cur: &[T], prev: &[T], out: &mut Vec<T>) {
    let one = T::c(1);
    match k {
        Kind::Gate => {
            let keep = one - pre[g::FIRST];
            out.push(cur[g::L] - keep * prev[g::L] - pre[g::LC] - pre[g::CL0] * cur[g::X0] - pre[g::CL1] * cur[g::X1]);
            out.push(cur[g::G] - keep * prev[g::G] - pre[g::GC] - pre[g::CG0] * cur[g::X0] - pre[g::CG1] * cur[g::X1]);
            out.push((pre[g::LAST] - pre[g::WG]) * (cur[g::R] - pre[g::RS]));
            out.push(pre[g::LAST] * (cur[g::OUT] - cur[g::L] * cur[g::R]));
        }
        Kind::Range => {
            let s = cur[r::S];
            let mut m = T::c(0);
            let mut p = one;
            for j in 0..4 {
                m = m + cur[r::C0 + j] * p;
                p = p * T::c(1 << 16);
            }
            out.push(s * s - s);
            out.push(cur[r::V] - (T::c(2) * s - one) * m);
            out.push(cur[r::R] - s * m);
        }
        Kind::Table => {}
        // padding rows of a state are zero, so its commitment is canonical
        Kind::StateIn | Kind::StateOut => out.push((one - pre[1]) * cur[0]),
    }
    let _ = prev;
}

/// The LogUp fractions of a row: (numerator, key, value), the term num / (α − (key + β·value)).
pub fn fractions<T: Fe>(k: Kind, pre: &[T], cur: &[T], out: &mut Vec<(T, T, T)>) {
    match k {
        Kind::Gate => {
            out.push((-pre[g::Q0], pre[g::SRC0], cur[g::X0]));
            out.push((-pre[g::Q1], pre[g::SRC1], cur[g::X1]));
            out.push((pre[g::MULT], pre[g::DST], cur[g::OUT]));
            out.push((pre[g::WG], pre[g::DST] + T::c(OFF_G), cur[g::G]));
            out.push((-pre[g::WG], pre[g::DST] + T::c(OFF_R), cur[g::R]));
            out.push((pre[g::WL], pre[g::DST] + T::c(OFF_L), cur[g::L]));
        }
        Kind::Range => {
            out.push((-pre[r::QR], pre[r::ID], cur[r::V]));
            out.push((pre[r::WR], pre[r::ID] + T::c(D_RG), cur[r::R]));
            for j in 0..4 {
                // the class in the key slot (preprocessed), the limb in the value slot: a limb only matches an entry
                // of its own class (a linear key class·s + limb would let a free limb reach any class)
                out.push((-pre[r::QR], T::c(RT) + pre[r::K0 + j], cur[r::C0 + j]));
            }
        }
        Kind::Table => out.push((cur[0], T::c(RT) + pre[0], pre[1])),
        Kind::StateIn => out.push((pre[2], pre[0], cur[0])),
        Kind::StateOut => out.push((-pre[1], pre[0], cur[0])),
    }
}

pub trait ToE: Fe {
    fn e(self) -> E;
}
impl ToE for F {
    #[inline]
    fn e(self) -> E {
        E::from_f(self)
    }
}
impl ToE for E {
    #[inline]
    fn e(self) -> E {
        self
    }
}

#[inline]
fn den<T: ToE>(w: T, v: T, alpha: E, beta: E) -> E {
    alpha - (w.e() + beta * v.e())
}

/// The helper constraints (h_j = n_a/d_a + n_b/d_b, cleared of denominators) and the running-sum constraint.
fn aux_constraints<T: ToE>(fr: &[(T, T, T)], h: &[E], z: E, zp: E, alpha: E, beta: E, delta_n: E, out: &mut Vec<E>) {
    let mut sum = E::ZERO;
    for (j, pair) in fr.chunks(2).enumerate() {
        let da = den(pair[0].1, pair[0].2, alpha, beta);
        if pair.len() == 2 {
            let db = den(pair[1].1, pair[1].2, alpha, beta);
            out.push(h[j] * da * db - (pair[0].0.e() * db + pair[1].0.e() * da));
        } else {
            out.push(h[j] * da - pair[0].0.e());
        }
        sum = sum + h[j];
    }
    out.push(z - zp - sum + delta_n);
}

/// A segment's columns, as the prover builds them.
pub struct SegCols {
    pub kind: Kind,
    pub log_n: u32,
    pub pre: Vec<Vec<F>>,
    pub main: Vec<Vec<F>>,
}

/// Where the prover gets segments from (built on demand: a tick has ~10 segments of up to 2^20 rows).
pub trait Source: Sync {
    fn n_segments(&self) -> usize;
    fn shape(&self, s: usize) -> (Kind, u32);
    fn pre(&self, s: usize) -> Vec<Vec<F>>;
    fn main(&self, s: usize) -> Vec<Vec<F>>;
}

#[derive(Clone, Debug)]
pub struct SegProof {
    pub main_root: Digest,
    pub aux_root: Digest,
    pub comp_root: Digest,
    pub delta: E,
    pub fri_roots: Vec<Digest>,
    pub ood: Vec<E>,
    pub fri_final: Vec<E>,
    pub queries: Vec<QueryProof>,
}

/// The public part of one segmented statement.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub label: Vec<u8>,
    /// segment shapes and preprocessed roots (the verifier's setup)
    pub shapes: Vec<(Kind, u32)>,
    pub pre_roots: Vec<Digest>,
}

fn absorb_header(t: &mut Transcript, h: &Header, p: &Params) {
    t.absorb(&h.label);
    let mut b = vec![];
    for v in [p.blowup as u64, p.queries as u64, p.final_deg as u64, h.shapes.len() as u64] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for (k, l) in &h.shapes {
        b.push(*k as u8);
        b.extend_from_slice(&l.to_le_bytes());
    }
    t.absorb(&b);
    for r in &h.pre_roots {
        t.absorb(r);
    }
}

/// The preprocessed root of one segment (setup).
pub fn pre_root(pre: &[Vec<F>], params: &Params) -> Digest {
    let big_n = pre[0].len() * params.blowup;
    let (_, lde) = interp_and_extend(pre, big_n);
    pair_tree(&lde).root()
}

/// The commitment of a main trace alone (a state's VAL column): its LDE's Merkle root.
pub fn main_root(main: &[Vec<F>], params: &Params) -> Digest {
    pre_root(main, params)
}

fn coset_points(big_n: usize) -> Vec<F> {
    let w = F::root_of_unity(big_n.trailing_zeros());
    let mut xs = Vec::with_capacity(big_n);
    let mut x = F::GENERATOR;
    for _ in 0..big_n {
        xs.push(x);
        x = x * w;
    }
    xs
}

pub struct ProveStats {
    pub satisfied: Vec<bool>,
    pub ms: Vec<f64>,
}

/// Prove a segmented statement. Pass 1 commits every main trace; α, β; pass 2 proves each segment.
pub fn prove(src: &dyn Source, h: &Header, params: &Params, log: bool) -> (Vec<SegProof>, ProveStats) {
    let mut t = Transcript::new(b"wire-stark segmented v1");
    absorb_header(&mut t, h, params);
    let ns = src.n_segments();
    let t0 = std::time::Instant::now();
    for s in 0..ns {
        let main = src.main(s);
        let root = main_root(&main, params);
        t.absorb(&root);
    }
    if log {
        eprintln!("  main commitments: {:.1} s", t0.elapsed().as_secs_f64());
    }
    let alpha = t.challenge_e();
    let beta = t.challenge_e();
    let mut proofs = vec![];
    let mut stats = ProveStats { satisfied: vec![], ms: vec![] };
    for s in 0..ns {
        let t1 = std::time::Instant::now();
        let (kind, log_n) = src.shape(s);
        let cols = SegCols { kind, log_n, pre: src.pre(s), main: src.main(s) };
        let (p, ok) = prove_segment(&cols, &mut t, alpha, beta, params);
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        if log {
            eprintln!("  segment {:2} {:9} 2^{}: {:7.1} s{}", s, kind.name(), log_n, ms / 1e3, if ok { "" } else { "  (constraints FAIL)" });
        }
        stats.satisfied.push(ok);
        stats.ms.push(ms);
        proofs.push(p);
    }
    (proofs, stats)
}

fn prove_segment(c: &SegCols, t: &mut Transcript, alpha: E, beta: E, params: &Params) -> (SegProof, bool) {
    let kind = c.kind;
    let n = 1usize << c.log_n;
    let b = params.blowup;
    let big_n = n * b;
    let (np, nm, nh) = (kind.n_pre(), kind.n_main(), kind.n_helpers());
    assert!(c.pre.len() == np && c.main.len() == nm && c.pre[0].len() == n);
    let (pre_coeffs, pre_lde) = interp_and_extend(&c.pre, big_n);
    let pre_tree = pair_tree(&pre_lde);
    let (main_coeffs, main_lde) = interp_and_extend(&c.main, big_n);
    let main_tree = pair_tree(&main_lde);

    // aux: helpers and Z, on the trace domain
    let nf = kind.n_frac();
    let mut nums = Vec::with_capacity(n * nf);
    let mut dens = Vec::with_capacity(n * nf);
    {
        let mut prow = vec![F::ZERO; np];
        let mut mrow = vec![F::ZERO; nm];
        let mut fr = vec![];
        for i in 0..n {
            for k in 0..np {
                prow[k] = c.pre[k][i];
            }
            for k in 0..nm {
                mrow[k] = c.main[k][i];
            }
            fr.clear();
            fractions(kind, &prow, &mrow, &mut fr);
            for &(num, w, v) in &fr {
                nums.push(num);
                dens.push(den(w, v, alpha, beta));
            }
        }
    }
    let inv = batch_inv_e(&dens);
    drop(dens);
    let mut hcols: Vec<Vec<E>> = vec![Vec::with_capacity(n); nh];
    let mut total = E::ZERO;
    for i in 0..n {
        for j in 0..nh {
            let mut hv = E::ZERO;
            for q in 2 * j..(2 * j + 2).min(nf) {
                hv = hv + inv[i * nf + q].mulf(nums[i * nf + q]);
            }
            hcols[j].push(hv);
            total = total + hv;
        }
    }
    drop(inv);
    drop(nums);
    let delta = total;
    let delta_n = delta * E::from_f(F(n as u64).inv());
    let mut zc = Vec::with_capacity(n);
    let mut acc = E::ZERO;
    for i in 0..n {
        for j in 0..nh {
            acc = acc + hcols[j][i];
        }
        acc = acc - delta_n;
        zc.push(acc);
    }
    let mut satisfied = acc.is_zero();
    hcols.push(zc);
    let aux_base: Vec<Vec<F>> = hcols.iter().flat_map(|c| [c.iter().map(|e| e.0).collect::<Vec<F>>(), c.iter().map(|e| e.1).collect()]).collect();
    drop(hcols);
    let (aux_coeffs, aux_lde) = interp_and_extend(&aux_base, big_n);
    drop(aux_base);
    let aux_tree = pair_tree(&aux_lde);
    t.absorb(&delta_bytes(delta));
    t.absorb(&main_tree.root());
    t.absorb(&aux_tree.root());

    // composition
    let gamma = t.challenge_e();
    let ncons = kind.n_base() + nh + 1;
    let mut gp = Vec::with_capacity(ncons);
    let mut ga = E::ONE;
    for _ in 0..ncons {
        gp.push(ga);
        ga = ga * gamma;
    }
    let xs = coset_points(big_n);
    let zh: Vec<F> = xs.iter().map(|&x| x.pow(n as u64) - F::ONE).collect();
    let zh_inv = batch_inv(&zh);
    drop(zh);
    let na = kind.n_aux();
    let comp: Vec<E> = par_range(big_n, |rg| {
        let mut prow = vec![F::ZERO; np];
        let mut cur = vec![F::ZERO; nm];
        let mut prv = vec![F::ZERO; nm];
        let mut cs: Vec<F> = Vec::with_capacity(8);
        let mut ce: Vec<E> = Vec::with_capacity(8);
        let mut fr = Vec::with_capacity(nf);
        let mut hv = vec![E::ZERO; nh];
        rg.map(|i| {
            let ip = (i + big_n - b) % big_n;
            for k in 0..np {
                prow[k] = pre_lde[k][i];
            }
            for k in 0..nm {
                cur[k] = main_lde[k][i];
                prv[k] = main_lde[k][ip];
            }
            cs.clear();
            base_constraints(kind, &prow, &cur, &prv, &mut cs);
            fr.clear();
            fractions(kind, &prow, &cur, &mut fr);
            for j in 0..nh {
                hv[j] = E(aux_lde[2 * j][i], aux_lde[2 * j + 1][i]);
            }
            let z = E(aux_lde[2 * (na - 1)][i], aux_lde[2 * (na - 1) + 1][i]);
            let zp = E(aux_lde[2 * (na - 1)][ip], aux_lde[2 * (na - 1) + 1][ip]);
            ce.clear();
            aux_constraints(&fr, &hv, z, zp, alpha, beta, delta_n, &mut ce);
            let mut s = E::ZERO;
            for (j, &v) in cs.iter().enumerate() {
                s = s + gp[j].mulf(v);
            }
            for (j, &v) in ce.iter().enumerate() {
                s = s + gp[cs.len() + j] * v;
            }
            s.mulf(zh_inv[i])
        })
        .collect()
    });
    drop(zh_inv);
    let cc = coset_interp_e(&comp, F::GENERATOR);
    drop(comp);
    if cc[2 * n..].iter().any(|c| !c.is_zero()) {
        satisfied = false;
    }
    let h0: Vec<E> = cc[..n].to_vec();
    let h1: Vec<E> = cc[n..2 * n].to_vec();
    drop(cc);
    let h0l = coset_eval_e(&h0, big_n, F::GENERATOR);
    let h1l = coset_eval_e(&h1, big_n, F::GENERATOR);
    let comp_cols = vec![
        h0l.iter().map(|e| e.0).collect::<Vec<F>>(),
        h0l.iter().map(|e| e.1).collect(),
        h1l.iter().map(|e| e.0).collect(),
        h1l.iter().map(|e| e.1).collect(),
    ];
    drop(h0l);
    drop(h1l);
    let comp_tree = pair_tree(&comp_cols);
    t.absorb(&comp_tree.root());

    // out-of-domain values: [pre(z)][main(z)][aux(z)][H0(z) H1(z)][main(zw)][aux(zw)]
    let z = t.challenge_e();
    let zw = z.mulf(F::root_of_unity(c.log_n).inv());
    let u = E(F::ZERO, F::ONE);
    let auxe = |k: usize, p: E| eval_at(&aux_coeffs[2 * k], p) + u * eval_at(&aux_coeffs[2 * k + 1], p);
    let mut ood: Vec<E> = vec![];
    ood.extend(pre_coeffs.iter().map(|c| eval_at(c, z)));
    ood.extend(main_coeffs.iter().map(|c| eval_at(c, z)));
    ood.extend((0..na).map(|k| auxe(k, z)));
    ood.push(eval_at_e(&h0, z));
    ood.push(eval_at_e(&h1, z));
    ood.extend(main_coeffs.iter().map(|c| eval_at(c, zw)));
    ood.extend((0..na).map(|k| auxe(k, zw)));
    t.absorb_e(&ood);
    drop(pre_coeffs);
    drop(main_coeffs);
    drop(aux_coeffs);

    // DEEP
    let dch = t.challenge_e();
    let co = deep_coeffs(kind, dch);
    let ia = batch_inv_e(&xs.iter().map(|&x| E::from_f(x) - z).collect::<Vec<E>>());
    let ib = batch_inv_e(&xs.iter().map(|&x| E::from_f(x) - zw).collect::<Vec<E>>());
    let deep: Vec<E> = par_range(big_n, |rg| {
        let mut row = Row::new(kind);
        rg.map(|i| {
            row.fill(&pre_lde, &main_lde, &aux_lde, &comp_cols, i);
            deep_at(kind, &row, &ood, ia[i], ib[i], &co)
        })
        .collect()
    });
    drop(ia);
    drop(ib);
    drop(xs);

    // FRI
    let folds = fri_folds(n, params.final_deg);
    let mut layers: Vec<Vec<E>> = vec![deep];
    let mut fri_trees: Vec<Tree> = vec![];
    let mut fri_roots = vec![];
    let mut shift = F::GENERATOR;
    let inv2 = F(2).inv();
    for k in 0..folds {
        let rc = t.challenge_e();
        let f = &layers[k];
        let nk = f.len();
        let hh = nk / 2;
        let wk = F::root_of_unity(nk.trailing_zeros());
        let mut xk = Vec::with_capacity(hh);
        let mut x = shift;
        for _ in 0..hh {
            xk.push(x);
            x = x * wk;
        }
        let xinv = batch_inv(&xk);
        let next: Vec<E> = (0..hh).map(|i| (f[i] + f[i + hh]).mulf(inv2) + rc * (f[i] - f[i + hh]).mulf(inv2 * xinv[i])).collect();
        shift = shift * shift;
        if k + 1 < folds {
            let cols = vec![next.iter().map(|e| e.0).collect::<Vec<F>>(), next.iter().map(|e| e.1).collect()];
            let tr = pair_tree(&cols);
            t.absorb(&tr.root());
            fri_roots.push(tr.root());
            fri_trees.push(tr);
        }
        layers.push(next);
    }
    let last = layers.last().unwrap();
    let fc = coset_interp_e(last, shift);
    let dk = n >> folds;
    if fc[dk..].iter().any(|c| !c.is_zero()) {
        satisfied = false;
    }
    let fri_final: Vec<E> = fc[..dk].to_vec();
    t.absorb_e(&fri_final);

    let mut queries = Vec::with_capacity(params.queries);
    for _ in 0..params.queries {
        let j = t.index(big_n / 2);
        let mut q = QueryProof {
            pre: open(&pre_lde, &pre_tree, j),
            main: open(&main_lde, &main_tree, j),
            aux: open(&aux_lde, &aux_tree, j),
            comp: open(&comp_cols, &comp_tree, j),
            fri: vec![],
        };
        for (k, tr) in fri_trees.iter().enumerate() {
            let f = &layers[k + 1];
            let hh = f.len() / 2;
            let jj = j % hh;
            q.fri.push(Opening { vals: vec![f[jj].0, f[jj].1, f[jj + hh].0, f[jj + hh].1], path: tr.path(jj) });
        }
        queries.push(q);
    }
    let p = SegProof {
        main_root: main_tree.root(),
        aux_root: aux_tree.root(),
        comp_root: comp_tree.root(),
        delta,
        fri_roots,
        ood,
        fri_final,
        queries,
    };
    (p, satisfied)
}

fn delta_bytes(d: E) -> Vec<u8> {
    let mut b = d.0 .0.to_le_bytes().to_vec();
    b.extend_from_slice(&d.1 .0.to_le_bytes());
    b
}

/// One row of every committed column at an LDE point: pre, main and aux (base pairs), comp (4).
struct Row {
    base: Vec<F>,
    aux: Vec<E>,
    h: [E; 2],
}

impl Row {
    fn new(k: Kind) -> Row {
        Row { base: vec![F::ZERO; k.n_pre() + k.n_main()], aux: vec![E::ZERO; k.n_aux()], h: [E::ZERO; 2] }
    }
    fn fill(&mut self, pre: &[Vec<F>], main: &[Vec<F>], aux: &[Vec<F>], comp: &[Vec<F>], i: usize) {
        let np = pre.len();
        for (k, c) in pre.iter().enumerate() {
            self.base[k] = c[i];
        }
        for (k, c) in main.iter().enumerate() {
            self.base[np + k] = c[i];
        }
        for k in 0..self.aux.len() {
            self.aux[k] = E(aux[2 * k][i], aux[2 * k + 1][i]);
        }
        self.h = [E(comp[0][i], comp[1][i]), E(comp[2][i], comp[3][i])];
    }
}

fn n_deep(k: Kind) -> usize {
    k.n_pre() + 2 * k.n_main() + 2 * k.n_aux() + 2
}

fn deep_coeffs(k: Kind, d: E) -> Vec<E> {
    let mut out = Vec::with_capacity(n_deep(k));
    let mut a = E::ONE;
    for _ in 0..n_deep(k) {
        out.push(a);
        a = a * d;
    }
    out
}

fn deep_at(k: Kind, row: &Row, ood: &[E], inv_xz: E, inv_xzw: E, co: &[E]) -> E {
    let (np, nm, na) = (k.n_pre(), k.n_main(), k.n_aux());
    let mut s1 = E::ZERO;
    let mut s2 = E::ZERO;
    let mut q = 0;
    for c in 0..np + nm {
        s1 = s1 + co[q] * (E::from_f(row.base[c]) - ood[c]);
        q += 1;
    }
    for c in 0..na {
        s1 = s1 + co[q] * (row.aux[c] - ood[np + nm + c]);
        q += 1;
    }
    for c in 0..2 {
        s1 = s1 + co[q] * (row.h[c] - ood[np + nm + na + c]);
        q += 1;
    }
    let off = np + nm + na + 2;
    for c in 0..nm {
        s2 = s2 + co[q] * (E::from_f(row.base[np + c]) - ood[off + c]);
        q += 1;
    }
    for c in 0..na {
        s2 = s2 + co[q] * (row.aux[c] - ood[off + nm + c]);
        q += 1;
    }
    s1 * inv_xz + s2 * inv_xzw
}

/// Verify a segmented proof against its header; `delta_public(α, β)` is the verifier's own LogUp term (public table
/// entries). Returns the segments' main roots (the state commitments among them) on success.
pub fn verify(h: &Header, proofs: &[SegProof], params: &Params, delta_public: &dyn Fn(E, E) -> E) -> Result<(), String> {
    if params.blowup < 4 || !params.blowup.is_power_of_two() || params.queries == 0 || params.final_deg == 0 {
        return Err("bad parameters".into());
    }
    if proofs.len() != h.shapes.len() || h.pre_roots.len() != h.shapes.len() {
        return Err("wrong number of segments".into());
    }
    let mut t = Transcript::new(b"wire-stark segmented v1");
    absorb_header(&mut t, h, params);
    for p in proofs {
        t.absorb(&p.main_root);
    }
    let alpha = t.challenge_e();
    let beta = t.challenge_e();
    let mut total = delta_public(alpha, beta);
    for (s, p) in proofs.iter().enumerate() {
        let (kind, log_n) = h.shapes[s];
        verify_segment(kind, log_n, &h.pre_roots[s], p, &mut t, alpha, beta, params).map_err(|e| format!("segment {} ({}): {}", s, kind.name(), e))?;
        total = total + p.delta;
    }
    if !total.is_zero() {
        return Err("the LogUp sums of the segments do not balance: a read has no matching write".into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_segment(kind: Kind, log_n: u32, pre_root: &Digest, p: &SegProof, t: &mut Transcript, alpha: E, beta: E, params: &Params) -> Result<(), String> {
    let n = 1usize << log_n;
    let big_n = n * params.blowup;
    let (np, nm, na, nh) = (kind.n_pre(), kind.n_main(), kind.n_aux(), kind.n_helpers());
    let delta_n = p.delta * E::from_f(F(n as u64).inv());
    t.absorb(&delta_bytes(p.delta));
    t.absorb(&p.main_root);
    t.absorb(&p.aux_root);
    let gamma = t.challenge_e();
    t.absorb(&p.comp_root);
    let z = t.challenge_e();
    if p.ood.len() != np + 2 * nm + 2 * na + 2 {
        return Err("wrong number of out-of-domain values".into());
    }
    let ood = &p.ood;
    t.absorb_e(ood);
    let pre_z = &ood[..np];
    let cur = &ood[np..np + nm];
    let auxz = &ood[np + nm..np + nm + na];
    let hz = &ood[np + nm + na..np + nm + na + 2];
    let off = np + nm + na + 2;
    let prv = &ood[off..off + nm];
    let auxw = &ood[off + nm..off + nm + na];
    let mut cs: Vec<E> = vec![];
    base_constraints(kind, pre_z, cur, prv, &mut cs);
    let mut fr = vec![];
    fractions(kind, pre_z, cur, &mut fr);
    aux_constraints(&fr, &auxz[..nh], auxz[na - 1], auxw[na - 1], alpha, beta, delta_n, &mut cs);
    let mut acc = E::ZERO;
    let mut gg = E::ONE;
    for c in cs {
        acc = acc + gg * c;
        gg = gg * gamma;
    }
    let zn = z.pow(n as u64);
    if (zn - E::ONE).is_zero() {
        return Err("degenerate out-of-domain point".into());
    }
    if acc * (zn - E::ONE).inv() != hz[0] + zn * hz[1] {
        return Err("constraints do not hold at the out-of-domain point".into());
    }
    let dch = t.challenge_e();
    let co = deep_coeffs(kind, dch);
    let zw = z.mulf(F::root_of_unity(log_n).inv());
    let folds = fri_folds(n, params.final_deg);
    if p.fri_roots.len() != folds.saturating_sub(1) {
        return Err("wrong number of FRI layers".into());
    }
    let mut rs = vec![];
    for k in 0..folds {
        rs.push(t.challenge_e());
        if k + 1 < folds {
            t.absorb(&p.fri_roots[k]);
        }
    }
    if p.fri_final.len() != n >> folds {
        return Err("wrong FRI final degree".into());
    }
    t.absorb_e(&p.fri_final);
    if p.queries.len() != params.queries {
        return Err("wrong number of queries".into());
    }
    let w_big = F::root_of_unity(big_n.trailing_zeros());
    let inv2 = F(2).inv();
    let depth = (big_n / 2).trailing_zeros() as usize;
    for q in &p.queries {
        let j = t.index(big_n / 2);
        let chk = |o: &Opening, root: &Digest, width: usize, what: &str| -> Result<(), String> {
            if o.vals.len() != 2 * width || o.path.len() != depth || !verify_path(root, j, leaf_hash(&o.vals), &o.path) {
                return Err(format!("Merkle opening of the {} commitment fails", what));
            }
            Ok(())
        };
        chk(&q.pre, pre_root, np, "preprocessed")?;
        chk(&q.main, &p.main_root, nm, "trace")?;
        chk(&q.aux, &p.aux_root, 2 * na, "aux")?;
        chk(&q.comp, &p.comp_root, 4, "composition")?;
        let mut d = [E::ZERO; 2];
        for side in 0..2 {
            let pos = j + side * big_n / 2;
            let x = F::GENERATOR * w_big.pow(pos as u64);
            let mut row = Row::new(kind);
            row.base[..np].copy_from_slice(&q.pre.vals[side * np..(side + 1) * np]);
            row.base[np..].copy_from_slice(&q.main.vals[side * nm..(side + 1) * nm]);
            for k in 0..na {
                row.aux[k] = E(q.aux.vals[side * 2 * na + 2 * k], q.aux.vals[side * 2 * na + 2 * k + 1]);
            }
            let cv = &q.comp.vals[side * 4..side * 4 + 4];
            row.h = [E(cv[0], cv[1]), E(cv[2], cv[3])];
            d[side] = deep_at(kind, &row, ood, (E::from_f(x) - z).inv(), (E::from_f(x) - zw).inv(), &co);
        }
        let mut shift = F::GENERATOR;
        let mut nk = big_n;
        let mut idx = j;
        let mut pair = d;
        if q.fri.len() != folds.saturating_sub(1) {
            return Err("wrong number of FRI openings".into());
        }
        for k in 0..folds {
            let hh = nk / 2;
            let x = shift * F::root_of_unity(nk.trailing_zeros()).pow(idx as u64);
            let v = (pair[0] + pair[1]).mulf(inv2) + rs[k] * (pair[0] - pair[1]).mulf(inv2 * x.inv());
            shift = shift * shift;
            nk = hh;
            if k + 1 < folds {
                let o = &q.fri[k];
                let h2 = nk / 2;
                let jj = idx % h2;
                if o.vals.len() != 4 || !verify_path(&p.fri_roots[k], jj, leaf_hash(&o.vals), &o.path) {
                    return Err(format!("FRI layer {} opening fails", k + 1));
                }
                let got = [E(o.vals[0], o.vals[1]), E(o.vals[2], o.vals[3])];
                if (if idx >= h2 { got[1] } else { got[0] }) != v {
                    return Err(format!("FRI layer {} is not the fold of layer {}", k + 1, k));
                }
                pair = got;
                idx = jj;
            } else {
                let x_last = shift * F::root_of_unity(nk.trailing_zeros()).pow(idx as u64);
                if eval_at_e(&p.fri_final, E::from_f(x_last)) != v {
                    return Err("FRI final polynomial does not match".into());
                }
            }
        }
    }
    Ok(())
}

// ---- serialization -------------------------------------------------------------------------

pub struct W(pub Vec<u8>);
impl W {
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn d(&mut self, d: &Digest) {
        self.0.extend_from_slice(d);
    }
    pub fn e(&mut self, e: &E) {
        self.u64(e.0 .0);
        self.u64(e.1 .0);
    }
    fn open(&mut self, o: &Opening) {
        self.u32(o.vals.len() as u32);
        for v in &o.vals {
            self.u64(v.0);
        }
        self.u32(o.path.len() as u32);
        for p in &o.path {
            self.d(p);
        }
    }
    pub fn seg(&mut self, p: &SegProof) {
        self.d(&p.main_root);
        self.d(&p.aux_root);
        self.d(&p.comp_root);
        self.e(&p.delta);
        self.u32(p.fri_roots.len() as u32);
        for r in &p.fri_roots {
            self.d(r);
        }
        self.u32(p.ood.len() as u32);
        for e in &p.ood {
            self.e(e);
        }
        self.u32(p.fri_final.len() as u32);
        for e in &p.fri_final {
            self.e(e);
        }
        self.u32(p.queries.len() as u32);
        for q in &p.queries {
            self.open(&q.pre);
            self.open(&q.main);
            self.open(&q.aux);
            self.open(&q.comp);
            self.u32(q.fri.len() as u32);
            for o in &q.fri {
                self.open(o);
            }
        }
    }
}

pub struct Rd<'a>(pub &'a [u8], pub usize);
impl<'a> Rd<'a> {
    pub fn take(&mut self, k: usize) -> Result<&'a [u8], String> {
        if self.1 + k > self.0.len() {
            return Err("proof truncated".into());
        }
        let s = &self.0[self.1..self.1 + k];
        self.1 += k;
        Ok(s)
    }
    pub fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f(&mut self) -> Result<F, String> {
        let v = self.u64()?;
        if v >= crate::field::P {
            return Err("non-canonical field element".into());
        }
        Ok(F(v))
    }
    pub fn d(&mut self) -> Result<Digest, String> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    pub fn e(&mut self) -> Result<E, String> {
        Ok(E(self.f()?, self.f()?))
    }
    pub fn len(&mut self, max: usize) -> Result<usize, String> {
        let k = self.u32()? as usize;
        if k > max {
            return Err("length out of range".into());
        }
        Ok(k)
    }
    fn open(&mut self) -> Result<Opening, String> {
        let k = self.len(1 << 10)?;
        let vals = (0..k).map(|_| self.f()).collect::<Result<_, _>>()?;
        let k = self.len(64)?;
        let path = (0..k).map(|_| self.d()).collect::<Result<_, _>>()?;
        Ok(Opening { vals, path })
    }
    pub fn seg(&mut self) -> Result<SegProof, String> {
        let main_root = self.d()?;
        let aux_root = self.d()?;
        let comp_root = self.d()?;
        let delta = self.e()?;
        let k = self.len(64)?;
        let fri_roots = (0..k).map(|_| self.d()).collect::<Result<_, _>>()?;
        let k = self.len(1 << 10)?;
        let ood = (0..k).map(|_| self.e()).collect::<Result<_, _>>()?;
        let k = self.len(1 << 16)?;
        let fri_final = (0..k).map(|_| self.e()).collect::<Result<_, _>>()?;
        let k = self.len(1 << 12)?;
        let mut queries = Vec::with_capacity(k);
        for _ in 0..k {
            let pre = self.open()?;
            let main = self.open()?;
            let aux = self.open()?;
            let comp = self.open()?;
            let kf = self.len(64)?;
            let fri = (0..kf).map(|_| self.open()).collect::<Result<_, _>>()?;
            queries.push(QueryProof { pre, main, aux, comp, fri });
        }
        Ok(SegProof { main_root, aux_root, comp_root, delta, fri_roots, ood, fri_final, queries })
    }
}
