//! The STARK: trace commitments, DEEP-ALI composition, FRI, proof (de)serialization, verifier.
//!
//! Commitments are SHA-256 Merkle trees over the low-degree extension (blowup b, coset g = 7 of
//! the 2^k roots of unity). Leaf j of every tree holds the rows at positions j and j + N/2, the
//! two points FRI folds together, so a query opens one leaf per tree.

use crate::air::{self, Challenges, Layout};
use crate::field::{batch_inv, batch_inv_e, E, F};
use crate::merkle::{leaf_hash, verify_path, Transcript, Tree};
use crate::net::{self, Net};
use crate::ntt::{coset_eval, coset_eval_e, coset_interp_e, eval_at, eval_at_e, intt};
use crate::sha256::Digest;

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub blowup: usize,
    pub queries: usize,
    /// FRI stops folding when the degree bound is at most this; the last polynomial is sent.
    pub final_deg: usize,
}

impl Default for Params {
    fn default() -> Params {
        Params { blowup: 8, queries: 40, final_deg: 8 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    pub net_hash: Digest,
    pub bits: usize,
    pub inputs: Vec<i64>,
    pub outputs: Vec<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct Opening {
    pub vals: Vec<F>,
    pub path: Vec<Digest>,
}

#[derive(Clone, Debug, Default)]
pub struct QueryProof {
    pub pre: Opening,
    pub main: Opening,
    pub aux: Opening,
    pub comp: Opening,
    pub fri: Vec<Opening>,
}

#[derive(Clone, Debug)]
pub struct Proof {
    pub stmt: Statement,
    pub params: Params,
    pub log_n: u32,
    pub main_root: Digest,
    pub aux_root: Digest,
    pub comp_root: Digest,
    pub fri_roots: Vec<Digest>,
    pub ood: Vec<E>,
    pub fri_final: Vec<E>,
    pub queries: Vec<QueryProof>,
}

/// The verifier's setup for a net: the preprocessed columns' extension and Merkle tree.
pub struct Setup {
    pub lay: Layout,
    pub coeffs: Vec<Vec<F>>,
    pub lde: Vec<Vec<F>>,
    pub tree: Tree,
}

/// Threads for the prover's and setup's data-parallel loops: WIRE_STARK_THREADS, else all cores.
pub fn threads() -> usize {
    std::env::var("WIRE_STARK_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
        .max(1)
}

/// f over 0..n split into contiguous chunks, one per thread; results concatenated in order.
pub(crate) fn par_range<R: Send>(n: usize, f: impl Fn(std::ops::Range<usize>) -> Vec<R> + Sync) -> Vec<R> {
    let t = threads().min(n.max(1));
    if t <= 1 {
        return f(0..n);
    }
    let chunk = (n + t - 1) / t;
    let parts: Vec<Vec<R>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..t)
            .map(|k| {
                let f = &f;
                sc.spawn(move || f((k * chunk).min(n)..((k + 1) * chunk).min(n)))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    parts.into_iter().flatten().collect()
}

pub(crate) fn pair_tree(cols: &[Vec<F>]) -> Tree {
    let big_n = cols[0].len();
    let h = big_n / 2;
    let leaves = par_range(h, |r| {
        let mut buf = Vec::with_capacity(cols.len() * 2);
        r.map(|j| {
            buf.clear();
            for c in cols {
                buf.push(c[j]);
            }
            for c in cols {
                buf.push(c[j + h]);
            }
            leaf_hash(&buf)
        })
        .collect()
    });
    Tree::new(leaves)
}

pub(crate) fn open(cols: &[Vec<F>], tree: &Tree, j: usize) -> Opening {
    let h = cols[0].len() / 2;
    let mut vals: Vec<F> = cols.iter().map(|c| c[j]).collect();
    vals.extend(cols.iter().map(|c| c[j + h]));
    Opening { vals, path: tree.path(j) }
}

pub(crate) fn interp_and_extend(cols: &[Vec<F>], big_n: usize) -> (Vec<Vec<F>>, Vec<Vec<F>>) {
    let both: Vec<(Vec<F>, Vec<F>)> = par_range(cols.len(), |r| {
        r.map(|k| {
            let mut a = cols[k].clone();
            intt(&mut a);
            let l = coset_eval(&a, big_n, F::GENERATOR);
            (a, l)
        })
        .collect()
    });
    both.into_iter().unzip()
}

pub fn setup(net: &Net, params: &Params) -> Setup {
    let lay = air::layout(net, 2 * params.final_deg.max(8));
    let pre = air::pre_columns(&lay);
    let (coeffs, lde) = interp_and_extend(&pre, lay.n * params.blowup);
    let tree = pair_tree(&lde);
    Setup { lay, coeffs, lde, tree }
}

fn absorb_statement(t: &mut Transcript, s: &Statement, p: &Params, log_n: u32, pre_root: &Digest) {
    t.absorb(&s.net_hash);
    let mut b = vec![];
    for v in [s.bits as u64, p.blowup as u64, p.queries as u64, p.final_deg as u64, log_n as u64] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in s.inputs.iter().chain(&[i64::MIN]).chain(&s.outputs) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    t.absorb(&b);
    t.absorb(pre_root);
}

/// The number of FRI folds: halve the degree bound n until it is at most final_deg.
pub(crate) fn fri_folds(n: usize, final_deg: usize) -> usize {
    let mut d = n;
    let mut k = 0;
    while d > final_deg {
        d /= 2;
        k += 1;
    }
    k
}

pub struct ProveInfo {
    pub satisfied: bool,
    pub rows: usize,
    pub n: usize,
    pub n_main: usize,
}

/// Prove that `net` maps stmt.inputs to stmt.outputs, with witness `values` (every wire).
/// A trace that violates the constraints is proved anyway (the proof will not verify);
/// `ProveInfo::satisfied` reports it.
pub fn prove(net: &Net, st: &Setup, values: &[i64], stmt: &Statement, params: &Params) -> Result<(Proof, ProveInfo), String> {
    let bits = stmt.bits;
    let lay = &st.lay;
    let n = lay.n;
    let log_n = n.trailing_zeros();
    let b = params.blowup;
    let big_n = n * b;
    let mut t = Transcript::new(b"wire-stark v1");
    absorb_statement(&mut t, stmt, params, log_n, &st.tree.root());

    let prof = std::env::var("WIRE_STARK_PROFILE").is_ok();
    let mut tp = std::time::Instant::now();
    let mut phase = "";
    let mut lap = |next: &'static str| {
        if prof && !phase.is_empty() {
            eprintln!("  {:>8.1} ms  {}", tp.elapsed().as_secs_f64() * 1e3, phase);
        }
        phase = next;
        tp = std::time::Instant::now();
    };
    lap("main trace + LDE + Merkle");
    // main trace
    let main = air::main_trace(net, lay, values, bits)?;
    let nm = main.len();
    let (main_coeffs, main_lde) = interp_and_extend(&main, big_n);
    let main_tree = pair_tree(&main_lde);
    t.absorb(&main_tree.root());

    lap("LogUp column + LDE + Merkle");
    // LogUp running sum
    let alpha = t.challenge_e();
    let beta = t.challenge_e();
    let delta = air::public_delta(net, lay, &stmt.inputs, &stmt.outputs, alpha, beta);
    let ch = Challenges { alpha, beta, delta_n: delta * E::from_f(F(n as u64).inv()) };
    let pre = &st.lde; // (only used on the extension below)
    let pre_rows: Vec<Vec<F>> = air::pre_columns(lay);
    let mut dens = Vec::with_capacity(2 * n);
    for i in 0..n {
        dens.push(alpha - (E::from_f(pre_rows[air::SRC][i]) + beta.mulf(main[air::X][i])));
        dens.push(alpha - (E::from_f(pre_rows[air::DST][i]) + beta.mulf(main[air::OUT][i])));
    }
    let inv = batch_inv_e(&dens);
    let mut zre = vec![F::ZERO; n];
    let mut zim = vec![F::ZERO; n];
    let mut acc = E::ZERO;
    for i in 0..n {
        acc = acc + inv[2 * i].mulf(pre_rows[air::QREAD][i]) - inv[2 * i + 1].mulf(pre_rows[air::MULT][i]) - ch.delta_n;
        zre[i] = acc.0;
        zim[i] = acc.1;
    }
    let mut satisfied = acc.is_zero();
    let (aux_coeffs, aux_lde) = interp_and_extend(&[zre, zim], big_n);
    let aux_tree = pair_tree(&aux_lde);
    t.absorb(&aux_tree.root());

    lap("composition (constraints on the LDE, interpolate, H0/H1 LDE + Merkle)");
    // composition polynomial: sum of gamma^j c_j / (x^n - 1), degree < 2n
    let gamma = t.challenge_e();
    let nb = air::n_base_constraints(bits);
    let mut gp = Vec::with_capacity(nb + 1);
    let mut gacc = E::ONE;
    for _ in 0..nb + 1 {
        gp.push(gacc);
        gacc = gacc * gamma;
    }
    let w_big = F::root_of_unity(big_n.trailing_zeros());
    let mut xs = Vec::with_capacity(big_n);
    let mut x = F::GENERATOR;
    for _ in 0..big_n {
        xs.push(x);
        x = x * w_big;
    }
    let zh: Vec<F> = xs.iter().map(|&x| x.pow(n as u64) - F::ONE).collect();
    let zh_inv = batch_inv(&zh);
    let comp: Vec<E> = par_range(big_n, |rg| {
        let mut prow = vec![F::ZERO; air::N_PRE];
        let mut cur = vec![F::ZERO; nm];
        let mut prv = vec![F::ZERO; nm];
        let mut cs: Vec<F> = Vec::with_capacity(nb);
        rg.map(|i| {
            let ip = (i + big_n - b) % big_n;
            for c in 0..air::N_PRE {
                prow[c] = pre[c][i];
            }
            for c in 0..nm {
                cur[c] = main_lde[c][i];
                prv[c] = main_lde[c][ip];
            }
            cs.clear();
            air::base_constraints(&prow, &cur, &prv, bits, &mut cs);
            let mut s = E::ZERO;
            for (j, &c) in cs.iter().enumerate() {
                s = s + gp[j].mulf(c);
            }
            let mut pe = [E::ZERO; air::N_PRE];
            for c in 0..air::N_PRE {
                pe[c] = E::from_f(prow[c]);
            }
            let mut ce = [E::ZERO; air::OUT + 1];
            ce[air::X] = E::from_f(cur[air::X]);
            ce[air::OUT] = E::from_f(cur[air::OUT]);
            let z = E(aux_lde[0][i], aux_lde[1][i]);
            let zp = E(aux_lde[0][ip], aux_lde[1][ip]);
            s = s + gp[nb] * air::logup_constraint(&pe, &ce, z, zp, &ch);
            s.mulf(zh_inv[i])
        })
        .collect()
    });
    let cc = coset_interp_e(&comp, F::GENERATOR);
    if cc[2 * n..].iter().any(|c| !c.is_zero()) {
        satisfied = false;
    }
    let h0: Vec<E> = cc[..n].to_vec();
    let h1: Vec<E> = cc[n..2 * n].to_vec();
    let h0l = coset_eval_e(&h0, big_n, F::GENERATOR);
    let h1l = coset_eval_e(&h1, big_n, F::GENERATOR);
    let comp_cols = vec![
        h0l.iter().map(|e| e.0).collect::<Vec<F>>(),
        h0l.iter().map(|e| e.1).collect(),
        h1l.iter().map(|e| e.0).collect(),
        h1l.iter().map(|e| e.1).collect(),
    ];
    let comp_tree = pair_tree(&comp_cols);
    t.absorb(&comp_tree.root());

    lap("out-of-domain evaluations");
    // out-of-domain point
    let z = t.challenge_e();
    let wn_inv = F::root_of_unity(log_n).inv();
    let zw = z.mulf(wn_inv);
    let mut ood = Vec::new();
    for c in &st.coeffs {
        ood.push(eval_at(c, z));
    }
    for c in &main_coeffs {
        ood.push(eval_at(c, z));
    }
    for c in &main_coeffs {
        ood.push(eval_at(c, zw));
    }
    let u = E(F::ZERO, F::ONE);
    let zc = |p: E| eval_at(&aux_coeffs[0], p) + u * eval_at(&aux_coeffs[1], p);
    ood.push(zc(z));
    ood.push(zc(zw));
    ood.push(eval_at_e(&h0, z));
    ood.push(eval_at_e(&h1, z));
    t.absorb_e(&ood);

    lap("DEEP polynomial");
    // DEEP composition
    let dch = t.challenge_e();
    let all_cols: Vec<&Vec<F>> = pre.iter().chain(main_lde.iter()).collect();
    let deep = deep_values(&all_cols, &aux_lde, &comp_cols, &ood, nm, z, zw, dch, &xs);

    lap("FRI");
    // FRI
    let folds = fri_folds(n, params.final_deg);
    let mut layers: Vec<Vec<E>> = vec![deep];
    let mut fri_trees: Vec<Tree> = vec![];
    let mut fri_roots = vec![];
    let mut shift = F::GENERATOR;
    for k in 0..folds {
        let r = t.challenge_e();
        let f = &layers[k];
        let nk = f.len();
        let h = nk / 2;
        let wk = F::root_of_unity(nk.trailing_zeros());
        let mut xk = Vec::with_capacity(h);
        let mut x = shift;
        for _ in 0..h {
            xk.push(x);
            x = x * wk;
        }
        let xinv = batch_inv(&xk);
        let inv2 = F(2).inv();
        let next: Vec<E> = (0..h)
            .map(|i| {
                let a = f[i];
                let bb = f[i + h];
                (a + bb).mulf(inv2) + r * (a - bb).mulf(inv2 * xinv[i])
            })
            .collect();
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

    lap("queries");
    // queries
    let mut queries = Vec::with_capacity(params.queries);
    for _ in 0..params.queries {
        let j = t.index(big_n / 2);
        let mut q = QueryProof {
            pre: open(&st.lde, &st.tree, j),
            main: open(&main_lde, &main_tree, j),
            aux: open(&aux_lde, &aux_tree, j),
            comp: open(&comp_cols, &comp_tree, j),
            fri: vec![],
        };
        for (k, tr) in fri_trees.iter().enumerate() {
            let f = &layers[k + 1];
            let h = f.len() / 2;
            let jj = j % h;
            let cols = vec![vec![f[jj].0, f[jj + h].0], vec![f[jj].1, f[jj + h].1]];
            let vals = vec![cols[0][0], cols[1][0], cols[0][1], cols[1][1]];
            q.fri.push(Opening { vals, path: tr.path(jj) });
        }
        queries.push(q);
    }
    lap("");
    let proof = Proof {
        stmt: stmt.clone(),
        params: *params,
        log_n,
        main_root: main_tree.root(),
        aux_root: aux_tree.root(),
        comp_root: comp_tree.root(),
        fri_roots,
        ood,
        fri_final,
        queries,
    };
    Ok((proof, ProveInfo { satisfied, rows: lay.rows, n, n_main: nm }))
}

/// DEEP coefficients in order: pre and main at z, aux at z, H0 and H1 at z, main at zw, aux at zw.
fn deep_coeffs(n_pre: usize, nm: usize, d: E) -> Vec<E> {
    let total = n_pre + nm + 1 + 2 + nm + 1;
    let mut out = Vec::with_capacity(total);
    let mut a = E::ONE;
    for _ in 0..total {
        out.push(a);
        a = a * d;
    }
    out
}

/// OOD layout: [pre(z) x N_PRE][main(z) x nm][main(zw) x nm][Z(z)][Z(zw)][H0(z)][H1(z)]
fn deep_at(
    base: &[F],
    aux: E,
    h: [E; 2],
    ood: &[E],
    nm: usize,
    x: F,
    inv_xz: E,
    inv_xzw: E,
    co: &[E],
) -> E {
    let np = air::N_PRE;
    let mut s1 = E::ZERO; // over (x - z)
    let mut s2 = E::ZERO; // over (x - zw)
    let mut k = 0;
    for c in 0..np + nm {
        s1 = s1 + co[k] * (E::from_f(base[c]) - ood[c]);
        k += 1;
    }
    s1 = s1 + co[k] * (aux - ood[np + 2 * nm]);
    k += 1;
    s1 = s1 + co[k] * (h[0] - ood[np + 2 * nm + 2]);
    k += 1;
    s1 = s1 + co[k] * (h[1] - ood[np + 2 * nm + 3]);
    k += 1;
    for c in 0..nm {
        s2 = s2 + co[k] * (E::from_f(base[np + c]) - ood[np + nm + c]);
        k += 1;
    }
    s2 = s2 + co[k] * (aux - ood[np + 2 * nm + 1]);
    let _ = x;
    s1 * inv_xz + s2 * inv_xzw
}

#[allow(clippy::too_many_arguments)]
fn deep_values(
    cols: &[&Vec<F>],
    aux: &[Vec<F>],
    comp: &[Vec<F>],
    ood: &[E],
    nm: usize,
    z: E,
    zw: E,
    d: E,
    xs: &[F],
) -> Vec<E> {
    let co = deep_coeffs(air::N_PRE, nm, d);
    let a: Vec<E> = xs.iter().map(|&x| E::from_f(x) - z).collect();
    let bb: Vec<E> = xs.iter().map(|&x| E::from_f(x) - zw).collect();
    let ia = batch_inv_e(&a);
    let ib = batch_inv_e(&bb);
    par_range(xs.len(), |r| {
        let mut base = vec![F::ZERO; cols.len()];
        r.map(|i| {
            for (c, col) in cols.iter().enumerate() {
                base[c] = col[i];
            }
            let h = [E(comp[0][i], comp[1][i]), E(comp[2][i], comp[3][i])];
            deep_at(&base, E(aux[0][i], aux[1][i]), h, ood, nm, xs[i], ia[i], ib[i], &co)
        })
        .collect()
    })
}

/// Verify a proof for `net` against `stmt` (normally proof.stmt, or a claim to check).
/// `check_hash` false skips comparing the statement's net hash with the net (for experiments
/// showing that the preprocessed commitment alone binds the weights).
pub fn verify(net: &Net, st: &Setup, proof: &Proof, stmt: &Statement, check_hash: bool) -> Result<(), String> {
    if check_hash && stmt.net_hash != net::net_hash(net) {
        return Err("statement names another net (hash mismatch)".into());
    }
    if stmt.inputs.len() != net.inputs.len() || stmt.outputs.len() != net.outputs.len() {
        return Err("wrong number of inputs or outputs".into());
    }
    let (_, _, _, fanin) = net::stats(net);
    let mut public: Vec<i64> = stmt.inputs.clone();
    public.extend(net.consts.iter().map(|c| c.1));
    air::bits_sound(stmt.bits, fanin, &public)?;
    let params = proof.params;
    if params.blowup < 4 || !params.blowup.is_power_of_two() || params.queries == 0 {
        return Err("bad parameters".into());
    }
    let n = st.lay.n;
    if proof.log_n != n.trailing_zeros() {
        return Err("trace length differs from the net's layout".into());
    }
    let bits = stmt.bits;
    let nm = air::n_main(bits);
    let big_n = n * params.blowup;
    let mut t = Transcript::new(b"wire-stark v1");
    absorb_statement(&mut t, stmt, &params, proof.log_n, &st.tree.root());
    t.absorb(&proof.main_root);
    let alpha = t.challenge_e();
    let beta = t.challenge_e();
    let delta = air::public_delta(net, &st.lay, &stmt.inputs, &stmt.outputs, alpha, beta);
    let ch = Challenges { alpha, beta, delta_n: delta * E::from_f(F(n as u64).inv()) };
    t.absorb(&proof.aux_root);
    let gamma = t.challenge_e();
    t.absorb(&proof.comp_root);
    let z = t.challenge_e();
    let np = air::N_PRE;
    if proof.ood.len() != np + 2 * nm + 4 {
        return Err("wrong number of out-of-domain values".into());
    }
    let ood = &proof.ood;
    t.absorb_e(ood);

    // the constraints at z must match the committed composition polynomial
    let pre_z = &ood[..np];
    let cur = &ood[np..np + nm];
    let prv = &ood[np + nm..np + 2 * nm];
    let mut cs: Vec<E> = vec![];
    air::base_constraints(pre_z, cur, prv, bits, &mut cs);
    cs.push(air::logup_constraint(pre_z, cur, ood[np + 2 * nm], ood[np + 2 * nm + 1], &ch));
    let mut acc = E::ZERO;
    let mut g = E::ONE;
    for c in cs {
        acc = acc + g * c;
        g = g * gamma;
    }
    let zn = z.pow(n as u64);
    if (zn - E::ONE).is_zero() {
        return Err("degenerate out-of-domain point".into());
    }
    let c_z = acc * (zn - E::ONE).inv();
    if c_z != ood[np + 2 * nm + 2] + zn * ood[np + 2 * nm + 3] {
        return Err("constraints do not hold at the out-of-domain point".into());
    }

    let dch = t.challenge_e();
    let co = deep_coeffs(np, nm, dch);
    let zw = z.mulf(F::root_of_unity(proof.log_n).inv());
    let folds = fri_folds(n, params.final_deg);
    if proof.fri_roots.len() != folds.saturating_sub(1) {
        return Err("wrong number of FRI layers".into());
    }
    let mut rs = vec![];
    for k in 0..folds {
        rs.push(t.challenge_e());
        if k + 1 < folds {
            t.absorb(&proof.fri_roots[k]);
        }
    }
    let dk = n >> folds;
    if proof.fri_final.len() != dk {
        return Err("wrong FRI final degree".into());
    }
    t.absorb_e(&proof.fri_final);
    if proof.queries.len() != params.queries {
        return Err("wrong number of queries".into());
    }
    let w_big = F::root_of_unity(big_n.trailing_zeros());
    let inv2 = F(2).inv();
    for q in &proof.queries {
        let j = t.index(big_n / 2);
        let chk = |o: &Opening, root: &Digest, width: usize, what: &str| -> Result<(), String> {
            if o.vals.len() != 2 * width || !verify_path(root, j, leaf_hash(&o.vals), &o.path) || o.path.len() != (big_n / 2).trailing_zeros() as usize {
                return Err(format!("Merkle opening of the {} commitment fails", what));
            }
            Ok(())
        };
        chk(&q.pre, &st.tree.root(), np, "preprocessed")?;
        chk(&q.main, &proof.main_root, nm, "trace")?;
        chk(&q.aux, &proof.aux_root, 2, "LogUp")?;
        chk(&q.comp, &proof.comp_root, 4, "composition")?;
        let mut d = [E::ZERO; 2];
        for side in 0..2 {
            let pos = j + side * big_n / 2;
            let x = F::GENERATOR * w_big.pow(pos as u64);
            let mut base: Vec<F> = q.pre.vals[side * np..(side + 1) * np].to_vec();
            base.extend_from_slice(&q.main.vals[side * nm..(side + 1) * nm]);
            let aux = E(q.aux.vals[side * 2], q.aux.vals[side * 2 + 1]);
            let cv = &q.comp.vals[side * 4..side * 4 + 4];
            let h = [E(cv[0], cv[1]), E(cv[2], cv[3])];
            let ixz = (E::from_f(x) - z).inv();
            let ixzw = (E::from_f(x) - zw).inv();
            d[side] = deep_at(&base, aux, h, ood, nm, x, ixz, ixzw, &co);
        }
        // fold down
        let mut shift = F::GENERATOR;
        let mut nk = big_n;
        let mut idx = j; // index within the pair (< nk / 2)
        let mut pair = d;
        for k in 0..folds {
            let h = nk / 2;
            let x = shift * F::root_of_unity(nk.trailing_zeros()).pow(idx as u64);
            let v = (pair[0] + pair[1]).mulf(inv2) + rs[k] * (pair[0] - pair[1]).mulf(inv2 * x.inv());
            shift = shift * shift;
            nk = h;
            if k + 1 < folds {
                let o = &q.fri[k];
                let h2 = nk / 2;
                let jj = idx % h2;
                if o.vals.len() != 4 || !verify_path(&proof.fri_roots[k], jj, leaf_hash(&o.vals), &o.path) {
                    return Err(format!("FRI layer {} opening fails", k + 1));
                }
                let got = [E(o.vals[0], o.vals[1]), E(o.vals[2], o.vals[3])];
                let mine = if idx >= h2 { got[1] } else { got[0] };
                if mine != v {
                    return Err(format!("FRI layer {} is not the fold of layer {}", k + 1, k));
                }
                pair = got;
                idx = jj;
            } else {
                let x_last = shift * F::root_of_unity(nk.trailing_zeros()).pow(idx as u64);
                if eval_at_e(&proof.fri_final, E::from_f(x_last)) != v {
                    return Err("FRI final polynomial does not match".into());
                }
            }
        }
        if q.fri.len() != folds.saturating_sub(1) {
            return Err("wrong number of FRI openings".into());
        }
    }
    Ok(())
}

// ---- serialization ------------------------------------------------------------------------

struct W(Vec<u8>);
impl W {
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn d(&mut self, d: &Digest) {
        self.0.extend_from_slice(d);
    }
    fn e(&mut self, e: &E) {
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
}

struct Rd<'a>(&'a [u8], usize);
impl<'a> Rd<'a> {
    fn take(&mut self, k: usize) -> Result<&'a [u8], String> {
        if self.1 + k > self.0.len() {
            return Err("proof truncated".into());
        }
        let s = &self.0[self.1..self.1 + k];
        self.1 += k;
        Ok(s)
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f(&mut self) -> Result<F, String> {
        let v = self.u64()?;
        if v >= crate::field::P {
            return Err("non-canonical field element".into());
        }
        Ok(F(v))
    }
    fn d(&mut self) -> Result<Digest, String> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    fn e(&mut self) -> Result<E, String> {
        Ok(E(self.f()?, self.f()?))
    }
    fn len(&mut self, max: usize) -> Result<usize, String> {
        let k = self.u32()? as usize;
        if k > max {
            return Err("length out of range".into());
        }
        Ok(k)
    }
    fn open(&mut self) -> Result<Opening, String> {
        let k = self.len(1 << 16)?;
        let vals = (0..k).map(|_| self.f()).collect::<Result<_, _>>()?;
        let k = self.len(64)?;
        let path = (0..k).map(|_| self.d()).collect::<Result<_, _>>()?;
        Ok(Opening { vals, path })
    }
}

const MAGIC: &[u8; 8] = b"WSTARK01";

pub fn to_bytes(p: &Proof) -> Vec<u8> {
    let mut w = W(MAGIC.to_vec());
    w.d(&p.stmt.net_hash);
    w.u32(p.stmt.bits as u32);
    w.u32(p.stmt.inputs.len() as u32);
    for v in &p.stmt.inputs {
        w.u64(*v as u64);
    }
    w.u32(p.stmt.outputs.len() as u32);
    for v in &p.stmt.outputs {
        w.u64(*v as u64);
    }
    w.u32(p.params.blowup as u32);
    w.u32(p.params.queries as u32);
    w.u32(p.params.final_deg as u32);
    w.u32(p.log_n);
    w.d(&p.main_root);
    w.d(&p.aux_root);
    w.d(&p.comp_root);
    w.u32(p.fri_roots.len() as u32);
    for r in &p.fri_roots {
        w.d(r);
    }
    w.u32(p.ood.len() as u32);
    for e in &p.ood {
        w.e(e);
    }
    w.u32(p.fri_final.len() as u32);
    for e in &p.fri_final {
        w.e(e);
    }
    w.u32(p.queries.len() as u32);
    for q in &p.queries {
        w.open(&q.pre);
        w.open(&q.main);
        w.open(&q.aux);
        w.open(&q.comp);
        w.u32(q.fri.len() as u32);
        for o in &q.fri {
            w.open(o);
        }
    }
    w.0
}

pub fn from_bytes(b: &[u8]) -> Result<Proof, String> {
    let mut r = Rd(b, 0);
    if r.take(8)? != MAGIC {
        return Err("not a wire-stark proof".into());
    }
    let net_hash = r.d()?;
    let bits = r.u32()? as usize;
    let k = r.len(1 << 20)?;
    let inputs = (0..k).map(|_| r.u64().map(|v| v as i64)).collect::<Result<_, _>>()?;
    let k = r.len(1 << 20)?;
    let outputs = (0..k).map(|_| r.u64().map(|v| v as i64)).collect::<Result<_, _>>()?;
    let params = Params { blowup: r.u32()? as usize, queries: r.u32()? as usize, final_deg: r.u32()? as usize };
    let log_n = r.u32()?;
    if log_n > 28 || params.final_deg == 0 {
        return Err("bad parameters".into());
    }
    let main_root = r.d()?;
    let aux_root = r.d()?;
    let comp_root = r.d()?;
    let k = r.len(64)?;
    let fri_roots = (0..k).map(|_| r.d()).collect::<Result<_, _>>()?;
    let k = r.len(1 << 16)?;
    let ood = (0..k).map(|_| r.e()).collect::<Result<_, _>>()?;
    let k = r.len(1 << 16)?;
    let fri_final = (0..k).map(|_| r.e()).collect::<Result<_, _>>()?;
    let k = r.len(1 << 12)?;
    let mut queries = Vec::with_capacity(k);
    for _ in 0..k {
        let pre = r.open()?;
        let main = r.open()?;
        let aux = r.open()?;
        let comp = r.open()?;
        let kf = r.len(64)?;
        let fri = (0..kf).map(|_| r.open()).collect::<Result<_, _>>()?;
        queries.push(QueryProof { pre, main, aux, comp, fri });
    }
    if r.1 != b.len() {
        return Err("trailing bytes after the proof".into());
    }
    Ok(Proof {
        stmt: Statement { net_hash, bits, inputs, outputs },
        params,
        log_n,
        main_root,
        aux_root,
        comp_root,
        fri_roots,
        ood,
        fri_final,
        queries,
    })
}

