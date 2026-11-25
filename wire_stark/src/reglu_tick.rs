//! Per-tick proofs of the recurrent ReGLU program: calibrate, setup, prove, verify a chain
//! (docs/wire_stark.md, "Per-tick proofs of the recurrent ReGLU toy").
//!
//!   wire_stark reglu-calibrate PROG STATES... --out WIDTHS
//!   wire_stark reglu-setup PROG WIDTHS --out SETUP
//!   wire_stark reglu-prove PROG WIDTHS SETUP STATES --from t0 --to t1 --dir DIR [--resume] [--tamper state-out|value:W]
//!   wire_stark reglu-verify PROG WIDTHS SETUP PROOF... (--prompt a,b,.. [--limit N] | --initial STATES[:t])
//!                           --final STATES[:t] [--answer a,..] [--halt PORT:INDEX] [--recompute-setup]
//!   wire_stark reglu-commit PROG WIDTHS STATES [--check]   the state commitments; --check: every tick's evaluation
//!                           equals the next recorded state and fits the widths (provable as is, no recalibration)
//! Common options: --seg-log K (segment size 2^K rows, default 20), --blowup, --queries, --final-deg, --quiet.

use crate::field::E;
use crate::reglu::{load_states, Program};
use crate::reglu_air::{self as ra, Layout, Plan, TickSource, Widths};
use crate::seg::{self, Header, Kind, Rd, SegProof, W};
use crate::sha256::{hex, Digest};
use crate::stark::Params;
use std::time::Instant;

fn die(msg: &str) -> ! {
    eprintln!("wire_stark: {}", msg);
    std::process::exit(2)
}

/// Positional args and --key value pairs.
pub struct Args {
    pub pos: Vec<String>,
    pub kv: std::collections::HashMap<String, String>,
}

pub fn args(a: &[String]) -> Args {
    let mut pos = vec![];
    let mut kv = std::collections::HashMap::new();
    let mut i = 0;
    while i < a.len() {
        if let Some(k) = a[i].strip_prefix("--") {
            if matches!(k, "recompute-setup" | "quiet" | "resume" | "check") {
                kv.insert(k.to_string(), "1".to_string());
            } else {
                i += 1;
                kv.insert(k.to_string(), a.get(i).cloned().unwrap_or_else(|| die(&format!("--{} needs a value", k))));
            }
        } else {
            pos.push(a[i].clone());
        }
        i += 1;
    }
    Args { pos, kv }
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }
    fn num(&self, k: &str, d: usize) -> usize {
        self.get(k).map(|s| s.parse().unwrap_or_else(|_| die(&format!("bad --{}", k)))).unwrap_or(d)
    }
    fn params(&self) -> Params {
        Params { blowup: self.num("blowup", 8), queries: self.num("queries", 40), final_deg: self.num("final-deg", 8) }
    }
    fn quiet(&self) -> bool {
        self.kv.contains_key("quiet")
    }
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| die(&format!("{}: {}", path, e)))
}

fn ints(s: &str) -> Vec<i64> {
    s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().unwrap_or_else(|_| die("bad integer list"))).collect()
}

fn need(a: &Args, n: usize, usage: &str) {
    if a.pos.len() < n {
        die(&format!("usage: {}", usage));
    }
}

/// reglu-calibrate PROG STATES... --out WIDTHS: widths from the per-gate maxima over every tick of the runs.
pub fn calibrate(a: &Args) {
    need(a, 2, "reglu-calibrate PROG STATES... --out WIDTHS");
    let prog = Program::load(&a.pos[0]).unwrap_or_else(|e| die(&e));
    let pl = ra::plan(&prog);
    let mut m = ra::Maxima::new(prog.ow.len(), prog.n_state());
    let mut ticks = 0;
    for path in &a.pos[1..] {
        let st = load_states(path).unwrap_or_else(|e| die(&e));
        for t in 0..st.len() - 1 {
            let v = prog.eval(&st[t]).unwrap_or_else(|(i, c)| die(&format!("{} tick {}: gate {} error {}", path, t, i, c)));
            if prog.outputs(&v)[..prog.n_state()] != st[t + 1][..] {
                die(&format!("{} tick {}: evaluation differs from the recorded next state", path, t));
            }
            m.add(&prog, &st[t], &v);
            ticks += 1;
        }
    }
    let (w, bd) = ra::calibrate(&prog, &pl, &m, a.num("slack", 8) as u32);
    let out = a.get("out").unwrap_or_else(|| die("--out WIDTHS"));
    std::fs::write(out, w.to_bytes()).unwrap_or_else(|e| die(&e.to_string()));
    let cnt = |c: &[u8]| pl.gates.iter().filter(|&&g| c[g as usize] != ra::NONE).count();
    let lay = ra::layout(&prog, &pl, &w, a.num("seg-log", 20) as u32);
    let gate_rows: usize = (0..pl.gates.len()).map(|k| pl.rows_of(k)).sum();
    let padded: usize = lay.shapes().iter().map(|s| 1usize << s.1).sum();
    println!(
        "{{\"ticks\": {}, \"gates\": {}, \"cone_gates\": {}, \"dynamic_terms\": {}, \"gate_rows\": {}, \"g_checks\": {}, \"l_checks\": {}, \"out_checks\": {}, \"range_rows\": {}, \"segments\": {}, \"padded_rows\": {}, \"fails\": {}, \"widths_sha256\": \"{}\"}}",
        ticks,
        prog.ow.len(),
        pl.gates.len(),
        pl.terms.len(),
        gate_rows,
        cnt(&w.cg),
        cnt(&w.cl),
        cnt(&w.co),
        lay.ranges.len(),
        lay.shapes().len(),
        padded,
        bd.fails.len(),
        hex(&w.hash())
    );
    for (k, f) in bd.fails.iter().take(10) {
        eprintln!("  gate {} (#{}): {:?}", k, pl.gates[*k], f);
    }
    if !bd.fails.is_empty() {
        std::process::exit(1);
    }
}

pub struct Ctx {
    pub prog: Program,
    pub pl: Plan,
    pub w: Widths,
    pub lay: Layout,
    pub params: Params,
}

fn context(a: &Args, prog_path: &str, widths_path: &str) -> Ctx {
    let t0 = Instant::now();
    let prog = Program::load(prog_path).unwrap_or_else(|e| die(&e));
    let w = Widths::from_bytes(&read(widths_path)).unwrap_or_else(|e| die(&e));
    if w.cl.len() != prog.ow.len() {
        die("widths file is for another program");
    }
    let pl = ra::plan(&prog);
    let bd = ra::analyze(&prog, &pl, &w);
    if !bd.fails.is_empty() {
        die(&format!("the widths fail the static bound analysis at {} gates (first: {:?}): unsound, refused", bd.fails.len(), bd.fails[0]));
    }
    let lay = ra::layout(&prog, &pl, &w, a.num("seg-log", 20) as u32);
    if !a.quiet() {
        eprintln!("program {} loaded, planned and bound-checked in {:.1} s", &hex(&prog.hash)[..16], t0.elapsed().as_secs_f64());
    }
    Ctx { prog, pl, w, lay, params: a.params() }
}

fn label(c: &Ctx) -> Vec<u8> {
    let mut l = b"reglu-tick v1".to_vec();
    l.extend_from_slice(&c.prog.hash);
    l.extend_from_slice(&c.w.hash());
    l
}

const SETUP_MAGIC: &[u8; 8] = b"RGLUSET1";

fn setup_roots(c: &Ctx) -> Vec<Digest> {
    let src = TickSource { p: &c.prog, pl: &c.pl, lay: &c.lay, values: None, state_in: None, state_out: None };
    (0..c.lay.shapes().len()).map(|s| seg::pre_root(&src.build(s, false).unwrap().0, &c.params)).collect()
}

/// reglu-setup PROG WIDTHS --out SETUP: the preprocessed roots of every segment (the verifier's one-time setup).
pub fn setup(a: &Args) {
    need(a, 2, "reglu-setup PROG WIDTHS --out SETUP");
    let c = context(a, &a.pos[0], &a.pos[1]);
    let t0 = Instant::now();
    let roots = setup_roots(&c);
    let mut wr = W(SETUP_MAGIC.to_vec());
    wr.d(&c.prog.hash);
    wr.d(&c.w.hash());
    for v in [c.params.blowup, c.params.queries, c.params.final_deg, c.lay.seg_log as usize] {
        wr.u64(v as u64);
    }
    let shapes = c.lay.shapes();
    wr.u32(shapes.len() as u32);
    for ((k, l), r) in shapes.iter().zip(&roots) {
        wr.u32(*k as u32);
        wr.u32(*l);
        wr.d(r);
    }
    let out = a.get("out").unwrap_or_else(|| die("--out SETUP"));
    std::fs::write(out, &wr.0).unwrap_or_else(|e| die(&e.to_string()));
    let rows: usize = shapes.iter().map(|s| 1usize << s.1).sum();
    let kinds: Vec<String> = shapes.iter().map(|(k, l)| format!("\"{} 2^{}\"", k.name(), l)).collect();
    println!("{{\"segments\": [{}], \"padded_rows\": {}, \"setup_s\": {:.1}}}", kinds.join(", "), rows, t0.elapsed().as_secs_f64());
}

fn load_setup(c: &Ctx, path: &str) -> Header {
    let b = read(path);
    let mut r = Rd(&b, 0);
    let mut parse = || -> Result<Header, String> {
        if r.take(8)? != SETUP_MAGIC {
            return Err("not a setup file".into());
        }
        if r.d()? != c.prog.hash || r.d()? != c.w.hash() {
            return Err("setup is for another program or widths".into());
        }
        let p = [r.u64()?, r.u64()?, r.u64()?, r.u64()?];
        if p != [c.params.blowup as u64, c.params.queries as u64, c.params.final_deg as u64, c.lay.seg_log as u64] {
            return Err("setup has other parameters".into());
        }
        let k = r.len(1 << 12)?;
        let mut shapes = vec![];
        let mut pre_roots = vec![];
        for _ in 0..k {
            let kind = Kind::from_u8(r.u32()? as u8).ok_or("segment kind")?;
            shapes.push((kind, r.u32()?));
            pre_roots.push(r.d()?);
        }
        if shapes != c.lay.shapes() {
            return Err("setup's segment shapes differ from the program's layout".into());
        }
        Ok(Header { label: label(c), shapes, pre_roots })
    };
    parse().unwrap_or_else(|e| die(&format!("{}: {}", path, e)))
}

const TICK_MAGIC: &[u8; 8] = b"RGLUTCK1";

fn tick_bytes(c: &Ctx, segs: &[SegProof]) -> Vec<u8> {
    let mut w = W(TICK_MAGIC.to_vec());
    w.d(&c.prog.hash);
    w.d(&c.w.hash());
    w.u32(segs.len() as u32);
    for s in segs {
        w.seg(s);
    }
    w.0
}

fn tick_from_bytes(c: &Ctx, b: &[u8]) -> Result<Vec<SegProof>, String> {
    let mut r = Rd(b, 0);
    if r.take(8)? != TICK_MAGIC {
        return Err("not a tick proof".into());
    }
    if r.d()? != c.prog.hash {
        return Err("the proof names another program (hash mismatch)".into());
    }
    if r.d()? != c.w.hash() {
        return Err("the proof names other widths (hash mismatch)".into());
    }
    let k = r.len(1 << 12)?;
    let segs = (0..k).map(|_| r.seg()).collect::<Result<Vec<_>, _>>()?;
    if r.1 != b.len() {
        return Err("trailing bytes after the proof".into());
    }
    Ok(segs)
}

/// reglu-prove: prove ticks t0..t1 of a recorded run, one proof file per tick. Every proved S_t+1 is the Rust
/// evaluation of S_t and must equal the recorded state (the IncrementalPackedNetwork run) bit for bit.
pub fn prove(a: &Args) {
    need(a, 4, "reglu-prove PROG WIDTHS SETUP STATES --from t0 --to t1 --dir DIR");
    let c = context(a, &a.pos[0], &a.pos[1]);
    let h = load_setup(&c, &a.pos[2]);
    let states = load_states(&a.pos[3]).unwrap_or_else(|e| die(&e));
    let t0 = a.num("from", 0);
    let t1 = a.num("to", t0 + 1).min(states.len() - 1);
    let dir = a.get("dir").unwrap_or_else(|| die("--dir DIR"));
    std::fs::create_dir_all(dir).unwrap_or_else(|e| die(&e.to_string()));
    let ns = c.prog.n_state();
    for t in t0..t1 {
        if a.kv.contains_key("resume") && std::path::Path::new(&format!("{}/tick_{:04}.proof", dir, t)).exists() {
            eprintln!("tick {}: already proved, skipped (--resume)", t);
            continue;
        }
        let te = Instant::now();
        let mut v = c.prog.eval(&states[t]).unwrap_or_else(|(i, e)| die(&format!("tick {}: gate {} error {}", t, i, e)));
        let next: Vec<i64> = c.prog.outputs(&v)[..ns].to_vec();
        if next != states[t + 1] {
            die(&format!("tick {}: the evaluation differs from the recorded run", t));
        }
        let mut claim = next.clone();
        match a.get("tamper") {
            None => {}
            Some("state-out") => claim[0] += 1,
            Some(s) if s.starts_with("value:") => {
                let w: usize = s[6..].parse().unwrap_or_else(|_| die("bad --tamper value:W"));
                v[w] += 1;
            }
            Some(s) => die(&format!("unknown tamper {}", s)),
        }
        let eval_s = te.elapsed().as_secs_f64();
        let src = TickSource { p: &c.prog, pl: &c.pl, lay: &c.lay, values: Some(&v), state_in: Some(&states[t]), state_out: Some(claim) };
        let tp = Instant::now();
        let (segs, st) = seg::prove(&src, &h, &c.params, !a.quiet());
        let prove_s = tp.elapsed().as_secs_f64();
        let bytes = tick_bytes(&c, &segs);
        let path = format!("{}/tick_{:04}.proof", dir, t);
        // written whole, then renamed: a killed run leaves no partial proof, and --resume skips finished ticks
        let tmp = format!("{}.tmp", path);
        std::fs::write(&tmp, &bytes).unwrap_or_else(|e| die(&e.to_string()));
        std::fs::rename(&tmp, &path).unwrap_or_else(|e| die(&e.to_string()));
        let ok = st.satisfied.iter().all(|&x| x);
        let per: Vec<String> = h.shapes.iter().zip(&st.ms).map(|((k, l), ms)| format!("[\"{}\", {}, {:.0}]", k.name(), l, ms)).collect();
        let k = segs.len();
        println!(
            "{{\"tick\": {}, \"proof\": \"{}\", \"bytes\": {}, \"eval_s\": {:.2}, \"prove_s\": {:.1}, \"satisfied\": {}, \"state_in\": \"{}\", \"state_out\": \"{}\", \"segments_ms\": [{}]}}",
            t,
            path,
            bytes.len(),
            eval_s,
            prove_s,
            ok,
            &hex(&segs[k - 2].main_root)[..16],
            &hex(&segs[k - 1].main_root)[..16],
            per.join(", ")
        );
    }
}

/// The commitment of a state: the Merkle root of its VAL column's LDE (what a StateIn / StateOut segment commits).
fn state_root(c: &Ctx, s: &[i64]) -> Digest {
    seg::main_root(&[ra::state_column(s, c.lay.state_log)], &c.params)
}

/// reglu-commit PROG WIDTHS STATES [--check]: one JSON line with the commitment (state root, first 16 hex digits and
/// in full) of every state of STATES, the roots reglu-verify binds. With --check, every tick S_t -> S_t+1 is evaluated:
/// the next state must equal the recorded one, and every range-checked value (state inputs, dynamic G, the L and
/// output checks) must fit its width code; the first misfits are listed. Nothing is proved (docs/reglu_kit.md).
pub fn commit(a: &Args) {
    need(a, 3, "reglu-commit PROG WIDTHS STATES [--check]");
    let c = context(a, &a.pos[0], &a.pos[1]);
    let states = load_states(&a.pos[2]).unwrap_or_else(|e| die(&e));
    let roots: Vec<String> = states.iter().map(|s| format!("\"{}\"", hex(&state_root(&c, s)))).collect();
    let mut misfits: Vec<String> = vec![];
    let mut n_misfit = 0usize;
    let mut checked = 0usize;
    let mut equal = true;
    if a.kv.contains_key("check") {
        let ns = c.prog.n_state();
        for t in 0..states.len().saturating_sub(1) {
            let v = c.prog.eval(&states[t]).unwrap_or_else(|(i, e)| die(&format!("tick {}: gate {} error {}", t, i, e)));
            if c.prog.outputs(&v)[..ns] != states[t + 1][..] {
                equal = false;
            }
            for rr in &c.lay.ranges {
                let x = if rr.id < 1 << 32 {
                    v[rr.id as usize]
                } else {
                    let wire = (rr.id & 0xffff_ffff) as usize;
                    let gi = c.pl.gate_of[wire] as usize - 1;
                    let (l, g) = c.prog.sums(&v, gi).unwrap();
                    if rr.id >> 32 == 1 { g } else { l }
                };
                if x.unsigned_abs() as u128 > ra::bound_of(rr.code) {
                    n_misfit += 1;
                    if misfits.len() < 8 {
                        misfits.push(format!("[{}, {}, {}, {}]", t, rr.id, x, rr.code));
                    }
                }
            }
            checked += 1;
        }
    }
    println!(
        "{{\"program\": \"{}\", \"widths_sha256\": \"{}\", \"states\": {}, \"roots\": [{}], \"ticks_checked\": {}, \"next_states_equal\": {}, \"misfits\": {}, \"first_misfits\": [{}]}}",
        hex(&c.prog.hash),
        hex(&c.w.hash()),
        states.len(),
        roots.join(", "),
        checked,
        equal,
        n_misfit,
        misfits.join(", ")
    );
    if !equal || n_misfit > 0 {
        std::process::exit(1);
    }
}

/// reglu-verify: a chain of tick proofs from S_0 (built from the public prompt, or given) to S_T (given in full, its
/// answer read out): every proof, and that each tick's state-in commitment is the previous tick's state-out.
pub fn verify(a: &Args) {
    need(a, 4, "reglu-verify PROG WIDTHS SETUP PROOF... (--prompt ..|--initial ..) --final STATES[:t]");
    let c = context(a, &a.pos[0], &a.pos[1]);
    let tv = Instant::now();
    let mut h = load_setup(&c, &a.pos[2]);
    let reject = |m: String| -> ! {
        println!("REJECT: {}", m);
        std::process::exit(1)
    };
    if a.kv.contains_key("recompute-setup") {
        let ts = Instant::now();
        let roots = setup_roots(&c);
        if roots != h.pre_roots {
            reject("the setup file's preprocessed roots are not the program's".into());
        }
        h.pre_roots = roots;
        eprintln!("setup recomputed and matches ({:.1} s)", ts.elapsed().as_secs_f64());
    }
    let pick = |spec: &str| -> Vec<i64> {
        let (path, t) = match spec.rsplit_once(':') {
            Some((p, t)) if !t.is_empty() && t.chars().all(|ch| ch.is_ascii_digit()) => (p, Some(t.parse::<usize>().unwrap())),
            _ => (spec, None),
        };
        let st = load_states(path).unwrap_or_else(|e| die(&e));
        let t = t.unwrap_or(st.len() - 1);
        st.get(t).cloned().unwrap_or_else(|| die("state index out of range"))
    };
    let s0 = if let Some(pr) = a.get("prompt") {
        c.prog.initial_state(&ints(pr), a.num("limit", c.prog.capacity)).unwrap_or_else(|e| reject(e))
    } else {
        pick(a.get("initial").unwrap_or_else(|| die("--prompt or --initial")))
    };
    let s_t = pick(a.get("final").unwrap_or_else(|| die("--final STATES[:t]")));
    if c.prog.check_state_dtypes(&s0).is_err() {
        reject("S_0 is outside the port dtypes".into());
    }
    let r0 = state_root(&c, &s0);
    let mut cur = r0;
    let ns = h.shapes.len();
    let lay = &c.lay;
    let dp = |al: E, be: E| lay.delta_public(al, be);
    let mut total_bytes = 0;
    for (t, path) in a.pos[3..].iter().enumerate() {
        let b = read(path);
        total_bytes += b.len();
        let segs = tick_from_bytes(&c, &b).unwrap_or_else(|e| reject(format!("tick {}: {}", t, e)));
        if segs.len() != ns {
            reject(format!("tick {}: wrong number of segments", t));
        }
        if segs[ns - 2].main_root != cur {
            reject(format!(
                "tick {}: its input state is not the previous state (commitment {} != {})",
                t,
                &hex(&segs[ns - 2].main_root)[..16],
                &hex(&cur)[..16]
            ));
        }
        seg::verify(&h, &segs, &c.params, &dp).unwrap_or_else(|e| reject(format!("tick {}: {}", t, e)));
        cur = segs[ns - 1].main_root;
    }
    if state_root(&c, &s_t) != cur {
        reject("the final state is not the last proved state".into());
    }
    // the answer, for programs with the actor runtime's cache ports (a test program has none)
    let ans: Option<Vec<i64>> = if c.prog.port("at").is_ok() { Some(c.prog.public_answer(&s_t).unwrap_or_else(|e| reject(e))) } else { None };
    if let Some(want) = a.get("answer") {
        if Some(ints(want)) != ans {
            reject(format!("the proved final state's answer is {:?}, not {:?}", ans, ints(want)));
        }
    }
    // --halt PORT:INDEX: the final state must have halted (that state element nonzero; for the actor runtime
    // `regs:13`, region.REGS' `halt`, which the program keeps frozen once set)
    let mut halt_note = String::new();
    if let Some(spec) = a.get("halt") {
        let (name, idx) = spec.rsplit_once(':').unwrap_or_else(|| die("--halt PORT:INDEX"));
        let idx: usize = idx.parse().unwrap_or_else(|_| die("--halt PORT:INDEX"));
        let port = c.prog.port(name).unwrap_or_else(|e| reject(e));
        if port.start + idx >= port.stop {
            reject(format!("--halt: index {} outside port {}", idx, name));
        }
        let v = s_t[port.start + idx];
        if v == 0 {
            reject(format!("the proved final state has not halted ({}[{}] = 0)", name, idx));
        }
        halt_note = format!(", halted ({}[{}] = {})", name, idx, v);
    }
    println!(
        "ACCEPT: program {} ({} ticks, {} proof bytes) maps S_0 {} to S_T {}; answer {:?}{} ({:.1} s)",
        &hex(&c.prog.hash)[..16],
        a.pos.len() - 3,
        total_bytes,
        &hex(&r0)[..16],
        &hex(&cur)[..16],
        ans,
        halt_note,
        tv.elapsed().as_secs_f64()
    );
}
