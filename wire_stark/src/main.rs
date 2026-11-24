//! wire_stark: prove and verify evaluations of compiled wire nets (docs/wire_stark.md).
//!
//!   wire_stark prove  NET.wnet PROOF [--bits B] [--queries Q] [--blowup K] [--recompute]
//!                                    [--tamper output|value:W]
//!   wire_stark verify NET.wnet PROOF [--inputs a,b,..] [--outputs y,..] [--no-hash-check]
//!   wire_stark bench  NET.wnet...    (prove + verify, one JSON line per net)
//!   wire_stark bitlinear M K         (a synthetic M x K trit BitLinear layer, int8 inputs)
//!   wire_stark flipall NET.wnet PROOF [stride]   (flip a bit in every stride-th byte: all must be rejected)

mod air;
mod field;
mod merkle;
mod net;
mod ntt;
mod reglu;
mod reglu_air;
mod reglu_cli;
mod reglu_tick;
mod seg;
mod sha256;
mod stark;

use stark::{Params, Statement};
use std::time::Instant;

fn die(msg: &str) -> ! {
    eprintln!("wire_stark: {}", msg);
    std::process::exit(2)
}

fn ints(s: &str) -> Vec<i64> {
    if s.is_empty() {
        return vec![];
    }
    s.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| die("bad integer list"))).collect()
}

struct Opts {
    pos: Vec<String>,
    bits: Option<usize>,
    params: Params,
    recompute: bool,
    tamper: Option<String>,
    inputs: Option<Vec<i64>>,
    outputs: Option<Vec<i64>>,
    no_hash: bool,
}

fn opts(args: &[String]) -> Opts {
    let mut o = Opts {
        pos: vec![],
        bits: None,
        params: Params::default(),
        recompute: false,
        tamper: None,
        inputs: None,
        outputs: None,
        no_hash: false,
    };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut val = || {
            i += 1;
            args.get(i).cloned().unwrap_or_else(|| die(&format!("{} needs a value", a)))
        };
        match a.as_str() {
            "--bits" => o.bits = Some(val().parse().unwrap_or_else(|_| die("bad --bits"))),
            "--queries" => o.params.queries = val().parse().unwrap_or_else(|_| die("bad --queries")),
            "--blowup" => o.params.blowup = val().parse().unwrap_or_else(|_| die("bad --blowup")),
            "--recompute" => o.recompute = true,
            "--no-hash-check" => o.no_hash = true,
            "--tamper" => o.tamper = Some(val()),
            "--inputs" => o.inputs = Some(ints(&val())),
            "--outputs" => o.outputs = Some(ints(&val())),
            _ => o.pos.push(a.clone()),
        }
        i += 1;
    }
    o
}

fn load(path: &str) -> (net::Net, Option<net::Run>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| die(&format!("{}: {}", path, e)));
    net::parse(&text).unwrap_or_else(|e| die(&format!("{}: {}", path, e)))
}

struct Proved {
    proof: stark::Proof,
    info: stark::ProveInfo,
    setup_ms: f64,
    prove_ms: f64,
}

fn prove_net(nt: &net::Net, inputs: Vec<i64>, values: Vec<i64>, o: &Opts, quiet: bool) -> Result<Proved, String> {
    let t0 = Instant::now();
    let st = stark::setup(nt, &o.params);
    let setup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut values = values;
    let mut outputs: Vec<i64> = nt.outputs.iter().map(|&w| values[w]).collect();
    match o.tamper.as_deref() {
        None => {}
        Some("output") => outputs[0] += 1,
        Some(t) if t.starts_with("value:") => {
            let w: usize = t[6..].parse().map_err(|_| "bad --tamper value:W")?;
            if w >= values.len() {
                return Err("tampered wire out of range".into());
            }
            values[w] += 1;
        }
        Some(t) => return Err(format!("unknown tamper {:?}", t)),
    }
    let (_, _, _, fanin) = net::stats(nt);
    let bits = o.bits.unwrap_or_else(|| air::needed_bits(nt, &st.lay, &values).max(1));
    let mut public = inputs.clone();
    public.extend(nt.consts.iter().map(|c| c.1));
    air::bits_sound(bits, fanin, &public)?;
    let stmt = Statement { net_hash: net::net_hash(nt), bits, inputs, outputs };
    let t1 = Instant::now();
    let (proof, info) = stark::prove(nt, &st, &values, &stmt, &o.params)?;
    let prove_ms = t1.elapsed().as_secs_f64() * 1e3;
    if !info.satisfied && !quiet {
        eprintln!("wire_stark: warning: the trace does not satisfy the constraints; the proof will not verify");
    }
    Ok(Proved { proof, info, setup_ms, prove_ms })
}

fn run_values(nt: &net::Net, run: Option<net::Run>, recompute: bool) -> (Vec<i64>, Vec<i64>) {
    let run = run.unwrap_or_else(|| die("the net file has no trace"));
    if recompute {
        let v = net::evaluate(nt, &run.inputs).unwrap_or_else(|e| die(&e));
        return (run.inputs, v);
    }
    let (v, diff) = air::run_values(nt, &run).unwrap_or_else(|e| die(&e));
    if !diff.is_empty() {
        eprintln!("wire_stark: warning: the trace differs from the net's own evaluation at wires {:?}", &diff[..diff.len().min(8)]);
    }
    (run.inputs, v)
}

fn json_line(name: &str, nt: &net::Net, p: &Proved, bytes: usize, verify_setup_ms: f64, verify_ms: f64, ok: bool) -> String {
    let (layers, ops, weights, fanin) = net::stats(nt);
    let nm = p.info.n_main;
    format!(
        "{{\"net\": \"{}\", \"wires\": {}, \"layers\": {}, \"ops\": {}, \"weights\": {}, \"fanin\": {}, \"rows\": {}, \"n\": {}, \"bits\": {}, \"cols_pre\": {}, \"cols_main\": {}, \"cols_aux\": 2, \"cols_comp\": 4, \"constraints\": {}, \"degree\": {}, \"blowup\": {}, \"queries\": {}, \"proof_bytes\": {}, \"setup_ms\": {:.1}, \"prove_ms\": {:.1}, \"verify_setup_ms\": {:.1}, \"verify_ms\": {:.1}, \"ok\": {}}}",
        name, nt.n_wires, layers, ops, weights, fanin, p.info.rows, p.info.n, p.proof.stmt.bits, air::N_PRE, nm,
        air::n_base_constraints(p.proof.stmt.bits) + 1, air::MAX_DEGREE, p.proof.params.blowup, p.proof.params.queries,
        bytes, p.setup_ms, p.prove_ms, verify_setup_ms, verify_ms, ok
    )
}

fn bench_one(name: &str, nt: &net::Net, inputs: Vec<i64>, values: Vec<i64>, o: &Opts) {
    let p = prove_net(nt, inputs, values, o, false).unwrap_or_else(|e| die(&e));
    let bytes = stark::to_bytes(&p.proof);
    let t0 = Instant::now();
    let st = stark::setup(nt, &p.proof.params);
    let vs = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let back = stark::from_bytes(&bytes).unwrap_or_else(|e| die(&e));
    let r = stark::verify(nt, &st, &back, &back.stmt, true);
    let vm = t1.elapsed().as_secs_f64() * 1e3;
    if let Err(e) = &r {
        eprintln!("wire_stark: {}: {}", name, e);
    }
    println!("{}", json_line(name, nt, &p, bytes.len(), vs, vm, r.is_ok()));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        die("usage: wire_stark prove|verify|bench|bitlinear ... (see src/main.rs)");
    }
    let o = opts(&args[1..]);
    match args[0].as_str() {
        "prove" => {
            if o.pos.len() != 2 {
                die("usage: wire_stark prove NET.wnet PROOF [options]");
            }
            let (nt, run) = load(&o.pos[0]);
            let (inputs, values) = run_values(&nt, run, o.recompute);
            let p = prove_net(&nt, inputs, values, &o, false).unwrap_or_else(|e| die(&e));
            let bytes = stark::to_bytes(&p.proof);
            std::fs::write(&o.pos[1], &bytes).unwrap_or_else(|e| die(&e.to_string()));
            println!(
                "proved {}: net {} inputs {:?} -> outputs {:?}; {} rows (n = {}), {} main columns, B = {}, proof {} bytes, {:.1} ms",
                nt.name,
                &sha256::hex(&p.proof.stmt.net_hash)[..16],
                p.proof.stmt.inputs,
                p.proof.stmt.outputs,
                p.info.rows,
                p.info.n,
                p.info.n_main,
                p.proof.stmt.bits,
                bytes.len(),
                p.prove_ms
            );
        }
        "verify" => {
            if o.pos.len() != 2 {
                die("usage: wire_stark verify NET.wnet PROOF [--inputs ..] [--outputs ..]");
            }
            let (nt, _) = load(&o.pos[0]);
            let bytes = std::fs::read(&o.pos[1]).unwrap_or_else(|e| die(&e.to_string()));
            let proof = match stark::from_bytes(&bytes) {
                Ok(p) => p,
                Err(e) => {
                    println!("REJECT: {}", e);
                    std::process::exit(1)
                }
            };
            let mut stmt = proof.stmt.clone();
            if let Some(i) = &o.inputs {
                stmt.inputs = i.clone();
            }
            if let Some(y) = &o.outputs {
                stmt.outputs = y.clone();
            }
            let t0 = Instant::now();
            let st = stark::setup(&nt, &proof.params);
            let r = stark::verify(&nt, &st, &proof, &stmt, !o.no_hash);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            match r {
                Ok(()) => println!(
                    "ACCEPT: net {} ({}) maps {:?} to {:?} ({:.1} ms with setup)",
                    &sha256::hex(&stmt.net_hash)[..16],
                    nt.name,
                    stmt.inputs,
                    stmt.outputs,
                    ms
                ),
                Err(e) => {
                    println!("REJECT: {}", e);
                    std::process::exit(1)
                }
            }
        }
        "bench" => {
            for path in &o.pos {
                let (nt, run) = load(path);
                let (inputs, values) = run_values(&nt, run, o.recompute);
                let name = nt.name.clone();
                bench_one(&name, &nt, inputs, values, &o);
            }
        }
        "bitlinear" => {
            if o.pos.len() != 2 {
                die("usage: wire_stark bitlinear M K");
            }
            let m: usize = o.pos[0].parse().unwrap_or_else(|_| die("bad M"));
            let k: usize = o.pos[1].parse().unwrap_or_else(|_| die("bad K"));
            let (nt, xs) = net::bitlinear(m, k, 1);
            let values = net::evaluate(&nt, &xs).unwrap_or_else(|e| die(&e));
            let name = nt.name.clone();
            bench_one(&name, &nt, xs, values, &o);
        }
        "flipall" => {
            // flip one bit in every `stride`-th byte of a proof; every flip must be rejected
            if o.pos.len() < 2 {
                die("usage: wire_stark flipall NET.wnet PROOF [stride]");
            }
            let (nt, _) = load(&o.pos[0]);
            let bytes = std::fs::read(&o.pos[1]).unwrap_or_else(|e| die(&e.to_string()));
            let stride: usize = o.pos.get(2).map(|s| s.parse().unwrap_or(1)).unwrap_or(1).max(1);
            let proof = stark::from_bytes(&bytes).unwrap_or_else(|e| die(&e));
            let st = stark::setup(&nt, &proof.params);
            if stark::verify(&nt, &st, &proof, &proof.stmt, true).is_err() {
                die("the untouched proof does not verify");
            }
            let (mut tried, mut accepted) = (0, 0);
            let mut reasons: std::collections::BTreeMap<String, usize> = Default::default();
            for i in (0..bytes.len()).step_by(stride) {
                let mut b = bytes.clone();
                b[i] ^= 1 << (i % 8);
                tried += 1;
                let r = stark::from_bytes(&b).and_then(|p| stark::verify(&nt, &st, &p, &p.stmt, true));
                match r {
                    Ok(()) => {
                        accepted += 1;
                        eprintln!("accepted a proof with byte {} flipped", i);
                    }
                    Err(e) => {
                        let key = e.split(" (").next().unwrap_or(&e).to_string();
                        *reasons.entry(key).or_default() += 1;
                    }
                }
            }
            println!("{} bit flips, {} accepted", tried, accepted);
            for (k, v) in reasons {
                println!("  {:6}  {}", v, k);
            }
            if accepted > 0 {
                std::process::exit(1);
            }
        }
        "reglu-stats" => reglu_cli::stats(&o.pos),
        "reglu-calibrate" => reglu_tick::calibrate(&reglu_tick::args(&args[1..])),
        "reglu-setup" => reglu_tick::setup(&reglu_tick::args(&args[1..])),
        "reglu-prove" => reglu_tick::prove(&reglu_tick::args(&args[1..])),
        "reglu-verify" => reglu_tick::verify(&reglu_tick::args(&args[1..])),
        "reglu-commit" => reglu_tick::commit(&reglu_tick::args(&args[1..])),
        _ => die("unknown command"),
    }
}
