//! Commands for the recurrent ReGLU program (docs/wire_stark.md, "Per-tick proofs of the recurrent ReGLU toy").

use crate::reglu::{bitlen, load_states, Program};
use std::time::Instant;

fn die(msg: &str) -> ! {
    eprintln!("wire_stark: {}", msg);
    std::process::exit(2)
}

/// reglu-stats PROG STATES [T]: evaluate ticks 0..T, check each against the recorded next state, and report the bit
/// widths of every gate's sums and output over the run (the numbers behind the range-check design).
pub fn stats(pos: &[String]) {
    let prog = Program::load(&pos[0]).unwrap_or_else(|e| die(&e));
    let states = load_states(&pos[1]).unwrap_or_else(|e| die(&e));
    let t_max = pos.get(2).map(|s| s.parse().unwrap()).unwrap_or(states.len() - 1).min(states.len() - 1);
    let ng = prog.ow.len();
    let mut bl = vec![0u8; ng];
    let mut bg = vec![0u8; ng];
    let mut bo = vec![0u8; ng];
    let mut pos_g = vec![0u32; ng]; // ticks with G > 0
    let mut br = vec![0u8; ng];
    let mut prod_max = vec![0u32; 130]; // histogram of bitlen(L) + bitlen(R) over (gate, tick) with L, R != 0
    let (mut max_l, mut max_g, mut max_o) = (0u64, 0u64, 0u64);
    let mut ge62 = [0usize; 3];
    let ns = prog.n_state();
    let t0 = Instant::now();
    for t in 0..t_max {
        let v = prog.eval(&states[t]).unwrap_or_else(|(i, c)| die(&format!("tick {}: gate {} error {}", t, i, c)));
        let out = prog.outputs(&v);
        if out[..ns] != states[t + 1][..] {
            die(&format!("tick {}: evaluation differs from the recorded next state", t));
        }
        for i in 0..ng {
            let (l, g) = prog.sums(&v, i).unwrap();
            bl[i] = bl[i].max(bitlen(l) as u8);
            bg[i] = bg[i].max(bitlen(g) as u8);
            bo[i] = bo[i].max(bitlen(v[prog.ow[i] as usize]) as u8);
            if g > 0 {
                pos_g[i] += 1;
            }
            let r = g.max(0);
            br[i] = br[i].max(bitlen(r) as u8);
            if l != 0 && r != 0 {
                prod_max[(bitlen(l) + bitlen(r)) as usize] += 1;
            }
            let o = v[prog.ow[i] as usize];
            max_l = max_l.max(l.unsigned_abs());
            max_g = max_g.max(g.unsigned_abs());
            max_o = max_o.max(o.unsigned_abs());
            for (k, x) in [l, g, o].iter().enumerate() {
                if x.unsigned_abs() >= 1u64 << 62 {
                    ge62[k] += 1;
                }
            }
        }
    }
    eprintln!("{} ticks checked bit for bit in {:.1} s", t_max, t0.elapsed().as_secs_f64());
    let hist = |b: &[u8]| {
        let mut h = [0usize; 65];
        for &x in b {
            h[x as usize] += 1;
        }
        h
    };
    let (hl, hg, ho) = (hist(&bl), hist(&bg), hist(&bo));
    println!("bits  gates(|L|)  gates(|G|)  gates(|out|)");
    for k in 0..65 {
        if hl[k] + hg[k] + ho[k] > 0 {
            println!("{:4}  {:10}  {:10}  {:10}", k, hl[k], hg[k], ho[k]);
        }
    }
    println!("max |L| {} |G| {} |out| {}; (gate, tick) pairs with |L|, |G|, |out| >= 2^62: {:?}", max_l, max_g, max_o, ge62);
    println!("per (gate, tick) with L, R != 0: bitlen(L) + bitlen(R) histogram:");
    for k in 0..130 {
        if prod_max[k] > 0 {
            print!(" {}:{}", k, prod_max[k]);
        }
    }
    println!();
    let wide_r = (0..ng).filter(|&i| bl[i] as u32 + br[i] as u32 > 63).count();
    println!("gates with max bits(L) + max bits(R) > 63: {}", wide_r);
    let wide = (0..ng).filter(|&i| bl[i] as u32 + bg[i] as u32 > 62).count();
    println!("gates with bits(L) + bits(G) > 62: {}", wide);
    let never = (0..ng).filter(|&i| pos_g[i] == 0).count();
    let always = (0..ng).filter(|&i| pos_g[i] == t_max as u32).count();
    println!("gates with G <= 0 on every tick: {}, G > 0 on every tick: {}", never, always);
    let mut lmax = vec![0usize; 65];
    for i in 0..ng {
        lmax[bl[i].max(bg[i]) as usize] += 1;
    }
    let mut acc = 0;
    print!("cumulative gates by max(bits L, bits G):");
    for k in 0..65 {
        acc += lmax[k];
        if lmax[k] > 0 {
            print!(" {}:{:.4}", k, acc as f64 / ng as f64);
        }
    }
    println!();
}
