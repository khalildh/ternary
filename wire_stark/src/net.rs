//! Wire nets as exported by examples/wire/stark_export.tern, their hash, and evaluation.

use crate::sha256::{sha256, Digest};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Op {
    pub dst: usize,
    pub layer: usize,
    pub left: Vec<(usize, i8)>,
    pub gate: Vec<(usize, i8)>,
}

#[derive(Clone, Debug)]
pub struct Net {
    pub name: String,
    pub n_wires: usize,
    pub inputs: Vec<usize>,
    pub consts: Vec<(usize, i64)>,
    pub ops: Vec<Op>,
    pub outputs: Vec<usize>,
}

/// One run: the input values and every wire value (the execution trace from tern).
#[derive(Clone, Debug, Default)]
pub struct Run {
    pub inputs: Vec<i64>,
    pub values: Vec<i64>,
}

fn num<T: std::str::FromStr>(t: Option<&str>, what: &str) -> Result<T, String> {
    t.ok_or_else(|| format!("missing {}", what))?
        .parse::<T>()
        .map_err(|_| format!("bad {}", what))
}

fn terms<'a>(it: &mut impl Iterator<Item = &'a str>) -> Result<Vec<(usize, i8)>, String> {
    let k: usize = num(it.next(), "term count")?;
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let w: usize = num(it.next(), "term wire")?;
        let t: i8 = num(it.next(), "term trit")?;
        if t != 1 && t != -1 {
            return Err(format!("weight {} is not a nonzero trit", t));
        }
        out.push((w, t));
    }
    Ok(out)
}

pub fn parse(text: &str) -> Result<(Net, Option<Run>), String> {
    let mut net = Net {
        name: String::new(),
        n_wires: 0,
        inputs: vec![],
        consts: vec![],
        ops: vec![],
        outputs: vec![],
    };
    let mut run = Run::default();
    let mut has_run = false;
    let mut layer = 0usize;
    let mut header = false;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(tag) = it.next() else { continue };
        match tag {
            "wirenet" => {
                if it.next() != Some("1") {
                    return Err("unsupported wirenet version".into());
                }
                header = true;
            }
            "name" => net.name = it.next().unwrap_or("").to_string(),
            "wires" => net.n_wires = num(it.next(), "wires")?,
            "input" => net.inputs.push(num(it.next(), "input")?),
            "const" => {
                let w = num(it.next(), "const wire")?;
                let v = num(it.next(), "const value")?;
                net.consts.push((w, v));
            }
            "layer" => layer = num(it.next(), "layer")?,
            "op" => {
                let dst = num(it.next(), "op dst")?;
                if it.next() != Some("L") {
                    return Err("op: expected L".into());
                }
                let left = terms(&mut it)?;
                if it.next() != Some("G") {
                    return Err("op: expected G".into());
                }
                let gate = terms(&mut it)?;
                net.ops.push(Op { dst, layer, left, gate });
            }
            "output" => net.outputs.push(num(it.next(), "output")?),
            "trace" => has_run = true,
            "inputs" => {
                let k: usize = num(it.next(), "inputs count")?;
                for _ in 0..k {
                    run.inputs.push(num(it.next(), "input value")?);
                }
            }
            "values" => {
                let k: usize = num(it.next(), "values count")?;
                for _ in 0..k {
                    run.values.push(num(it.next(), "wire value")?);
                }
            }
            "end" => {}
            _ => return Err(format!("unknown record {:?}", tag)),
        }
    }
    if !header {
        return Err("not a wirenet file".into());
    }
    check(&net)?;
    Ok((net, if has_run { Some(run) } else { None }))
}

/// Every wire defined exactly once; operations read only wires of earlier layers (a DAG).
pub fn check(net: &Net) -> Result<(), String> {
    let mut level = vec![usize::MAX; net.n_wires];
    let mut def = |w: usize, l: usize| -> Result<(), String> {
        if w >= net.n_wires {
            return Err(format!("wire {} out of range", w));
        }
        if level[w] != usize::MAX {
            return Err(format!("wire {} defined twice", w));
        }
        level[w] = l;
        Ok(())
    };
    for &w in &net.inputs {
        def(w, 0)?;
    }
    for &(w, _) in &net.consts {
        def(w, 0)?;
    }
    for op in &net.ops {
        if op.layer == 0 {
            return Err("op in layer 0".into());
        }
        def(op.dst, op.layer)?;
    }
    if let Some(w) = level.iter().position(|&l| l == usize::MAX) {
        return Err(format!("wire {} is never defined", w));
    }
    for op in &net.ops {
        for &(w, _) in op.left.iter().chain(op.gate.iter()) {
            if w >= net.n_wires || level[w] >= op.layer {
                return Err(format!("op {} reads wire {} of a later layer", op.dst, w));
            }
        }
    }
    for &w in &net.outputs {
        if w >= net.n_wires {
            return Err(format!("output {} out of range", w));
        }
    }
    Ok(())
}

/// The canonical text of the net (no name, no trace); its SHA-256 identifies the net.
pub fn canonical(net: &Net) -> String {
    let mut s = format!("wirenet 1\nwires {}\n", net.n_wires);
    for w in &net.inputs {
        s += &format!("input {}\n", w);
    }
    for (w, v) in &net.consts {
        s += &format!("const {} {}\n", w, v);
    }
    let mut layer = 0;
    for op in &net.ops {
        if op.layer != layer {
            layer = op.layer;
            s += &format!("layer {}\n", layer);
        }
        s += &format!("op {} L {}", op.dst, op.left.len());
        for (w, t) in &op.left {
            s += &format!(" {} {}", w, t);
        }
        s += &format!(" G {}", op.gate.len());
        for (w, t) in &op.gate {
            s += &format!(" {} {}", w, t);
        }
        s += "\n";
    }
    for w in &net.outputs {
        s += &format!("output {}\n", w);
    }
    s
}

pub fn net_hash(net: &Net) -> Digest {
    sha256(canonical(net).as_bytes())
}

/// Evaluate the net on integers (i128, so overflow is caught): every wire value.
pub fn evaluate(net: &Net, inputs: &[i64]) -> Result<Vec<i64>, String> {
    if inputs.len() != net.inputs.len() {
        return Err("wrong number of inputs".into());
    }
    let mut v = vec![0i64; net.n_wires];
    for (k, &w) in net.inputs.iter().enumerate() {
        v[w] = inputs[k];
    }
    for &(w, c) in &net.consts {
        v[w] = c;
    }
    let mut ops: Vec<&Op> = net.ops.iter().collect();
    ops.sort_by_key(|o| o.layer);
    for op in ops {
        let dot = |ts: &[(usize, i8)]| ts.iter().map(|&(w, t)| t as i128 * v[w] as i128).sum::<i128>();
        let out = dot(&op.left) * dot(&op.gate).max(0);
        v[op.dst] = i64::try_from(out).map_err(|_| format!("wire {} overflows i64", op.dst))?;
    }
    Ok(v)
}

/// Number of reads of each wire (term rows whose source it is), after merging left and gate.
pub fn merged_terms(op: &Op) -> Vec<(usize, i8, i8)> {
    let mut m: HashMap<usize, (i8, i8)> = HashMap::new();
    for &(w, t) in &op.left {
        m.entry(w).or_default().0 += t;
    }
    for &(w, t) in &op.gate {
        m.entry(w).or_default().1 += t;
    }
    let mut out: Vec<(usize, i8, i8)> = m.into_iter().map(|(w, (l, g))| (w, l, g)).collect();
    out.sort();
    out
}

/// Statistics: (layers, operations, nonzero trit weights, max fan-in of one affine form).
pub fn stats(net: &Net) -> (usize, usize, usize, usize) {
    let layers = net.ops.iter().map(|o| o.layer).max().unwrap_or(0);
    let weights = net.ops.iter().map(|o| o.left.len() + o.gate.len()).sum();
    let fanin = net.ops.iter().map(|o| o.left.len().max(o.gate.len())).max().unwrap_or(0);
    (layers, net.ops.len(), weights, fanin)
}

/// A synthetic BitLinear layer for the extrapolation: y = W x, W an m x k trit matrix with
/// density 2/3 from a fixed PRNG, x int8 inputs. Each output is a plain sum (gate = constant 1).
pub fn bitlinear(m: usize, k: usize, seed: u64) -> (Net, Vec<i64>) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let one = 0usize;
    let mut net = Net {
        name: format!("bitlinear{}x{}", m, k),
        n_wires: 1 + k + m,
        inputs: (1..=k).collect(),
        consts: vec![(one, 1)],
        ops: vec![],
        outputs: vec![],
    };
    for i in 0..m {
        let mut left = vec![];
        for j in 0..k {
            let t = (rnd() % 3) as i8 - 1;
            if t != 0 {
                left.push((1 + j, t));
            }
        }
        net.ops.push(Op { dst: 1 + k + i, layer: 1, left, gate: vec![(one, 1)] });
        net.outputs.push(1 + k + i);
    }
    let xs: Vec<i64> = (0..k).map(|_| (rnd() % 255) as i64 - 127).collect();
    (net, xs)
}
