//! The packed recurrent ReGLU program (tfs/packed_reglu.py's arrays, exported by tfs/reglu_stark_export.py) and its
//! checked int64 evaluation, as tfs/packed_reglu_cpu.c does it.
//!
//! A gate writes v[ow[i]] = (sum of ±v[li[j]]) * relu(sum of ±v[gi[j]]); wires below the first gate output are
//! the state inputs (fw) and constant cells; outputs are gathered from yw, the first fw.len() of them are the next
//! state. One sign bit per edge (1 = −1).

use crate::sha256::{Digest, Sha256};

pub struct Port {
    pub name: String,
    pub start: usize,
    pub stop: usize,
    /// 0 bool, 1 int8, 2 int32, 3 int64
    pub dtype: u8,
}

pub struct Program {
    pub n_wires: usize,
    pub fw: Vec<u32>,
    pub ow: Vec<u32>,
    pub lp: Vec<u32>,
    pub li: Vec<u32>,
    pub lneg: Vec<u8>,
    pub gp: Vec<u32>,
    pub gi: Vec<u32>,
    pub gneg: Vec<u8>,
    pub yw: Vec<u32>,
    pub const_index: Vec<u32>,
    pub const_value: Vec<i64>,
    pub state_index: Vec<u32>,
    pub state_value: Vec<i64>,
    pub ports: Vec<Port>,
    pub capacity: usize,
    pub vocabulary: usize,
    #[allow(dead_code)]
    pub ticks_per_token: usize,
    pub publish: i64,
    pub ret: i64,
    /// SHA-256 of the program file
    pub hash: Digest,
}

struct Rd<'a>(&'a [u8], usize);
impl<'a> Rd<'a> {
    fn take(&mut self, k: usize) -> Result<&'a [u8], String> {
        if self.1 + k > self.0.len() {
            return Err("program file truncated".into());
        }
        let s = &self.0[self.1..self.1 + k];
        self.1 += k;
        Ok(s)
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len(&mut self) -> Result<usize, String> {
        let k = self.u64()? as usize;
        if k > 1 << 32 {
            return Err("array too long".into());
        }
        Ok(k)
    }
    fn u32s(&mut self) -> Result<Vec<u32>, String> {
        let k = self.len()?;
        Ok(self.take(4 * k)?.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn i64s(&mut self) -> Result<Vec<i64>, String> {
        let k = self.len()?;
        Ok(self.take(8 * k)?.chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn u8s(&mut self) -> Result<Vec<u8>, String> {
        let k = self.len()?;
        Ok(self.take(k)?.to_vec())
    }
}

fn unpack_signs(bits: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if bits.len() != (n + 7) / 8 {
        return Err("sign bit count".into());
    }
    if n % 8 != 0 && bits[bits.len() - 1] >> (n % 8) != 0 {
        return Err("nonzero sign padding".into());
    }
    Ok((0..n).map(|j| (bits[j / 8] >> (j % 8)) & 1).collect())
}

impl Program {
    pub fn parse(b: &[u8]) -> Result<Program, String> {
        let mut h = Sha256::new();
        h.update(b);
        let hash = h.finish();
        let mut r = Rd(b, 0);
        if r.take(8)? != b"RGLUPRG1" {
            return Err("not a ReGLU program file".into());
        }
        let n_wires = r.u64()? as usize;
        let fw = r.u32s()?;
        let ow = r.u32s()?;
        let lp = r.u32s()?;
        let li = r.u32s()?;
        let lsb = r.u8s()?;
        let gp = r.u32s()?;
        let gi = r.u32s()?;
        let gsb = r.u8s()?;
        let yw = r.u32s()?;
        let const_index = r.u32s()?;
        let const_value = r.i64s()?;
        let state_index = r.u32s()?;
        let state_value = r.i64s()?;
        let nl = r.u64()? as usize;
        let ng = r.u64()? as usize;
        let lneg = unpack_signs(&lsb, nl)?;
        let gneg = unpack_signs(&gsb, ng)?;
        let np = r.len()?;
        let mut ports = vec![];
        for _ in 0..np {
            let k = r.len()?;
            let name = String::from_utf8(r.take(k)?.to_vec()).map_err(|_| "port name")?;
            let start = r.u64()? as usize;
            let stop = r.u64()? as usize;
            let dtype = r.u64()? as u8;
            ports.push(Port { name, start, stop, dtype });
        }
        let capacity = r.u64()? as usize;
        let vocabulary = r.u64()? as usize;
        let ticks_per_token = r.u64()? as usize;
        let publish = r.u64()? as i64;
        let ret = r.u64()? as i64;
        if r.1 != b.len() {
            return Err("trailing bytes in the program file".into());
        }
        let p = Program {
            n_wires,
            fw,
            ow,
            lp,
            li,
            lneg,
            gp,
            gi,
            gneg,
            yw,
            const_index,
            const_value,
            state_index,
            state_value,
            ports,
            capacity,
            vocabulary,
            ticks_per_token,
            publish,
            ret,
            hash,
        };
        p.validate()?;
        Ok(p)
    }

    pub fn load(path: &str) -> Result<Program, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
        Program::parse(&b)
    }

    /// tfs/packed_reglu.py's validate: bounds, SSA outputs, causal reads, sorted constants, port layout.
    fn validate(&self) -> Result<(), String> {
        let nw = self.n_wires as u32;
        let n = self.ow.len();
        for (k, a) in [("fw", &self.fw), ("ow", &self.ow), ("li", &self.li), ("gi", &self.gi), ("yw", &self.yw), ("const", &self.const_index)] {
            if a.iter().any(|&w| w >= nw) {
                return Err(format!("wire bounds: {}", k));
            }
        }
        if self.ow.windows(2).any(|w| w[1] <= w[0]) {
            return Err("non-SSA outputs".into());
        }
        if self.const_index.windows(2).any(|w| w[1] <= w[0]) || self.const_index.len() != self.const_value.len() {
            return Err("constants".into());
        }
        if self.state_index.len() != self.state_value.len() || self.state_index.iter().any(|&i| i as usize >= self.fw.len()) {
            return Err("initial state".into());
        }
        let mut seen = vec![false; self.n_wires];
        for &w in self.fw.iter().chain(&self.const_index).chain(&self.ow) {
            if seen[w as usize] {
                return Err("a wire is written twice (input, constant or gate output)".into());
            }
            seen[w as usize] = true;
        }
        for (ptr, idx, neg) in [(&self.lp, &self.li, &self.lneg), (&self.gp, &self.gi, &self.gneg)] {
            if ptr.len() != n + 1 || ptr[0] != 0 || ptr[n] as usize != idx.len() || idx.len() != neg.len() {
                return Err("sparse offsets".into());
            }
            for i in 0..n {
                if ptr[i + 1] < ptr[i] {
                    return Err("sparse offsets".into());
                }
                for j in ptr[i] as usize..ptr[i + 1] as usize {
                    if idx[j] >= self.ow[i] {
                        return Err("noncausal weights".into());
                    }
                }
            }
        }
        let mut cur = 0;
        for p in &self.ports {
            if p.start != cur || p.stop < p.start || p.dtype > 3 {
                return Err("port layout".into());
            }
            cur = p.stop;
        }
        if cur != self.fw.len() || self.yw.len() < self.fw.len() {
            return Err("port layout does not cover the state".into());
        }
        Ok(())
    }

    pub fn n_state(&self) -> usize {
        self.fw.len()
    }

    pub fn port(&self, name: &str) -> Result<&Port, String> {
        self.ports.iter().find(|p| p.name == name).ok_or_else(|| format!("no state port {}", name))
    }

    /// Port dtype bounds of a state, inclusive (bool 0..1).
    pub fn check_state_dtypes(&self, s: &[i64]) -> Result<(), String> {
        for p in &self.ports {
            let (lo, hi) = match p.dtype {
                0 => (0, 1),
                1 => (i8::MIN as i64, i8::MAX as i64),
                2 => (i32::MIN as i64, i32::MAX as i64),
                _ => (i64::MIN, i64::MAX),
            };
            if s[p.start..p.stop].iter().any(|&v| v < lo || v > hi) {
                return Err(format!("state port {} outside its dtype", p.name));
            }
        }
        Ok(())
    }

    /// S_0 from a prompt, as tfs/recurrent_actor.py's Run.run writes it into fresh(): p[:len] = prompt,
    /// prompt_length = len, budget = limit.
    pub fn initial_state(&self, prompt: &[i64], limit: usize) -> Result<Vec<i64>, String> {
        if prompt.len() > limit || limit > self.capacity {
            return Err("prompt/budget outside capacity".into());
        }
        if prompt.iter().any(|&t| t < 0 || t as usize >= self.vocabulary) {
            return Err("token outside vocabulary".into());
        }
        let mut s = vec![0i64; self.n_state()];
        for (&i, &v) in self.state_index.iter().zip(&self.state_value) {
            s[i as usize] = v;
        }
        let p = self.port("p")?;
        if p.stop - p.start < prompt.len() {
            return Err("prompt longer than the p port".into());
        }
        s[p.start..p.start + prompt.len()].copy_from_slice(prompt);
        let pl = self.port("prompt_length")?;
        s[pl.start] = prompt.len() as i64;
        let b = self.port("budget")?;
        s[b.start] = limit as i64;
        Ok(s)
    }

    /// The public answer of owner 0 in a state, as region.Clock.public_answer reads it: the tokens of owner 0 after
    /// its last PUBLISH up to the next RET.
    pub fn public_answer(&self, s: &[i64]) -> Result<Vec<i64>, String> {
        let at = s[self.port("at")?.start] as usize;
        let t = self.port("t")?;
        let o = self.port("o")?;
        if at > t.stop - t.start {
            return Err("at outside the cache".into());
        }
        let ids: Vec<i64> = (0..at).filter(|&k| s[o.start + k] == 0).map(|k| s[t.start + k]).collect();
        let begin = match ids.iter().rposition(|&x| x == self.publish) {
            Some(b) => b,
            None => return Ok(vec![]),
        };
        match ids[begin..].iter().position(|&x| x == self.ret) {
            Some(e) => Ok(ids[begin + 1..begin + e].to_vec()),
            None => Ok(vec![]),
        }
    }

    /// Evaluate one microtick with checked int64 arithmetic (packed_reglu_cpu.c): all wire values, or the
    /// error code of the first failing gate (1 left sum, 2 gate sum, 3 product).
    pub fn eval(&self, state: &[i64]) -> Result<Vec<i64>, (usize, i32)> {
        let mut v = vec![0i64; self.n_wires];
        for (&i, &c) in self.const_index.iter().zip(&self.const_value) {
            v[i as usize] = c;
        }
        for (k, &w) in self.fw.iter().enumerate() {
            v[w as usize] = state[k];
        }
        for i in 0..self.ow.len() {
            let (l, g) = self.sums(&v, i).map_err(|c| (i, c))?;
            let r = g.max(0);
            v[self.ow[i] as usize] = l.checked_mul(r).ok_or((i, 3))?;
        }
        Ok(v)
    }

    /// The two checked sums of gate i.
    #[inline]
    pub fn sums(&self, v: &[i64], i: usize) -> Result<(i64, i64), i32> {
        let mut l: i64 = 0;
        for j in self.lp[i] as usize..self.lp[i + 1] as usize {
            let x = v[self.li[j] as usize];
            let t = if self.lneg[j] == 1 { x.checked_neg().ok_or(1)? } else { x };
            l = l.checked_add(t).ok_or(1)?;
        }
        let mut g: i64 = 0;
        for j in self.gp[i] as usize..self.gp[i + 1] as usize {
            let x = v[self.gi[j] as usize];
            let t = if self.gneg[j] == 1 { x.checked_neg().ok_or(2)? } else { x };
            g = g.checked_add(t).ok_or(2)?;
        }
        Ok((l, g))
    }

    pub fn outputs(&self, v: &[i64]) -> Vec<i64> {
        self.yw.iter().map(|&w| v[w as usize]).collect()
    }
}

/// A states file of tfs/reglu_stark_export.py: S_0 .. S_T, each n_state int64.
pub fn load_states(path: &str) -> Result<Vec<Vec<i64>>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
    if b.len() < 24 || &b[..8] != b"RGLUSTS1" {
        return Err("not a states file".into());
    }
    let ns = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    let k = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
    if b.len() != 24 + 8 * ns * k {
        return Err("states file size".into());
    }
    Ok((0..k)
        .map(|t| b[24 + 8 * ns * t..24 + 8 * ns * (t + 1)].chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
        .collect())
}

pub fn bitlen(x: i64) -> u32 {
    64 - x.unsigned_abs().leading_zeros()
}
