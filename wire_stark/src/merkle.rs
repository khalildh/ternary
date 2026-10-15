//! SHA-256 Merkle trees over leaves of field elements, and the Fiat-Shamir transcript.

use crate::field::{E, F, P};
use crate::sha256::{sha256, Digest, Sha256};

pub fn leaf_hash(vals: &[F]) -> Digest {
    let mut h = Sha256::new();
    for v in vals {
        h.update(&v.0.to_le_bytes());
    }
    h.finish()
}

fn node(a: &Digest, b: &Digest) -> Digest {
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(a);
    buf[32..].copy_from_slice(b);
    sha256(&buf)
}

pub struct Tree {
    /// levels[0] = leaf hashes, last = [root]
    levels: Vec<Vec<Digest>>,
}

impl Tree {
    pub fn new(leaves: Vec<Digest>) -> Tree {
        assert!(leaves.len().is_power_of_two());
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            let next: Vec<Digest> = prev.chunks(2).map(|c| node(&c[0], &c[1])).collect();
            levels.push(next);
        }
        Tree { levels }
    }
    pub fn root(&self) -> Digest {
        self.levels.last().unwrap()[0]
    }
    pub fn path(&self, mut i: usize) -> Vec<Digest> {
        let mut out = Vec::new();
        for lvl in &self.levels[..self.levels.len() - 1] {
            out.push(lvl[i ^ 1]);
            i >>= 1;
        }
        out
    }
}

pub fn verify_path(root: &Digest, mut i: usize, leaf: Digest, path: &[Digest]) -> bool {
    let mut h = leaf;
    for s in path {
        h = if i & 1 == 0 { node(&h, s) } else { node(s, &h) };
        i >>= 1;
    }
    &h == root
}

/// Fiat-Shamir: a SHA-256 hash chain over everything the prover sends.
pub struct Transcript {
    state: Digest,
    ctr: u64,
}

impl Transcript {
    pub fn new(label: &[u8]) -> Transcript {
        Transcript { state: sha256(label), ctr: 0 }
    }
    pub fn absorb(&mut self, data: &[u8]) {
        let mut h = Sha256::new();
        h.update(&self.state);
        h.update(data);
        self.state = h.finish();
        self.ctr = 0;
    }
    pub fn absorb_f(&mut self, xs: &[F]) {
        let mut b = Vec::with_capacity(xs.len() * 8);
        for x in xs {
            b.extend_from_slice(&x.0.to_le_bytes());
        }
        self.absorb(&b);
    }
    pub fn absorb_e(&mut self, xs: &[E]) {
        let fs: Vec<F> = xs.iter().flat_map(|e| [e.0, e.1]).collect();
        self.absorb_f(&fs);
    }
    fn squeeze(&mut self) -> Digest {
        let mut h = Sha256::new();
        h.update(&self.state);
        h.update(&self.ctr.to_le_bytes());
        self.ctr += 1;
        h.finish()
    }
    pub fn challenge_f(&mut self) -> F {
        loop {
            let d = self.squeeze();
            let v = u64::from_le_bytes(d[..8].try_into().unwrap());
            if v < P {
                return F(v);
            }
        }
    }
    pub fn challenge_e(&mut self) -> E {
        E(self.challenge_f(), self.challenge_f())
    }
    pub fn index(&mut self, bound: usize) -> usize {
        assert!(bound.is_power_of_two());
        let d = self.squeeze();
        (u64::from_le_bytes(d[..8].try_into().unwrap()) as usize) & (bound - 1)
    }
}
