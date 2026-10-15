//! The Goldilocks field F_p, p = 2^64 - 2^32 + 1, and its quadratic extension E = F[u]/(u^2 - 7).
//!
//! Elements are kept canonical (< p). F has two-adicity 32 (NTTs up to 2^32 points) and
//! multiplicative generator 7. The trace lives in F; every random challenge (LogUp, constraint
//! mixing, the out-of-domain point, DEEP and FRI coefficients) lives in E (~128 bits).

use std::ops::{Add, Mul, Neg, Sub};

pub const P: u64 = 0xFFFF_FFFF_0000_0001;
const EPS: u64 = 0xFFFF_FFFF; // 2^64 - p

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub struct F(pub u64);

#[inline]
fn reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_hi = hi >> 32;
    let hi_lo = hi & EPS;
    // x = lo + hi_lo * 2^64 + hi_hi * 2^96, 2^64 = EPS (mod p), 2^96 = -1 (mod p)
    let (mut t0, borrow) = lo.overflowing_sub(hi_hi);
    if borrow {
        t0 = t0.wrapping_sub(EPS);
    }
    let t1 = hi_lo * EPS;
    let (mut r, carry) = t0.overflowing_add(t1);
    if carry {
        r = r.wrapping_add(EPS);
    }
    if r >= P {
        r - P
    } else {
        r
    }
}

impl F {
    pub const ZERO: F = F(0);
    pub const ONE: F = F(1);
    #[inline]
    pub fn new(v: u64) -> F {
        F(if v >= P { v - P } else { v })
    }
    /// A signed integer, |v| < p.
    #[inline]
    pub fn from_i64(v: i64) -> F {
        if v >= 0 {
            F::new(v as u64)
        } else {
            -F::new(v.unsigned_abs())
        }
    }
    /// The signed integer in (-p/2, p/2) this element represents.
    #[allow(dead_code)]
    pub fn to_i64(self) -> i64 {
        if self.0 > P / 2 {
            -((P - self.0) as i64)
        } else {
            self.0 as i64
        }
    }
    pub fn pow(self, mut e: u64) -> F {
        let mut b = self;
        let mut r = F::ONE;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b;
            }
            b = b * b;
            e >>= 1;
        }
        r
    }
    pub fn inv(self) -> F {
        assert!(self.0 != 0, "inverse of 0");
        self.pow(P - 2)
    }
    /// A primitive 2^k-th root of unity.
    pub fn root_of_unity(k: u32) -> F {
        assert!(k <= 32);
        F(7).pow((P - 1) >> k)
    }
    pub const GENERATOR: F = F(7);
}

impl Add for F {
    type Output = F;
    #[inline]
    fn add(self, o: F) -> F {
        let (s, c) = self.0.overflowing_add(o.0);
        let mut s = if c { s.wrapping_add(EPS) } else { s };
        if s >= P {
            s -= P;
        }
        F(s)
    }
}
impl Sub for F {
    type Output = F;
    #[inline]
    fn sub(self, o: F) -> F {
        let (d, b) = self.0.overflowing_sub(o.0);
        F(if b { d.wrapping_sub(EPS) } else { d })
    }
}
impl Mul for F {
    type Output = F;
    #[inline]
    fn mul(self, o: F) -> F {
        F(reduce128(self.0 as u128 * o.0 as u128))
    }
}
impl Neg for F {
    type Output = F;
    #[inline]
    fn neg(self) -> F {
        if self.0 == 0 {
            self
        } else {
            F(P - self.0)
        }
    }
}

/// Batch inversion (Montgomery's trick); every element must be nonzero.
pub fn batch_inv(xs: &[F]) -> Vec<F> {
    let mut acc = Vec::with_capacity(xs.len());
    let mut a = F::ONE;
    for &x in xs {
        acc.push(a);
        a = a * x;
    }
    let mut inv = a.inv();
    let mut out = vec![F::ZERO; xs.len()];
    for i in (0..xs.len()).rev() {
        out[i] = acc[i] * inv;
        inv = inv * xs[i];
    }
    out
}

/// a + b u with u^2 = 7.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct E(pub F, pub F);

const W: F = F(7);

impl E {
    pub const ZERO: E = E(F::ZERO, F::ZERO);
    pub const ONE: E = E(F::ONE, F::ZERO);
    #[inline]
    pub fn from_f(a: F) -> E {
        E(a, F::ZERO)
    }
    pub fn inv(self) -> E {
        let n = self.0 * self.0 - W * self.1 * self.1;
        let ni = n.inv();
        E(self.0 * ni, -(self.1 * ni))
    }
    pub fn pow(self, mut e: u64) -> E {
        let mut b = self;
        let mut r = E::ONE;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b;
            }
            b = b * b;
            e >>= 1;
        }
        r
    }
    #[inline]
    pub fn mulf(self, f: F) -> E {
        E(self.0 * f, self.1 * f)
    }
    pub fn is_zero(self) -> bool {
        self.0 .0 == 0 && self.1 .0 == 0
    }
}

impl Add for E {
    type Output = E;
    #[inline]
    fn add(self, o: E) -> E {
        E(self.0 + o.0, self.1 + o.1)
    }
}
impl Sub for E {
    type Output = E;
    #[inline]
    fn sub(self, o: E) -> E {
        E(self.0 - o.0, self.1 - o.1)
    }
}
impl Mul for E {
    type Output = E;
    #[inline]
    fn mul(self, o: E) -> E {
        let a = self.0 * o.0;
        let b = self.1 * o.1;
        let c = (self.0 + self.1) * (o.0 + o.1);
        E(a + W * b, c - a - b)
    }
}
impl Neg for E {
    type Output = E;
    #[inline]
    fn neg(self) -> E {
        E(-self.0, -self.1)
    }
}

pub fn batch_inv_e(xs: &[E]) -> Vec<E> {
    let mut acc = Vec::with_capacity(xs.len());
    let mut a = E::ONE;
    for &x in xs {
        acc.push(a);
        a = a * x;
    }
    let mut inv = a.inv();
    let mut out = vec![E::ZERO; xs.len()];
    for i in (0..xs.len()).rev() {
        out[i] = acc[i] * inv;
        inv = inv * xs[i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn field_basics() {
        let a = F::new(P - 5);
        let b = F(12345678901234567);
        assert_eq!((a * b) * b.inv(), a);
        assert_eq!(a + F(5), F::ZERO);
        assert_eq!(F::from_i64(-3).to_i64(), -3);
        let w = F::root_of_unity(32);
        assert_eq!(w.pow(1 << 32), F::ONE);
        assert_ne!(w.pow(1 << 31), F::ONE);
        let x = E(F(3), F(9));
        assert_eq!(x * x.inv(), E::ONE);
        // 7 is a non-residue: x^2 = 7 has no root in F, so E is a field
        assert_ne!(W.pow((P - 1) / 2), F::ONE);
    }
}
