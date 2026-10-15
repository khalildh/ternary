//! Radix-2 NTT over F, coset low-degree extension, polynomial evaluation.

use crate::field::{E, F};

fn bit_reverse(a: &mut [F]) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
}

/// In place: coefficients -> evaluations at w^i (w a primitive n-th root), natural order.
pub fn ntt(a: &mut [F]) {
    let n = a.len();
    assert!(n.is_power_of_two());
    if n == 1 {
        return;
    }
    bit_reverse(a);
    let logn = n.trailing_zeros();
    let mut len = 2;
    for s in 1..=logn {
        let wl = F::root_of_unity(s);
        let half = len / 2;
        let mut tw = Vec::with_capacity(half);
        let mut w = F::ONE;
        for _ in 0..half {
            tw.push(w);
            w = w * wl;
        }
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let u = a[start + k];
                let v = a[start + k + half] * tw[k];
                a[start + k] = u + v;
                a[start + k + half] = u - v;
            }
        }
        len <<= 1;
    }
}

/// In place: evaluations at w^i -> coefficients.
pub fn intt(a: &mut [F]) {
    let n = a.len();
    ntt(a);
    a[1..].reverse();
    let ninv = F(n as u64).inv();
    for x in a.iter_mut() {
        *x = *x * ninv;
    }
}

/// Evaluations of the polynomial with these coefficients on the coset shift * <w_m>, m >= len.
pub fn coset_eval(coeffs: &[F], m: usize, shift: F) -> Vec<F> {
    assert!(m >= coeffs.len());
    let mut a = vec![F::ZERO; m];
    let mut s = F::ONE;
    for (i, &c) in coeffs.iter().enumerate() {
        a[i] = c * s;
        s = s * shift;
    }
    ntt(&mut a);
    a
}

/// Coefficients of the polynomial whose evaluations on shift * <w_m> are `evals`.
pub fn coset_interp(evals: &[F], shift: F) -> Vec<F> {
    let mut a = evals.to_vec();
    intt(&mut a);
    let si = shift.inv();
    let mut s = F::ONE;
    for x in a.iter_mut() {
        *x = *x * s;
        s = s * si;
    }
    a
}

pub fn coset_interp_e(evals: &[E], shift: F) -> Vec<E> {
    let re: Vec<F> = evals.iter().map(|e| e.0).collect();
    let im: Vec<F> = evals.iter().map(|e| e.1).collect();
    let a = coset_interp(&re, shift);
    let b = coset_interp(&im, shift);
    a.into_iter().zip(b).map(|(x, y)| E(x, y)).collect()
}

pub fn coset_eval_e(coeffs: &[E], m: usize, shift: F) -> Vec<E> {
    let re: Vec<F> = coeffs.iter().map(|e| e.0).collect();
    let im: Vec<F> = coeffs.iter().map(|e| e.1).collect();
    let a = coset_eval(&re, m, shift);
    let b = coset_eval(&im, m, shift);
    a.into_iter().zip(b).map(|(x, y)| E(x, y)).collect()
}

/// p(z) for base-field coefficients and an extension point.
pub fn eval_at(coeffs: &[F], z: E) -> E {
    let mut acc = E::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * z + E::from_f(c);
    }
    acc
}

pub fn eval_at_e(coeffs: &[E], z: E) -> E {
    let mut acc = E::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * z + c;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_and_coset() {
        let c: Vec<F> = (0..16u64).map(|i| F(i * i + 3)).collect();
        let mut a = c.clone();
        ntt(&mut a);
        let w = F::root_of_unity(4);
        assert_eq!(eval_at(&c, E::from_f(w.pow(5))), E::from_f(a[5]));
        intt(&mut a);
        assert_eq!(a, c);
        let ev = coset_eval(&c, 64, F::GENERATOR);
        let w64 = F::root_of_unity(6);
        assert_eq!(E::from_f(ev[9]), eval_at(&c, E::from_f(F::GENERATOR * w64.pow(9))));
        let back = coset_interp(&ev, F::GENERATOR);
        assert_eq!(&back[..16], &c[..]);
        assert!(back[16..].iter().all(|x| *x == F::ZERO));
    }
}
