// Copyright 2026 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.

//! Gaussian instrumental resolution smearing.
//!
//! Each measured point sees `I_s(q) = ∫ R(q', q) I(q') dq'` with `R` a
//! Gaussian of standard deviation `σ_q` (Pedersen, Posselt & Mortensen
//! 1990, <https://doi.org/10.1107/S0021889890003946>).

use crate::fit::CubicSpline;
use crate::{Intensity, Result};

/// Smear `theory` onto `q` with a Gaussian resolution of standard
/// deviation `sigma_q` per point (`σ_q = 0` → plain interpolation).
///
/// The Gaussian is truncated at ±3σ_q; nodes at `q' < 0` are dropped and
/// the weights renormalized, so a constant `I` stays constant.
///
/// # Errors
/// Length mismatch, negative or non-finite `σ_q`, an empty theory grid,
/// or a theory grid that does not cover every `q ± 3σ_q` (clipped at 0).
pub fn smear(theory: &Intensity, q: &[f64], sigma_q: &[f64]) -> Result<Vec<f64>> {
    Kernel::new(q, sigma_q, &theory.q)?.apply(theory)
}

/// Kernel half-width in units of σ_q.
pub(crate) const HALF_WIDTH: f64 = 3.0;
/// Equally spaced nodes over ±HALF_WIDTH (spacing 0.2σ_q).
const NODES: usize = 31;

/// Precomputed quadrature nodes, so refits only pay spline evaluations.
#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    /// Node q values, all points concatenated.
    nodes: Vec<f64>,
    /// Normalized weights matching `nodes`.
    weights: Vec<f64>,
    /// `nodes[offsets[i]..offsets[i + 1]]` belong to point `i`.
    offsets: Vec<usize>,
}

impl Kernel {
    /// # Errors
    /// See [`smear`].
    pub(crate) fn new(q: &[f64], sigma_q: &[f64], theory_q: &[f64]) -> Result<Self> {
        if q.len() != sigma_q.len() {
            return Err(crate::Error::validation(format!(
                "q ({}) and σ_q ({}) length mismatch",
                q.len(),
                sigma_q.len()
            )));
        }
        let (Some(&lo), Some(&hi)) = (theory_q.first(), theory_q.last()) else {
            return Err(crate::Error::validation("theory q-grid is empty"));
        };
        // Grids are built as lo + i·Δ, so allow float slack at the ends.
        let slack = 1e-9 * hi.abs().max(1.0);
        let mut kernel = Self {
            nodes: Vec::with_capacity(q.len() * NODES),
            weights: Vec::with_capacity(q.len() * NODES),
            offsets: vec![0],
        };
        for (&qi, &si) in q.iter().zip(sigma_q) {
            if !si.is_finite() || si < 0.0 {
                return Err(crate::Error::validation(format!(
                    "σ_q must be finite and ≥ 0 (got {si} at q = {qi})"
                )));
            }
            let start = kernel.nodes.len();
            if si == 0.0 {
                kernel.nodes.push(qi);
                kernel.weights.push(1.0);
            } else {
                for k in 0..NODES {
                    let t = HALF_WIDTH * (2.0 * k as f64 / (NODES - 1) as f64 - 1.0);
                    let qn = qi + si * t;
                    if qn >= 0.0 {
                        kernel.nodes.push(qn);
                        kernel.weights.push((-0.5 * t * t).exp());
                    }
                }
            }
            let node_range = &kernel.nodes[start..];
            let first = node_range.first().copied().unwrap_or(qi);
            let last = node_range.last().copied().unwrap_or(qi);
            if first < lo - slack || last > hi + slack {
                return Err(crate::Error::validation(format!(
                    "theory q-range [{lo}, {hi}] does not cover q ± 3σ_q = [{first}, {last}] \
                     at q = {qi}; extend the theory q-range"
                )));
            }
            let norm: f64 = kernel.weights[start..].iter().sum();
            kernel.weights[start..].iter_mut().for_each(|w| *w /= norm);
            kernel.offsets.push(kernel.nodes.len());
        }
        Ok(kernel)
    }

    /// Smeared theory at each point the kernel was built for.
    ///
    /// # Errors
    /// The theory grid differs in length from its intensities.
    pub(crate) fn apply(&self, theory: &Intensity) -> Result<Vec<f64>> {
        if theory.q.len() != theory.total.len() {
            return Err(crate::Error::validation(
                "theory q and intensity length mismatch",
            ));
        }
        let spline = CubicSpline::new(&theory.q, &theory.total);
        Ok(self
            .offsets
            .windows(2)
            .map(|w| {
                let (nodes, weights) = (&self.nodes[w[0]..w[1]], &self.weights[w[0]..w[1]]);
                nodes
                    .iter()
                    .zip(weights)
                    .map(|(&qn, &wn)| wn * spline.eval(qn))
                    .sum()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn theory(q: Vec<f64>, f: impl Fn(f64) -> f64) -> Intensity {
        Intensity {
            total: q.iter().map(|&x| f(x)).collect(),
            q,
            ..Default::default()
        }
    }

    fn grid(n: usize, qmax: f64) -> Vec<f64> {
        (0..n).map(|i| qmax * i as f64 / (n - 1) as f64).collect()
    }

    // Invariant I7: Δq = 0 is the identity (spline interpolation).
    #[test]
    fn zero_resolution_is_identity() {
        let th = theory(grid(101, 0.5), |q| (-q * q * 40.0).exp());
        let q = vec![0.0, 0.05, 0.1234, 0.5];
        let out = smear(&th, &q, &[0.0; 4]).unwrap();
        let spline = CubicSpline::new(&th.q, &th.total);
        for (&qi, &yi) in q.iter().zip(&out) {
            assert_eq!(yi, spline.eval(qi));
        }
    }

    // Invariant I7: weights are normalized, including near q = 0 where
    // negative nodes are dropped.
    #[test]
    fn constant_in_constant_out() {
        let th = theory(grid(51, 1.0), |_| 3.5);
        let q = vec![0.0, 0.01, 0.2, 0.5];
        let out = smear(&th, &q, &[0.02, 0.02, 0.05, 0.1]).unwrap();
        for y in out {
            assert!((y - 3.5).abs() < 1e-12, "{y}");
        }
    }

    // Gaussian convolution of a linear function is exact away from q = 0.
    #[test]
    fn linear_is_preserved_by_symmetric_kernel() {
        let th = theory(grid(201, 1.0), |q| 2.0 + 3.0 * q);
        let out = smear(&th, &[0.5], &[0.05]).unwrap();
        assert!((out[0] - 3.5).abs() < 1e-10, "{}", out[0]);
    }

    // Convolving q² adds the kernel variance: E[(q+ε)²] = q² + σ_eff².
    #[test]
    fn quadratic_gains_kernel_variance() {
        let th = theory(grid(401, 1.0), |q| q * q);
        let sigma = 0.05;
        let out = smear(&th, &[0.5], &[sigma]).unwrap();
        // ±3σ truncation shrinks the variance by ~2.7 %.
        let excess = out[0] - 0.25;
        assert!(
            excess > 0.95 * sigma * sigma && excess < sigma * sigma,
            "{excess}"
        );
    }

    proptest::proptest! {
        // Invariant I7: normalized weights for any q ≥ 0 and σ_q the grid covers.
        #[test]
        fn constant_stays_constant(q in 0.0..0.4_f64, dq in 0.0..0.03_f64, c in -5.0..5.0_f64) {
            let th = theory(grid(41, 0.5), |_| c);
            let out = smear(&th, &[q], &[dq]).unwrap();
            proptest::prop_assert!((out[0] - c).abs() <= 1e-12 * c.abs().max(1.0));
        }
    }

    #[test]
    fn negative_or_nan_resolution_is_rejected() {
        let th = theory(grid(11, 1.0), |_| 1.0);
        assert!(smear(&th, &[0.5], &[-0.01]).is_err());
        assert!(smear(&th, &[0.5], &[f64::NAN]).is_err());
    }

    #[test]
    fn length_mismatch_is_rejected() {
        let th = theory(grid(11, 1.0), |_| 1.0);
        assert!(smear(&th, &[0.5, 0.6], &[0.01]).is_err());
    }

    #[test]
    fn uncovered_range_is_rejected() {
        let th = theory(grid(11, 0.5), |_| 1.0);
        let err = smear(&th, &[0.49], &[0.01]).unwrap_err();
        assert!(err.to_string().contains("cover"), "{err}");
        assert!(smear(&th, &[0.4], &[0.01]).is_ok());
    }
}
