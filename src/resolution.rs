// Copyright 2026 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.

//! Gaussian instrumental resolution smearing.
//!
//! Each measured point sees `I_s(q) = ∫ R(q', q) I(q') dq'` with `R` a
//! Gaussian of standard deviation `σ_q` (Pedersen, Posselt & Mortensen
//! 1990, <https://doi.org/10.1107/S0021889890003946>).

use crate::fit::{CubicSpline, SplinePoint};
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

/// # Errors
/// [`crate::Error::Validation`] unless `sigma_q` has `n` entries, each
/// finite and ≥ 0.
pub(crate) fn check_sigma_q(n: usize, sigma_q: &[f64]) -> Result<()> {
    if sigma_q.len() != n {
        return Err(crate::Error::validation(format!(
            "q ({n}) and σ_q ({}) length mismatch",
            sigma_q.len()
        )));
    }
    if let Some(bad) = sigma_q.iter().find(|dq| !dq.is_finite() || **dq < 0.0) {
        return Err(crate::Error::validation(format!(
            "σ_q must be finite and ≥ 0 (got {bad})"
        )));
    }
    Ok(())
}

/// Kernel half-width in units of σ_q.
pub(crate) const HALF_WIDTH: f64 = 3.0;
/// Equally spaced nodes over ±HALF_WIDTH (spacing 0.2σ_q).
const NODES: usize = 31;

/// Precomputed quadrature nodes, located on the theory grid, so refits
/// only pay the spline solve and a weighted sum.
#[derive(Debug, Clone)]
pub(crate) struct Kernel {
    /// The theory grid the nodes are located on.
    theory_q: Vec<f64>,
    /// Node positions on `theory_q`, all points concatenated.
    nodes: Vec<SplinePoint>,
    /// Normalized weights matching `nodes`.
    weights: Vec<f64>,
    /// `nodes[offsets[i]..offsets[i + 1]]` belong to point `i`.
    offsets: Vec<usize>,
}

impl Kernel {
    /// # Errors
    /// See [`smear`].
    pub(crate) fn new(q: &[f64], sigma_q: &[f64], theory_q: &[f64]) -> Result<Self> {
        check_sigma_q(q.len(), sigma_q)?;
        let (Some(&lo), Some(&hi)) = (theory_q.first(), theory_q.last()) else {
            return Err(crate::Error::validation("theory q-grid is empty"));
        };
        // Grids are built as lo + i·Δ, so allow float slack at the ends.
        let slack = 1e-9 * hi.abs().max(1.0);
        let mut node_q = Vec::with_capacity(q.len() * NODES);
        let mut kernel = Self {
            theory_q: theory_q.to_vec(),
            nodes: Vec::with_capacity(q.len() * NODES),
            weights: Vec::with_capacity(q.len() * NODES),
            offsets: vec![0],
        };
        for (&qi, &si) in q.iter().zip(sigma_q) {
            let start = node_q.len();
            if si == 0.0 {
                node_q.push(qi);
                kernel.weights.push(1.0);
            } else {
                for k in 0..NODES {
                    let t = HALF_WIDTH * (2.0 * k as f64 / (NODES - 1) as f64 - 1.0);
                    let qn = qi + si * t;
                    if qn >= 0.0 {
                        node_q.push(qn);
                        kernel.weights.push((-0.5 * t * t).exp());
                    }
                }
            }
            let node_range = &node_q[start..];
            let first = node_range.first().copied().unwrap_or(qi);
            let last = node_range.last().copied().unwrap_or(qi);
            if first < lo - slack || last > hi + slack {
                return Err(crate::Error::validation(format!(
                    "theory q-range [{lo}, {hi}] does not cover q ± 3σ_q = [{first}, {last}] \
                     at q = {qi}; extend the theory q-range (for `direct`: a larger box lowers \
                     q_min = 2π/L, a larger pmax raises q_max)"
                )));
            }
            let norm: f64 = kernel.weights[start..].iter().sum();
            kernel.weights[start..].iter_mut().for_each(|w| *w /= norm);
            kernel.offsets.push(node_q.len());
        }
        kernel.nodes = node_q
            .into_iter()
            .map(|qn| SplinePoint::new(theory_q, qn))
            .collect();
        Ok(kernel)
    }

    /// Smeared theory at each point the kernel was built for.
    ///
    /// # Errors
    /// `theory` is not on the grid the kernel was built for, or differs in
    /// length from its intensities.
    pub(crate) fn apply(&self, theory: &Intensity) -> Result<Vec<f64>> {
        if theory.q != self.theory_q || theory.q.len() != theory.total.len() {
            return Err(crate::Error::validation(
                "theory is not on the kernel's q grid",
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
                    .map(|(qn, &wn)| wn * spline.eval_at(qn))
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
            assert_eq!(yi, spline.eval(&th.q, qi));
        }
    }

    // Nodes are located on the build grid, so another grid must not be
    // silently misread.
    #[test]
    fn kernel_rejects_theory_on_another_grid() {
        let th = theory(grid(51, 1.0), |q| q);
        let kernel = Kernel::new(&[0.5], &[0.01], &th.q).unwrap();
        assert!(kernel.apply(&th).is_ok());
        let other = theory(grid(52, 1.0), |q| q);
        assert!(matches!(
            kernel.apply(&other),
            Err(crate::Error::Validation(_))
        ));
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
