// Copyright 2026 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.

//! Fitting against experimental SAXS/SANS data.
//!
//! Provides experimental data parsing and bounded minimisation over the
//! (volume_scale, contrast_density) fit parameters. Scale and optional
//! flat background are solved analytically at each trial point.

use crate::error::IoResultExt;
use crate::resolution::Kernel;
use crate::{Intensity, Result};
use std::io::BufRead;
use std::path::Path;

/// Experimental data: q, I(q), σ(q), and optionally the Gaussian
/// q-resolution σ_q.
#[derive(Debug, Clone)]
pub struct ExpData {
    /// Scattering vector magnitudes q (Å⁻¹).
    pub q: Vec<f64>,
    /// Measured scattering intensity I(q) at each q.
    pub intensity: Vec<f64>,
    /// Experimental uncertainty σ(q) on each intensity (σ=1 if absent).
    pub sigma: Vec<f64>,
    /// Per-point resolution σ_q ≥ 0 (Å⁻¹); private so only validated
    /// values get in.
    sigma_q: Option<Vec<f64>>,
}

impl ExpData {
    /// Load from a file. Auto-detects CSV (comma-separated) vs
    /// whitespace-separated. Skips comment lines starting with
    /// `#` or alphabetic characters, and blank lines.
    ///
    /// A 4th column is read as the resolution σ_q (Gaussian standard
    /// deviation, SasView convention) only if every row has a finite,
    /// non-negative value there; otherwise it is ignored.
    ///
    /// # Errors
    /// I/O failure or no parsable data rows.
    pub fn from_file(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_path(path)?;
        let reader = std::io::BufReader::new(file);

        let mut q = Vec::new();
        let mut intensity = Vec::new();
        let mut sigma = Vec::new();
        let mut sigma_q = Vec::new();

        for line in reader.lines() {
            let line = line.with_path(path)?;
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || trimmed.starts_with(|c: char| c.is_alphabetic())
            {
                continue;
            }
            // Auto-detect delimiter: comma → CSV, otherwise whitespace
            let parts: Vec<&str> = if trimmed.contains(',') {
                trimmed.split(',').map(str::trim).collect()
            } else {
                trimmed.split_whitespace().collect()
            };
            if parts.len() < 2 {
                continue;
            }
            let (Ok(qi), Ok(ii)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) else {
                continue;
            };
            let si = parts
                .get(2)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0);
            q.push(qi);
            intensity.push(ii);
            sigma.push(si);
            sigma_q.push(parts.get(3).and_then(|s| s.parse::<f64>().ok()));
        }

        if q.is_empty() {
            return Err(crate::Error::validation(format!(
                "no data points found in {} (expected 2–3 columns: q, I [, σ]; \
                 whitespace or comma separated)",
                path.display()
            )));
        }

        // σ=1 fallback means unweighted χ² — warn the user since
        // fit quality metrics won't be comparable to weighted fits.
        if sigma.iter().all(|&s| s == 1.0) {
            log::warn!(
                "No σ column found in {}; using σ=1 (unweighted χ²)",
                path.display()
            );
        }

        log::info!(
            "Loaded {} experimental data points from {} (q = {:.4}–{:.4} Å⁻¹)",
            q.len(),
            path.display(),
            q.first().unwrap(),
            q.last().unwrap()
        );

        let sigma_q: Option<Vec<f64>> = sigma_q
            .into_iter()
            .collect::<Option<Vec<f64>>>()
            .filter(|dq| crate::resolution::check_sigma_q(q.len(), dq).is_ok());
        if sigma_q.is_some() {
            log::info!("Read resolution σ_q from 4th column of {}", path.display());
        }

        Ok(Self {
            q,
            intensity,
            sigma,
            sigma_q,
        })
    }

    /// Build from in-memory arrays. `q` and `intensity` must be the
    /// same non-zero length; `sigma` is either empty (→ σ=1, unweighted
    /// χ²) or the same length as `q`.
    ///
    /// # Errors
    /// Empty data or length mismatch.
    pub fn from_arrays(q: Vec<f64>, intensity: Vec<f64>, sigma: Vec<f64>) -> Result<Self> {
        if q.is_empty() {
            return Err(crate::Error::validation("experimental data is empty"));
        }
        if intensity.len() != q.len() {
            return Err(crate::Error::validation(format!(
                "q ({}) and intensity ({}) length mismatch",
                q.len(),
                intensity.len()
            )));
        }
        let sigma = if sigma.is_empty() {
            vec![1.0; q.len()]
        } else if sigma.len() == q.len() {
            sigma
        } else {
            return Err(crate::Error::validation(format!(
                "q ({}) and sigma ({}) length mismatch",
                q.len(),
                sigma.len()
            )));
        };
        Ok(Self {
            q,
            intensity,
            sigma,
            sigma_q: None,
        })
    }

    /// Attach a per-point resolution σ_q (Gaussian standard deviation, Å⁻¹).
    ///
    /// # Errors
    /// Length differs from `q`, or any σ_q is negative or non-finite.
    pub fn with_resolution(mut self, sigma_q: Vec<f64>) -> Result<Self> {
        crate::resolution::check_sigma_q(self.q.len(), &sigma_q)?;
        self.sigma_q = Some(sigma_q);
        Ok(self)
    }

    /// Per-point resolution σ_q, if the data carry one.
    pub fn resolution(&self) -> Option<&[f64]> {
        self.sigma_q.as_deref()
    }

    /// Maximum q value in the experimental data.
    pub fn q_max(&self) -> f64 {
        self.q.iter().copied().fold(0.0_f64, f64::max)
    }

    /// Largest `q + 3σ_q`: the theory grid must reach this to smear.
    pub fn q_max_smeared(&self) -> f64 {
        match &self.sigma_q {
            None => self.q_max(),
            Some(dq) => self
                .q
                .iter()
                .zip(dq)
                .map(|(q, dq)| q + crate::resolution::HALF_WIDTH * dq)
                .fold(0.0_f64, f64::max),
        }
    }
}

/// Natural cubic spline on a borrowed `(xs, ys)` table.
/// Second-derivative recurrence follows Numerical Recipes §3.3.
#[derive(Debug, Clone)]
pub(crate) struct CubicSpline<'a> {
    ys: &'a [f64],
    y2: Vec<f64>,
}

impl<'a> CubicSpline<'a> {
    pub(crate) fn new(xs: &'a [f64], ys: &'a [f64]) -> Self {
        let n = xs.len();
        let mut y2 = vec![0.0; n];
        if n < 3 {
            return Self { ys, y2 };
        }
        let mut u = vec![0.0; n];
        for i in 1..n - 1 {
            let sig = (xs[i] - xs[i - 1]) / (xs[i + 1] - xs[i - 1]);
            let p = sig * y2[i - 1] + 2.0;
            y2[i] = (sig - 1.0) / p;
            u[i] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
                - (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1]);
            u[i] = (6.0 * u[i] / (xs[i + 1] - xs[i - 1]) - sig * u[i - 1]) / p;
        }
        for i in (0..n - 1).rev() {
            y2[i] = y2[i] * y2[i + 1] + u[i];
        }
        Self { ys, y2 }
    }

    /// Value at `x` on the grid `xs` the spline was built on.
    #[cfg(test)]
    pub(crate) fn eval(&self, xs: &[f64], x: f64) -> f64 {
        self.eval_at(&SplinePoint::new(xs, x))
    }

    /// Value at a point located on this spline's grid.
    pub(crate) fn eval_at(&self, point: &SplinePoint) -> f64 {
        match *point {
            SplinePoint::Clamped(i) => self.ys[i],
            SplinePoint::Interior { i, a, b, h } => {
                let (y0, y1) = (self.ys[i - 1], self.ys[i]);
                let (d0, d1) = (self.y2[i - 1], self.y2[i]);
                a * y0 + b * y1 + ((a * a * a - a) * d0 + (b * b * b - b) * d1) * h * h / 6.0
            }
        }
    }
}

/// Where `x` falls on a spline grid. Depends only on the grid, so fits that
/// re-evaluate at fixed points locate them once.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SplinePoint {
    /// Outside the grid: the nearest end value.
    Clamped(usize),
    /// Between `xs[i - 1]` and `xs[i]`, with the cubic-spline weights.
    Interior { i: usize, a: f64, b: f64, h: f64 },
}

impl SplinePoint {
    /// `xs` must be non-empty and ascending.
    pub(crate) fn new(xs: &[f64], x: f64) -> Self {
        let last = xs.len() - 1;
        if x <= xs[0] {
            return Self::Clamped(0);
        }
        if x >= xs[last] {
            return Self::Clamped(last);
        }
        let i = xs.partition_point(|&v| v < x);
        if i == 0 {
            return Self::Clamped(0);
        }
        let (x0, x1) = (xs[i - 1], xs[i]);
        let h = x1 - x0;
        Self::Interior {
            i,
            a: (x1 - x) / h,
            b: (x - x0) / h,
            h,
        }
    }
}

/// Compute χ²/N between a theoretical curve and experimental data,
/// with the optimal linear scale factor determined analytically.
///
/// Reference χ² fit. Default [`FitOptions`] must reproduce it.
#[cfg(test)]
pub(crate) fn chi2_per_point(theory: &Intensity, exp: &ExpData) -> f64 {
    let n = exp.q.len() as f64;
    let spline = CubicSpline::new(&theory.q, &theory.total);
    let interpolated: Vec<f64> = exp.q.iter().map(|&qi| spline.eval(&theory.q, qi)).collect();

    let (num, den) = interpolated
        .iter()
        .zip(&exp.intensity)
        .zip(&exp.sigma)
        .fold((0.0, 0.0), |(num, den), ((&i_th, &i_exp), &sigma)| {
            let s2 = sigma * sigma;
            (num + i_th * i_exp / s2, den + i_th * i_th / s2)
        });
    let scale = num / den;

    let chi2: f64 = interpolated
        .iter()
        .zip(&exp.intensity)
        .zip(&exp.sigma)
        .map(|((&i_th, &i_exp), &sigma)| {
            let residual = (scale * i_th - i_exp) / sigma;
            residual * residual
        })
        .sum();
    chi2 / n
}

/// Result of a fit against experimental data.
#[derive(Debug, Clone)]
pub struct FitResult {
    /// Fitted excluded-volume scaling factor c₁.
    pub volume_scale: f64,
    /// Fitted hydration-shell contrast density c₂.
    pub contrast_density: f64,
    /// Minimised χ²/N at the fitted parameters.
    pub chi2: f64,
    /// Optimal linear scale factor between theory and experiment.
    pub scale: f64,
    /// Fitted flat background (0 unless [`FitOptions::background`]).
    pub background: f64,
}

/// How residuals `r = (s·I + b − I_exp)/σ` enter the (c₁, c₂) objective.
///
/// Scale `s` and background `b` are always weighted linear least squares;
/// only the outer objective changes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Residual {
    /// χ²/N = Σr²/N.
    #[default]
    Linear,
    /// Residuals of `ln I` with σ_ln = σ/I_exp, which weights the
    /// low-intensity tail more evenly; needs `I_exp > 0` and `s·I + b > 0`.
    Log,
    /// Huber loss with threshold δ > 0 (σ units): quadratic for |r| ≤ δ,
    /// linear beyond, so outliers pull less. Reported as 2Σρ/N (= χ²/N
    /// when every |r| ≤ δ).
    Huber(f64),
}

/// How the (c₁, c₂) box is searched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Search {
    /// Box-constrained Nelder-Mead from (1, 0.03).
    #[default]
    NelderMead,
    /// Endpoint-inclusive grid; both counts must be ≥ 2. Finds the best
    /// sampled point, not the continuous optimum.
    Grid {
        /// Points along c₁.
        c1_points: usize,
        /// Points along c₂.
        c2_points: usize,
    },
}

/// Fit configuration. `Default` reproduces the plain X-ray χ² fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitOptions {
    /// Bounds on excluded-volume scale c₁.
    pub c1_bounds: (f64, f64),
    /// Bounds on hydration contrast c₂.
    pub c2_bounds: (f64, f64),
    /// Search strategy.
    pub search: Search,
    /// Fit a flat background `b` alongside the scale.
    pub background: bool,
    /// Residual model of the objective.
    pub residual: Residual,
    /// Smear theory with [`ExpData::resolution`]; the theory q-range must
    /// reach [`ExpData::q_max_smeared`].
    pub smear: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            c1_bounds: DEFAULT_C1_BOUNDS,
            c2_bounds: DEFAULT_C2_BOUNDS,
            search: Search::default(),
            background: false,
            residual: Residual::default(),
            smear: false,
        }
    }
}

/// Objective value with the analytic (s, b) that achieved it.
#[derive(Debug, Clone, Copy)]
struct Score {
    chi2: f64,
    scale: f64,
    background: f64,
}

/// Validated pairing of data and options; maps a theory curve to a score.
/// How theory reaches the measured q; located once per fit.
enum Sampling {
    Interpolate {
        theory_q: Vec<f64>,
        points: Vec<SplinePoint>,
    },
    Smear(Kernel),
}

struct Objective<'a> {
    exp: &'a ExpData,
    sampling: Sampling,
    background: bool,
    residual: Residual,
}

impl<'a> Objective<'a> {
    /// `theory_q` is the grid every `eval(c1, c2)` returns.
    fn new(exp: &'a ExpData, options: &FitOptions, theory_q: &[f64]) -> Result<Self> {
        if let Residual::Huber(delta) = options.residual
            && !(delta.is_finite() && delta > 0.0)
        {
            return Err(crate::Error::validation(format!(
                "Huber threshold must be finite and > 0 (got {delta})"
            )));
        }
        if options.residual == Residual::Log
            && exp.intensity.iter().any(|&y| y.is_nan() || y <= 0.0)
        {
            return Err(crate::Error::validation(
                "log residuals need every measured intensity > 0",
            ));
        }
        let sampling = if options.smear {
            let sigma_q = exp.resolution().ok_or_else(|| {
                crate::Error::usage("smearing needs a resolution σ_q (4th data column)")
            })?;
            Sampling::Smear(Kernel::new(&exp.q, sigma_q, theory_q)?)
        } else if theory_q.is_empty() {
            return Err(crate::Error::validation("theory q-grid is empty"));
        } else {
            Sampling::Interpolate {
                theory_q: theory_q.to_vec(),
                points: exp
                    .q
                    .iter()
                    .map(|&q| SplinePoint::new(theory_q, q))
                    .collect(),
            }
        };
        Ok(Self {
            exp,
            sampling,
            background: options.background,
            residual: options.residual,
        })
    }

    /// Theory at the measured q (smeared if requested), before s and b.
    fn model(&self, theory: &Intensity) -> Result<Vec<f64>> {
        match &self.sampling {
            Sampling::Smear(kernel) => kernel.apply(theory),
            Sampling::Interpolate { theory_q, points } => {
                if theory.q != *theory_q || theory.q.len() != theory.total.len() {
                    return Err(crate::Error::validation(
                        "theory is not on the objective's q grid",
                    ));
                }
                let spline = CubicSpline::new(&theory.q, &theory.total);
                Ok(points.iter().map(|p| spline.eval_at(p)).collect())
            }
        }
    }

    /// # Errors
    /// No positive scale exists (I8), (s, b) are degenerate, or a log
    /// residual meets `s·I + b ≤ 0`.
    fn score(&self, theory: &Intensity) -> Result<Score> {
        let model = self.model(theory)?;
        let (scale, background) = self.linear_coefficients(&model)?;
        let exp = self.exp;
        let points = model.iter().zip(&exp.intensity).zip(&exp.sigma);
        let n = model.len() as f64;
        let chi2: f64 = match self.residual {
            Residual::Linear => points
                .map(|((&m, &y), &sigma)| {
                    let r = (scale * m + background - y) / sigma;
                    r * r
                })
                .sum(),
            Residual::Log => points
                .map(|((&m, &y), &sigma)| {
                    let fit = scale * m + background;
                    if fit > 0.0 {
                        let r = (fit.ln() - y.ln()) * y / sigma;
                        Ok(r * r)
                    } else {
                        Err(crate::Error::validation(
                            "log residual needs s·I + b > 0 at every q",
                        ))
                    }
                })
                .sum::<Result<f64>>()?,
            Residual::Huber(delta) => points
                .map(|((&m, &y), &sigma)| {
                    let r = ((scale * m + background - y) / sigma).abs();
                    if r <= delta {
                        r * r
                    } else {
                        delta * (2.0 * r - delta)
                    }
                })
                .sum(),
        };
        Ok(Score {
            chi2: chi2 / n,
            scale,
            background,
        })
    }

    /// Weighted least squares for `I_exp ≈ s·m + b` (b = 0 unless enabled).
    fn linear_coefficients(&self, model: &[f64]) -> Result<(f64, f64)> {
        let exp = self.exp;
        let points = model.iter().zip(&exp.intensity).zip(&exp.sigma);
        let (scale, background) = if self.background {
            let (mut w, mut wx, mut wy, mut wxx, mut wxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for ((&m, &y), &sigma) in points {
                let wi = 1.0 / (sigma * sigma);
                w += wi;
                wx += wi * m;
                wy += wi * y;
                wxx += wi * m * m;
                wxy += wi * m * y;
            }
            let det = w * wxx - wx * wx;
            // Flat theory cannot separate scale from background.
            if det.is_nan() || det <= 1e-12 * w * wxx {
                return Err(crate::Error::validation(
                    "scale and background are degenerate: theory is (nearly) flat over the data",
                ));
            }
            ((w * wxy - wx * wy) / det, (wxx * wy - wx * wxy) / det)
        } else {
            // Keeps the accumulation order of the reference fit, so default
            // fits stay bit-identical.
            let (num, den) = points.fold((0.0, 0.0), |(num, den), ((&m, &y), &sigma)| {
                let s2 = sigma * sigma;
                (num + m * y / s2, den + m * m / s2)
            });
            (num / den, 0.0)
        };
        if !(scale.is_finite() && scale > 0.0) {
            return Err(crate::Error::validation(format!(
                "fitted scale must be positive (got {scale}); theory is zero or \
                 anti-correlated with the data"
            )));
        }
        Ok((scale, background))
    }
}

/// Default physical bounds for fitted excluded-volume scale `c₁`.
///
/// This is wider than pepsi's ±5% radius range so non-Fraser EV
/// (voronoi, grid) whose nominal volumes differ in scale still fit in-range.
pub const DEFAULT_C1_BOUNDS: (f64, f64) = (0.5, 2.0);

/// Default physical bounds for fitted hydration contrast `c₂`.
///
/// `c₂ ≤ 0.1` is roughly 10% fractional excess density, corresponding
/// to pepsi's `d_rho = 0.0334 e/Å³ ÷ ρ_water`.
pub const DEFAULT_C2_BOUNDS: (f64, f64) = (0.0, 0.1);

/// Box-constrained Nelder-Mead: every trial vertex is clamped into
/// the caller-supplied bounds before the cost evaluation.
fn nelder_mead_2d(
    cost: impl Fn(f64, f64) -> f64,
    initial: [(f64, f64); 3],
    c1_bounds: (f64, f64),
    c2_bounds: (f64, f64),
) -> (f64, f64, f64) {
    const MAX_ITER: usize = 500;
    const TOLERANCE: f64 = 1e-10;

    let eval = |x: f64, y: f64| {
        let cx = x.clamp(c1_bounds.0, c1_bounds.1);
        let cy = y.clamp(c2_bounds.0, c2_bounds.1);
        (cx, cy, cost(cx, cy))
    };

    let mut simplex: [(f64, f64, f64); 3] = initial.map(|(x, y)| eval(x, y));

    for _ in 0..MAX_ITER {
        simplex.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());

        if simplex[2].2 - simplex[0].2 < TOLERANCE {
            break;
        }

        let cx = 0.5 * (simplex[0].0 + simplex[1].0);
        let cy = 0.5 * (simplex[0].1 + simplex[1].1);

        let rx = 2.0 * cx - simplex[2].0;
        let ry = 2.0 * cy - simplex[2].1;
        let (rx, ry, fr) = eval(rx, ry);

        if fr < simplex[0].2 {
            let ex = 3.0 * cx - 2.0 * simplex[2].0;
            let ey = 3.0 * cy - 2.0 * simplex[2].1;
            let (ex, ey, fe) = eval(ex, ey);
            simplex[2] = if fe < fr { (ex, ey, fe) } else { (rx, ry, fr) };
        } else if fr < simplex[1].2 {
            simplex[2] = (rx, ry, fr);
        } else {
            let kx = 0.5 * (cx + simplex[2].0);
            let ky = 0.5 * (cy + simplex[2].1);
            let (kx, ky, fk) = eval(kx, ky);
            if fk < simplex[2].2 {
                simplex[2] = (kx, ky, fk);
            } else {
                for i in 1..3 {
                    let sx = 0.5 * (simplex[i].0 + simplex[0].0);
                    let sy = 0.5 * (simplex[i].1 + simplex[0].1);
                    simplex[i] = eval(sx, sy);
                }
            }
        }

        log::debug!(
            "Nelder-Mead: χ²/N = {:.6}, c₁ = {:.4}, c₂ = {:.4}",
            simplex[0].2,
            simplex[0].0,
            simplex[0].1
        );
    }

    simplex.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
    (simplex[0].0, simplex[0].1, simplex[0].2)
}

fn bounded_offset(start: f64, bounds: (f64, f64), preferred_delta: f64) -> f64 {
    let delta = preferred_delta.abs().min((bounds.1 - bounds.0) / 2.0);
    if preferred_delta >= 0.0 {
        if start + delta <= bounds.1 {
            start + delta
        } else {
            start - delta
        }
    } else if start - delta >= bounds.0 {
        start - delta
    } else {
        start + delta
    }
}

fn initial_simplex(c1_bounds: (f64, f64), c2_bounds: (f64, f64)) -> [(f64, f64); 3] {
    let c1 = 1.0_f64.clamp(c1_bounds.0, c1_bounds.1);
    let c2 = 0.03_f64.clamp(c2_bounds.0, c2_bounds.1);
    [
        (c1, c2),
        (bounded_offset(c1, c1_bounds, 0.08), c2),
        (c1, bounded_offset(c2, c2_bounds, -0.015)),
    ]
}

/// Fit (volume_scale, contrast_density) against experimental data
/// using Nelder-Mead simplex. The `eval` closure takes (c1, c2)
/// and returns a theoretical `Intensity`.
///
/// # Errors
/// See [`fit_parameters_with`].
pub fn fit_parameters<F>(exp: &ExpData, eval: F) -> Result<FitResult>
where
    F: Fn(f64, f64) -> Intensity,
{
    fit_parameters_with(exp, eval, &FitOptions::default())
}

/// Fit (volume_scale, contrast_density) against experimental data
/// using Nelder-Mead simplex over caller-supplied bounds.
///
/// # Errors
/// See [`fit_parameters_with`].
pub fn fit_parameters_with_bounds<F>(
    exp: &ExpData,
    eval: F,
    c1_bounds: (f64, f64),
    c2_bounds: (f64, f64),
) -> Result<FitResult>
where
    F: Fn(f64, f64) -> Intensity,
{
    let options = FitOptions {
        c1_bounds,
        c2_bounds,
        ..FitOptions::default()
    };
    fit_parameters_with(exp, eval, &options)
}

/// Fit `(volume_scale, contrast_density)` against experimental data
/// by exhaustively evaluating an endpoint-inclusive rectangular grid
/// over the same physical bounds as [`fit_parameters`].
///
/// # Errors
/// See [`fit_parameters_with`].
pub fn fit_parameters_grid<F>(
    exp: &ExpData,
    eval: F,
    c1_points: usize,
    c2_points: usize,
) -> Result<FitResult>
where
    F: Fn(f64, f64) -> Intensity,
{
    fit_parameters_grid_with_bounds(
        exp,
        eval,
        c1_points,
        c2_points,
        DEFAULT_C1_BOUNDS,
        DEFAULT_C2_BOUNDS,
    )
}

/// Fit `(volume_scale, contrast_density)` against experimental data
/// by exhaustively evaluating an endpoint-inclusive rectangular grid
/// over caller-supplied fit bounds.
///
/// # Errors
/// See [`fit_parameters_with`].
pub fn fit_parameters_grid_with_bounds<F>(
    exp: &ExpData,
    eval: F,
    c1_points: usize,
    c2_points: usize,
    c1_bounds: (f64, f64),
    c2_bounds: (f64, f64),
) -> Result<FitResult>
where
    F: Fn(f64, f64) -> Intensity,
{
    let options = FitOptions {
        c1_bounds,
        c2_bounds,
        search: Search::Grid {
            c1_points,
            c2_points,
        },
        ..FitOptions::default()
    };
    fit_parameters_with(exp, eval, &options)
}

/// Fit `(volume_scale, contrast_density)` with the given options. At each
/// trial point the scale `s > 0` (and background `b` if enabled) are
/// solved analytically; `eval` must return the same q-grid every call.
///
/// # Errors
/// Invalid bounds or grid size, an invalid residual setting, smearing
/// without resolution data or with a too-short theory grid, or no
/// positive scale at the optimum.
pub fn fit_parameters_with<F>(exp: &ExpData, eval: F, options: &FitOptions) -> Result<FitResult>
where
    F: Fn(f64, f64) -> Intensity,
{
    let (c1_bounds, c2_bounds) = (options.c1_bounds, options.c2_bounds);
    if let Search::Grid {
        c1_points,
        c2_points,
    } = options.search
        && (c1_points < 2 || c2_points < 2)
    {
        return Err(crate::Error::validation(format!(
            "grid fit requires at least 2 points per axis (got c1_points={c1_points}, \
             c2_points={c2_points})"
        )));
    }
    validate_bounds("c1", c1_bounds)?;
    validate_bounds("c2", c2_bounds)?;

    let initial = initial_simplex(c1_bounds, c2_bounds);
    let (initial_c1, initial_c2) = initial[0];
    let first = eval(initial_c1, initial_c2);
    let objective = Objective::new(exp, options, &first.q)?;
    // Failed trial points (e.g. no positive scale) are steered away from.
    let cost = |c1: f64, c2: f64| {
        objective
            .score(&eval(c1, c2))
            .map_or(f64::INFINITY, |score| score.chi2)
    };

    let (label, c1, c2) = match options.search {
        Search::NelderMead => {
            log::info!(
                "Fit: initial χ²/N = {:.4} at excluded volume (c₁) = {:.4}, hydration shell (c₂) = {:.4} \
                 (bounds: c₁ ∈ [{:.2}, {:.2}], c₂ ∈ [{:.3}, {:.4}])",
                objective
                    .score(&first)
                    .map_or(f64::INFINITY, |score| score.chi2),
                initial_c1,
                initial_c2,
                c1_bounds.0,
                c1_bounds.1,
                c2_bounds.0,
                c2_bounds.1
            );
            let (c1, c2, _) = nelder_mead_2d(cost, initial, c1_bounds, c2_bounds);
            ("Fit", c1, c2)
        }
        Search::Grid {
            c1_points,
            c2_points,
        } => {
            let (c1, c2) = grid_search(cost, c1_points, c2_points, c1_bounds, c2_bounds)?;
            ("Grid fit", c1, c2)
        }
    };

    let Score {
        chi2,
        scale,
        background,
    } = objective.score(&eval(c1, c2))?;

    warn_if_on_bound(c1, c2, c1_bounds, c2_bounds);

    log::info!(
        "{label}: χ²/N = {chi2:.4}, excluded volume (c₁) = {c1:.4}, \
         hydration shell (c₂) = {c2:.4}, scale = {scale:.6e}, background = {background:.6e}"
    );

    Ok(FitResult {
        volume_scale: c1,
        contrast_density: c2,
        chi2,
        scale,
        background,
    })
}

/// Best finite-cost point of an endpoint-inclusive grid.
fn grid_search(
    cost: impl Fn(f64, f64) -> f64,
    c1_points: usize,
    c2_points: usize,
    c1_bounds: (f64, f64),
    c2_bounds: (f64, f64),
) -> Result<(f64, f64)> {
    let grid_value = |(lo, hi): (f64, f64), points: usize, i: usize| {
        lo + (hi - lo) * i as f64 / (points - 1) as f64
    };

    log::info!(
        "Grid fit: exhaustive search over {c1_points}×{c2_points} points \
         (c₁ ∈ [{:.2}, {:.2}], c₂ ∈ [{:.3}, {:.4}])",
        c1_bounds.0,
        c1_bounds.1,
        c2_bounds.0,
        c2_bounds.1
    );

    let mut best: Option<(f64, f64, f64)> = None;
    for i in 0..c1_points {
        let c1 = grid_value(c1_bounds, c1_points, i);
        for j in 0..c2_points {
            let c2 = grid_value(c2_bounds, c2_points, j);
            let chi2 = cost(c1, c2);
            if !chi2.is_finite() {
                continue;
            }
            if best.is_none_or(|(_, _, best_chi2)| chi2 < best_chi2) {
                best = Some((c1, c2, chi2));
            }
        }
    }

    best.map(|(c1, c2, _)| (c1, c2))
        .ok_or_else(|| crate::Error::internal("grid fit did not find any finite χ² value"))
}

/// Warns when the optimum lies on a bound, i.e. the true minimum may be outside the box.
fn warn_if_on_bound(c1: f64, c2: f64, c1_bounds: (f64, f64), c2_bounds: (f64, f64)) {
    let on_bound = |v: f64, (lo, hi): (f64, f64)| v <= lo + 1e-6 || v >= hi - 1e-6;
    if on_bound(c1, c1_bounds) || on_bound(c2, c2_bounds) {
        log::warn!(
            "Fit hit bound: c₁ = {c1:.4} (∈ [{:.2}, {:.2}]), c₂ = {c2:.4} (∈ [{:.3}, {:.4}]). \
             The fit wanted to go further — check the structure and experimental data.",
            c1_bounds.0,
            c1_bounds.1,
            c2_bounds.0,
            c2_bounds.1
        );
    }
}

fn validate_bounds(name: &str, (lo, hi): (f64, f64)) -> Result<()> {
    if !lo.is_finite() || !hi.is_finite() {
        return Err(crate::Error::validation(format!(
            "{name} bounds must be finite"
        )));
    }
    if lo >= hi {
        return Err(crate::Error::validation(format!(
            "{name} lower bound must be less than upper bound"
        )));
    }
    Ok(())
}

/// Write the fitted curve `s·I + b` (smeared if the fit was) as CSV:
/// q, I_exp, I_fit, sigma.
///
/// # Errors
/// I/O failure, or `options` rejected as in [`fit_parameters_with`].
pub(crate) fn write_fit_csv(
    path: &Path,
    exp: &ExpData,
    theory: &Intensity,
    options: &FitOptions,
    result: &FitResult,
) -> Result<()> {
    use std::io::{BufWriter, Write};
    let model = Objective::new(exp, options, &theory.q)?.model(theory)?;
    let file = std::fs::File::create(path).with_path(path)?;
    let mut out = BufWriter::new(file);
    log::info!("Writing fitted curve to {}", path.display());
    writeln!(out, "q,i_exp,i_fit,sigma")?;
    for (((&q, &i_exp), &sigma), &m) in exp.q.iter().zip(&exp.intensity).zip(&exp.sigma).zip(&model)
    {
        let i_fit = result.scale * m + result.background;
        writeln!(out, "{q:.6},{i_exp:.6},{i_fit:.6},{sigma:.6}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_spline_matches_linear_on_linear_data() {
        let xs = vec![0.0, 1.0, 2.0];
        let ys = vec![10.0, 20.0, 30.0];
        let spline = CubicSpline::new(&xs, &ys);
        assert_eq!(spline.eval(&xs, -1.0), 10.0);
        assert_eq!(spline.eval(&xs, 3.0), 30.0);
        assert_eq!(spline.eval(&xs, 0.5), 15.0);
        assert_eq!(spline.eval(&xs, 1.5), 25.0);
    }

    #[test]
    fn load_lyzexp() {
        let exp = ExpData::from_file(std::path::Path::new("tests/lysozyme/lyzexp.dat")).unwrap();
        assert!(exp.q.len() > 100);
        assert!(exp.q[0] > 0.0);
        assert!(exp.intensity[0] > 0.0);
        assert!(exp.sigma[0] > 0.0);
    }

    #[test]
    fn nelder_mead_initial_simplex_respects_custom_bounds() {
        let simplex = initial_simplex((2.0, 3.0), (0.2, 0.4));

        for &(c1, c2) in &simplex {
            assert!((2.0..=3.0).contains(&c1));
            assert!((0.2..=0.4).contains(&c2));
        }
        assert_ne!(simplex[0], simplex[1]);
        assert_ne!(simplex[0], simplex[2]);
    }

    #[test]
    fn nelder_mead_rejects_invalid_bounds() {
        let exp =
            ExpData::from_arrays(vec![0.0, 1.0, 2.0], vec![1.0, 1.25, 0.4], Vec::new()).unwrap();
        let err = fit_parameters_with_bounds(
            &exp,
            |c1, c2| Intensity {
                q: vec![0.0, 1.0, 2.0],
                total: vec![1.0, c1, 10.0 * c2],
                contributions: None,
                ..Default::default()
            },
            (2.0, 0.5),
            DEFAULT_C2_BOUNDS,
        )
        .unwrap_err();

        assert!(err.to_string().contains("lower bound"));
    }

    #[test]
    fn grid_fit_finds_sampled_minimum() {
        let exp =
            ExpData::from_arrays(vec![0.0, 1.0, 2.0], vec![1.0, 1.25, 0.4], Vec::new()).unwrap();
        let fit = fit_parameters_grid(
            &exp,
            |c1, c2| Intensity {
                q: vec![0.0, 1.0, 2.0],
                total: vec![1.0, c1, 10.0 * c2],
                contributions: None,
                ..Default::default()
            },
            7,
            6,
        )
        .unwrap();

        assert!((fit.volume_scale - 1.25).abs() < 1e-12);
        assert!((fit.contrast_density - 0.04).abs() < 1e-12);
        assert!(fit.chi2 < 1e-24);
    }

    #[test]
    fn grid_fit_rejects_degenerate_axes() {
        let exp =
            ExpData::from_arrays(vec![0.0, 1.0, 2.0], vec![1.0, 1.25, 0.4], Vec::new()).unwrap();
        let err = fit_parameters_grid(
            &exp,
            |c1, c2| Intensity {
                q: vec![0.0, 1.0, 2.0],
                total: vec![1.0, c1, 10.0 * c2],
                contributions: None,
                ..Default::default()
            },
            1,
            6,
        )
        .unwrap_err();

        assert!(err.to_string().contains("at least 2 points"));
    }

    #[test]
    fn grid_fit_accepts_custom_c2_bounds() {
        let exp =
            ExpData::from_arrays(vec![0.0, 1.0, 2.0], vec![1.0, 1.25, 12.0], Vec::new()).unwrap();
        let fit = fit_parameters_grid_with_bounds(
            &exp,
            |c1, c2| Intensity {
                q: vec![0.0, 1.0, 2.0],
                total: vec![1.0, c1, 10.0 * c2],
                contributions: None,
                ..Default::default()
            },
            7,
            6,
            (0.5, 2.0),
            (0.0, 2.0),
        )
        .unwrap();

        assert!((fit.volume_scale - 1.25).abs() < 1e-12);
        assert!((fit.contrast_density - 1.2).abs() < 1e-12);
        assert!(fit.chi2 < 1e-24);
    }

    #[test]
    fn grid_fit_rejects_invalid_bounds() {
        let exp =
            ExpData::from_arrays(vec![0.0, 1.0, 2.0], vec![1.0, 1.25, 12.0], Vec::new()).unwrap();
        let err = fit_parameters_grid_with_bounds(
            &exp,
            |c1, c2| Intensity {
                q: vec![0.0, 1.0, 2.0],
                total: vec![1.0, c1, 10.0 * c2],
                contributions: None,
                ..Default::default()
            },
            7,
            6,
            (0.5, 2.0),
            (2.0, 0.0),
        )
        .unwrap_err();

        assert!(err.to_string().contains("lower bound"));
    }

    /// Smooth decaying curve on a fine grid, shaped by (c1, c2).
    fn model(c1: f64, c2: f64, qmax: f64) -> Intensity {
        let q: Vec<f64> = (0..401).map(|i| qmax * i as f64 / 400.0).collect();
        let total = q
            .iter()
            .map(|&q| (-(c1 * 20.0) * q * q).exp() + c2 * (1.0 + 10.0 * q * q).recip())
            .collect();
        Intensity {
            q,
            total,
            contributions: None,
            ..Default::default()
        }
    }

    fn synthetic(scale: f64, background: f64, c1: f64, c2: f64) -> ExpData {
        let th = model(c1, c2, 0.5);
        let spline = CubicSpline::new(&th.q, &th.total);
        let q: Vec<f64> = (1..60).map(|i| 0.005 * i as f64).collect();
        let y = q
            .iter()
            .map(|&q| scale * spline.eval(&th.q, q) + background)
            .collect();
        let sigma = q.iter().map(|&q| 0.01 + 0.05 * q).collect();
        ExpData::from_arrays(q, y, sigma).unwrap()
    }

    // Invariant I6 (fit side): default options reproduce the reference χ².
    #[test]
    fn default_objective_matches_legacy_chi2_bitwise() {
        let exp = ExpData::from_file(std::path::Path::new("tests/lysozyme/lyzexp.dat")).unwrap();
        let th = model(1.1, 0.04, 0.6);
        let objective = Objective::new(&exp, &FitOptions::default(), &th.q).unwrap();
        let score = objective.score(&th).unwrap();
        assert_eq!(score.chi2.to_bits(), chi2_per_point(&th, &exp).to_bits());
        assert_eq!(score.background, 0.0);
    }

    #[test]
    fn background_is_recovered() {
        let exp = synthetic(2.0, 0.3, 1.2, 0.05);
        let options = FitOptions {
            background: true,
            ..FitOptions::default()
        };
        let fit = fit_parameters_with(&exp, |c1, c2| model(c1, c2, 0.5), &options).unwrap();
        assert!((fit.scale - 2.0).abs() < 1e-3, "{fit:?}");
        assert!((fit.background - 0.3).abs() < 1e-3, "{fit:?}");
        assert!((fit.volume_scale - 1.2).abs() < 1e-3, "{fit:?}");
        assert!(fit.chi2 < 1e-6, "{fit:?}");
    }

    #[test]
    fn without_background_offset_data_fit_worse() {
        let exp = synthetic(2.0, 0.3, 1.2, 0.05);
        let plain = fit_parameters(&exp, |c1, c2| model(c1, c2, 0.5)).unwrap();
        assert_eq!(plain.background, 0.0);
        assert!(plain.chi2 > 1.0, "{plain:?}");
    }

    // Invariant I8: a zero theory has no positive scale.
    #[test]
    fn zero_theory_is_rejected() {
        let exp = synthetic(1.0, 0.0, 1.0, 0.03);
        let zero = |_: f64, _: f64| Intensity {
            q: vec![0.0, 0.5],
            total: vec![0.0, 0.0],
            ..Default::default()
        };
        let err = fit_parameters(&exp, zero).unwrap_err();
        assert!(err.to_string().contains("scale must be positive"), "{err}");
    }

    // Invariant I8: anti-correlated theory would need s < 0.
    #[test]
    fn negative_scale_is_rejected() {
        let exp = synthetic(1.0, 0.0, 1.0, 0.03);
        let th = model(1.0, 0.03, 0.5);
        let flipped = Intensity {
            total: th.total.iter().map(|y| -y).collect(),
            ..th
        };
        let objective = Objective::new(&exp, &FitOptions::default(), &flipped.q).unwrap();
        assert!(objective.score(&flipped).is_err());
    }

    #[test]
    fn flat_theory_with_background_is_degenerate() {
        let exp = synthetic(1.0, 0.0, 1.0, 0.03);
        let flat = Intensity {
            q: vec![0.0, 0.5],
            total: vec![1.0, 1.0],
            ..Default::default()
        };
        let options = FitOptions {
            background: true,
            ..FitOptions::default()
        };
        let objective = Objective::new(&exp, &options, &flat.q).unwrap();
        let err = objective.score(&flat).unwrap_err();
        assert!(err.to_string().contains("degenerate"), "{err}");
    }

    // Invariant I8: log residuals need positive data and positive s·I + b.
    #[test]
    fn log_residual_requires_positive_data() {
        let mut exp = synthetic(1.0, 0.0, 1.0, 0.03);
        exp.intensity[3] = 0.0;
        let options = FitOptions {
            residual: Residual::Log,
            ..FitOptions::default()
        };
        assert!(Objective::new(&exp, &options, &[0.0, 0.5]).is_err());
    }

    #[test]
    fn log_residual_requires_positive_fit() {
        // Data falling below zero-crossing of s·I + b forces b < 0 enough
        // that the fitted curve goes negative somewhere.
        let q = vec![0.1, 0.2, 0.3, 0.4];
        let exp = ExpData::from_arrays(q, vec![1.0, 1e-6, 1e-6, 1e-6], Vec::new()).unwrap();
        let th = Intensity {
            q: vec![0.0, 0.5],
            total: vec![2.0, 0.0],
            ..Default::default()
        };
        let options = FitOptions {
            residual: Residual::Log,
            background: true,
            ..FitOptions::default()
        };
        let objective = Objective::new(&exp, &options, &th.q).unwrap();
        let err = objective.score(&th).unwrap_err();
        assert!(err.to_string().contains("s·I + b > 0"), "{err}");
    }

    #[test]
    fn log_fit_recovers_parameters() {
        let exp = synthetic(2.0, 0.0, 1.2, 0.05);
        let options = FitOptions {
            residual: Residual::Log,
            ..FitOptions::default()
        };
        let fit = fit_parameters_with(&exp, |c1, c2| model(c1, c2, 0.5), &options).unwrap();
        assert!((fit.volume_scale - 1.2).abs() < 1e-3, "{fit:?}");
        assert!((fit.contrast_density - 0.05).abs() < 1e-3, "{fit:?}");
    }

    #[test]
    fn huber_threshold_must_be_positive() {
        let exp = synthetic(1.0, 0.0, 1.0, 0.03);
        for delta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let options = FitOptions {
                residual: Residual::Huber(delta),
                ..FitOptions::default()
            };
            assert!(
                Objective::new(&exp, &options, &[0.0, 0.5]).is_err(),
                "{delta}"
            );
        }
    }

    #[test]
    fn huber_equals_chi2_inside_threshold_and_damps_outliers() {
        let mut exp = synthetic(1.0, 0.0, 1.0, 0.03);
        let th = model(1.05, 0.03, 0.5);
        let linear = Objective::new(&exp, &FitOptions::default(), &th.q).unwrap();
        let huber_opts = FitOptions {
            residual: Residual::Huber(1e6),
            ..FitOptions::default()
        };
        let huber = Objective::new(&exp, &huber_opts, &th.q).unwrap();
        let (l, h) = (linear.score(&th).unwrap(), huber.score(&th).unwrap());
        assert!((l.chi2 - h.chi2).abs() <= 1e-12 * l.chi2);

        exp.intensity[10] += 100.0;
        let tight = FitOptions {
            residual: Residual::Huber(1.0),
            ..FitOptions::default()
        };
        let l = Objective::new(&exp, &FitOptions::default(), &th.q)
            .unwrap()
            .score(&th)
            .unwrap();
        let h = Objective::new(&exp, &tight, &th.q)
            .unwrap()
            .score(&th)
            .unwrap();
        assert!(h.chi2 < 0.1 * l.chi2, "{} vs {}", h.chi2, l.chi2);
    }

    #[test]
    fn smearing_without_resolution_is_a_usage_error() {
        let exp = synthetic(1.0, 0.0, 1.0, 0.03);
        let options = FitOptions {
            smear: true,
            ..FitOptions::default()
        };
        let err = fit_parameters_with(&exp, |c1, c2| model(c1, c2, 0.5), &options).unwrap_err();
        assert!(err.to_string().contains("σ_q"), "{err}");
    }

    #[test]
    fn smeared_fit_recovers_parameters() {
        let dq = 0.01;
        let truth = model(1.2, 0.05, 0.5);
        let base = synthetic(1.0, 0.0, 1.2, 0.05);
        let sigma_q = vec![dq; base.q.len()];
        let y: Vec<f64> = crate::resolution::smear(&truth, &base.q, &sigma_q)
            .unwrap()
            .iter()
            .map(|y| 3.0 * y)
            .collect();
        let exp = ExpData::from_arrays(base.q.clone(), y, base.sigma.clone())
            .unwrap()
            .with_resolution(sigma_q)
            .unwrap();
        assert!(exp.q_max_smeared() <= 0.5);
        let options = FitOptions {
            smear: true,
            ..FitOptions::default()
        };
        let fit = fit_parameters_with(&exp, |c1, c2| model(c1, c2, 0.5), &options).unwrap();
        assert!((fit.volume_scale - 1.2).abs() < 1e-3, "{fit:?}");
        assert!((fit.scale - 3.0).abs() < 1e-3, "{fit:?}");
    }

    #[test]
    fn grid_search_via_options_matches_wrapper() {
        let exp =
            ExpData::from_arrays(vec![0.0, 1.0, 2.0], vec![1.0, 1.25, 0.4], Vec::new()).unwrap();
        let eval = |c1, c2| Intensity {
            q: vec![0.0, 1.0, 2.0],
            total: vec![1.0, c1, 10.0 * c2],
            contributions: None,
            ..Default::default()
        };
        let options = FitOptions {
            search: Search::Grid {
                c1_points: 7,
                c2_points: 6,
            },
            ..FitOptions::default()
        };
        let a = fit_parameters_with(&exp, eval, &options).unwrap();
        let b = fit_parameters_grid(&exp, eval, 7, 6).unwrap();
        assert_eq!(
            (a.volume_scale, a.contrast_density, a.chi2.to_bits()),
            (b.volume_scale, b.contrast_density, b.chi2.to_bits())
        );
    }

    // Invariant I7: σ_q must be ≥ 0, finite, and match q in length.
    #[test]
    fn with_resolution_validates() {
        let exp = ExpData::from_arrays(vec![0.1, 0.2], vec![1.0, 1.0], Vec::new()).unwrap();
        assert!(exp.resolution().is_none());
        assert!(exp.clone().with_resolution(vec![0.01]).is_err());
        assert!(exp.clone().with_resolution(vec![0.01, -0.01]).is_err());
        assert!(exp.clone().with_resolution(vec![0.01, f64::NAN]).is_err());
        let exp = exp.with_resolution(vec![0.0, 0.01]).unwrap();
        assert_eq!(exp.resolution(), Some(&[0.0, 0.01][..]));
        assert!((exp.q_max_smeared() - 0.23).abs() < 1e-12);
    }

    #[test]
    fn from_file_reads_complete_resolution_column_only() {
        let dir = std::env::temp_dir().join(format!("pripps-fit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let full = dir.join("full.dat");
        std::fs::write(&full, "# q I s dq\n0.1 1 0.1 0.005\n0.2 2 0.1 0.006\n").unwrap();
        let partial = dir.join("partial.dat");
        std::fs::write(&partial, "0.1 1 0.1 0.005\n0.2 2 0.1\n").unwrap();
        let negative = dir.join("negative.dat");
        std::fs::write(&negative, "0.1,1,0.1,0.005\n0.2,2,0.1,-1\n").unwrap();

        let exp = ExpData::from_file(&full).unwrap();
        assert_eq!(exp.resolution(), Some(&[0.005, 0.006][..]));
        assert!(ExpData::from_file(&partial).unwrap().resolution().is_none());
        assert!(
            ExpData::from_file(&negative)
                .unwrap()
                .resolution()
                .is_none()
        );
        assert!(
            ExpData::from_file(std::path::Path::new("tests/lysozyme/lyzexp.dat"))
                .unwrap()
                .resolution()
                .is_none()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
