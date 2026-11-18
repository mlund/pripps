// Copyright 2025 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.
// You may obtain a copy of the license at
//
//     http://www.apache.org/licenses/license-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the license is distributed on an "as is" basis,
// without warranties or conditions of any kind, either express or implied.
// See the license for the specific language governing permissions and
// limitations under the license.

//! Explicit calculation using discrete q vectors

use crate::solvent::SolventConfig;
use crate::{
    Contributions, Error, Intensity, IntensityCalculator, QGrid, Result, Structure, Vector3,
    formfactor::FormFactorMap,
};
use itertools::Itertools;
use num_complex::Complex;
use rayon::prelude::*;
use std::{cmp::Ordering, f64::consts::PI};

/// Reciprocal-space sampling directions (h, k, l).
///
/// The discrete method estimates the orientationally-averaged scattering
/// intensity I(q) by evaluating it along a fixed set of directions. For a
/// periodic box with side lengths L, only wavevectors commensurate with the
/// box contribute, namely the reciprocal-lattice vectors
///
/// ```text
///     q = 2π · p · (h, k, l) / L,    p = 1, 2, …, p_max
/// ```
///
/// Each (h, k, l) below fixes a direction; the integer multiples p (applied in
/// [`DirectTransform::new`]) step outward along it to span the |q| range.
///
/// These are the thirteen low-index directions of the [100], [110] and [111]
/// families. The cube has 26 such directions, but because the scattering
/// density is real, F(−q) = F(q)\* and hence I(q) = I(−q) (Friedel's law).
/// Antipodal pairs are therefore redundant and only one representative of each
/// is kept, leaving thirteen.
const MILLER_INDEX: [Vector3; 13] = [
    Vector3::new(1.0, 0.0, 0.0),
    Vector3::new(0.0, 1.0, 0.0),
    Vector3::new(0.0, 0.0, 1.0),
    Vector3::new(1.0, 1.0, 0.0),
    Vector3::new(0.0, 1.0, 1.0),
    Vector3::new(1.0, 0.0, 1.0),
    Vector3::new(-1.0, 1.0, 0.0),
    Vector3::new(-1.0, 0.0, 1.0),
    Vector3::new(0.0, -1.0, 1.0),
    Vector3::new(1.0, 1.0, 1.0),
    Vector3::new(-1.0, 1.0, 1.0),
    Vector3::new(1.0, -1.0, 1.0),
    Vector3::new(1.0, 1.0, -1.0),
];

/// Calculate I(q) using discrete q vectors
///
/// References:
///
/// - http://doi.org/d8zgw5
/// - http://doi.org/10.1063/1.449987
#[derive(Debug)]
pub(crate) struct DirectTransform {
    grid: QGrid,
    /// The grid's q-vectors times the box; divided by the box sides per frame.
    directions: Vec<Vector3>,
    /// The same vectors as integer lattice indices, for phase tables.
    indices: Vec<[i32; 3]>,
    /// Form factors for each atom kind
    formfactors: FormFactorMap,
    /// Optional solvent correction
    solvent: Option<SolventConfig>,
    /// When set, the box is split into this many contiguous, equal-size
    /// molecules so the per-molecule self term `Σ_m|F_m|²` is accumulated
    /// alongside `I_box = |Σ_m F_m|²` (see [`Intensity::self_term`]).
    num_molecules: Option<usize>,
}

/// e^{i2πn·x_a/L_a} for n = 0..=n_max, per atom and axis; negative n by
/// conjugation. A q-vector's phase is then three table lookups and two
/// complex products instead of a sin and cos, which pays when the atoms are
/// few (mass centres) and the q-vectors many (lattice grids).
struct PhaseTable {
    stride: usize,
    /// Atom-major, `stride` powers per atom.
    powers: [Vec<Complex<f64>>; 3],
}

/// Table entries (16 bytes each) beyond which sin/cos is used instead.
const MAX_PHASE_ENTRIES: usize = 1 << 20;

impl PhaseTable {
    fn new_if_small(pos: &[Vector3], box_sides: &Vector3, indices: &[[i32; 3]]) -> Option<Self> {
        let n_max = indices.iter().flatten().map(|n| n.unsigned_abs()).max()? as usize;
        let stride = n_max + 1;
        if pos.len() * stride * 3 > MAX_PHASE_ENTRIES {
            return None;
        }
        let powers = [0, 1, 2].map(|axis| {
            pos.iter()
                .flat_map(|r| {
                    let step = Complex::from_polar(1.0, 2.0 * PI * r[axis] / box_sides[axis]);
                    std::iter::successors(Some(Complex::new(1.0, 0.0)), move |p| Some(p * step))
                        .take(stride)
                })
                .collect()
        });
        Some(Self { stride, powers })
    }

    fn phase(&self, atom: usize, axis: usize, n: i32) -> Complex<f64> {
        let p = self.powers[axis][atom * self.stride + n.unsigned_abs() as usize];
        if n < 0 { p.conj() } else { p }
    }

    /// Σ f_j e^{iq·r_j} over the atoms from `first` on.
    fn amplitude(&self, first: usize, form_factors: &[f64], n: [i32; 3]) -> Complex<f64> {
        form_factors
            .iter()
            .enumerate()
            .map(|(j, &f)| {
                let atom = first + j;
                f * self.phase(atom, 0, n[0])
                    * self.phase(atom, 1, n[1])
                    * self.phase(atom, 2, n[2])
            })
            .sum()
    }
}

/// Complex amplitude A(q) = Σ f_i · exp(i·q·r_i) for a set of
/// scatterers at given positions with given form factor values.
fn complex_amplitude(q: &Vector3, positions: &[Vector3], form_factors: &[f64]) -> Complex<f64> {
    let (re, im) = positions
        .iter()
        .zip(form_factors)
        .fold((0.0, 0.0), |(re, im), (r, &f)| {
            let qr = q.dot(r);
            (re + f * qr.cos(), im + f * qr.sin())
        });
    Complex::new(re, im)
}

impl IntensityCalculator for DirectTransform {
    fn calc_intensities(&self, structure: &Structure) -> Result<Intensity> {
        let box_sides = structure.box_sides.ok_or_else(|| {
            Error::usage("direct Fourier transform requires box side lengths on the structure")
        })?;

        match self.solvent.as_ref().filter(|cfg| cfg.is_active()) {
            None => self.vacuum_intensities(structure, &box_sides),
            Some(cfg) => self.solvent_intensities(structure, &box_sides, cfg),
        }
    }
}

impl DirectTransform {
    pub(crate) fn new(
        formfactors: FormFactorMap,
        p_max: usize,
        solvent: Option<SolventConfig>,
    ) -> Self {
        let mut transform = Self::from_grid(formfactors, QGrid::miller(p_max));
        transform.solvent = solvent;
        transform
    }

    /// Vacuum only: the solvent model groups by exact |q| (Miller grids).
    pub(crate) fn from_grid(formfactors: FormFactorMap, grid: QGrid) -> Self {
        let indices = grid.indices();
        let directions = to_directions(&indices);
        log::info!("Generated {} q-vectors", directions.len());
        Self {
            grid,
            formfactors,
            directions,
            indices,
            solvent: None,
            num_molecules: None,
        }
    }

    /// Split the box into `n` contiguous equal-size molecules so each
    /// calculation also emits the self term `Σ_m|F_m|²` in
    /// [`Intensity::self_term`] (for the effective structure factor).
    pub(crate) fn with_num_molecules(mut self, n: usize) -> Self {
        self.num_molecules = Some(n);
        self
    }

    fn vacuum_intensities(&self, structure: &Structure, box_sides: &Vector3) -> Result<Intensity> {
        // One path for both modes: `n = 1` is the whole box, so the per-molecule
        // sum collapses to the plain box amplitude and the extra self term is
        // dropped below. Commensurate q-vectors make `|Σ_m F_m|²` and `Σ_m|F_m|²`
        // PBC-invariant, so the molecule positions never need unwrapping.
        let phases = PhaseTable::new_if_small(&structure.pos, box_sides, &self.indices);
        let rows = self.vacuum_rows(structure, box_sides, phases.as_ref())?;
        let grouped = self.grid.group(rows);

        Ok(Intensity {
            q: grouped.iter().map(|g| g.0).collect(),
            total: grouped.iter().map(|g| g.1[0]).collect(),
            // The self term is only meaningful (and only output) when the box
            // was split into molecules; for the whole box it equals `total`.
            self_term: self
                .num_molecules
                .map(|_| grouped.iter().map(|g| g.1[1]).collect()),
            ..Default::default()
        })
    }

    /// (|q|, [|Σ_m F_m|², Σ_m |F_m|²]) per q-vector.
    fn vacuum_rows(
        &self,
        structure: &Structure,
        box_sides: &Vector3,
        phases: Option<&PhaseTable>,
    ) -> Result<Vec<(f64, [f64; 2])>> {
        let n = self.num_molecules.unwrap_or(1);
        let m = (structure.pos.len() / n).max(1);
        self.directions
            .par_iter()
            .zip(&self.indices)
            .map(|(dir, &index)| {
                let q = dir.component_div(box_sides);
                let ff = eval_atom_form_factors(q.norm(), &structure.ids, &self.formfactors)?;
                let mut a = Complex::new(0.0, 0.0);
                let mut self_term = 0.0;
                for (mol, (pos, ff)) in structure.pos.chunks(m).zip(ff.chunks(m)).enumerate() {
                    let f_m = match phases {
                        Some(table) => table.amplitude(mol * m, ff, index),
                        None => complex_amplitude(&q, pos, ff),
                    };
                    a += f_m;
                    self_term += f_m.norm_sqr();
                }
                Ok((q.norm(), [a.norm_sqr(), self_term]))
            })
            .collect()
    }

    fn solvent_intensities(
        &self,
        structure: &Structure,
        box_sides: &Vector3,
        cfg: &SolventConfig,
    ) -> Result<Intensity> {
        let model = build_model(
            &self.formfactors,
            &self.directions,
            structure,
            box_sides,
            cfg,
        )?;
        Ok(model.intensity(
            cfg.excluded.volume_scale(),
            cfg.hydration.contrast_density(),
        ))
    }
}

pub(crate) fn directions(p_max: usize) -> Vec<Vector3> {
    to_directions(&miller_indices(p_max))
}

/// p·(h, k, l) for the 13 Miller directions and p = 1..=p_max.
pub(crate) fn miller_indices(p_max: usize) -> Vec<[i32; 3]> {
    MILLER_INDEX
        .iter()
        .flat_map(|dir| {
            (1..=p_max as i32).map(move |p| [dir.x, dir.y, dir.z].map(|c| p * c as i32))
        })
        .collect()
}

/// 2π·n, the q-vectors times the box sides.
pub(crate) fn to_directions(indices: &[[i32; 3]]) -> Vec<Vector3> {
    indices
        .iter()
        .map(|n| 2.0 * PI * Vector3::new(n[0].into(), n[1].into(), n[2].into()))
        .collect()
}

/// Precompute the atomic, excluded-volume, and hydration amplitudes
/// for every explicit q-vector. The cached q-vector rows are combined
/// and only then averaged by q magnitude, matching the one-shot
/// [`DirectTransform`] path.
pub(crate) fn build_model(
    formfactors: &FormFactorMap,
    directions: &[Vector3],
    structure: &Structure,
    box_sides: &Vector3,
    cfg: &SolventConfig,
) -> Result<DirectModel> {
    let excluded_dummies =
        cfg.excluded
            .unit_scale_dummies(structure, formfactors, cfg.bulk_electron_density)?;
    let excluded_deriv_dummies = cfg.excluded.unit_scale_derivative_dummies(
        structure,
        formfactors,
        cfg.bulk_electron_density,
    )?;
    let hydration_dummies = cfg.hydration.dummies(structure, formfactors)?;

    let rows = directions
        .par_iter()
        .map(|dir| dir.component_div(box_sides))
        .map(|q| {
            let qnorm = q.norm();

            let atom_ff = eval_atom_form_factors(qnorm, &structure.ids, formfactors)?;
            let atoms = complex_amplitude(&q, &structure.pos, &atom_ff);

            let mut excluded_ff = Vec::new();
            excluded_dummies.form_factors_at(qnorm, &mut excluded_ff)?;
            let excluded = complex_amplitude(&q, excluded_dummies.positions(), &excluded_ff);

            let excluded_deriv = match &excluded_deriv_dummies {
                Some(dummies) => {
                    let mut deriv_ff = Vec::new();
                    dummies.form_factors_at(qnorm, &mut deriv_ff)?;
                    complex_amplitude(&q, dummies.positions(), &deriv_ff)
                }
                None => Complex::new(0.0, 0.0),
            };

            let mut hydration_ff = Vec::new();
            hydration_dummies.form_factors_at(qnorm, &mut hydration_ff)?;
            let hydration = complex_amplitude(&q, hydration_dummies.positions(), &hydration_ff);

            Ok(DirectTerms {
                qnorm,
                atoms,
                excluded,
                excluded_deriv,
                hydration,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let q_values = unique_q_values(&rows);
    Ok(DirectModel { q_values, rows })
}

/// Cached explicit-transform state for solvent fitting.
pub struct DirectModel {
    q_values: Vec<f64>,
    rows: Vec<DirectTerms>,
}

impl DirectModel {
    /// Compute `I(q)` for the given solvent fit knobs.
    pub fn intensity(&self, volume_scale: f64, contrast_density: f64) -> Intensity {
        let (f0, f1) = crate::solvent::taylor_coefficients(volume_scale);
        let table = self
            .rows
            .iter()
            .map(|row| {
                let total = (row.atoms - (f0 * row.excluded + f1 * row.excluded_deriv)
                    + contrast_density * row.hydration)
                    .norm_sqr();
                (
                    row.qnorm,
                    total,
                    row.atoms.norm_sqr(),
                    row.excluded.norm_sqr(),
                    row.hydration.norm_sqr(),
                )
            })
            .collect();

        intensity_from_5col(table)
    }

    /// The q grid the fit was prepared over after duplicate q-norms are averaged.
    pub fn q_values(&self) -> &[f64] {
        &self.q_values
    }
}

#[derive(Debug, Clone, Copy)]
struct DirectTerms {
    qnorm: f64,
    atoms: Complex<f64>,
    excluded: Complex<f64>,
    /// First-order Taylor derivative (`C1`) amplitude of the excluded
    /// volume; `0` when the variant has no analytic width correction.
    excluded_deriv: Complex<f64>,
    hydration: Complex<f64>,
}

/// Evaluate form factors for each atom at a given q.
fn eval_atom_form_factors(
    q: f64,
    atom_ids: &[usize],
    formfactors: &FormFactorMap,
) -> Result<Vec<f64>> {
    let per_kind: Vec<f64> = formfactors
        .form_factors()
        .map(|ff| ff.eval(q))
        .try_collect()?;
    Ok(atom_ids.iter().map(|&id| per_kind[id]).collect())
}

/// Bin a q-magnitude for grouping duplicate q-values (q-vectors of the same
/// length along different Miller directions). The single rounding tolerance
/// used by every `average_*` helper here.
fn q_bin(q: f64) -> i64 {
    (q * 1e6).round() as i64
}

/// Merge duplicate q-values by averaging a fixed-width row of accumulated
/// columns, sorted by q. Used for the per-molecule (I_box, self) pair on both
/// the CPU and GPU direct paths.
pub(crate) fn average_by_qnorm<const C: usize>(rows: Vec<(f64, [f64; C])>) -> Vec<(f64, [f64; C])> {
    let mut out: Vec<(f64, [f64; C])> = rows
        .into_iter()
        .into_group_map_by(|(qn, _)| q_bin(*qn))
        .into_values()
        .map(|group| {
            let len = group.len() as f64;
            let mut acc = [0.0; C];
            for (_, v) in &group {
                for (a, &x) in acc.iter_mut().zip(v) {
                    *a += x;
                }
            }
            acc.iter_mut().for_each(|a| *a /= len);
            (group[0].0, acc)
        })
        .collect();
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    out
}

/// Merge duplicate q-values by averaging, for 2-column data. Thin wrapper over
/// [`average_by_qnorm`] so the grouping/binning/sort lives in one place.
pub(crate) fn average_duplicates(data: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    average_by_qnorm(data.into_iter().map(|(q, y)| (q, [y])).collect())
        .into_iter()
        .map(|(q, [y])| (q, y))
        .collect()
}

fn intensity_from_5col(table: Vec<(f64, f64, f64, f64, f64)>) -> Intensity {
    // Average the four data columns by q-magnitude (sorted) in one place.
    let grouped = average_by_qnorm(
        table
            .into_iter()
            .map(|(q, t, a, e, h)| (q, [t, a, e, h]))
            .collect(),
    );

    let mut q = Vec::with_capacity(grouped.len());
    let mut total = Vec::with_capacity(grouped.len());
    let mut atoms = Vec::with_capacity(grouped.len());
    let mut excluded = Vec::with_capacity(grouped.len());
    let mut hydration = Vec::with_capacity(grouped.len());
    for (qi, [t, a, e, h]) in grouped {
        q.push(qi);
        total.push(t);
        atoms.push(a);
        excluded.push(e);
        hydration.push(h);
    }

    Intensity {
        q,
        total,
        contributions: Some(Contributions {
            atoms,
            excluded,
            hydration,
        }),
        ..Default::default()
    }
}

fn unique_q_values(rows: &[DirectTerms]) -> Vec<f64> {
    average_duplicates(rows.iter().map(|row| (row.qnorm, 0.0)).collect())
        .into_iter()
        .map(|(q, _)| q)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_average_duplicates() {
        let v = vec![(1.0, 1.0), (3.0, 0.1), (2.0, 3.0), (2.0, 4.0), (1.0, 2.0)];
        let result = average_duplicates(v);
        assert_eq!(result, vec![(1.0, 1.5), (2.0, 3.5), (3.0, 0.1)]);
    }

    /// The phase table must reproduce sin/cos, including negative indices
    /// and molecules that start mid-table.
    #[test]
    fn phase_table_matches_sin_cos() {
        let yaml = "X: { formfactor: !Constant 1.0 }\nY: { formfactor: !Constant 0.5 }\n";
        let formfactors = crate::formfactor::formfactors_from_yaml_str(yaml).unwrap();
        let l = 37.0;
        let grid = QGrid::lattice([l; 3], 0.9, 40).unwrap();
        let transform = DirectTransform::from_grid(formfactors, grid).with_num_molecules(4);
        let structure = Structure {
            pos: (0..12)
                .map(|i| {
                    let t = i as f64;
                    Vector3::new((7.3 * t) % l - 5.0, (3.1 * t * t) % l, (11.7 * t + 2.0) % l)
                })
                .collect(),
            ids: (0..12).map(|i| i % 2).collect(),
            box_sides: Some(Vector3::from([l; 3])),
        };
        let box_sides = Vector3::from([l; 3]);
        let table = PhaseTable::new_if_small(&structure.pos, &box_sides, &transform.indices);
        assert!(table.is_some());
        let fast = transform
            .vacuum_rows(&structure, &box_sides, table.as_ref())
            .unwrap();
        let slow = transform.vacuum_rows(&structure, &box_sides, None).unwrap();
        for ((_, a), (_, b)) in fast.iter().zip(&slow) {
            for (x, y) in a.iter().zip(b) {
                approx::assert_relative_eq!(x, y, max_relative = 1e-10, epsilon = 1e-10);
            }
        }
    }
}
