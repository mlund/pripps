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

use crate::debye::sinc;
use crate::error::IoResultExt;
use crate::{AtomKind, Error, Result};
use itertools::Itertools;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering,
    collections::BTreeMap,
    fs::File,
    ops::Add,
    path::{Path, PathBuf},
};

/// A flat table pairing each [`AtomKind`] with its runtime [`FormFactor`],
/// stored in atom-kind id order. Lookups by id are `O(1)` vector indexes.
//
// Vec rather than `BTreeMap<AtomKind, FormFactor>`: every consumer
// iterates or indexes by id, and id *is* the entry's position, so a
// map adds lookup ceremony for no benefit. Keeping the type a
// newtype (rather than a bare `Vec`) lets Phase 2b+ add invariants
// without churning call sites.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FormFactorMap {
    entries: Vec<FormFactorEntry>,
}

#[derive(Debug, Clone, PartialEq)]
struct FormFactorEntry {
    kind: AtomKind,
    formfactor: FormFactor,
    excluded_solvent: Option<FormFactor>,
}

impl FormFactorMap {
    /// Number of atom-kind entries in the table.
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` if the table contains no entries. Test-only helper.
    #[cfg(test)]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over `(atom kind, form factor)` pairs in atom-kind id order.
    pub fn iter(&self) -> impl Iterator<Item = (&AtomKind, &FormFactor)> {
        self.entries
            .iter()
            .map(|entry| (&entry.kind, &entry.formfactor))
    }

    /// Atom kind at id `id`. Panics on out-of-range id.
    pub(crate) fn kind(&self, id: usize) -> &AtomKind {
        &self.entries[id].kind
    }

    /// Iterate over the atom kinds in id order.
    pub(crate) fn kinds(&self) -> impl Iterator<Item = &AtomKind> {
        self.entries.iter().map(|entry| &entry.kind)
    }

    /// Iterate over the form factors in id order.
    pub(crate) fn form_factors(&self) -> impl Iterator<Item = &FormFactor> {
        self.entries.iter().map(|entry| &entry.formfactor)
    }

    /// Linear-search the table for the kind named `name` and return
    /// a borrow of its form factor. Used by the solvent generators
    /// (SASA, Phase 2c/2d) to look up role-specific kinds like
    /// `H2O` without exposing the underlying storage.
    pub(crate) fn form_factor_by_name(&self, name: &str) -> Option<&FormFactor> {
        self.entries
            .iter()
            .find(|entry| entry.kind.name() == name)
            .map(|entry| &entry.formfactor)
    }

    /// Excluded-solvent form factor for the kind at id `id`, if one was
    /// defined. Panics on out-of-range id.
    pub(crate) fn excluded_solvent(&self, id: usize) -> Option<&FormFactor> {
        self.entries[id].excluded_solvent.as_ref()
    }

    /// Build a table from `(kind, form factor)` pairs with no excluded-solvent
    /// form factors. Test-only convenience over
    /// [`from_entries_with_excluded`](Self::from_entries_with_excluded).
    #[cfg(test)]
    pub(crate) fn from_entries(entries: Vec<(AtomKind, FormFactor)>) -> Self {
        Self::from_entries_with_excluded(
            entries
                .into_iter()
                .map(|(kind, formfactor)| (kind, formfactor, None))
                .collect(),
        )
    }

    /// Build a table from `(kind, form factor, optional excluded-solvent
    /// form factor)` triples, preserving their order as the atom-kind ids.
    pub(crate) fn from_entries_with_excluded(
        entries: Vec<(AtomKind, FormFactor, Option<FormFactor>)>,
    ) -> Self {
        Self {
            entries: entries
                .into_iter()
                .map(|(kind, formfactor, excluded_solvent)| FormFactorEntry {
                    kind,
                    formfactor,
                    excluded_solvent,
                })
                .collect(),
        }
    }
}

/// Runtime form factor model, 𝐹(𝑞).
///
/// Always directly usable: every variant can be evaluated on a valid q. The
/// declarative variants (`Alias`, `United`, `Linear`) only exist on
/// [`FormFactorSpec`] and are flattened into one of the four variants below
/// by [`read_formfactors`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum FormFactor {
    /// 𝐹(𝑞) = 𝑐
    Constant(f64),
    /// 𝐹(𝑞) = 𝑎 + 𝑏𝑞 + 𝑐𝑞² + … valid within an inclusive q range
    Polynomial { qrange: (f64, f64), coeff: Vec<f64> },
    /// Interpolated 𝐹(𝑞) from a list of (𝑞, 𝐹) pairs
    Table(Vec<(f64, f64)>),
    /// Multi-exponential, 𝐹(𝑞) = 𝑐 + ∑ 𝑎ᵢ exp(−𝑏ᵢ𝑞²), valid within an inclusive q range
    Gaussian {
        qrange: (f64, f64),
        ab: Vec<(f64, f64)>,
        c: f64,
    },
    /// 𝐹(𝑞) = 𝑎 · exp(−𝑏𝑞²). Const-constructible, no heap
    /// allocation. Used by the Fraser excluded-volume dummies where
    /// each atom gets its own single-term Gaussian sized by its
    /// displaced volume.
    SingleGaussian { a: f64, b: f64 },
    /// 𝐹(𝑞) = 𝑎 · 𝑞² · exp(−𝑏𝑞²). The `q²`-weighted sibling of
    /// [`SingleGaussian`](Self::SingleGaussian). This is the derivative
    /// (`C1`) basis of the first-order Taylor expansion of the Fraser
    /// excluded-volume dummy in the volume scale `c1`: with
    /// `C0 = a₀·exp(−bq²)` the exact dummy expands as
    /// `c1·C0 − (2/3)c1(c1−1)·C1`, where `C1 = a₀·b·q²·exp(−bq²)`.
    /// Only ever built internally (never parsed from YAML).
    SingleGaussianQ2 { a: f64, b: f64 },
}

impl FormFactor {
    /// Build a single-Gaussian form factor. Convenience constructor
    /// for dummy atoms (see [`crate::ExcludedVolume::Fraser`]).
    pub const fn single_gaussian(a: f64, b: f64) -> Self {
        Self::SingleGaussian { a, b }
    }

    /// Build a `q²`-weighted single-Gaussian form factor,
    /// `F(q) = a·q²·exp(−b q²)`. Convenience constructor for the
    /// first-order Taylor derivative (`C1`) dummies (see
    /// [`crate::ExcludedVolume::Fraser`]).
    pub const fn single_gaussian_q2(a: f64, b: f64) -> Self {
        Self::SingleGaussianQ2 { a, b }
    }

    /// Inclusive `(qmin, qmax)` range over which `F(q)` is valid. `Constant`
    /// and `SingleGaussian` are valid for all `q ≥ 0`; `Table` uses the first
    /// and last tabulated q.
    pub fn qrange(&self) -> (f64, f64) {
        use FormFactor::*;
        match self {
            Constant(_) | SingleGaussian { .. } | SingleGaussianQ2 { .. } => (0.0, f64::INFINITY),
            Gaussian { qrange, .. } => *qrange,
            Polynomial { qrange, .. } => *qrange,
            Table(table) => (table[0].0, table[table.len() - 1].0),
        }
    }

    /// Tabulate `F(q)` at the given q values. Errors if any q is out of range.
    pub fn to_table(&self, qvalues: impl IntoIterator<Item = f64>) -> Result<Vec<(f64, f64)>> {
        qvalues
            .into_iter()
            .map(|q| self.eval(q).map(|f| (q, f)))
            .try_collect()
    }

    /// Evaluate `F(q)` at scattering vector `q`. Errors with
    /// [`Error::QOutOfRange`] if `q` is outside the [`qrange`](Self::qrange).
    pub fn eval(&self, q: f64) -> Result<f64> {
        use FormFactor::*;
        let (lo, hi) = self.qrange();
        if !(lo..=hi).contains(&q) {
            return Err(Error::QOutOfRange { q, lo, hi });
        }
        Ok(match self {
            Constant(c) => *c,
            SingleGaussian { a, b } => a * (-b * q * q).exp(),
            SingleGaussianQ2 { a, b } => a * q * q * (-b * q * q).exp(),
            Gaussian { ab, c, .. } => eval_gaussian(q, ab, *c),
            Polynomial { coeff, .. } => eval_polynomium(coeff, q),
            Table(table) => interpolate(table, q),
        })
    }
}

/// Declarative form-factor specification as read from YAML.
///
/// Contains the four runtime variants plus three symbolic ones (`Alias`,
/// `United`, `Linear`) that reference other entries in the spec map by name.
/// Resolved into a [`FormFactor`] by [`read_formfactors`]; never seen by the
/// scattering calculators or by library consumers.
#[derive(Debug, Clone, Deserialize, PartialEq)]
enum FormFactorSpec {
    Constant(f64),
    Polynomial {
        qrange: (f64, f64),
        coeff: Vec<f64>,
    },
    Table(Vec<(f64, f64)>),
    Gaussian {
        qrange: (f64, f64),
        ab: Vec<(f64, f64)>,
        c: f64,
    },
    /// Refers by name to another entry in the spec map; replaced with a clone
    /// of that entry during resolution.
    Alias(String),
    /// United atom: a central site flanked by orbiters with distance offsets.
    /// 𝐹′(𝑞) = 𝐹(𝑞) + ∑ 𝑤ᵢ⋅𝐹ᵢ(𝑞)⋅sinc(𝑞𝑟ᵢ). Resolved to a `Table`.
    United {
        center: String,
        orbit: Vec<(String, f64, Option<f64>)>,
    },
    /// Linear combination, 𝐹(𝑞) = ∑ 𝑤ᵢ⋅𝐹ᵢ(𝑞). Resolved to a `Table`.
    Linear(Vec<(String, f64)>),
}

impl FormFactorSpec {
    /// Symbolic variants return `(0, ∞)` — the resolver passes rely on this to
    /// skip range filtering for not-yet-flattened entries, not as a correctness
    /// claim.
    fn qrange(&self) -> (f64, f64) {
        use FormFactorSpec::*;
        match self {
            Constant(_) => (0.0, f64::INFINITY),
            Gaussian { qrange, .. } => *qrange,
            Polynomial { qrange, .. } => *qrange,
            Table(table) => (table[0].0, table[table.len() - 1].0),
            Alias(_) | United { .. } | Linear(_) => (0.0, f64::INFINITY),
        }
    }

    /// Bails on unresolved symbolic variants. Only called from the resolver
    /// passes, after the relevant pass has flattened its own variant.
    fn eval(&self, q: f64) -> Result<f64> {
        use FormFactorSpec::*;
        let (lo, hi) = self.qrange();
        if !(lo..=hi).contains(&q) {
            return Err(Error::QOutOfRange { q, lo, hi });
        }
        Ok(match self {
            Constant(c) => *c,
            Gaussian { ab, c, .. } => eval_gaussian(q, ab, *c),
            Polynomial { coeff, .. } => eval_polynomium(coeff, q),
            Table(table) => interpolate(table, q),
            Alias(name) => {
                return Err(Error::internal(format!(
                    "unexpected alias form factor '{name}'"
                )));
            }
            Linear(_) => return Err(Error::internal("unexpected linear form factor")),
            United { center, .. } => {
                return Err(Error::internal(format!(
                    "unexpected united form factor '{center}'"
                )));
            }
        })
    }
}

impl TryFrom<FormFactorSpec> for FormFactor {
    type Error = Error;

    fn try_from(spec: FormFactorSpec) -> Result<Self> {
        use FormFactorSpec as S;
        Ok(match spec {
            S::Constant(c) => Self::Constant(c),
            S::Polynomial { qrange, coeff } => Self::Polynomial { qrange, coeff },
            S::Table(t) => Self::Table(t),
            S::Gaussian { qrange, ab, c } => Self::Gaussian { qrange, ab, c },
            S::Alias(name) => {
                return Err(Error::internal(format!(
                    "unresolved alias '{name}' reached conversion boundary"
                )));
            }
            S::United { center, .. } => {
                return Err(Error::internal(format!(
                    "unresolved united '{center}' reached conversion boundary"
                )));
            }
            S::Linear(_) => {
                return Err(Error::internal(
                    "unresolved linear form factor reached conversion boundary",
                ));
            }
        })
    }
}

/// Atom specification as read from YAML.
#[derive(Debug, Clone, Deserialize, PartialEq)]
struct AtomSpec {
    /// Radius of the atom in Å.
    radius: Option<f64>,
    /// Displaced solvent volume in Å³.
    displaced_volume: Option<f64>,
    /// Form factor for the atom.
    #[serde(alias = "ff")]
    formfactor: FormFactorSpec,
    /// Optional excluded-solvent form factor used by
    /// `ExcludedVolume::PerKind`.
    excluded_solvent: Option<FormFactorSpec>,
}

#[derive(Copy, Clone)]
enum SpecRole {
    FormFactor,
    ExcludedSolvent,
}

impl AtomSpec {
    fn spec(&self, role: SpecRole) -> Option<&FormFactorSpec> {
        match role {
            SpecRole::FormFactor => Some(&self.formfactor),
            SpecRole::ExcludedSolvent => self.excluded_solvent.as_ref(),
        }
    }

    fn spec_mut(&mut self, role: SpecRole) -> Option<&mut FormFactorSpec> {
        match role {
            SpecRole::FormFactor => Some(&mut self.formfactor),
            SpecRole::ExcludedSolvent => self.excluded_solvent.as_mut(),
        }
    }
}

// If `displaced_volume` is absent but `radius` is present,
// derive V = (4/3)πr³. Explicit `displaced_volume` in the YAML
// takes precedence — needed for united-atom groups (NH, SH)
// where the displaced volume includes implicit hydrogens that
// the effective radius doesn't account for.
impl From<(&str, &AtomSpec)> for AtomKind {
    fn from((name, spec): (&str, &AtomSpec)) -> Self {
        let displaced_volume = spec.displaced_volume.or_else(|| {
            spec.radius
                .map(|r| (4.0 / 3.0) * std::f64::consts::PI * r.powi(3))
        });
        Self {
            name: name.to_string(),
            sigma: spec.radius.map(|r| 2.0 * r),
            displaced_volume,
        }
    }
}

/// Evaluate Gaussian form factor, 𝐹(𝑞) = 𝑐 + ∑ 𝑎ᵢ exp(−𝑏ᵢ𝑠²)
/// where 𝑠 = 𝑞/(4π) (the International Tables / Cromer-Mann
/// convention). Both PepsiSAXS and FoXS use this convention;
/// published 𝑏 values are always in 𝑠² units.
#[inline]
fn eval_gaussian(q: f64, ab: &[(f64, f64)], c: f64) -> f64 {
    let s2 = q * q / (16.0 * std::f64::consts::PI * std::f64::consts::PI);
    ab.iter()
        .map(|(a, b)| a * f64::exp(-b * s2))
        .sum::<f64>()
        .add(c)
}

/// Evaluate polynomium form factor, 𝐹(𝑞) = ∑ 𝑐ᵢ𝑞ⁱ
#[inline]
fn eval_polynomium(coeff: &[f64], q: f64) -> f64 {
    coeff
        .iter()
        .enumerate()
        .map(|(i, c)| c * q.powi(i as i32))
        .sum()
}

/// Linear interpolation using binary search; requires x sorted (x,y) table
#[inline]
fn interpolate(table: &[(f64, f64)], x: f64) -> f64 {
    debug_assert!(table.is_sorted());
    assert!(table.len() >= 2);

    // Binary search to find interval
    let mut low = 0;
    let mut high = table.len() - 1;
    while low < high {
        let mid = (low + high) / 2;
        match x.partial_cmp(&table[mid].0).unwrap() {
            Ordering::Less => high = mid,
            Ordering::Greater => low = mid + 1,
            Ordering::Equal => return table[mid].1,
        }
    }
    // After binary search, `low` points to the second point in the interval
    let (x0, y0) = table[low - 1];
    let (x1, y1) = table[low];
    y0 + (x - x0) * (y1 - y0) / (x1 - x0)
}

/// Parse a YAML form-factor file into its raw, still-symbolic spec map
/// (keyed by species name). The symbolic variants (`!Alias`, `!United`,
/// `!Linear`) are left unresolved so that [`read_formfactors_merged`] can
/// combine maps from several files *before* resolution — letting an alias
/// in one file reference a definition supplied by another.
fn parse_specs(path: &Path) -> Result<BTreeMap<String, AtomSpec>> {
    let file = File::open(path).with_path(path)?;
    Ok(yaml_serde::from_reader(file)?)
}

/// Resolve the symbolic specs in `specs` and flatten them into a runtime
/// [`FormFactorMap`]. The inverse second half of [`parse_specs`].
fn finalize_specs(mut specs: BTreeMap<String, AtomSpec>) -> Result<FormFactorMap> {
    resolve_symbolic_specs(&mut specs, SpecRole::FormFactor)?;
    resolve_symbolic_specs(&mut specs, SpecRole::ExcludedSolvent)?;

    // Spec → runtime: the three resolvers above guarantee every remaining
    // variant is one of the four concrete ones, so `try_from` only errors if
    // a resolver pass has a bug.
    let entries: Vec<(AtomKind, FormFactor, Option<FormFactor>)> = specs
        .into_iter()
        .map(|(name, spec)| {
            let kind = AtomKind::from((&*name, &spec));
            let ff = FormFactor::try_from(spec.formfactor)?;
            let excluded_solvent = spec
                .excluded_solvent
                .map(FormFactor::try_from)
                .transpose()?;
            Ok((kind, ff, excluded_solvent))
        })
        .collect::<Result<_>>()?;

    Ok(FormFactorMap::from_entries_with_excluded(entries))
}

/// Read YAML file with form factors for different atom types (atomic or coarse grained)
pub fn read_formfactors(path: &Path) -> Result<FormFactorMap> {
    let formfactor = finalize_specs(parse_specs(path)?)?;
    log::info!(
        "Read form-factor definitions from {} for {} species",
        path.display(),
        formfactor.len(),
    );
    Ok(formfactor)
}

/// Form factors from YAML text, for callers without a filesystem (WASM).
pub(crate) fn formfactors_from_yaml_str(text: &str) -> Result<FormFactorMap> {
    finalize_specs(yaml_serde::from_str(text)?)
}

/// Read and merge several YAML form-factor files into one table.
///
/// Files are parsed in the given order and their species merged by name.
/// When the same species appears in more than one file, the **later** file
/// wins (last definition supplied), and a warning is logged naming the
/// species and the file that overrode it. Merging happens before symbolic
/// resolution, so an `!Alias` / `!United` / `!Linear` spec in one file may
/// reference a definition contributed by an earlier file.
pub fn read_formfactors_merged(paths: &[PathBuf]) -> Result<FormFactorMap> {
    let [first, rest @ ..] = paths else {
        return Err(Error::validation("no form-factor files supplied"));
    };

    let mut merged = parse_specs(first)?;
    for path in rest {
        for (name, spec) in parse_specs(path)? {
            use std::collections::btree_map::Entry;
            match merged.entry(name) {
                Entry::Occupied(mut entry) => {
                    log::warn!(
                        "Duplicate species '{}' redefined by {}; using the latest definition",
                        entry.key(),
                        path.display(),
                    );
                    entry.insert(spec);
                }
                Entry::Vacant(entry) => {
                    entry.insert(spec);
                }
            }
        }
    }

    let formfactor = finalize_specs(merged)?;
    log::info!(
        "Merged form-factor definitions from {} file(s) into {} species",
        paths.len(),
        formfactor.len(),
    );
    Ok(formfactor)
}

/// Convert all formfactors to a TABLE and Write to YAML file
///
/// The q-interval is hard-coded to [0.0, 0.5] with 100 points.
pub fn write_formfactors(formfactor: &FormFactorMap, path: &Path) -> Result<()> {
    log::info!("Exporting tabulated form factors to {}", path.display());

    let qvalues = crate::q_sampler::linear_q_values(0.0, 0.5, 100);
    let formfactor: Vec<_> = formfactor
        .iter()
        .map(|(kind, ff)| ff.to_table(qvalues.clone()).map(|t| (kind.name(), t)))
        .try_collect()?;

    let mut file = File::create(path).with_path(path)?;
    yaml_serde::to_writer(&mut file, &formfactor)?;
    Ok(())
}

/// Create N vector of form factors at given q value (N = number of atoms)
//
// Only evaluates kinds that are actually referenced by `atom_ids`,
// not every kind in the map. Form-factor YAMLs can mix definitions
// with different q-ranges — e.g. `poly_amino_acid.yaml` has atomic
// Gaussians out to q = 6 Å⁻¹ alongside residue-level Polynomials
// limited to q ≤ 0.75 — and evaluating all of them at a common q
// would error on unused entries with narrower ranges.
pub fn formfactor_by_index(
    formfactors: &FormFactorMap,
    q: f64,
    atom_ids: &[usize],
) -> Result<DVector<f64>> {
    let ffs: Vec<_> = formfactors.form_factors().collect();
    let mut cache: Vec<Option<f64>> = vec![None; ffs.len()];
    for &id in atom_ids {
        if cache[id].is_none() {
            cache[id] = Some(ffs[id].eval(q)?);
        }
    }
    Ok(DVector::from_iterator(
        atom_ids.len(),
        atom_ids.iter().map(|id| cache[*id].expect("filled above")),
    ))
}

/// Create an S x S matrix of form factor products at a given q value
/// (S = number of atom kinds). Library-facing helper; not called from
/// the CLI path but exercised by a unit test.
#[allow(dead_code)]
pub fn formfactor_product_by_id(formfactors: &FormFactorMap, q: f64) -> Result<DMatrix<f64>> {
    let f = DVector::from_vec(
        formfactors
            .form_factors()
            .map(|ff| ff.eval(q))
            .try_collect()?,
    );
    Ok(&f * f.transpose())
}

fn resolve_symbolic_specs(specs: &mut BTreeMap<String, AtomSpec>, role: SpecRole) -> Result<()> {
    convert_alias(specs, role)?;
    convert_linear(specs, role)?;
    convert_united(specs, role)
}

fn convert_linear(specs: &mut BTreeMap<String, AtomSpec>, role: SpecRole) -> Result<()> {
    const TABLE_LEN: usize = 100;
    const MAX_Q: f64 = 2.0; // Å⁻¹

    let no_linear: BTreeMap<String, FormFactorSpec> = specs
        .iter()
        .filter_map(|(name, spec)| {
            let spec = spec.spec(role)?;
            (!matches!(spec, FormFactorSpec::Linear(_))).then(|| (name.clone(), spec.clone()))
        })
        .collect();

    for spec in specs.values_mut() {
        let Some(FormFactorSpec::Linear(components)) = spec.spec(role) else {
            continue;
        };
        let components = components.clone();

        let get_ff = |name: &str| {
            no_linear
                .get(name)
                .ok_or_else(|| Error::UndefinedFormFactor(name.to_string()))
        };

        // 𝐹(𝑞) = ∑ 𝑤ᵢ⋅𝐹ᵢ(𝑞)
        let lin_combination = |q| -> Result<(f64, f64)> {
            components
                .iter()
                .map(|(name, weight)| Ok(weight * get_ff(name)?.eval(q)?))
                .sum::<Result<f64>>()
                .map(|f| (q, f))
        };

        // Find highest q_min and lowest q_max in the components
        let mut qmin = 0.0;
        let mut qmax = MAX_Q;
        for (name, ..) in components.iter() {
            let qrange = get_ff(name)?.qrange();
            qmin = qrange.0.max(qmin);
            qmax = qrange.1.min(qmax);
        }
        let qvalues = crate::q_sampler::linear_q_values(qmin, qmax, TABLE_LEN);

        let table = qvalues.iter().cloned().map(lin_combination).try_collect()?;
        *spec
            .spec_mut(role)
            .ok_or_else(|| Error::internal("missing linear form factor slot"))? =
            FormFactorSpec::Table(table);
    }
    Ok(())
}

fn convert_alias(specs: &mut BTreeMap<String, AtomSpec>, role: SpecRole) -> Result<()> {
    let no_alias: BTreeMap<String, FormFactorSpec> = specs
        .iter()
        .filter_map(|(name, spec)| {
            let spec = spec.spec(role)?;
            (!matches!(spec, FormFactorSpec::Alias(_))).then(|| (name.clone(), spec.clone()))
        })
        .collect();

    for spec in specs.values_mut() {
        let Some(FormFactorSpec::Alias(name)) = spec.spec(role) else {
            continue;
        };
        let name = name.clone();
        *spec
            .spec_mut(role)
            .ok_or_else(|| Error::internal("missing alias form factor slot"))? = no_alias
            .get(&name)
            .ok_or_else(|| Error::UndefinedFormFactor(name.to_string()))?
            .clone();
    }
    Ok(())
}

fn convert_united(specs: &mut BTreeMap<String, AtomSpec>, role: SpecRole) -> Result<()> {
    const TABLE_SIZE: usize = 100;
    const MAX_Q: f64 = 2.0; // Å⁻¹

    let no_united: BTreeMap<String, FormFactorSpec> = specs
        .iter()
        .filter_map(|(name, spec)| {
            let spec = spec.spec(role)?;
            (!matches!(spec, FormFactorSpec::United { .. })).then(|| (name.clone(), spec.clone()))
        })
        .collect();

    // Evaluates single united form factor to a tabulated form factor
    let eval = |ff: &FormFactorSpec| -> Result<FormFactorSpec> {
        let FormFactorSpec::United { center, orbit } = ff else {
            return Err(Error::internal("united form factor expected"));
        };
        let center_ff = &no_united
            .get(center)
            .ok_or_else(|| Error::UndefinedFormFactor(center.clone()))?;

        let (qmin, mut qmax) = center_ff.qrange();
        if qmax.is_infinite() {
            log::debug!("Infinite q-range for '{center}'; setting max q to {MAX_Q} Å⁻¹");
            qmax = MAX_Q;
        }

        let mut table: Vec<_> = (0..=TABLE_SIZE)
            .map(|i| qmin + (qmax - qmin) * i as f64 / TABLE_SIZE as f64)
            .map(|q| center_ff.eval(q).map(|f| (q, f)))
            .try_collect()?;

        for (name, offset, weight) in orbit {
            let orbit_ff = &no_united
                .get(name)
                .ok_or_else(|| Error::UndefinedFormFactor(name.clone()))?;
            let weight = weight.unwrap_or(1.0);
            for (q, f) in table.iter_mut() {
                *f += weight * orbit_ff.eval(*q)? * sinc(*q * offset);
            }
        }
        Ok(FormFactorSpec::Table(table))
    };

    for spec in specs.values_mut() {
        if matches!(spec.spec(role), Some(FormFactorSpec::United { .. })) {
            let resolved = eval(
                spec.spec(role)
                    .ok_or_else(|| Error::internal("missing united form factor slot"))?,
            )?;
            *spec
                .spec_mut(role)
                .ok_or_else(|| Error::internal("missing united form factor slot"))? = resolved;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_formfactor_eval() {
        let ff = FormFactor::Polynomial {
            qrange: (0.0, 1.0),
            coeff: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        };
        assert_relative_eq!(ff.eval(0.0).unwrap(), 1.0);
        assert_relative_eq!(ff.eval(1.0).unwrap(), 15.0);
    }

    #[test]
    fn single_gaussian_q2_evaluates_a_q2_exp() {
        let ff = FormFactor::single_gaussian_q2(2.0, 0.5);
        // q=0 → 0 (the q² prefactor).
        assert_eq!(ff.eval(0.0).unwrap(), 0.0);
        // q=1 → 2·1·exp(−0.5) = 2·e^-0.5.
        assert_relative_eq!(ff.eval(1.0).unwrap(), 2.0 * (-0.5f64).exp());
        // Valid for all q ≥ 0.
        assert_eq!(ff.qrange(), (0.0, f64::INFINITY));
    }

    #[test]
    fn error_variant_for_out_of_range_q() {
        let ff = FormFactor::Polynomial {
            qrange: (0.0, 1.0),
            coeff: vec![1.0],
        };
        let err = ff.eval(2.0).unwrap_err();
        assert!(
            matches!(err, Error::QOutOfRange { .. }),
            "expected QOutOfRange, got {err:?}",
        );
    }

    // Test Table and linear interpolation
    #[test]
    fn test_formfactor_eval_table() {
        let ff = FormFactor::Table(vec![(0.0, 1.0), (0.5, 2.0), (1.0, 3.0), (1.5, 6.0)]);
        assert_relative_eq!(ff.eval(0.0).unwrap(), 1.0); // first
        assert_relative_eq!(ff.eval(0.5).unwrap(), 2.0); // second
        assert_relative_eq!(ff.eval(1.0).unwrap(), 3.0); // third
        assert_relative_eq!(ff.eval(1.5).unwrap(), 6.0); // fourth
        assert_relative_eq!(ff.eval(0.25).unwrap(), 1.5); // between first and second
        assert_relative_eq!(ff.eval(0.75).unwrap(), 2.5); // between second and third
        assert!(ff.eval(-0.1).is_err()); // out of q range
        assert!(ff.eval(2.1).is_err()); // out of q range
    }

    #[test]
    fn single_gaussian_evaluates_in_q2_convention() {
        // SingleGaussian is for Fraser dummies — uses bare q²
        // convention (NOT the Cromer-Mann s² convention that
        // Gaussian uses). At q=0 both give F=a; at q>0 they
        // differ because SingleGaussian decays faster.
        let a = 5.486;
        let b = 0.42;
        let single = FormFactor::single_gaussian(a, b);
        assert_relative_eq!(single.eval(0.0).unwrap(), a);
        // At q=0.5: a * exp(-b * 0.25) = 5.486 * exp(-0.105) = 4.939
        let expected = a * (-b * 0.25_f64).exp();
        assert_relative_eq!(single.eval(0.5).unwrap(), expected);
        // Const-constructible: this compiles at const position.
        const _: FormFactor = FormFactor::single_gaussian(1.0, 2.0);
    }

    #[test]
    fn gaussian_evaluates_in_s2_convention() {
        // Gaussian uses the International Tables s² = (q/(4π))²
        // convention. At SAXS angles the form factor barely decays.
        let ff = FormFactor::Gaussian {
            qrange: (0.0, f64::INFINITY),
            ab: vec![(6.0, 20.0)],
            c: 0.0,
        };
        assert_relative_eq!(ff.eval(0.0).unwrap(), 6.0);
        // At q=0.5: s² = 0.25/(16π²) ≈ 0.001583
        // F = 6 * exp(-20 * 0.001583) = 6 * exp(-0.0317) ≈ 5.813
        let s2 = 0.25 / (16.0 * std::f64::consts::PI * std::f64::consts::PI);
        let expected = 6.0 * (-20.0 * s2).exp();
        assert_relative_eq!(ff.eval(0.5).unwrap(), expected, epsilon = 1e-10);
    }

    #[test]
    fn test_formfactor_product_at_q() {
        let formfactors = FormFactorMap::from_entries(vec![
            (AtomKind::new("A"), FormFactor::Constant(1.0)),
            (AtomKind::new("B"), FormFactor::Constant(2.0)),
        ]);
        let matrix = formfactor_product_by_id(&formfactors, 1.0).unwrap();
        assert_relative_eq!(matrix[(0, 0)], 1.0);
        assert_relative_eq!(matrix[(0, 1)], 2.0);
        assert_relative_eq!(matrix[(1, 1)], 4.0);
    }

    /// Round-trip the shipped YAML through `read_formfactors` and verify every
    /// resolved entry evaluates finitely at a q inside all declared ranges.
    /// Exercises the `Alias` / `United` / `Gaussian` / `Table` resolver paths
    /// end-to-end and pins the spec→runtime pipeline.
    #[test]
    fn test_read_formfactors_poly_amino_acid() {
        let path = Path::new("assets/poly_amino_acid.yaml");
        let ff = read_formfactors(path).expect("parse poly_amino_acid.yaml");
        assert!(!ff.is_empty(), "expected at least one species");
        for (kind, f) in ff.iter() {
            let v = f.eval(0.1).unwrap_or_else(|e| {
                panic!("eval failed for {} at q=0.1: {e}", kind.name());
            });
            assert!(v.is_finite(), "non-finite F(0.1) for {}", kind.name());
        }
    }

    #[test]
    fn read_formfactors_keeps_excluded_solvent() {
        let yaml = r"
ALA:
  radius: 3.1
  formfactor: !Polynomial { qrange: [0.0, 1.0], coeff: [10.0] }
  excluded_solvent: !Polynomial { qrange: [0.0, 1.0], coeff: [3.5] }
";
        let path = std::env::temp_dir().join("pripps_excluded_solvent.yaml");
        std::fs::write(&path, yaml).unwrap();
        let ff = read_formfactors(&path).unwrap();
        let excluded = ff.excluded_solvent(0).expect("excluded_solvent");
        assert_relative_eq!(excluded.eval(0.2).unwrap(), 3.5);
    }

    #[test]
    fn read_formfactors_merged_latest_wins_and_cross_file_alias() {
        // `base` defines C; `override_` redefines C (latest wins) and adds
        // an alias that resolves against the base file's C — exercising the
        // pre-resolution merge.
        let base = r"
C:
  formfactor: !Constant 6.0
N:
  formfactor: !Constant 7.0
";
        let override_ = r"
C:
  formfactor: !Constant 60.0
CA:
  formfactor: !Alias N
";
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.yaml");
        let over_path = dir.path().join("override.yaml");
        std::fs::write(&base_path, base).unwrap();
        std::fs::write(&over_path, override_).unwrap();

        let ff = read_formfactors_merged(&[base_path, over_path]).unwrap();

        // Union of species: C, N (from base) + CA (from override).
        assert_eq!(ff.len(), 3);
        let eval = |name: &str| {
            ff.form_factor_by_name(name)
                .unwrap_or_else(|| panic!("missing {name}"))
                .eval(0.0)
                .unwrap()
        };
        // Duplicate C: the later file's value wins.
        assert_relative_eq!(eval("C"), 60.0);
        assert_relative_eq!(eval("N"), 7.0);
        // Alias in the override resolves against base's N.
        assert_relative_eq!(eval("CA"), 7.0);
    }

    #[test]
    fn read_formfactors_resolves_symbolic_excluded_solvent() {
        let yaml = r"
H:
  formfactor: !Constant 1.0
  excluded_solvent: !Constant 0.2
O:
  formfactor: !Constant 8.0
  excluded_solvent: !Constant 1.0
ALIAS:
  formfactor: !Constant 2.0
  excluded_solvent: !Alias H
LINEAR:
  formfactor: !Constant 3.0
  excluded_solvent: !Linear [[H, 2.0], [O, 3.0]]
UNITED:
  formfactor: !Constant 4.0
  excluded_solvent: !United { center: O, orbit: [[H, 1.0, 2]] }
";
        let path = std::env::temp_dir().join("pripps_symbolic_excluded_solvent.yaml");
        std::fs::write(&path, yaml).unwrap();
        let ff = read_formfactors(&path).unwrap();

        let excluded_at = |name: &str| {
            let id = ff.kinds().position(|kind| kind.name() == name).unwrap();
            ff.excluded_solvent(id).unwrap().eval(0.0).unwrap()
        };

        assert_relative_eq!(excluded_at("ALIAS"), 0.2);
        assert_relative_eq!(excluded_at("LINEAR"), 3.4);
        assert_relative_eq!(excluded_at("UNITED"), 1.4);
    }
}
