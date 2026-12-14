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
use crate::radiation::{Radiation, RadiationKind};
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
    /// The radiation the entries were resolved for; fixes their units.
    radiation: Radiation,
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

    /// Radiation the table was resolved for.
    pub(crate) const fn radiation(&self) -> &Radiation {
        &self.radiation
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
            radiation: Radiation::Xray,
        }
    }

    /// The table for calculators with no separate solvent term. Neutron
    /// excluded solvent depends on x_D, so each neutron form factor becomes
    /// F − ρV and its excluded solvent is dropped (`Constant` pairs stay
    /// constant; others become a `Table` over their common q range). X-ray
    /// tables are returned as is: their vacuum convention keeps F.
    ///
    /// # Errors
    /// [`Error::Validation`] if the two q ranges don't overlap.
    pub(crate) fn without_separate_solvent(self) -> Result<Self> {
        if self.radiation == Radiation::Xray {
            return Ok(self);
        }
        let entries = self
            .entries
            .into_iter()
            .map(|entry| {
                let Some(excluded) = entry.excluded_solvent else {
                    return Ok(entry);
                };
                let formfactor = match (&entry.formfactor, &excluded) {
                    (FormFactor::Constant(f), FormFactor::Constant(e)) => {
                        FormFactor::Constant(f - e)
                    }
                    (f, e) => {
                        let lo = f.qrange().0.max(e.qrange().0);
                        let hi = f.qrange().1.min(e.qrange().1);
                        FormFactor::Table(tabulate(entry.kind.name(), (lo, hi), |q| {
                            Ok(f.eval(q)? - e.eval(q)?)
                        })?)
                    }
                };
                Ok(FormFactorEntry {
                    formfactor,
                    excluded_solvent: None,
                    ..entry
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { entries, ..self })
    }

    fn with_radiation(self, radiation: Radiation) -> Self {
        Self { radiation, ..self }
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
}

impl FormFactor {
    /// Build a single-Gaussian form factor. Convenience constructor
    /// for dummy atoms (see [`crate::ExcludedVolume::Fraser`]).
    pub const fn single_gaussian(a: f64, b: f64) -> Self {
        Self::SingleGaussian { a, b }
    }

    /// Inclusive `(qmin, qmax)` range over which `F(q)` is valid. `Constant`
    /// and `SingleGaussian` are valid for all `q ≥ 0`; `Table` uses the first
    /// and last tabulated q.
    pub fn qrange(&self) -> (f64, f64) {
        use FormFactor::*;
        match self {
            Constant(_) | SingleGaussian { .. } => (0.0, f64::INFINITY),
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

    /// `k·F(q)`, in the same variant and q range.
    fn scaled(self, k: f64) -> Self {
        use FormFactor::*;
        match self {
            Constant(c) => Constant(k * c),
            SingleGaussian { a, b } => SingleGaussian { a: k * a, b },
            Gaussian { qrange, ab, c } => Gaussian {
                qrange,
                ab: ab.into_iter().map(|(a, b)| (k * a, b)).collect(),
                c: k * c,
            },
            Polynomial { qrange, coeff } => Polynomial {
                qrange,
                coeff: coeff.into_iter().map(|c| k * c).collect(),
            },
            Table(table) => Table(table.into_iter().map(|(q, f)| (q, k * f)).collect()),
        }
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
    /// Neutron bead with deuteration-dependent amplitude, given at u = 0
    /// (`h`), ½ (`m`) and 1 (`d`). Resolved for one [`Radiation`] by
    /// [`exchange_amplitude`].
    Exchange {
        h: Box<FormFactorSpec>,
        m: Box<FormFactorSpec>,
        d: Box<FormFactorSpec>,
        #[serde(default)]
        by: ExchangeBy,
    },
}

/// What sets the deuteration u of an [`FormFactorSpec::Exchange`] bead.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq)]
enum ExchangeBy {
    /// Labile H of a solute: u = exchange · x_D.
    #[default]
    Labile,
    /// Solvent water: u = x_D.
    Solvent,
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
            Alias(_) | United { .. } | Linear(_) | Exchange { .. } => (0.0, f64::INFINITY),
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
            Exchange { .. } => return Err(Error::internal("unexpected exchange form factor")),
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
            S::Exchange { .. } => {
                return Err(Error::internal(
                    "unresolved exchange form factor reached conversion boundary",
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
fn parse_specs(path: &Path) -> Result<Specs> {
    let file = File::open(path).with_path(path)?;
    Ok(yaml_serde::from_reader(file)?)
}

/// The species of one or more form-factor files, still symbolic, and the
/// radiation their `radiation:` header declares.
#[derive(Default)]
struct Specs {
    radiation: RadiationKind,
    atoms: BTreeMap<String, AtomSpec>,
}

// Streamed by hand: `#[serde(flatten)]` and `yaml_serde::Value` drop YAML
// tags or reject duplicate keys, and a repeated species has always meant
// "last one wins" (`pepsi_atoms.yaml` relies on it).
impl<'de> Deserialize<'de> for Specs {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Specs;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a map of species, with an optional `radiation` key")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Specs, A::Error> {
                let mut specs = Specs::default();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "radiation" {
                        specs.radiation = map.next_value()?;
                    } else {
                        specs.atoms.insert(key, map.next_value()?);
                    }
                }
                Ok(specs)
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

/// Resolve the symbolic specs in `specs` for `radiation` and flatten them
/// into a runtime [`FormFactorMap`]. Second half of [`parse_specs`].
///
/// # Errors
/// [`Error::Usage`] if the file's radiation differs from `radiation`.
fn finalize_specs(specs: Specs, radiation: &Radiation) -> Result<FormFactorMap> {
    if specs.radiation != radiation.kind() {
        return Err(Error::usage(format!(
            "form factors are for {:?} but {:?} was requested",
            specs.radiation,
            radiation.kind()
        )));
    }
    let mut specs = specs.atoms;
    inherit_aliased_solvent(&mut specs);
    resolve_symbolic_specs(&mut specs, SpecRole::FormFactor, radiation)?;
    resolve_symbolic_specs(&mut specs, SpecRole::ExcludedSolvent, radiation)?;

    // Neutron files give the excluded solvent per unit density, since the
    // density depends on x_D; X-ray files give it absolute.
    let excluded_scale = radiation.neutron_sld();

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
                .transpose()?
                .map(|ff| match excluded_scale {
                    Some(k) => ff.scaled(k),
                    None => ff,
                });
            Ok((kind, ff, excluded_solvent))
        })
        .collect::<Result<_>>()?;

    Ok(FormFactorMap::from_entries_with_excluded(entries).with_radiation(*radiation))
}

/// Read YAML file with form factors for different atom types (atomic or
/// coarse grained), resolved for `radiation`.
///
/// # Errors
/// I/O and YAML errors; [`Error::Usage`] if the file is for another radiation.
pub fn read_formfactors(path: &Path, radiation: &Radiation) -> Result<FormFactorMap> {
    let formfactor = finalize_specs(parse_specs(path)?, radiation)?;
    log::info!(
        "Read form-factor definitions from {} for {} species",
        path.display(),
        formfactor.len(),
    );
    Ok(formfactor)
}

/// Form factors from YAML text, for callers without a filesystem (WASM).
pub(crate) fn formfactors_from_yaml_str(
    text: &str,
    radiation: &Radiation,
) -> Result<FormFactorMap> {
    finalize_specs(yaml_serde::from_str(text)?, radiation)
}

/// Read and merge several YAML form-factor files into one table.
///
/// Files are parsed in the given order and their species merged by name.
/// When the same species appears in more than one file, the **later** file
/// wins (last definition supplied), and a warning is logged naming the
/// species and the file that overrode it. Merging happens before symbolic
/// resolution, so an `!Alias` / `!United` / `!Linear` spec in one file may
/// reference a definition contributed by an earlier file.
///
/// # Errors
/// As [`read_formfactors`]; also [`Error::Usage`] if the files declare
/// different radiations.
pub fn read_formfactors_merged(paths: &[PathBuf], radiation: &Radiation) -> Result<FormFactorMap> {
    let [first, rest @ ..] = paths else {
        return Err(Error::validation("no form-factor files supplied"));
    };

    let mut merged = parse_specs(first)?;
    for path in rest {
        let specs = parse_specs(path)?;
        if specs.radiation != merged.radiation {
            return Err(Error::usage(format!(
                "{} is for {:?}, unlike the files before it",
                path.display(),
                specs.radiation
            )));
        }
        for (name, spec) in specs.atoms {
            use std::collections::btree_map::Entry;
            match merged.atoms.entry(name) {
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

    let formfactor = finalize_specs(merged, radiation)?;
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

/// An entry whose form factor is `!Alias T` and that has no excluded solvent
/// of its own takes a copy of the first excluded solvent along T's alias chain.
fn inherit_aliased_solvent(specs: &mut BTreeMap<String, AtomSpec>) {
    let inherited: Vec<(String, FormFactorSpec)> = specs
        .iter()
        .filter(|(_, spec)| spec.excluded_solvent.is_none())
        .filter_map(|(name, _)| Some((name.clone(), aliased_solvent(specs, name)?)))
        .collect();
    for (name, solvent) in inherited {
        if let Some(spec) = specs.get_mut(&name) {
            spec.excluded_solvent = Some(solvent);
        }
    }
}

/// The first excluded solvent met following form-factor aliases from `name`.
fn aliased_solvent(specs: &BTreeMap<String, AtomSpec>, name: &str) -> Option<FormFactorSpec> {
    let mut spec = specs.get(name)?;
    for _ in 0..=specs.len() {
        if let Some(solvent) = &spec.excluded_solvent {
            return Some(solvent.clone());
        }
        let FormFactorSpec::Alias(target) = &spec.formfactor else {
            return None;
        };
        spec = specs.get(target)?;
    }
    None
}

fn resolve_symbolic_specs(
    specs: &mut BTreeMap<String, AtomSpec>,
    role: SpecRole,
    radiation: &Radiation,
) -> Result<()> {
    convert_alias(specs, role)?;
    convert_exchange(specs, role, radiation)?;
    convert_linear(specs, role)?;
    convert_united(specs, role)
}

/// Bead amplitude at deuteration `u` from the amplitudes `f_h`, `f_m`, `f_d`
/// at u = 0, ½, 1. F² of a bead is close to quadratic in u while F is not, so
/// F² is Lagrange-interpolated through the three points. The sign is that of
/// the linear mix (1−u)·f_h + u·f_d: Σb(u) at q = 0, and continuous in u where
/// the mix crosses zero, since F² ≈ 0 there. Mirrors
/// `neutron.exchange_amplitude` in SingleBeadFormFactors.
fn exchange_amplitude(f_h: f64, f_m: f64, f_d: f64, u: f64) -> f64 {
    let l_h = 2.0 * (u - 0.5) * (u - 1.0);
    let l_m = -4.0 * u * (u - 1.0);
    let l_d = 2.0 * u * (u - 0.5);
    let squared = l_h * f_h * f_h + l_m * f_m * f_m + l_d * f_d * f_d;
    ((1.0 - u) * f_h + u * f_d).signum() * squared.max(0.0).sqrt()
}

/// Grid for form factors combined at load. Dense enough that linear
/// interpolation of a residue bead is ~1e-5 relative, far below the F²
/// exchange model's own error.
const RESOLVED_TABLE_LEN: usize = 256;
/// Å⁻¹. Tables stop here, although form factors are defined to q = ∞.
const RESOLVED_MAX_Q: f64 = 2.0;

/// `f` sampled on [`RESOLVED_TABLE_LEN`] points over `lo..=min(hi, RESOLVED_MAX_Q)`.
///
/// # Errors
/// [`Error::Validation`] naming `name` if that range is empty; errors of `f`.
fn tabulate(
    name: &str,
    (lo, hi): (f64, f64),
    f: impl Fn(f64) -> Result<f64>,
) -> Result<Vec<(f64, f64)>> {
    let hi = hi.min(RESOLVED_MAX_Q);
    if lo.partial_cmp(&hi) != Some(std::cmp::Ordering::Less) {
        return Err(Error::validation(format!(
            "'{name}': empty q range [{lo}, {hi}] (capped at {RESOLVED_MAX_Q} Å⁻¹)"
        )));
    }
    crate::q_sampler::linear_q_values(lo, hi, RESOLVED_TABLE_LEN)
        .into_iter()
        .map(|q| f(q).map(|v| (q, v)))
        .collect()
}

/// Replace every `Exchange` spec with its amplitude at the deuteration that
/// `radiation` gives: a `Constant` if the endpoints are constant (exact),
/// else a `Table` over their common q range.
fn convert_exchange(
    specs: &mut BTreeMap<String, AtomSpec>,
    role: SpecRole,
    radiation: &Radiation,
) -> Result<()> {
    for (name, spec) in specs.iter_mut() {
        let Some(slot) = spec.spec_mut(role) else {
            continue;
        };
        let FormFactorSpec::Exchange { h, m, d, by } = slot else {
            continue;
        };
        let Radiation::Neutron { d2o, exchange } = radiation else {
            return Err(Error::usage(format!(
                "'{name}' has an !Exchange form factor, which needs neutron radiation"
            )));
        };
        let endpoints = [h.as_ref(), m.as_ref(), d.as_ref()];
        let concrete = |s: &FormFactorSpec| {
            use FormFactorSpec::*;
            matches!(
                s,
                Constant(_) | Polynomial { .. } | Table(_) | Gaussian { .. }
            )
        };
        let same_kind = endpoints.map(std::mem::discriminant).iter().all_equal() && concrete(h);
        let qrange = h.qrange();
        if !same_kind || endpoints.iter().any(|e| e.qrange() != qrange) {
            return Err(Error::validation(format!(
                "'{name}': !Exchange endpoints must be concrete form factors \
                 of the same kind and q range"
            )));
        }
        let u = match by {
            ExchangeBy::Labile => d2o.get() * exchange.get(),
            ExchangeBy::Solvent => d2o.get(),
        };
        let amplitude = |q: f64| -> Result<f64> {
            Ok(exchange_amplitude(h.eval(q)?, m.eval(q)?, d.eval(q)?, u))
        };
        *slot = if matches!(h.as_ref(), FormFactorSpec::Constant(_)) {
            FormFactorSpec::Constant(amplitude(0.0)?)
        } else {
            FormFactorSpec::Table(tabulate(name, qrange, amplitude)?)
        };
    }
    Ok(())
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
    let resolved = specs
        .iter()
        .filter(|(_, spec)| matches!(spec.spec(role), Some(FormFactorSpec::Alias(_))))
        .map(|(name, _)| Ok((name.clone(), resolve_alias(specs, name, role)?)))
        .collect::<Result<Vec<_>>>()?;
    for (name, resolved) in resolved {
        *specs
            .get_mut(&name)
            .and_then(|spec| spec.spec_mut(role))
            .ok_or_else(|| Error::internal("missing alias form factor slot"))? = resolved;
    }
    Ok(())
}

/// The first non-alias spec reached by following aliases from `name` in `role`.
fn resolve_alias(
    specs: &BTreeMap<String, AtomSpec>,
    name: &str,
    role: SpecRole,
) -> Result<FormFactorSpec> {
    let mut current = name;
    for _ in 0..=specs.len() {
        match specs.get(current).and_then(|spec| spec.spec(role)) {
            Some(FormFactorSpec::Alias(next)) => current = next,
            Some(spec) => return Ok(spec.clone()),
            None => return Err(Error::UndefinedFormFactor(current.to_string())),
        }
    }
    Err(Error::validation(format!("alias cycle through '{name}'")))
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
        let ff = read_formfactors(path, &Radiation::Xray).expect("parse poly_amino_acid.yaml");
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
        let ff = read_formfactors(&path, &Radiation::Xray).unwrap();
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

        let ff = read_formfactors_merged(&[base_path, over_path], &Radiation::Xray).unwrap();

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
        let ff = read_formfactors(&path, &Radiation::Xray).unwrap();

        let excluded_at = |name: &str| {
            let id = ff.kinds().position(|kind| kind.name() == name).unwrap();
            ff.excluded_solvent(id).unwrap().eval(0.0).unwrap()
        };

        assert_relative_eq!(excluded_at("ALIAS"), 0.2);
        assert_relative_eq!(excluded_at("LINEAR"), 3.4);
        assert_relative_eq!(excluded_at("UNITED"), 1.4);
    }

    fn neutron(d2o: f64, exchange: f64) -> Radiation {
        Radiation::Neutron {
            d2o: crate::Fraction::new(d2o).unwrap(),
            exchange: crate::Fraction::new(exchange).unwrap(),
        }
    }

    fn eval(ff: &FormFactorMap, name: &str, q: f64) -> f64 {
        ff.form_factor_by_name(name).unwrap().eval(q).unwrap()
    }

    /// Endpoints linear in q, so the resolved table interpolates exactly
    /// wherever the F² model is itself linear in q; m.a₀ is the mean of h.a₀
    /// and d.a₀, as for a real bead.
    const BEAD: &str = r"
radiation: neutron
B:
  formfactor: !Exchange
    h: !Polynomial { qrange: [0.0, 0.75], coeff: [10.0, -4.0] }
    m: !Polynomial { qrange: [0.0, 0.75], coeff: [16.0, -5.0] }
    d: !Polynomial { qrange: [0.0, 0.75], coeff: [22.0, -7.0] }
  excluded_solvent: !Constant 100.0
W:
  formfactor: !Exchange { by: Solvent, h: !Constant -1.675, m: !Constant 8.735, d: !Constant 19.145 }
";

    // Invariant I1: a table is used only for the radiation it declares.
    #[test]
    fn radiation_must_match_the_file_header() {
        let xray = "C: { formfactor: !Constant 6.0 }\n";
        assert!(matches!(
            formfactors_from_yaml_str(xray, &neutron(1.0, 0.9)),
            Err(Error::Usage(_))
        ));
        assert!(matches!(
            formfactors_from_yaml_str(BEAD, &Radiation::Xray),
            Err(Error::Usage(_))
        ));
        let explicit = "radiation: xray\nC: { formfactor: !Constant 6.0 }\n";
        let ff = formfactors_from_yaml_str(explicit, &Radiation::Xray).unwrap();
        assert_eq!(ff.len(), 1);
        assert_eq!(*ff.radiation(), Radiation::Xray);
        let ff = formfactors_from_yaml_str(BEAD, &neutron(1.0, 0.9)).unwrap();
        assert_eq!(*ff.radiation(), neutron(1.0, 0.9));
    }

    // Invariant I1: merged files can't mix units.
    #[test]
    fn merged_files_must_agree_on_radiation() {
        let dir = tempfile::tempdir().unwrap();
        let (xray, neutron_path) = (dir.path().join("x.yaml"), dir.path().join("n.yaml"));
        std::fs::write(&xray, "C: { formfactor: !Constant 6.0 }\n").unwrap();
        std::fs::write(&neutron_path, BEAD).unwrap();
        for radiation in [Radiation::Xray, neutron(1.0, 0.9)] {
            let merged = read_formfactors_merged(&[xray.clone(), neutron_path.clone()], &radiation);
            assert!(matches!(merged, Err(Error::Usage(_))), "{radiation:?}");
        }
    }

    #[test]
    fn exchange_needs_neutron_radiation() {
        let yaml = "B: { formfactor: !Exchange { h: !Constant 1.0, m: !Constant 2.0, d: !Constant 3.0 } }\n";
        assert!(matches!(
            formfactors_from_yaml_str(yaml, &Radiation::Xray),
            Err(Error::Usage(_))
        ));
    }

    // Invariant I3: water is fully exchanged, u = x_D, and its length is
    // linear in u, which the F² model reproduces exactly.
    #[test]
    fn solvent_exchange_gives_water_scattering_length() {
        for x in [0.0, 0.1, 0.42, 0.5, 0.9, 1.0] {
            let ff = formfactors_from_yaml_str(BEAD, &neutron(x, 0.3)).unwrap();
            assert!(matches!(
                ff.form_factor_by_name("W"),
                Some(FormFactor::Constant(_))
            ));
            let b = -1.675 + x * (19.145 + 1.675);
            assert_relative_eq!(eval(&ff, "W", 0.3), b, epsilon = 1e-9);
        }
    }

    // Invariant I3: u ∈ {0, ½, 1} reproduces h, m, d; u = exchange · x_D.
    #[test]
    fn exchange_reproduces_its_endpoints() {
        for (u, a, b) in [(0.0, 10.0, -4.0), (0.5, 16.0, -5.0), (1.0, 22.0, -7.0)] {
            // exchange 0.5 at x_D = 2u gives the same u where 2u ≤ 1.
            let radiations = [neutron(u, 1.0)]
                .into_iter()
                .chain((u <= 0.5).then(|| neutron(2.0 * u, 0.5)));
            for radiation in radiations {
                let ff = formfactors_from_yaml_str(BEAD, &radiation).unwrap();
                for q in [0.0, 0.13, 0.5, 0.75] {
                    assert_relative_eq!(eval(&ff, "B", q), a + b * q, max_relative = 1e-12);
                }
            }
        }
    }

    // Invariant I4: endpoints of one bead share variant and q range.
    #[test]
    fn exchange_endpoints_must_agree() {
        for (m, d) in [
            (
                "!Polynomial { qrange: [0.0, 0.5], coeff: [1.0] }",
                "!Polynomial { qrange: [0.0, 0.75], coeff: [1.0] }",
            ),
            (
                "!Constant 1.0",
                "!Polynomial { qrange: [0.0, 0.75], coeff: [1.0] }",
            ),
            ("!Alias C", "!Alias C"),
        ] {
            let yaml = format!(
                "radiation: neutron\nC: {{ formfactor: !Constant 1.0 }}\n\
                 B: {{ formfactor: !Exchange {{ h: {m}, m: {m}, d: {d} }} }}\n"
            );
            let result = formfactors_from_yaml_str(&yaml, &neutron(1.0, 1.0));
            assert!(
                matches!(result, Err(Error::Validation(_))),
                "{m} {d}: {result:?}"
            );
        }
    }

    // Invariant I5: neutron excluded solvent is per unit density, scaled by
    // ρ(x_D) at load.
    #[test]
    fn neutron_excluded_solvent_scales_with_solvent_density() {
        for x in [0.0, 0.42, 1.0] {
            let radiation = neutron(x, 0.9);
            let ff = formfactors_from_yaml_str(BEAD, &radiation).unwrap();
            let id = ff.kinds().position(|k| k.name() == "B").unwrap();
            assert_relative_eq!(
                ff.excluded_solvent(id).unwrap().eval(0.0).unwrap(),
                100.0 * radiation.neutron_sld().unwrap(),
                max_relative = 1e-12
            );
        }
    }

    // Invariant I11: every shipped table parses, for its own radiation.
    #[test]
    fn every_asset_parses() {
        for entry in std::fs::read_dir("assets").unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "yaml") {
                continue;
            }
            let radiation = if path.to_string_lossy().contains("neutron") {
                neutron(0.42, 0.9)
            } else {
                Radiation::Xray
            };
            let ff = read_formfactors(&path, &radiation)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(!ff.is_empty(), "{}", path.display());
        }
    }

    #[test]
    fn neutron_asset_matches_scattering_lengths() {
        let path = Path::new("assets/poly_amino_acid_neutron.yaml");
        let (h, d) = (
            read_formfactors(path, &neutron(0.0, 0.9)).unwrap(),
            read_formfactors(path, &neutron(1.0, 1.0)).unwrap(),
        );
        // LYS has four labile H: backbone NH and side-chain NH3⁺.
        let gained = eval(&d, "LYS", 0.0) - eval(&h, "LYS", 0.0);
        assert_relative_eq!(gained, 4.0 * (6.671 + 3.739), max_relative = 1e-3);
        // Glycine has only its backbone NH.
        let gained = eval(&d, "GLY", 0.0) - eval(&h, "GLY", 0.0);
        assert_relative_eq!(gained, 6.671 + 3.739, max_relative = 1e-3);
    }

    // Tabulation caps q at 2 Å⁻¹, so endpoints starting beyond it are an
    // error, not an inverted table.
    #[test]
    fn exchange_beyond_table_cap_is_an_error() {
        const YAML: &str = r"
radiation: neutron
B:
  formfactor: !Exchange
    h: !Polynomial { qrange: [2.5, 3.0], coeff: [1.0] }
    m: !Polynomial { qrange: [2.5, 3.0], coeff: [2.0] }
    d: !Polynomial { qrange: [2.5, 3.0], coeff: [3.0] }
";
        assert!(matches!(
            formfactors_from_yaml_str(YAML, &neutron(0.5, 1.0)),
            Err(Error::Validation(_))
        ));
    }

    // Invariant I3: Σb(u) crosses zero at u = ½ while F(0.5) does at u = 5/6;
    // F stays continuous in u at both.
    #[test]
    fn exchange_amplitude_is_continuous_across_sign_changes() {
        const YAML: &str = r"
radiation: neutron
B:
  formfactor: !Exchange
    h: !Polynomial { qrange: [0.0, 1.0], coeff: [-2.0, -1.0] }
    m: !Polynomial { qrange: [0.0, 1.0], coeff: [0.0, -2.0] }
    d: !Polynomial { qrange: [0.0, 1.0], coeff: [2.0, -3.0] }
";
        let at = |x: f64| {
            let ff = formfactors_from_yaml_str(YAML, &neutron(x, 1.0)).unwrap();
            eval(&ff, "B", 0.5)
        };
        for x in [0.5, 5.0 / 6.0] {
            let (below, above) = (at(x - 1e-6), at(x + 1e-6));
            assert!(
                (below - above).abs() < 1e-2,
                "F jumps {below} → {above} at {x}"
            );
        }
    }

    proptest::proptest! {
        // Invariant I3: the resolved bead is the F² model at u = φ·x_D, and
        // F(0) = Σb(u).
        #[test]
        fn exchange_follows_the_quadratic_model(
            x in 0.0..=1.0_f64,
            phi in 0.0..=1.0_f64,
            q in 0.0..=0.75_f64,
        ) {
            let ff = formfactors_from_yaml_str(BEAD, &neutron(x, phi)).unwrap();
            let u = x * phi;
            let total = 10.0 + 12.0 * u;
            let expected = exchange_amplitude(10.0 - 4.0 * q, 16.0 - 5.0 * q, 22.0 - 7.0 * q, u);
            approx::assert_relative_eq!(eval(&ff, "B", q), expected, max_relative = 1e-4);
            approx::assert_relative_eq!(eval(&ff, "B", 0.0), total, max_relative = 1e-12);
        }
    }

    fn solvent_at(ff: &FormFactorMap, name: &str) -> Option<f64> {
        let id = ff.kinds().position(|k| k.name() == name).unwrap();
        ff.excluded_solvent(id).map(|e| e.eval(0.0).unwrap())
    }

    // An alias of an alias scatters as the final target, in both roles.
    #[test]
    fn alias_chain_scatters_as_final_target() {
        let yaml = "CYS: { formfactor: !Constant 10.0, excluded_solvent: !Constant 3.0 }\n\
                    CYY: { formfactor: !Alias CYS }\n\
                    CYX: { formfactor: !Alias CYY }\n";
        let ff = formfactors_from_yaml_str(yaml, &Radiation::Xray).unwrap();
        assert_relative_eq!(eval(&ff, "CYX", 0.0), 10.0);
        assert_eq!(solvent_at(&ff, "CYX"), Some(3.0));
    }

    // A solvent alias may point at an entry whose solvent is inherited.
    #[test]
    fn solvent_alias_to_an_aliasing_entry() {
        let yaml = "H2O: { formfactor: !Constant 1.0, excluded_solvent: !Constant 100.0 }\n\
                    CYS: { formfactor: !Constant 10.0, excluded_solvent: !Alias H2O }\n\
                    CYX: { formfactor: !Alias CYS }\n\
                    X: { formfactor: !Constant 1.0, excluded_solvent: !Alias CYX }\n";
        let ff = formfactors_from_yaml_str(yaml, &Radiation::Xray).unwrap();
        assert_eq!(solvent_at(&ff, "X"), Some(100.0));
    }

    // An alias cycle is an error, not a hang.
    #[test]
    fn alias_cycle_is_an_error() {
        let yaml = "A: { formfactor: !Alias B }\nB: { formfactor: !Alias A }\n";
        let error = formfactors_from_yaml_str(yaml, &Radiation::Xray)
            .err()
            .unwrap();
        assert!(error.to_string().contains("cycle"), "{error}");
    }
}
