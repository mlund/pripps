//! Scattering radiation: X-ray (electrons) or neutron (coherent scattering
//! lengths in an H2O/D2O mixture).
//!
//! A form-factor table is in the units of one radiation, and the solvent
//! density must be in the same units. So a [`Radiation`] owns that density
//! and callers never pass a neutron density by hand.

use crate::{Error, Result};

/// Bound coherent scattering lengths, fm (Sears 1992,
/// <https://doi.org/10.1080/10448639208218770>).
const B_HYDROGEN: f64 = -3.739;
const B_DEUTERIUM: f64 = 6.671;
const B_OXYGEN: f64 = 5.803;

/// Molecular volume of water, Å³. The same value as in the
/// SingleBeadFormFactors generator, so that match points agree.
const WATER_MOLECULAR_VOLUME: f64 = 29.9;

/// Default exchanged fraction of labile H, φ: typical for a protein in D2O.
pub const DEFAULT_EXCHANGE: f64 = 0.9;

/// A number in `[0, 1]`, such as a D2O or exchange fraction.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Fraction(f64);

impl Fraction {
    /// Validated fraction.
    ///
    /// # Errors
    /// [`Error::Validation`] unless `x` is finite and in `[0, 1]`.
    pub fn new(x: f64) -> Result<Self> {
        if (0.0..=1.0).contains(&x) {
            Ok(Self(x))
        } else {
            Err(Error::validation(format!("fraction {x} is not in [0, 1]")))
        }
    }

    /// The value, in `[0, 1]`.
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// The radiation a form-factor table describes, and for neutrons the solvent.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Radiation {
    /// Electron counts; solvent density in e/Å³.
    #[default]
    Xray,
    /// Coherent scattering lengths in fm; solvent density in fm/Å³.
    Neutron {
        /// D2O fraction of the solvent, x_D.
        d2o: Fraction,
        /// Fraction of labile H (on N, O, S) that exchanges with the solvent, φ.
        exchange: Fraction,
    },
}

impl Radiation {
    /// Neutron radiation; `exchange` defaults to [`DEFAULT_EXCHANGE`].
    ///
    /// # Errors
    /// [`Error::Validation`] if a fraction is outside `[0, 1]`.
    pub fn neutron(d2o: f64, exchange: Option<f64>) -> Result<Self> {
        Ok(Self::Neutron {
            d2o: Fraction::new(d2o)?,
            exchange: Fraction::new(exchange.unwrap_or(DEFAULT_EXCHANGE))?,
        })
    }

    /// The kind written in a form-factor file's `radiation:` header.
    pub(crate) const fn kind(&self) -> RadiationKind {
        match self {
            Self::Xray => RadiationKind::Xray,
            Self::Neutron { .. } => RadiationKind::Neutron,
        }
    }

    /// H2O/D2O scattering-length density (fm/Å³); `None` for X-rays.
    pub(crate) fn neutron_sld(&self) -> Option<f64> {
        let Self::Neutron { d2o, .. } = self else {
            return None;
        };
        let x = d2o.get();
        let b_hydrogen = (1.0 - x) * B_HYDROGEN + x * B_DEUTERIUM;
        Some((B_OXYGEN + 2.0 * b_hydrogen) / WATER_MOLECULAR_VOLUME)
    }

    /// Solvent density in the table's units: `xray_density` (e/Å³) for
    /// X-rays, [`Self::neutron_sld`] for neutrons.
    pub(crate) fn solvent_density(&self, xray_density: f64) -> f64 {
        self.neutron_sld().unwrap_or(xray_density)
    }
}

/// The `radiation:` header of a form-factor file; absent means X-ray.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum RadiationKind {
    #[default]
    Xray,
    Neutron,
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn neutron(d2o: f64, exchange: f64) -> Radiation {
        Radiation::neutron(d2o, Some(exchange)).unwrap()
    }

    // Invariant I2: fractions are finite and in [0, 1].
    #[test]
    fn fraction_rejects_values_outside_unit_interval() {
        for x in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert!(Fraction::new(x).is_err(), "{x}");
        }
        for x in [0.0, 0.42, 1.0] {
            assert_eq!(Fraction::new(x).unwrap().get(), x);
        }
    }

    // Invariant I1: the solvent density follows the radiation.
    #[test]
    fn xray_passes_its_electron_density_through() {
        assert_eq!(Radiation::Xray.solvent_density(0.334), 0.334);
        assert_eq!(Radiation::Xray.neutron_sld(), None);
    }

    /// H2O −0.56 and D2O 6.40 × 10⁻⁶ Å⁻² (1 fm/Å³ = 10⁻⁵ Å⁻²), as tabulated
    /// by e.g. the NIST SLD calculator for 1 g/cm³ water.
    #[test]
    fn neutron_solvent_density_matches_water_sld() {
        assert_relative_eq!(
            neutron(0.0, 0.9).solvent_density(0.334),
            -0.056,
            max_relative = 0.01
        );
        assert_relative_eq!(
            neutron(1.0, 0.9).solvent_density(0.334),
            0.640,
            max_relative = 0.01
        );
        // Linear in x_D.
        let (h, d) = (neutron(0.0, 1.0), neutron(1.0, 1.0));
        assert_relative_eq!(
            neutron(0.42, 1.0).solvent_density(0.0),
            0.58 * h.solvent_density(0.0) + 0.42 * d.solvent_density(0.0),
            max_relative = 1e-12
        );
    }

    #[test]
    fn neutron_defaults_exchange_and_validates_fractions() {
        assert_eq!(
            Radiation::neutron(0.8, None).unwrap(),
            neutron(0.8, DEFAULT_EXCHANGE)
        );
        assert!(Radiation::neutron(1.2, None).is_err());
        assert!(Radiation::neutron(0.5, Some(-0.1)).is_err());
    }
}
