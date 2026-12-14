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

/// A number in `[0, 1]`, such as a D2O or exchange fraction. Serialized as
/// the bare number and validated on reading.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, PartialOrd, serde::Serialize, serde::Deserialize,
)]
#[serde(try_from = "f64", into = "f64")]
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

impl TryFrom<f64> for Fraction {
    type Error = Error;

    fn try_from(x: f64) -> Result<Self> {
        Self::new(x)
    }
}

impl From<Fraction> for f64 {
    fn from(fraction: Fraction) -> Self {
        fraction.get()
    }
}

/// The radiation a form-factor table describes, and for neutrons the solvent.
/// Serialized tagged by `kind`: `{kind: xray}` or
/// `{kind: neutron, d2o: …, exchange: …}`; `exchange` defaults to
/// [`DEFAULT_EXCHANGE`] and unknown keys are refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", try_from = "StoredRadiation")]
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

/// A stored [`Radiation`] before its keys are checked against its kind.
/// Read through this, as serde ignores extra keys on the unit variant `Xray`.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredRadiation {
    kind: RadiationKind,
    #[serde(default, deserialize_with = "present")]
    d2o: Option<Fraction>,
    #[serde(default, deserialize_with = "present")]
    exchange: Option<Fraction>,
}

/// A key that is present must hold a fraction; only an omitted key is `None`.
fn present<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Fraction>, D::Error> {
    <Fraction as serde::Deserialize>::deserialize(deserializer).map(Some)
}

impl TryFrom<StoredRadiation> for Radiation {
    type Error = Error;

    fn try_from(stored: StoredRadiation) -> Result<Self> {
        match (stored.kind, stored.d2o, stored.exchange) {
            (RadiationKind::Xray, None, None) => Ok(Self::Xray),
            (RadiationKind::Xray, ..) => Err(Error::validation(
                "d2o and exchange are for neutron radiation only",
            )),
            (RadiationKind::Neutron, Some(d2o), exchange) => {
                Self::neutron(d2o.get(), exchange.map(Fraction::get))
            }
            (RadiationKind::Neutron, None, _) => {
                Err(Error::validation("neutron radiation needs d2o"))
            }
        }
    }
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

    proptest::proptest! {
        // Invariant I2: a stored number reads as a fraction iff it is in
        // [0, 1], and then writes back unchanged.
        #[test]
        fn fraction_round_trips_iff_in_unit_interval(x in -1.0..2.0_f64) {
            let text = yaml_serde::to_string(&x).unwrap();
            let read = yaml_serde::from_str::<Fraction>(&text);
            proptest::prop_assert_eq!(read.is_ok(), (0.0..=1.0).contains(&x));
            if let Ok(fraction) = read {
                proptest::prop_assert_eq!(fraction.get(), x);
                proptest::prop_assert_eq!(yaml_serde::to_string(&fraction).unwrap(), text);
            }
        }
    }

    #[test]
    fn radiation_round_trips_tagged_by_kind() {
        let xray = yaml_serde::to_string(&Radiation::Xray).unwrap();
        assert_eq!(xray, "kind: xray\n");
        assert_eq!(
            yaml_serde::from_str::<Radiation>(&xray).unwrap(),
            Radiation::Xray
        );
        let neutron = neutron(0.3, 0.7);
        let text = yaml_serde::to_string(&neutron).unwrap();
        assert_eq!(text, "kind: neutron\nd2o: 0.3\nexchange: 0.7\n");
        assert_eq!(yaml_serde::from_str::<Radiation>(&text).unwrap(), neutron);
    }

    // As `Radiation::neutron`, a stored neutron radiation without `exchange`
    // takes the default.
    #[test]
    fn stored_exchange_defaults_as_in_the_constructor() {
        let read: Radiation = yaml_serde::from_str("kind: neutron\nd2o: 0.3\n").unwrap();
        assert_eq!(read, Radiation::neutron(0.3, None).unwrap());
    }

    // A misspelled or misplaced key is refused rather than dropped.
    #[test]
    fn unknown_radiation_keys_are_refused() {
        for text in [
            "kind: xray\nd2o: 1.0\n",
            "kind: neutron\nd2o: 0.3\nexhange: 0.5\n",
        ] {
            assert!(yaml_serde::from_str::<Radiation>(text).is_err(), "{text}");
        }
    }

    // A null fraction is refused, not read as an omitted key.
    #[test]
    fn null_fractions_are_refused() {
        for text in [
            "kind: xray\nd2o: ~\n",
            "kind: neutron\nd2o: ~\n",
            "kind: neutron\nd2o: 0.3\nexchange: ~\n",
        ] {
            assert!(yaml_serde::from_str::<Radiation>(text).is_err(), "{text}");
        }
    }

    #[test]
    fn radiation_with_a_bad_fraction_is_refused() {
        let text = "kind: neutron\nd2o: 1.5\nexchange: 0.9\n";
        assert!(yaml_serde::from_str::<Radiation>(text).is_err());
    }
}
