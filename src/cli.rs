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

//! Definition of command line interfaces (CLI)

use crate::error::IoResultExt;
use crate::fit::{ExpData, FitOptions, Residual, Search};
use crate::{
    Error, ExcludedVolume, Hydration, Intensity, IntensityScheme, Pripps, Radiation, Result,
    SolventConfig, cli,
};
use clap::{Parser, Subcommand, ValueEnum, builder::styling::AnsiColor};

use pretty_env_logger::env_logger::DEFAULT_FILTER_ENV;
use std::env::set_var;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Commands
#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Scattering intensity using the Debye formula
    #[clap()]
    Debye {
        /// Minimum q value (1/Å)
        #[clap(long, default_value = "0.0")]
        qmin: f64,
        /// Maximum q value (1/Å)
        #[clap(long, default_value = "0.75")]
        qmax: f64,
        /// Number of q values
        #[clap(long, default_value = "100")]
        nq: usize,
        /// Solvent correction parameters (excluded volume and hydration)
        #[clap(flatten)]
        solvent: SolventArgs,
    },
    /// Scattering intensity using discrete q vectors
    Direct {
        /// Number of Miller index multiplications
        #[clap(short = 'p', long, default_value = "6")]
        pmax: usize,
        /// Cubic box side length (Å). Omit when using a trajectory
        /// (the per-frame box from the XTC is used instead).
        #[clap(short = 'b', long = "box")]
        side_length: Option<f64>,
        /// Force the CPU transform. When built with the `gpu` feature the
        /// vacuum transform runs on the GPU by default; this opts back out.
        /// (An active solvent model always uses the CPU.)
        #[clap(long)]
        cpu: bool,
        /// Solvent correction parameters (excluded volume and hydration)
        #[clap(flatten)]
        solvent: SolventArgs,
    },
    /// Scattering intensity via spherical-harmonic multipole expansion, O(N).
    Multipole {
        /// Minimum q value (1/Å)
        #[clap(long, default_value = "0.0")]
        qmin: f64,
        /// Maximum q value (1/Å)
        #[clap(long, default_value = "0.75")]
        qmax: f64,
        /// Number of q values. If unset, auto-selected at the
        /// Nyquist rate `2·l_max + 1` (floored at 21) so the theory
        /// curve is sampled densely enough to cubic-spline-interpolate
        /// onto experimental q without aliasing.
        #[clap(long)]
        nq: Option<usize>,
        /// Expansion order (multipole truncation). If unset,
        /// auto-computed from the structure's extent and qmax.
        #[clap(long)]
        lmax: Option<usize>,
        /// Solvent correction parameters (excluded volume and hydration)
        #[clap(flatten)]
        solvent: SolventArgs,
    },
}

/// Solvent correction parameters shared by Debye, Multipole, and Direct.
#[derive(Debug, Clone, clap::Args)]
pub struct SolventArgs {
    /// Excluded-volume model
    #[clap(long, value_enum, default_value_t = ExcludedKind::Disabled)]
    excluded: ExcludedKind,
    /// Scale on excluded-volume displaced volumes (PepsiSAXS `r0`)
    #[clap(long, default_value = "1.0")]
    volume_scale: f64,
    /// Grid spacing (Å) for `--excluded grid`
    #[clap(long, default_value = "1.0")]
    excluded_spacing: f64,
    /// Bulk solvent electron density (e/Å³) [default: 0.334]. X-ray only:
    /// neutron runs use the scattering-length density of the H2O/D2O mix.
    #[clap(long)]
    bulk_electron_density: Option<f64>,
    /// Hydration-shell model
    #[clap(long, value_enum, default_value_t = HydrationKind::Disabled)]
    hydration: HydrationKind,
    /// Water probe radius (Å). Defaults: 1.8 for SASA/grid,
    /// 6.0 for voronoi (larger probe smooths the granular
    /// explicit-sphere shell into an envelope-like layer).
    #[clap(long)]
    probe: Option<f64>,
    /// Grid spacing (Å) for `--hydration grid`. Default is the
    /// bulk-water linear spacing (≈30 Å³/molecule), so each grid
    /// cell holds exactly one water molecule (weight = 1.0).
    #[clap(long, default_value = "3.10516")]
    spacing: f64,
    /// Shell thickness (Å) for `--hydration grid`
    #[clap(long, default_value = "3.0")]
    thickness: f64,
    /// Hydration shell excess electron density (e/Å³).
    /// ~0.03 for SASA, ~0.017 for grid
    #[clap(long, default_value = "0.03")]
    contrast_density: f64,
}

impl SolventArgs {
    /// Build a [`SolventConfig`], returning `None` when neither
    /// excluded volume nor hydration is active.
    ///
    /// # Errors
    /// [`Error::Usage`] if `--bulk-electron-density` is given for neutrons.
    fn to_config(&self, radiation: &Radiation) -> Result<Option<SolventConfig>> {
        if self.bulk_electron_density.is_some() && radiation != &Radiation::Xray {
            return Err(Error::usage(
                "--bulk-electron-density is X-ray only; neutrons use the solvent SLD",
            ));
        }
        let excluded = match self.excluded {
            ExcludedKind::Disabled => ExcludedVolume::Disabled,
            ExcludedKind::Fraser => ExcludedVolume::Fraser {
                volume_scale: self.volume_scale,
            },
            ExcludedKind::Foxs => ExcludedVolume::FraserFoxs {
                volume_scale: self.volume_scale,
            },
            ExcludedKind::Grid => ExcludedVolume::Grid {
                spacing: self.excluded_spacing,
                volume_scale: self.volume_scale,
            },
            ExcludedKind::Voronoi => ExcludedVolume::Voronoi {
                volume_scale: self.volume_scale,
            },
            ExcludedKind::PerKind => ExcludedVolume::PerKind {
                volume_scale: self.volume_scale,
            },
        };
        let hydration = match self.hydration {
            HydrationKind::Disabled => Hydration::Disabled,
            HydrationKind::Sasa => Hydration::Sasa {
                probe: self.probe.unwrap_or(1.8),
                contrast_density: self.contrast_density,
            },
            HydrationKind::Grid => Hydration::Grid {
                spacing: self.spacing,
                thickness: self.thickness,
                probe: self.probe.unwrap_or(1.8),
                contrast_density: self.contrast_density,
            },
            HydrationKind::Voronoi => Hydration::Voronoi {
                probe: self.probe.unwrap_or(6.0),
                contrast_density: self.contrast_density,
            },
        };
        let cfg = SolventConfig {
            excluded,
            hydration,
            bulk_electron_density: self
                .bulk_electron_density
                .unwrap_or(SolventConfig::default().bulk_electron_density),
        };
        Ok(cfg.is_active().then_some(cfg))
    }
}

/// Which excluded-volume generator to use.
#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum ExcludedKind {
    /// No excluded-volume correction
    #[value(alias = "none")]
    Disabled,
    /// Fraser-style per-atom Gaussian displaced solvent
    Fraser,
    /// Fraser displaced solvent with FoXS volume parameters
    Foxs,
    /// Grid-based displaced-solvent volume
    Grid,
    /// Voronoi-tessellation displaced-solvent volume
    Voronoi,
    /// Per-species (per-kind) displaced solvent volumes
    PerKind,
}

/// Which hydration-shell generator to use.
#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum HydrationKind {
    /// No hydration-shell correction
    #[value(alias = "none")]
    Disabled,
    /// Solvent-accessible-surface-area (SASA) hydration shell
    Sasa,
    /// Grid-based hydration shell
    Grid,
    /// Voronoi-tessellation hydration shell
    Voronoi,
}

/// Optimizer used when fitting solvent parameters to experimental data.
#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum FitMethod {
    /// Box-constrained Nelder-Mead simplex search.
    NelderMead,
    /// Exhaustive endpoint-inclusive grid search over the fit bounds.
    Grid,
}

/// Radiation of the measurement; must match the atomfiles' `radiation:` header.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum RadiationArg {
    /// X-ray (SAXS): electron-count form factors
    Xray,
    /// Neutron (SANS): scattering-length form factors
    Neutron,
}

/// Residual of the fit objective.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum ResidualArg {
    /// χ² of the intensities
    Linear,
    /// χ² of ln I (weights the tail more evenly)
    Log,
    /// Huber loss (robust to outliers), threshold --huber-delta
    Huber,
}

#[derive(Parser)]
#[clap(version, about, long_about = None, color = clap::ColorChoice::Auto)]
#[command(styles=clap::builder::Styles::styled()
    .header(AnsiColor::Green.on_default().bold())
    .usage(AnsiColor::Green.on_default().bold())
    .literal(AnsiColor::Cyan.on_default().bold())
    .placeholder(AnsiColor::Cyan.on_default()))]
/// Top-level command line arguments.
pub struct Args {
    /// Scattering-intensity scheme to run
    #[clap(subcommand)]
    pub command: Commands,

    /// Form factor definitions for species (atoms, residues, etc.).
    /// Repeat the flag or pass several paths to merge multiple files;
    /// on a duplicate species the last file listed wins.
    #[clap(long = "atomfile", short = 'a', num_args = 1.., required = true)]
    pub atomfiles: Vec<PathBuf>,

    /// Input structure (xyz, pdb, gro etc.)
    #[clap(short = 'i', long)]
    input: PathBuf,

    /// Output CSV file with the I(q) curve.
    #[clap(short = 'o', long, default_value = "intensity.csv")]
    output: PathBuf,

    /// Radiation; neutron needs neutron atomfiles and --d2o
    #[clap(long, value_enum, default_value_t = RadiationArg::Xray)]
    radiation: RadiationArg,

    /// D2O fraction of the solvent, 0–1 (neutron)
    #[clap(long)]
    d2o: Option<f64>,

    /// Fraction of labile H that exchanges with the solvent, 0–1 (neutron) [default: 0.9]
    #[clap(long)]
    exchange: Option<f64>,

    /// Experimental data (q, I, σ[, σ_q]) for fitting c₁ and c₂
    #[clap(short = 'f', long)]
    fit: Option<PathBuf>,

    /// Fit a flat background b alongside the scale
    #[clap(long, requires = "fit")]
    background: bool,

    /// Residual of the fit objective
    #[clap(long, value_enum, default_value_t = ResidualArg::Linear, requires = "fit")]
    residual: ResidualArg,

    /// Huber threshold δ in σ units, for --residual huber
    #[clap(long, default_value = "1.345", requires = "fit")]
    huber_delta: f64,

    /// Smear theory with the Gaussian resolution σ_q (4th data column)
    #[clap(long, requires = "fit")]
    smear: bool,

    /// Fitting method to use with --fit
    #[clap(long, value_enum, default_value_t = FitMethod::NelderMead, requires = "fit")]
    fit_method: FitMethod,

    /// Number of c₁ grid points for --fit-method grid
    #[clap(long, default_value = "151", requires = "fit")]
    fit_c1_points: usize,

    /// Number of c₂ grid points for --fit-method grid
    #[clap(long, default_value = "101", requires = "fit")]
    fit_c2_points: usize,

    /// Bounds for fitted c₁ / excluded-volume scale: LOWER UPPER
    #[clap(
        long,
        value_names = ["LOWER", "UPPER"],
        num_args = 2,
        allow_hyphen_values = true,
        requires = "fit"
    )]
    fit_c1_bounds: Option<Vec<f64>>,

    /// Bounds for fitted c₂ / hydration-shell contrast: LOWER UPPER
    /// [default: 0 0.1 for X-ray, -0.1 0.1 for neutron]
    #[clap(
        long,
        value_names = ["LOWER", "UPPER"],
        num_args = 2,
        allow_hyphen_values = true,
        requires = "fit"
    )]
    fit_c2_bounds: Option<Vec<f64>>,
    /// Number of identical molecules in the box → add S_eff(q) (direct, vacuum)
    #[clap(long, conflicts_with = "fit")]
    num_molecules: Option<usize>,

    /// Optional .xtc trajectory file with structures to average over
    #[clap(short = 'x', long)]
    xtcfile: Option<PathBuf>,

    /// Optional stride for XTC frames (default: 1, i.e. use all frames)
    #[clap(short = 's', long, default_value = "1", requires = "xtcfile")]
    xtc_stride: std::num::NonZeroUsize,

    /// Optional file with weights for each frame in XTC file (one weight per line)
    #[clap(short = 'w', long, requires = "xtcfile")]
    weights: Option<PathBuf>,

    /// Verbose output. See more with e.g. RUST_LOG=Trace
    #[clap(long, short = 'v', action)]
    pub verbose: bool,
}

/// Parse CLI arguments, run the requested intensity computation (or
/// fit), and write the output. Wraps the real `main` so errors can be
/// reported uniformly.
pub fn do_main() -> Result<()> {
    let args = cli::Args::parse();
    // SAFETY: `set_var` is unsafe because it is not thread-safe.
    // This runs in `main` before rayon's global thread pool or any
    // other threads are spawned, so the single-threaded precondition
    // holds. `pretty_env_logger::init()` reads the variable
    // immediately after.
    if args.verbose {
        unsafe { set_var(DEFAULT_FILTER_ENV, "Debug") };
    } else if std::env::var(DEFAULT_FILTER_ENV).is_err() {
        unsafe { set_var(DEFAULT_FILTER_ENV, "Info") };
    }
    pretty_env_logger::init();

    let radiation = args.radiation()?;
    let pripps = Pripps::with_radiation(&args.atomfiles, radiation)?;
    let fit_options = args.fit_options();

    let (scheme, box_override, solvent) = command_to_scheme(args.command, &radiation)?;

    if let Some(fit_path) = &args.fit {
        // Fit mode: optimise (c1, c2) against experimental data
        let exp = ExpData::from_file(fit_path)?;
        let solvent = solvent.unwrap_or_default();
        // Smearing reads theory out to q + 3σ_q; the grid must reach there.
        let qmax = if fit_options.smear {
            exp.q_max_smeared()
        } else {
            exp.q_max()
        };
        let fit = |eval: &dyn Fn(f64, f64) -> Intensity| {
            fit_and_write(&exp, eval, &fit_options, &args.output)
        };

        match scheme {
            IntensityScheme::Debye {
                qmin: _,
                qmax: _,
                nq,
            } => {
                let model = pripps.debye_model(&args.input, 0.0, qmax, nq, &solvent)?;
                fit(&|c1, c2| model.intensity(c1, c2))?;
            }
            // Fitting always uses the cached CPU DirectModel; the GPU path is
            // for trajectory averaging, not the (c1, c2) optimisation loop.
            IntensityScheme::Direct { pmax } | IntensityScheme::DirectGpu { pmax } => {
                let box_sides = box_override
                    .ok_or_else(|| Error::usage("direct fitting requires box side lengths"))?;
                let model = pripps.direct_model(&args.input, pmax, box_sides, &solvent)?;
                fit(&|c1, c2| model.intensity(c1, c2))?;
            }
            IntensityScheme::Multipole {
                qmin: _,
                qmax: _,
                nq,
                l_max,
            } => {
                let model = pripps.multipole_model(&args.input, 0.0, qmax, nq, l_max, &solvent)?;
                fit(&|c1, c2| model.intensity(c1, c2))?;
            }
        };
    } else {
        let xtc_opts = args
            .xtcfile
            .as_deref()
            .map(|xtcfile| crate::TrajectoryOptions {
                xtcfile,
                stride: args.xtc_stride,
                weights: args.weights.as_deref(),
            });
        // Normal mode: compute I(q) and write output
        let intensity = pripps.intensity(
            scheme,
            &args.input,
            xtc_opts,
            box_override,
            solvent.as_ref(),
            args.num_molecules,
        )?;
        write_csv(&args.output, &intensity)?;
    }

    Ok(())
}

impl Args {
    /// # Errors
    /// [`Error::Usage`] if `--d2o`/`--exchange` are given for X-rays, or
    /// `--d2o` is missing for neutrons; [`Error::Validation`] if a fraction
    /// is outside [0, 1].
    fn radiation(&self) -> Result<Radiation> {
        match self.radiation {
            RadiationArg::Xray => {
                if self.d2o.is_some() || self.exchange.is_some() {
                    return Err(Error::usage(
                        "--d2o and --exchange need --radiation neutron",
                    ));
                }
                Ok(Radiation::Xray)
            }
            RadiationArg::Neutron => Radiation::neutron(
                self.d2o
                    .ok_or_else(|| Error::usage("--radiation neutron needs --d2o"))?,
                self.exchange,
            ),
        }
    }

    fn fit_options(&self) -> FitOptions {
        FitOptions {
            c1_bounds: fit_bounds_or_default(
                self.fit_c1_bounds.as_deref(),
                crate::fit::DEFAULT_C1_BOUNDS,
            ),
            c2_bounds: fit_bounds_or_default(
                self.fit_c2_bounds.as_deref(),
                crate::fit::DEFAULT_C2_BOUNDS,
            ),
            search: match self.fit_method {
                FitMethod::NelderMead => Search::NelderMead,
                FitMethod::Grid => Search::Grid {
                    c1_points: self.fit_c1_points,
                    c2_points: self.fit_c2_points,
                },
            },
            background: self.background,
            residual: match self.residual {
                ResidualArg::Linear => Residual::Linear,
                ResidualArg::Log => Residual::Log,
                ResidualArg::Huber => Residual::Huber(self.huber_delta),
            },
            smear: self.smear,
        }
    }
}

fn fit_bounds_or_default(values: Option<&[f64]>, default: (f64, f64)) -> (f64, f64) {
    values.map_or(default, |values| (values[0], values[1]))
}

/// Fit (c₁, c₂) with `eval`, log the result and write the fitted curve.
fn fit_and_write(
    exp: &ExpData,
    eval: &dyn Fn(f64, f64) -> Intensity,
    options: &FitOptions,
    output: &Path,
) -> Result<()> {
    let result = crate::fit::fit_parameters_with(exp, eval, options)?;
    log::info!(
        "Fitted volume_scale={:.4}, contrast_density={:.4}, background={:.4e} (χ²/N = {:.4})",
        result.volume_scale,
        result.contrast_density,
        result.background,
        result.chi2
    );
    let out = eval(result.volume_scale, result.contrast_density);
    crate::fit::write_fit_csv(output, exp, &out, options, &result)
}

/// Translate parsed CLI arguments into an [`IntensityScheme`], an
/// optional explicit box override (used by `Direct`), and an optional
/// [`SolventConfig`] when an excluded-volume or hydration model is selected.
fn command_to_scheme(
    command: Commands,
    radiation: &Radiation,
) -> Result<(IntensityScheme, Option<[f64; 3]>, Option<SolventConfig>)> {
    match command {
        Commands::Debye {
            qmin,
            qmax,
            nq,
            solvent,
        } => Ok((
            IntensityScheme::Debye { qmin, qmax, nq },
            None,
            solvent.to_config(radiation)?,
        )),
        Commands::Direct {
            pmax,
            side_length,
            cpu,
            solvent,
        } => Ok((
            // GPU is the default route when compiled in; `--cpu` forces the
            // CPU path, and a build without the `gpu` feature is always CPU.
            if cfg!(feature = "gpu") && !cpu {
                IntensityScheme::DirectGpu { pmax }
            } else {
                IntensityScheme::Direct { pmax }
            },
            side_length.map(|s| [s; 3]),
            solvent.to_config(radiation)?,
        )),
        Commands::Multipole {
            qmin,
            qmax,
            nq,
            lmax,
            solvent,
        } => Ok((
            IntensityScheme::Multipole {
                qmin,
                qmax,
                nq,
                l_max: lmax,
            },
            None,
            solvent.to_config(radiation)?,
        )),
    }
}

/// Write the intensity curve as CSV: two columns for the vacuum path,
/// five when the three-contribution Multipole path populated
/// `contributions`. The first row is a literal header; subsequent
/// rows are comma-separated `f64` values — safe raw-format CSV
/// because numeric fields never contain commas or quotes.
// `File` writes are unbuffered — each `writeln!` would be one
// `write(2)` without the `BufWriter` wrapper. For a trajectory
// averaging over thousands of frames × ~100 q points, that's
// hundreds of thousands of syscalls otherwise.
fn write_csv(path: &Path, curve: &Intensity) -> Result<()> {
    let file = std::fs::File::create(path).with_path(path)?;
    let mut out = BufWriter::new(file);
    log::info!("Writing {}", path.display());

    // Header and rows gate the same optional blocks (contributions, then the
    // `p,s_eff` structure-factor pair) so their column sets can't diverge.
    let mut header = String::from("q,total");
    if curve.contributions.is_some() {
        header.push_str(",atoms,excluded,hydration");
    }
    if curve.effective_structure_factor.is_some() {
        header.push_str(",p,s_eff");
    }
    writeln!(out, "{header}")?;

    for i in 0..curve.q.len() {
        write!(out, "{:.6},{:.6}", curve.q[i], curve.total[i])?;
        if let Some(c) = &curve.contributions {
            write!(
                out,
                ",{:.6},{:.6},{:.6}",
                c.atoms[i], c.excluded[i], c.hydration[i]
            )?;
        }
        if let (Some(p), Some(s)) = (&curve.form_factor, &curve.effective_structure_factor) {
            write!(out, ",{:.6},{:.6}", p[i], s[i])?;
        }
        writeln!(out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(extra: &[&str]) -> std::result::Result<Args, clap::Error> {
        let base = ["pripps", "-a", "ff.yaml", "-i", "x.pdb"];
        let mut argv: Vec<&str> = base.to_vec();
        let (top, sub): (Vec<&str>, Vec<&str>) = {
            let i = extra
                .iter()
                .position(|a| *a == "debye")
                .unwrap_or(extra.len());
            (extra[..i].to_vec(), extra[i..].to_vec())
        };
        argv.extend(top);
        argv.extend(if sub.is_empty() { vec!["debye"] } else { sub });
        Args::try_parse_from(argv)
    }

    fn solvent_of(args: Args, radiation: &Radiation) -> Result<Option<SolventConfig>> {
        command_to_scheme(args.command, radiation).map(|(_, _, s)| s)
    }

    #[test]
    fn default_radiation_is_xray() {
        assert_eq!(parse(&[]).unwrap().radiation().unwrap(), Radiation::Xray);
    }

    // Invariant I2: --d2o/--exchange go through Fraction.
    #[test]
    fn neutron_builds_validated_fractions() {
        let r = parse(&["--radiation", "neutron", "--d2o", "0.42"])
            .unwrap()
            .radiation()
            .unwrap();
        assert_eq!(
            r,
            Radiation::Neutron {
                d2o: crate::Fraction::new(0.42).unwrap(),
                exchange: crate::Fraction::new(crate::DEFAULT_EXCHANGE).unwrap(),
            }
        );
        let bad = parse(&["--radiation", "neutron", "--d2o", "1.2"]).unwrap();
        assert!(matches!(bad.radiation(), Err(Error::Validation(_))));
    }

    // Invariant I1: neutron parameters can't silently apply to an X-ray run.
    #[test]
    fn neutron_flags_require_neutron_and_d2o() {
        for argv in [
            &["--d2o", "1"][..],
            &["--exchange", "0.8"],
            &["--radiation", "neutron"],
            &["--radiation", "neutron", "--exchange", "0.8"],
        ] {
            let r = parse(argv).unwrap().radiation();
            assert!(matches!(r, Err(Error::Usage(_))), "{argv:?}: {r:?}");
        }
    }

    // Invariant I1: neutrons take ρ from the SLD, never from the e/Å³ flag.
    #[test]
    fn bulk_density_flag_conflicts_with_neutron() {
        let neutron = parse(&["--radiation", "neutron", "--d2o", "1"])
            .unwrap()
            .radiation()
            .unwrap();
        let argv = [
            "debye",
            "--excluded",
            "fraser",
            "--bulk-electron-density",
            "0.3",
        ];
        assert!(matches!(
            solvent_of(parse(&argv).unwrap(), &neutron),
            Err(Error::Usage(_))
        ));
        let xray = solvent_of(parse(&argv).unwrap(), &Radiation::Xray).unwrap();
        assert_eq!(xray.unwrap().bulk_electron_density, 0.3);
        // Unset flag gives the X-ray default.
        let unset = solvent_of(
            parse(&["debye", "--excluded", "fraser"]).unwrap(),
            &Radiation::Xray,
        );
        assert_eq!(
            unset.unwrap().unwrap().bulk_electron_density,
            SolventConfig::default().bulk_electron_density
        );
    }

    // Invariant I6: no fit flags → FitOptions::default().
    #[test]
    fn default_fit_options_are_unchanged() {
        assert_eq!(
            parse(&["-f", "d.dat"]).unwrap().fit_options(),
            FitOptions::default()
        );
    }

    // c₂ scales the H2O amplitude, which already follows x_D, so neutron
    // shell-excess bounds equal the X-ray ones.
    #[test]
    fn c2_default_bounds_ignore_radiation() {
        let n = parse(&["--radiation", "neutron", "--d2o", "1", "-f", "d.dat"]).unwrap();
        assert_eq!(n.fit_options().c2_bounds, crate::fit::DEFAULT_C2_BOUNDS);
        let explicit = parse(&[
            "--radiation",
            "neutron",
            "--d2o",
            "1",
            "-f",
            "d.dat",
            "--fit-c2-bounds",
            "0",
            "0.05",
        ])
        .unwrap();
        assert_eq!(explicit.fit_options().c2_bounds, (0.0, 0.05));
    }

    #[test]
    fn fit_flags_map_to_options() {
        let o = parse(&[
            "-f",
            "d.dat",
            "--background",
            "--smear",
            "--residual",
            "huber",
            "--huber-delta",
            "2",
        ])
        .unwrap()
        .fit_options();
        assert!(o.background && o.smear);
        assert_eq!(o.residual, Residual::Huber(2.0));
        let log = parse(&["-f", "d.dat", "--residual", "log"])
            .unwrap()
            .fit_options();
        assert_eq!(log.residual, Residual::Log);
    }

    #[test]
    fn fit_flags_require_fit() {
        for flag in [&["--background"][..], &["--smear"], &["--residual", "log"]] {
            assert!(parse(flag).is_err(), "{flag:?}");
        }
    }
}
