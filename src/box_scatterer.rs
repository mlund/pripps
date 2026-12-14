//! Scattering from a periodic box of identical molecules, frame by frame.
//!
//! A small public face over the direct (explicit q-vector) transform for
//! callers that generate frames themselves, such as a Monte Carlo run, rather
//! than reading structure files.

use crate::explicit::DirectTransform;
use crate::formfactor::{FormFactorMap, formfactors_from_yaml_str};
use crate::structure::Structure;
use crate::{AtomKind, Error, FindByName, IntensityCalculator, QGrid, Radiation, Result, Vector3};

/// Box intensity and per-molecule self term, averaged over q-vectors of
/// equal length. `S_eff = total / self_term`; `P = self_term / n_molecules`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoxIntensity {
    /// Scattering vector magnitudes (Å⁻¹), ascending.
    pub q: Vec<f64>,
    /// `|Σ_m F_m(q)|²`
    pub total: Vec<f64>,
    /// `Σ_m |F_m(q)|²`
    pub self_term: Vec<f64>,
}

/// Evaluates box and self intensities for frames of a fixed set of molecules.
pub struct BoxScatterer {
    /// Form-factor id of every bead in the box, molecule after molecule.
    ids: Vec<usize>,
    grid: QGrid,
    backend: Backend,
}

// One per scatterer, so variant size is irrelevant; which side is larger
// differs between native and wasm wgpu.
#[allow(clippy::large_enum_variant)]
enum Backend {
    Cpu(DirectTransform),
    #[cfg(feature = "gpu")]
    Gpu(crate::gpu::GpuDirectTransform),
}

impl BoxScatterer {
    /// GPU version of [`new_cpu`](Self::new_cpu), with phases in f32. Fails
    /// if no GPU adapter is available, so callers can fall back to the CPU.
    #[cfg(feature = "gpu")]
    pub async fn new_gpu(
        formfactors_yaml: &str,
        molecule_kinds: &[impl AsRef<str>],
        n_molecules: usize,
        grid: QGrid,
    ) -> Result<Self> {
        Self::new_gpu_with(
            formfactors_yaml,
            Radiation::Xray,
            molecule_kinds,
            n_molecules,
            grid,
        )
        .await
    }

    /// GPU version of [`new_cpu_with`](Self::new_cpu_with).
    #[cfg(feature = "gpu")]
    pub async fn new_gpu_with(
        formfactors_yaml: &str,
        radiation: Radiation,
        molecule_kinds: &[impl AsRef<str>],
        n_molecules: usize,
        grid: QGrid,
    ) -> Result<Self> {
        let (formfactors, ids) =
            prepare(formfactors_yaml, &radiation, molecule_kinds, n_molecules)?;
        let transform = crate::gpu::GpuDirectTransform::new_async(formfactors, grid.clone())
            .await?
            .with_num_molecules(n_molecules);
        Ok(Self {
            ids,
            grid,
            backend: Backend::Gpu(transform),
        })
    }

    /// `formfactors_yaml` is the text of a pripps form-factor file;
    /// `molecule_kinds` names each bead of one molecule, matched exactly
    /// against the file's kinds (no united-atom resolution, which needs
    /// atomistic residue context). Positions passed to
    /// [`evaluate`](Self::evaluate) are `n_molecules` such molecules in order.
    /// `grid` sets the sampled q-vectors; its largest |q| must stay inside
    /// the form factors' range.
    pub fn new_cpu(
        formfactors_yaml: &str,
        molecule_kinds: &[impl AsRef<str>],
        n_molecules: usize,
        grid: QGrid,
    ) -> Result<Self> {
        Self::new_cpu_with(
            formfactors_yaml,
            Radiation::Xray,
            molecule_kinds,
            n_molecules,
            grid,
        )
    }

    /// As [`new_cpu`](Self::new_cpu), for a form-factor file of `radiation`
    /// such as [`crate::NEUTRON_RESIDUE_FORM_FACTORS`]. Under neutrons each
    /// bead's excluded solvent is subtracted at the density the D2O fraction gives.
    ///
    /// # Errors
    /// As [`new_cpu`](Self::new_cpu); also [`Error::Usage`] if the file is
    /// for another radiation.
    pub fn new_cpu_with(
        formfactors_yaml: &str,
        radiation: Radiation,
        molecule_kinds: &[impl AsRef<str>],
        n_molecules: usize,
        grid: QGrid,
    ) -> Result<Self> {
        let (formfactors, ids) =
            prepare(formfactors_yaml, &radiation, molecule_kinds, n_molecules)?;
        let transform =
            DirectTransform::from_grid(formfactors, grid.clone()).with_num_molecules(n_molecules);
        Ok(Self {
            ids,
            grid,
            backend: Backend::Cpu(transform),
        })
    }

    /// Async because the GPU result is read back asynchronously in the
    /// browser. The CPU version completes immediately; the native GPU version
    /// blocks its thread while the device runs, as wgpu offers no wakeup.
    pub async fn evaluate(
        &self,
        positions: &[[f64; 3]],
        box_sides: [f64; 3],
    ) -> Result<BoxIntensity> {
        if positions.len() != self.ids.len() {
            return Err(Error::usage(format!(
                "expected {} bead positions, got {}",
                self.ids.len(),
                positions.len()
            )));
        }
        if !box_sides.iter().all(|&l| l.is_finite() && l > 0.0) {
            return Err(Error::usage(format!("invalid box sides {box_sides:?}")));
        }
        self.grid.check_box(box_sides)?;
        let structure = Structure {
            pos: positions.iter().map(|&p| Vector3::from(p)).collect(),
            ids: self.ids.clone(),
            box_sides: Some(Vector3::from(box_sides)),
        };
        let intensity = match &self.backend {
            Backend::Cpu(transform) => transform.calc_intensities(&structure)?,
            #[cfg(feature = "gpu")]
            Backend::Gpu(transform) => transform.calc_intensities_async(&structure).await?,
        };
        // Both backends set it when split into molecules; zeros keep the
        // lengths matched even if a degenerate path ever leaves it out.
        let self_term = intensity
            .self_term
            .unwrap_or_else(|| vec![0.0; intensity.q.len()]);
        Ok(BoxIntensity {
            self_term,
            q: intensity.q,
            total: intensity.total,
        })
    }
}

/// Form factors and box ids, shared by both constructors so their checks
/// can't drift apart.
fn prepare(
    formfactors_yaml: &str,
    radiation: &Radiation,
    molecule_kinds: &[impl AsRef<str>],
    n_molecules: usize,
) -> Result<(FormFactorMap, Vec<usize>)> {
    if n_molecules == 0 || molecule_kinds.is_empty() {
        return Err(Error::usage(
            "a box needs at least one molecule with one bead",
        ));
    }
    // Box scattering has no separate solvent term. X-ray box tables already
    // fold it in; neutron ones can't, since it depends on x_D.
    let formfactors =
        formfactors_from_yaml_str(formfactors_yaml, radiation)?.without_separate_solvent()?;
    let ids = box_ids(&formfactors, molecule_kinds, n_molecules)?;
    Ok((formfactors, ids))
}

/// Form-factor ids for `n_molecules` copies of one molecule's beads. An
/// unknown kind is an error rather than a silent zero contribution.
fn box_ids(
    formfactors: &FormFactorMap,
    molecule_kinds: &[impl AsRef<str>],
    n_molecules: usize,
) -> Result<Vec<usize>> {
    let kinds: Vec<AtomKind> = formfactors.kinds().cloned().collect();
    let id_of = |name: &str| {
        kinds
            .find_name(name)
            .ok_or_else(|| Error::usage(format!("no form factor for bead kind '{name}'")))
    };
    let molecule: Vec<usize> = molecule_kinds
        .iter()
        .map(|kind| id_of(kind.as_ref()))
        .collect::<Result<_>>()?;
    Ok(molecule.repeat(n_molecules))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const UNIT: &str = "X: { formfactor: !Constant 1.0 }\n";

    fn evaluate(scatterer: &BoxScatterer, positions: &[[f64; 3]], l: f64) -> BoxIntensity {
        pollster::block_on(scatterer.evaluate(positions, [l; 3])).unwrap()
    }

    /// CPU, and with the `gpu` feature also the GPU, which must exist then:
    /// every lattice test runs on both backends.
    fn backends(kinds: &[&str], n: usize, grid: &QGrid) -> Vec<(&'static str, BoxScatterer)> {
        let backends = vec![(
            "cpu",
            BoxScatterer::new_cpu(UNIT, kinds, n, grid.clone()).unwrap(),
        )];
        #[cfg(feature = "gpu")]
        let mut backends = backends;
        #[cfg(feature = "gpu")]
        backends.push((
            "gpu",
            pollster::block_on(BoxScatterer::new_gpu(UNIT, kinds, n, grid.clone()))
                .expect("GPU adapter required with --features gpu"),
        ));
        backends
    }

    /// f32 phases on the GPU.
    const TOLERANCE: f64 = 1e-5;

    /// Bin 1 holds n = (1,0,0)-type (3) and (1,1,0)-type (6) vectors. For two
    /// points L/4 apart along x, |1 + e^{iπh/2}|² is 2 for h = ±1 and 4 for
    /// h = 0: x gives 2, y and z 4 each, the four (±1,·,·) diagonals 2 each,
    /// (0,1,±1) 4 each; 26 over 9 vectors.
    #[test]
    fn lattice_bin_gives_the_worked_intensity() {
        let grid = QGrid::lattice([40.0; 3], 0.225, usize::MAX).unwrap();
        for (name, scatterer) in backends(&["X"], 2, &grid) {
            let result = evaluate(&scatterer, &[[0.0; 3], [10.0, 0.0, 0.0]], 40.0);
            assert_eq!(result.q, grid.q(), "{name}");
            approx::assert_relative_eq!(result.total[0], 26.0 / 9.0, max_relative = TOLERANCE);
            approx::assert_relative_eq!(result.self_term[0], 2.0, max_relative = TOLERANCE);
        }
    }

    #[test]
    fn lattice_results_ignore_wrapping_by_the_box() {
        let grid = QGrid::lattice([40.0; 3], 0.6, 20).unwrap();
        let inside = [
            [1.0, 2.0, 3.0],
            [2.5, 2.0, 3.0],
            [20.0, 7.0, 11.0],
            [21.0, 8.0, 11.5],
        ];
        let mut shifted = inside;
        shifted[2][1] -= 40.0;
        shifted[3][1] -= 40.0;
        for (name, scatterer) in backends(&["X", "X"], 2, &grid) {
            let (a, b) = (
                evaluate(&scatterer, &inside, 40.0),
                evaluate(&scatterer, &shifted, 40.0),
            );
            for (x, y) in a.total.iter().zip(&b.total) {
                approx::assert_relative_eq!(x, y, max_relative = TOLERANCE, epsilon = TOLERANCE);
            }
            assert_eq!(a.q.len(), grid.q().len(), "{name}");
        }
    }

    /// Uncorrelated points: ⟨|Σ e^{iq·r}|²⟩ = N per vector, so total/N ≈ 1
    /// in every bin, within the noise of its vector count.
    #[test]
    fn random_points_scatter_as_an_ideal_gas() {
        let (n, l) = (400, 60.0);
        let grid = QGrid::lattice([l; 3], 0.8, 200).unwrap();
        let mut seed = 12345u64;
        let mut uniform = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * l
        };
        let positions: Vec<[f64; 3]> = (0..n).map(|_| [uniform(), uniform(), uniform()]).collect();
        for (name, scatterer) in backends(&["X"], n, &grid) {
            let result = evaluate(&scatterer, &positions, l);
            for (k, &count) in grid.vectors_per_bin().iter().enumerate() {
                // Exponential |ρ|²/N per vector: relative error 1/√count; 4σ.
                let s = result.total[k] / n as f64;
                assert!(
                    (s - 1.0).abs() < 4.0 / (count as f64).sqrt(),
                    "{name} bin {k}: {s}"
                );
            }
        }
    }

    #[test]
    fn a_box_other_than_the_grids_is_an_error() {
        let grid = QGrid::lattice([40.0; 3], 0.3, 10).unwrap();
        let scatterer = BoxScatterer::new_cpu(UNIT, &["X"], 1, grid).unwrap();
        assert!(pollster::block_on(scatterer.evaluate(&[[0.0; 3]], [41.0; 3])).is_err());
    }

    /// More q-vectors than one GPU dispatch dimension allows (65 535).
    #[test]
    fn one_point_scatters_one_on_a_large_grid() {
        let grid = QGrid::lattice([405.0; 3], 0.5, usize::MAX).unwrap();
        assert!(grid.vectors_per_bin().iter().sum::<usize>() > 65_535);
        for (name, scatterer) in backends(&["X"], 1, &grid) {
            let result = evaluate(&scatterer, &[[3.0, 2.0, 1.0]], 405.0);
            for total in &result.total {
                approx::assert_relative_eq!(*total, 1.0, max_relative = TOLERANCE);
            }
            assert_eq!(result.total.len(), grid.q().len(), "{name}");
        }
    }

    /// Two unit scatterers L/4 apart along x: each q-vector gives
    /// |1 + exp(iq·d)|² = 2 + 2cos(q_x d), with q_x d = ±π/2 or 0. Averaged
    /// per Miller shell: [100] (2+4+4)/3, [110] (4·2+2·4)/6, [111] 2.
    #[test]
    fn two_point_scatterers_give_the_worked_intensity() {
        let scatterer = BoxScatterer::new_cpu(UNIT, &["X"], 2, QGrid::miller(1)).unwrap();
        let result = evaluate(&scatterer, &[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], 40.0);
        let two_pi_over_l = std::f64::consts::TAU / 40.0;
        let expected_q = [1.0, 2f64.sqrt(), 3f64.sqrt()].map(|s| s * two_pi_over_l);
        for (q, expected) in result.q.iter().zip(expected_q) {
            approx::assert_relative_eq!(*q, expected, max_relative = 1e-12);
        }
        let expected_total = [10.0 / 3.0, 8.0 / 3.0, 2.0];
        for (total, expected) in result.total.iter().zip(expected_total) {
            approx::assert_relative_eq!(*total, expected, max_relative = 1e-12);
        }
        assert_eq!(result.self_term, [2.0; 3]);
    }

    /// q-vectors are commensurate with the box, so molecules need no
    /// unwrapping: moving one by a box length changes nothing.
    #[test]
    fn moving_a_molecule_by_the_box_length_changes_nothing() {
        let scatterer = BoxScatterer::new_cpu(UNIT, &["X", "X"], 2, QGrid::miller(3)).unwrap();
        let inside = [
            [1.0, 2.0, 3.0],
            [2.5, 2.0, 3.0],
            [20.0, 7.0, 11.0],
            [21.0, 8.0, 11.5],
        ];
        let mut shifted = inside;
        shifted[2][0] += 40.0;
        shifted[3][0] += 40.0;
        let (a, b) = (
            evaluate(&scatterer, &inside, 40.0),
            evaluate(&scatterer, &shifted, 40.0),
        );
        for (x, y) in a.total.iter().zip(&b.total) {
            approx::assert_relative_eq!(x, y, max_relative = 1e-9);
        }
    }

    /// An all-bead box with many q-vectors per axis: tens of thousands of
    /// beads still match an explicit sin/cos sum, bin by bin.
    #[test]
    fn large_bead_box_matches_brute_force() {
        let (l, n_molecules, beads) = (200.0, 500, 50);
        let grid = QGrid::lattice([l; 3], 0.5, 2).unwrap();
        let scatterer =
            BoxScatterer::new_cpu(UNIT, &vec!["X"; beads], n_molecules, grid.clone()).unwrap();
        let positions: Vec<[f64; 3]> = (0..n_molecules * beads)
            .map(|i| {
                let t = i as f64;
                [
                    (7.31 * t) % l,
                    (3.17 * t + 0.5 * t.sqrt()) % l,
                    (11.73 * t) % l,
                ]
            })
            .collect();
        let result = evaluate(&scatterer, &positions, l);

        let rows = grid
            .indices()
            .iter()
            .map(|n| {
                let q = Vector3::new(n[0].into(), n[1].into(), n[2].into()) * TAU / l;
                let amplitude = |p: &[[f64; 3]]| {
                    p.iter().fold((0.0, 0.0), |(re, im), r| {
                        let qr = q.dot(&Vector3::from(*r));
                        (re + qr.cos(), im + qr.sin())
                    })
                };
                let (mut re, mut im, mut self_term) = (0.0, 0.0, 0.0);
                for molecule in positions.chunks(beads) {
                    let (a, b) = amplitude(molecule);
                    (re, im, self_term) = (re + a, im + b, self_term + a * a + b * b);
                }
                (q.norm(), [re * re + im * im, self_term])
            })
            .collect();
        let expected = grid.group(rows);
        for ((total, self_term), (_, [e_total, e_self])) in
            result.total.iter().zip(&result.self_term).zip(&expected)
        {
            approx::assert_relative_eq!(*total, *e_total, max_relative = 1e-8);
            approx::assert_relative_eq!(*self_term, *e_self, max_relative = 1e-8);
        }
    }

    /// A bead without a form factor would silently scatter nothing.
    #[test]
    fn unknown_bead_kind_is_an_error_naming_it() {
        let error = BoxScatterer::new_cpu(UNIT, &["X", "NTR"], 1, QGrid::miller(1))
            .err()
            .unwrap();
        assert!(error.to_string().contains("NTR"), "{error}");
    }

    /// The GPU evaluates the phases in f32, so it agrees with the CPU only
    /// to f32 precision.
    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_matches_cpu() {
        let kinds = ["X", "X", "X"];
        let positions: Vec<[f64; 3]> = (0..12)
            .map(|i| {
                let t = i as f64;
                [
                    (7.3 * t) % 50.0,
                    (3.1 * t * t) % 50.0,
                    (11.7 * t + 2.0) % 50.0,
                ]
            })
            .collect();
        let grids = [
            QGrid::miller(4),
            QGrid::lattice([50.0; 3], 0.6, 30).unwrap(),
        ];
        for grid in grids {
            let gpu = pollster::block_on(BoxScatterer::new_gpu(UNIT, &kinds, 4, grid.clone()))
                .expect("GPU adapter required with --features gpu");
            let cpu = BoxScatterer::new_cpu(UNIT, &kinds, 4, grid).unwrap();
            let (a, b) = (
                evaluate(&cpu, &positions, 50.0),
                evaluate(&gpu, &positions, 50.0),
            );
            assert_eq!(a.q, b.q);
            for (x, y) in a
                .total
                .iter()
                .chain(&a.self_term)
                .zip(b.total.iter().chain(&b.self_term))
            {
                approx::assert_relative_eq!(x, y, max_relative = 1e-4, epsilon = 1e-4);
            }
        }
    }

    /// The path `pripps direct --num-molecules` takes: form factors and beads
    /// read from files. BoxScatterer must resolve the same names to the same
    /// form factors from YAML text.
    #[test]
    fn matches_the_file_based_direct_path() {
        let yaml_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/poly_amino_acid_combined.yaml"
        );
        let kinds = ["LYS", "GLU", "ALA"];
        let positions = [
            [1.0, 2.0, 3.0],
            [4.5, 2.0, 3.5],
            [3.0, 5.0, 1.0],
            [20.0, 21.0, 19.0],
            [23.5, 20.5, 22.0],
            [21.0, 24.0, 18.5],
        ];
        let l = 60.0;
        let mut xyz = format!("{}\nfixture\n", positions.len());
        for (kind, [x, y, z]) in kinds.iter().cycle().zip(&positions) {
            xyz += &format!("{kind} {x} {y} {z}\n");
        }
        let dir = tempfile::tempdir().unwrap();
        let xyz_path = dir.path().join("box.xyz");
        std::fs::write(&xyz_path, xyz).unwrap();

        let formfactors = crate::formfactor::read_formfactors(
            std::path::Path::new(yaml_path),
            &crate::Radiation::Xray,
        )
        .unwrap();
        let atomkinds: Vec<_> = formfactors.kinds().cloned().collect();
        let mut structure = Structure::from_file(&xyz_path, &atomkinds).unwrap();
        structure.box_sides = Some(Vector3::from([l; 3]));
        let reference = DirectTransform::new(formfactors, 3, None)
            .with_num_molecules(2)
            .calc_intensities(&structure)
            .unwrap();

        let yaml = std::fs::read_to_string(yaml_path).unwrap();
        let scatterer = BoxScatterer::new_cpu(&yaml, &kinds, 2, QGrid::miller(3)).unwrap(); // |q| ≤ 0.54 Å⁻¹, inside the 0.75 range of residue form factors
        let result = evaluate(&scatterer, &positions, l);
        assert_eq!(result.q, reference.q);
        assert_eq!(result.total, reference.total);
        assert_eq!(Some(result.self_term), reference.self_term);
    }

    fn neutron(d2o: f64) -> Radiation {
        Radiation::Neutron {
            d2o: crate::Fraction::new(d2o).unwrap(),
            exchange: crate::Fraction::new(1.0).unwrap(),
        }
    }

    // Invariant I5: a neutron bead scatters as F − ρ(x_D)·V. Linear in u
    // (m is the mean), so F(u) = 10 + 10u exactly.
    #[test]
    fn neutron_bead_subtracts_its_excluded_solvent() {
        const YAML: &str = "radiation: neutron\n\
            X: { formfactor: !Exchange { h: !Constant 10.0, m: !Constant 15.0, d: !Constant 20.0 }, \
                 excluded_solvent: !Constant 100.0 }\n";
        for x in [0.0, 0.42, 1.0] {
            let radiation = neutron(x);
            let scatterer =
                BoxScatterer::new_cpu_with(YAML, radiation, &["X"], 1, QGrid::miller(1)).unwrap();
            let result = evaluate(&scatterer, &[[0.0; 3]], 40.0);
            let amplitude = 10.0 + 10.0 * x - 100.0 * radiation.neutron_sld().unwrap();
            for (total, self_term) in result.total.iter().zip(&result.self_term) {
                approx::assert_relative_eq!(*total, amplitude * amplitude, max_relative = 1e-12);
                approx::assert_relative_eq!(
                    *self_term,
                    amplitude * amplitude,
                    max_relative = 1e-12
                );
            }
        }
    }

    fn self_term(yaml: &str, kind: &str, radiation: Radiation) -> Vec<f64> {
        let scatterer =
            BoxScatterer::new_cpu_with(yaml, radiation, &[kind], 1, QGrid::miller(1)).unwrap();
        evaluate(&scatterer, &[[0.0; 3]], 40.0).self_term
    }

    // An alias scatters as its target, excluded solvent included (#28), also
    // when that solvent is itself an alias.
    #[test]
    fn alias_takes_its_targets_excluded_solvent() {
        const SOLVENTS: [&str; 2] = ["!Constant 100.0", "!Alias H2O"];
        for solvent in SOLVENTS {
            let yaml = format!(
                "radiation: neutron\n\
                 H2O: {{ formfactor: !Constant 1.0, excluded_solvent: !Constant 100.0 }}\n\
                 CYS: {{ formfactor: !Constant 10.0, excluded_solvent: {solvent} }}\n\
                 CYX: {{ formfactor: !Alias CYS }}\n"
            );
            let radiation = neutron(0.0);
            assert_eq!(
                self_term(&yaml, "CYX", radiation),
                self_term(&yaml, "CYS", radiation),
                "{solvent}"
            );
        }
    }

    // An alias to an undefined kind is an error, never a silent zero.
    #[test]
    fn alias_to_an_undefined_kind_is_an_error() {
        const YAML: &str = "radiation: neutron\n\
            CYS: { formfactor: !Constant 10.0, excluded_solvent: !Constant 100.0 }\n\
            CYX: { formfactor: !Alias NOPE }\n";
        let made = BoxScatterer::new_cpu_with(YAML, neutron(0.0), &["CYX"], 1, QGrid::miller(1));
        let error = made.err().unwrap();
        assert!(error.to_string().contains("NOPE"), "{error}");
    }

    // An alias with its own excluded solvent keeps it.
    #[test]
    fn alias_keeps_its_own_excluded_solvent() {
        const YAML: &str = "radiation: neutron\n\
            CYS: { formfactor: !Constant 10.0, excluded_solvent: !Constant 100.0 }\n\
            CYX: { formfactor: !Alias CYS, excluded_solvent: !Constant 50.0 }\n";
        let radiation = neutron(0.0);
        let amplitude = 10.0 - 50.0 * radiation.neutron_sld().unwrap();
        for p in self_term(YAML, "CYX", radiation) {
            approx::assert_relative_eq!(p, amplitude * amplitude, max_relative = 1e-12);
        }
    }

    // Invariants I1, I6: an X-ray box is unchanged by the explicit radiation,
    // and a neutron file is refused for X-rays.
    #[test]
    fn radiation_constructor_keeps_xray_and_checks_the_file() {
        let positions = [[0.0; 3], [10.0, 0.0, 0.0]];
        let old = BoxScatterer::new_cpu(UNIT, &["X"], 2, QGrid::miller(2)).unwrap();
        let new =
            BoxScatterer::new_cpu_with(UNIT, Radiation::Xray, &["X"], 2, QGrid::miller(2)).unwrap();
        assert_eq!(
            evaluate(&old, &positions, 40.0),
            evaluate(&new, &positions, 40.0)
        );
        assert!(
            BoxScatterer::new_cpu(
                crate::NEUTRON_RESIDUE_FORM_FACTORS,
                &["ALA"],
                1,
                QGrid::miller(1)
            )
            .is_err()
        );
        assert!(
            BoxScatterer::new_cpu_with(UNIT, neutron(1.0), &["X"], 1, QGrid::miller(1)).is_err()
        );
    }

    #[test]
    fn neutron_residue_box_is_finite() {
        let kinds = ["LYS", "GLY"];
        let scatterer = BoxScatterer::new_cpu_with(
            crate::NEUTRON_RESIDUE_FORM_FACTORS,
            neutron(1.0),
            &kinds,
            1,
            QGrid::miller(1),
        )
        .unwrap();
        let result = evaluate(&scatterer, &[[0.0; 3], [3.8, 0.0, 0.0]], 200.0);
        assert!(result.total.iter().all(|i| i.is_finite() && *i > 0.0));
    }

    #[test]
    fn empty_box_is_an_error() {
        assert!(BoxScatterer::new_cpu(UNIT, &["X"], 0, QGrid::miller(1)).is_err());
        assert!(BoxScatterer::new_cpu(UNIT, &[] as &[&str], 2, QGrid::miller(1)).is_err());
    }

    /// A zero, negative or NaN side would give inf/NaN curves, not an error.
    #[test]
    fn invalid_box_is_an_error() {
        let scatterer = BoxScatterer::new_cpu(UNIT, &["X"], 1, QGrid::miller(1)).unwrap();
        for sides in [
            [0.0, 40.0, 40.0],
            [40.0, -1.0, 40.0],
            [40.0, 40.0, f64::NAN],
        ] {
            assert!(pollster::block_on(scatterer.evaluate(&[[0.0; 3]], sides)).is_err());
        }
    }

    #[test]
    fn wrong_number_of_positions_is_an_error() {
        let scatterer = BoxScatterer::new_cpu(UNIT, &["X"], 2, QGrid::miller(1)).unwrap();
        let result = pollster::block_on(scatterer.evaluate(&[[0.0; 3]], [40.0; 3]));
        assert!(result.is_err());
    }
}
