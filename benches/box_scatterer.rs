// Copyright 2026 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.

//! CPU `BoxScatterer::evaluate` on lattice grids, sized like a many-body
//! run: one point per body (mass centres) and residue beads per body.
//! With `--features gpu`, the same cases also run on the GPU backend.
//!
//! Run:
//! ```sh
//! cargo bench --bench box_scatterer [--features gpu]
//! ```

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use pripps::{BoxScatterer, QGrid, RESIDUE_FORM_FACTORS};
use std::hint::black_box;

const N_BODIES: usize = 200;
/// 200 bodies at 5 mM.
const BOX: f64 = 405.0;
const Q_MAX: f64 = 0.5;
const RESIDUES: [&str; 20] = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
];

/// Deterministic, roughly uniform positions in the box.
fn positions(n: usize) -> Vec<[f64; 3]> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * BOX
    };
    (0..n).map(|_| [next(), next(), next()]).collect()
}

/// CPU names carry no prefix, so saved CPU baselines still compare.
fn backends(yaml: &str, kinds: &[&str], grid: &QGrid) -> Vec<(&'static str, BoxScatterer)> {
    let cpu = BoxScatterer::new_cpu(yaml, kinds, N_BODIES, grid.clone()).unwrap();
    #[allow(unused_mut)]
    let mut backends = vec![("", cpu)];
    #[cfg(feature = "gpu")]
    backends.push((
        "gpu/",
        pollster::block_on(BoxScatterer::new_gpu(yaml, kinds, N_BODIES, grid.clone()))
            .expect("GPU adapter required with --features gpu"),
    ));
    backends
}

fn bench_box(c: &mut Criterion) {
    let mut group = c.benchmark_group("box_scatterer");
    group.sample_size(10);
    let grid = |cap| QGrid::lattice([BOX; 3], Q_MAX, cap).unwrap();

    let yaml = "COM: { formfactor: !Constant 1.0 }\n";
    let pos = positions(N_BODIES);
    for (prefix, scatterer) in backends(yaml, &["COM"], &grid(500)) {
        group.bench_function(format!("{prefix}centres"), |b| {
            b.iter(|| pollster::block_on(scatterer.evaluate(black_box(&pos), [BOX; 3])).unwrap())
        });
    }

    for beads in [50, 100] {
        let kinds: Vec<&str> = (0..beads).map(|i| RESIDUES[i % RESIDUES.len()]).collect();
        let pos = positions(N_BODIES * beads);
        for (prefix, scatterer) in backends(RESIDUE_FORM_FACTORS, &kinds, &grid(16)) {
            group.bench_function(BenchmarkId::new(format!("{prefix}beads"), beads), |b| {
                b.iter(|| {
                    pollster::block_on(scatterer.evaluate(black_box(&pos), [BOX; 3])).unwrap()
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_box);
criterion_main!(benches);
