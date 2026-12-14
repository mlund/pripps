// Copyright 2026 Mikael Lund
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

//! Box amplitudes on integer reciprocal-lattice q-vectors.

use crate::{Result, Vector3, formfactor::FormFactorMap};
use itertools::Itertools;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::ops::{AddAssign, Range};

/// Sums over a fixed set of lattice q-vectors q = 2π(n_x/L_x, n_y/L_y, n_z/L_z).
///
/// Loops atom by atom, so each atom needs only three short phase tables.
/// Vectors sharing (n_x, n_y) form a row: its x·y phase is one product,
/// and the row's inner loop is a z-table lookup and a complex multiply.
#[derive(Debug)]
pub(crate) struct LatticeSum {
    /// Largest |n| per axis; tables hold n = -n_max..=n_max.
    n_max: [usize; 3],
    rows: Vec<Row>,
    /// Lattice indices in row order.
    indices: Vec<[i32; 3]>,
    /// z-table index (n_z + n_max) per vector, in row order.
    z: Vec<usize>,
    /// Input position of each vector in row order.
    order: Vec<usize>,
}

/// Vectors `start..end` (row order) share these x and y table indices.
#[derive(Debug)]
struct Row {
    x: usize,
    y: usize,
    start: usize,
    end: usize,
}

/// One molecule's positions and kinds.
type Molecule<'a> = (&'a [Vector3], &'a [usize]);

impl LatticeSum {
    pub(crate) fn new(indices: &[[i32; 3]]) -> Self {
        let n_max = [0, 1, 2].map(|a| {
            indices
                .iter()
                .map(|n| n[a].unsigned_abs() as usize)
                .max()
                .unwrap_or(0)
        });
        let mut order: Vec<usize> = (0..indices.len()).collect();
        order.sort_by_key(|&i| indices[i]);
        let indices: Vec<[i32; 3]> = order.iter().map(|&i| indices[i]).collect();
        let offset = |n: &[i32; 3], a: usize| (n[a] + n_max[a] as i32) as usize;

        let mut rows: Vec<Row> = Vec::new();
        for (s, n) in indices.iter().enumerate() {
            let (x, y) = (offset(n, 0), offset(n, 1));
            match rows.last_mut() {
                Some(row) if row.x == x && row.y == y => row.end = s + 1,
                _ => rows.push(Row {
                    x,
                    y,
                    start: s,
                    end: s + 1,
                }),
            }
        }
        let z = indices.iter().map(|n| offset(n, 2)).collect();
        Self {
            n_max,
            rows,
            indices,
            z,
            order,
        }
    }

    /// (|q|, [|Σ_m F_m|², Σ_m |F_m|²]) per q-vector, in the order given to `new`, for
    /// `n_molecules` equal, contiguous molecules. Results don't depend on
    /// thread scheduling; per-thread buffers stay within a fixed budget.
    pub(crate) fn intensities(
        &self,
        pos: &[Vector3],
        kinds: &[usize],
        formfactors: &FormFactorMap,
        n_molecules: usize,
        box_sides: &Vector3,
    ) -> Result<Vec<(f64, [f64; 2])>> {
        self.sum(pos, kinds, formfactors, n_molecules, box_sides, None)
    }

    /// As [`Self::intensities`], with at most `max_tile_q` q-vectors per tile.
    #[cfg(test)]
    fn intensities_tiled(
        &self,
        pos: &[Vector3],
        kinds: &[usize],
        formfactors: &FormFactorMap,
        n_molecules: usize,
        box_sides: &Vector3,
        max_tile_q: usize,
    ) -> Result<Vec<(f64, [f64; 2])>> {
        self.sum(
            pos,
            kinds,
            formfactors,
            n_molecules,
            box_sides,
            Some(max_tile_q),
        )
    }

    /// Row ranges of at most `max_q` vectors, but never splitting a row.
    fn tiles(&self, max_q: usize) -> Vec<Tile> {
        let mut tiles: Vec<Tile> = Vec::new();
        for (i, row) in self.rows.iter().enumerate() {
            match tiles.last_mut() {
                Some(tile) if row.end - tile.q.start <= max_q.max(1) => {
                    tile.rows.end = i + 1;
                    tile.q.end = row.end;
                }
                _ => tiles.push(Tile {
                    rows: i..i + 1,
                    q: row.start..row.end,
                }),
            }
        }
        tiles
    }

    fn sum(
        &self,
        pos: &[Vector3],
        kinds: &[usize],
        formfactors: &FormFactorMap,
        n_molecules: usize,
        box_sides: &Vector3,
        max_tile_q: Option<usize>,
    ) -> Result<Vec<(f64, [f64; 2])>> {
        assert_eq!(pos.len(), kinds.len(), "one kind per position");
        let q: Vec<f64> = self
            .indices
            .iter()
            // Operation order as in `explicit::to_directions`, so |q| matches
            // the GPU backend's bit for bit.
            .map(|n| {
                (TAU * Vector3::from(n.map(f64::from)))
                    .component_div(box_sides)
                    .norm()
            })
            .collect();
        let kind_ff: Vec<Vec<f64>> = formfactors
            .form_factors()
            .map(|ff| q.iter().map(|&q| ff.eval(q)).try_collect())
            .try_collect()?;

        let size = (pos.len() / n_molecules.max(1)).max(1);
        let molecules: Vec<Molecule> = pos.chunks(size).zip(kinds.chunks(size)).collect();
        // A few groups per thread balance load; each holds N_q buffers.
        let n_groups = 4 * rayon::current_num_threads();
        let sum_groups =
            |items: &[Molecule], per_group: usize, close: bool, tile: &Tile| -> Vec<Sums> {
                items
                    .par_chunks(per_group)
                    .map(|group| {
                        let mut sums = Sums::new(tile.q.len(), self.n_max);
                        for &(pos, kinds) in group {
                            sums.add_atoms(self, tile, pos, kinds, &kind_ff, box_sides, close);
                        }
                        sums
                    })
                    .collect()
            };

        // Groups are added in a fixed order, so results are reproducible.
        let mut acc = Sums::new(q.len(), self.n_max);
        for tile in
            self.tiles(max_tile_q.unwrap_or_else(|| GROUP_BUDGET / (n_groups * Sums::BYTES_PER_Q)))
        {
            let r = tile.q.clone();
            if molecules.len() >= rayon::current_num_threads() {
                let per_group = molecules.len().div_ceil(n_groups);
                let groups = sum_groups(&molecules, per_group, true, &tile);
                add_in_order(&mut acc.total[r.clone()], &column(&groups, |g| &g.total));
                add_in_order(&mut acc.self_term[r], &column(&groups, |g| &g.self_term));
            } else {
                // Too few molecules to go round: split each one's atoms instead.
                for &(pos, kinds) in &molecules {
                    let per_part = pos.len().div_ceil(n_groups);
                    let parts: Vec<Molecule> =
                        pos.chunks(per_part).zip(kinds.chunks(per_part)).collect();
                    let groups = sum_groups(&parts, 1, false, &tile);
                    add_in_order(
                        &mut acc.molecule[r.clone()],
                        &column(&groups, |g| &g.molecule),
                    );
                    acc.close(r.clone());
                }
            }
        }

        let mut out = vec![(0.0, [0.0; 2]); self.order.len()];
        for (((&i, &q), a), &s) in self
            .order
            .iter()
            .zip(&q)
            .zip(&acc.total)
            .zip(&acc.self_term)
        {
            out[i] = (q, [a.norm_sqr(), s]);
        }
        Ok(out)
    }
}

/// Consecutive rows and the q-vectors (row order) they span.
struct Tile {
    rows: Range<usize>,
    q: Range<usize>,
}

/// Bytes of group buffers live at once, bounding memory on big grids
/// and many threads.
const GROUP_BUDGET: usize = 256 << 20;

/// One group's running Σ_m F_m and Σ_m |F_m|² over a tile's q-vectors.
struct Sums {
    total: Vec<Complex<f64>>,
    self_term: Vec<f64>,
    /// F_m of the molecule being summed; zero between molecules.
    molecule: Vec<Complex<f64>>,
    tables: Tables,
}

impl Sums {
    const BYTES_PER_Q: usize = 2 * size_of::<Complex<f64>>() + size_of::<f64>();

    fn new(n_q: usize, n_max: [usize; 3]) -> Self {
        Self {
            total: vec![Complex::new(0.0, 0.0); n_q],
            self_term: vec![0.0; n_q],
            molecule: vec![Complex::new(0.0, 0.0); n_q],
            tables: Tables::new(n_max),
        }
    }

    /// Adds the atoms' terms over `tile` to the open F_m; with `close`, the
    /// last atom also ends the molecule.
    #[allow(clippy::too_many_arguments)]
    fn add_atoms(
        &mut self,
        lattice: &LatticeSum,
        tile: &Tile,
        pos: &[Vector3],
        kinds: &[usize],
        kind_ff: &[Vec<f64>],
        box_sides: &Vector3,
        close: bool,
    ) {
        let last = if close { pos.len() - 1 } else { usize::MAX };
        for (j, (r, &kind)) in pos.iter().zip(kinds).enumerate() {
            self.tables.fill(r, box_sides);
            let (tables, ff) = (&self.tables, &kind_ff[kind]);
            for row in &lattice.rows[tile.rows.clone()] {
                let xy = tables.x[row.x] * tables.y[row.y];
                let range = row.start..row.end;
                let local = row.start - tile.q.start..row.end - tile.q.start;
                let terms = lattice.z[range.clone()]
                    .iter()
                    .zip(&ff[range])
                    .map(|(&z, &f)| xy * tables.z[z] * f);
                if j != last {
                    self.molecule[local]
                        .iter_mut()
                        .zip(terms)
                        .for_each(|(m, t)| *m += t);
                } else {
                    // Fused `close`: saves a pass over all q-vectors per
                    // molecule, i.e. per atom for point scatterers.
                    for (((m, a), s), t) in self.molecule[local.clone()]
                        .iter_mut()
                        .zip(&mut self.total[local.clone()])
                        .zip(&mut self.self_term[local])
                        .zip(terms)
                    {
                        let f_m = *m + t;
                        *a += f_m;
                        *s += f_m.norm_sqr();
                        *m = Complex::new(0.0, 0.0);
                    }
                }
            }
        }
    }

    /// Ends the open molecule over `q`: F_m into both sums, then reset.
    fn close(&mut self, q: Range<usize>) {
        for ((m, a), s) in self.molecule[q.clone()]
            .iter_mut()
            .zip(&mut self.total[q.clone()])
            .zip(&mut self.self_term[q])
        {
            *a += *m;
            *s += m.norm_sqr();
            *m = Complex::new(0.0, 0.0);
        }
    }
}

fn column<'a, T>(groups: &'a [Sums], field: impl Fn(&'a Sums) -> &'a Vec<T>) -> Vec<&'a [T]> {
    groups.iter().map(|g| field(g).as_slice()).collect()
}

/// dst += Σ srcs element-wise, adding the sources in order; parallel over
/// q-vectors.
fn add_in_order<T: Copy + AddAssign + Send + Sync>(dst: &mut [T], srcs: &[&[T]]) {
    dst.par_chunks_mut(MERGE_CHUNK)
        .enumerate()
        .for_each(|(c, chunk)| {
            for src in srcs {
                let src = &src[c * MERGE_CHUNK..];
                chunk.iter_mut().zip(src).for_each(|(a, &b)| *a += b);
            }
        });
}

/// q-vectors per parallel merge task.
const MERGE_CHUNK: usize = 1024;

/// One atom's e^{2πi n x_a/L_a}, n = -n_max..=n_max, per axis.
struct Tables {
    x: Vec<Complex<f64>>,
    y: Vec<Complex<f64>>,
    z: Vec<Complex<f64>>,
}

impl Tables {
    fn new(n_max: [usize; 3]) -> Self {
        let table = |n: usize| vec![Complex::new(0.0, 0.0); 2 * n + 1];
        Self {
            x: table(n_max[0]),
            y: table(n_max[1]),
            z: table(n_max[2]),
        }
    }

    fn fill(&mut self, r: &Vector3, box_sides: &Vector3) {
        for (a, table) in [&mut self.x, &mut self.y, &mut self.z]
            .into_iter()
            .enumerate()
        {
            let n_max = table.len() / 2;
            let step = Complex::from_polar(1.0, TAU * r[a] / box_sides[a]);
            let mut p = Complex::new(1.0, 0.0);
            table[n_max] = p;
            for n in 1..=n_max {
                p *= step;
                table[n_max + n] = p;
                table[n_max - n] = p.conj();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Radiation;
    use crate::formfactor::formfactors_from_yaml_str;
    use approx::assert_relative_eq;

    const YAML: &str = "\
A: { formfactor: !Constant 0.5 }
B: { formfactor: !Polynomial { qrange: [0.0, 3.0], coeff: [1.0, 0.0, -0.2] } }
C: { formfactor: !Constant 1.3 }
";

    #[test]
    fn one_atom_scatters_its_form_factor_squared() {
        let formfactors =
            formfactors_from_yaml_str("X: { formfactor: !Constant 0.5 }\n", &Radiation::Xray)
                .unwrap();
        let indices = [[1, 0, 0], [0, -2, 3], [-4, 1, -1]];
        let l = Vector3::new(30.0, 40.0, 50.0);
        let pos = [Vector3::new(1.3, -7.0, 22.5)];
        let rows = LatticeSum::new(&indices)
            .intensities(&pos, &[0], &formfactors, 1, &l)
            .unwrap();
        // |n/L| by hand for each index above.
        let expected_q = [
            1.0 / 30.0,
            (0.05f64.powi(2) + 0.06f64.powi(2)).sqrt(),
            ((4.0f64 / 30.0).powi(2) + 0.025f64.powi(2) + 0.02f64.powi(2)).sqrt(),
        ]
        .map(|k| TAU * k);
        assert_eq!(rows.len(), 3);
        for (&(q, [total, self_term]), expected_q) in rows.iter().zip(expected_q) {
            assert_relative_eq!(q, expected_q, max_relative = 1e-12);
            assert_relative_eq!(total, 0.25, max_relative = 1e-12);
            assert_relative_eq!(self_term, 0.25, max_relative = 1e-12);
        }
    }

    /// Independent reference: explicit sin/cos per (vector, atom).
    fn brute_force(
        indices: &[[i32; 3]],
        pos: &[Vector3],
        kinds: &[usize],
        formfactors: &FormFactorMap,
        n_molecules: usize,
        l: &Vector3,
    ) -> Vec<(f64, [f64; 2])> {
        let ff: Vec<_> = formfactors.form_factors().collect();
        let size = pos.len() / n_molecules;
        indices
            .iter()
            .map(|n| {
                let q = Vector3::new(n[0] as f64 / l.x, n[1] as f64 / l.y, n[2] as f64 / l.z) * TAU;
                let (mut re_tot, mut im_tot, mut self_term) = (0.0, 0.0, 0.0);
                for m in 0..n_molecules {
                    let (mut re, mut im) = (0.0, 0.0);
                    for j in m * size..(m + 1) * size {
                        let f = ff[kinds[j]].eval(q.norm()).unwrap();
                        re += f * q.dot(&pos[j]).cos();
                        im += f * q.dot(&pos[j]).sin();
                    }
                    re_tot += re;
                    im_tot += im;
                    self_term += re * re + im * im;
                }
                (q.norm(), [re_tot * re_tot + im_tot * im_tot, self_term])
            })
            .collect()
    }

    /// Unsorted indices with negative components, repeated (n_x, n_y) rows
    /// and gaps in n_z; positions partly outside the box; three kinds.
    fn system(n_atoms: usize) -> (Vec<[i32; 3]>, Vec<Vector3>, Vec<usize>) {
        let indices = vec![
            [2, -1, 3],
            [0, 0, 1],
            [2, -1, -4],
            [-3, 2, 0],
            [1, 1, 1],
            [2, -1, 0],
            [0, 5, -2],
            [-1, -1, 2],
        ];
        let pos = (0..n_atoms)
            .map(|i| {
                let t = i as f64;
                Vector3::new(
                    (7.3 * t) % 31.0 - 5.0,
                    (3.1 * t * t) % 29.0,
                    11.7 * t % 43.0 + 2.0,
                )
            })
            .collect();
        let kinds = (0..n_atoms).map(|i| (i * 7) % 3).collect();
        (indices, pos, kinds)
    }

    const L: Vector3 = Vector3::new(31.0, 29.0, 43.0);

    fn assert_rows_eq(a: &[(f64, [f64; 2])], b: &[(f64, [f64; 2])]) {
        assert_eq!(a.len(), b.len());
        for ((qa, a), (qb, b)) in a.iter().zip(b) {
            assert_relative_eq!(qa, qb, max_relative = 1e-12);
            for (x, y) in a.iter().zip(b) {
                assert_relative_eq!(x, y, max_relative = 1e-10, epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn mixed_kinds_match_brute_force_in_input_order() {
        let formfactors = formfactors_from_yaml_str(YAML, &Radiation::Xray).unwrap();
        let (indices, pos, kinds) = system(13);
        let rows = LatticeSum::new(&indices)
            .intensities(&pos, &kinds, &formfactors, 1, &L)
            .unwrap();
        assert_rows_eq(
            &rows,
            &brute_force(&indices, &pos, &kinds, &formfactors, 1, &L),
        );
        for (_, [total, self_term]) in rows {
            assert_relative_eq!(total, self_term, max_relative = 1e-12);
        }
    }

    /// Few molecules split their atoms across threads, many split by
    /// molecule: both must match, whatever the thread count.
    #[test]
    fn molecules_match_brute_force_self_term() {
        let formfactors = formfactors_from_yaml_str(YAML, &Radiation::Xray).unwrap();
        let (indices, pos, kinds) = system(15);
        let sum = LatticeSum::new(&indices);
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for n_molecules in [1, 3, 5, 15] {
                let rows = pool
                    .install(|| sum.intensities(&pos, &kinds, &formfactors, n_molecules, &L))
                    .unwrap();
                let expected = brute_force(&indices, &pos, &kinds, &formfactors, n_molecules, &L);
                assert_rows_eq(&rows, &expected);
            }
        }
    }

    /// Tiles in q bound the group buffers; any tile size must give the same
    /// result, including tiles smaller than a row.
    #[test]
    fn tiling_in_q_matches_brute_force() {
        let formfactors = formfactors_from_yaml_str(YAML, &Radiation::Xray).unwrap();
        let (indices, pos, kinds) = system(15);
        let sum = LatticeSum::new(&indices);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        for max_tile_q in [1, 2, 3, 100] {
            for n_molecules in [1, 3, 15] {
                let rows = pool
                    .install(|| {
                        sum.intensities_tiled(
                            &pos,
                            &kinds,
                            &formfactors,
                            n_molecules,
                            &L,
                            max_tile_q,
                        )
                    })
                    .unwrap();
                let expected = brute_force(&indices, &pos, &kinds, &formfactors, n_molecules, &L);
                assert_rows_eq(&rows, &expected);
            }
        }
    }

    #[test]
    fn repeated_calls_agree_bitwise() {
        let formfactors = formfactors_from_yaml_str(YAML, &Radiation::Xray).unwrap();
        let (indices, pos, kinds) = system(200);
        let sum = LatticeSum::new(&indices);
        for n_molecules in [1, 200] {
            let run = || {
                sum.intensities(&pos, &kinds, &formfactors, n_molecules, &L)
                    .unwrap()
            };
            let first = run();
            for _ in 0..5 {
                assert_eq!(run(), first);
            }
        }
    }
}
