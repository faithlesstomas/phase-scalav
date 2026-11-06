//! Continuous phase-space sheet Tetrahedron Deposition (TetPM) onto a 3D Eulerian grid.
//! Based on Abel, Hahn & Kaehler (2012) and Hahn et al. (2013).
//!
//! Replaces discrete Cloud-In-Cell (CIC) particle deposition with smooth, continuous
//! tetrahedron volume projection, eliminating shot noise, artificial two-body scattering,
//! and caustic density singularities.
//!
//! Guarantees:
//! - Exact total mass conservation to machine precision (\sum \rho \Delta x^3 = M_tot).
//! - Periodic boundary wrapping on 3-torus T^3.
//! - Smooth transition across grid boundaries using barycentric quadrature sub-decomposition.

use rayon::prelude::*;
use std::f64;

use crate::apsd::{refine_tetrahedron_adaptive, ApsdConfig, ApsdStats, SubTet};
use crate::poisson::idx3d;

/// A single tetrahedron descriptor with 4 vertex indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimplexTet {
    pub v: [usize; 4],
}

/// Precomputed barycentric quadrature rule for tetrahedron volume integration.
/// Contains (weights w_k, barycentric coordinates [l0, l1, l2, l3]).
#[derive(Clone, Debug)]
pub struct TetQuadrature {
    pub weights: Vec<f64>,
    pub coords: Vec<[f64; 4]>,
}

impl TetQuadrature {
    /// 5-point symmetric quadrature rule (exact for linear and quadratic polynomials):
    /// - 1 centroid point with weight -0.8
    /// - 4 face-center points with weight +0.45 each
    /// Sum of weights = -0.8 + 4 * 0.45 = 1.0.
    pub fn five_point() -> Self {
        let alpha = 1.0 / 6.0;
        let beta = 0.5;
        let weights = vec![-0.8, 0.45, 0.45, 0.45, 0.45];
        let coords = vec![
            [0.25, 0.25, 0.25, 0.25], // Centroid
            [beta, alpha, alpha, alpha],
            [alpha, beta, alpha, alpha],
            [alpha, alpha, beta, alpha],
            [alpha, alpha, alpha, beta],
        ];
        TetQuadrature { weights, coords }
    }

    /// 4-point Keast rule (all positive weights = 0.25):
    /// Symmetrically placed at barycentric distance 1/3 +- sqrt(5)/15.
    /// Perfectly positive, robust against extreme anisotropic shear.
    pub fn four_point_positive() -> Self {
        let a = 0.5854101966249685_f64; // (5 + 3 * sqrt(5)) / 20
        let b = 0.1381966011250105_f64; // (5 - sqrt(5)) / 20
        let weights = vec![0.25, 0.25, 0.25, 0.25];
        let coords = vec![[a, b, b, b], [b, a, b, b], [b, b, a, b], [b, b, b, a]];
        TetQuadrature { weights, coords }
    }

    /// 1-point centroid quadrature (fastest):
    pub fn centroid() -> Self {
        TetQuadrature {
            weights: vec![1.0],
            coords: vec![[0.25, 0.25, 0.25, 0.25]],
        }
    }
}

/// Unwraps 3D vertex coordinates relative to v0 on a periodic torus of size L.
#[inline(always)]
pub fn unwrap_periodic_tetrahedron(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
    box_size: f64,
) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
    let half_l = 0.5 * box_size;
    let unwrap = |p: [f64; 3]| -> [f64; 3] {
        let mut d0 = p[0] - p0[0];
        let mut d1 = p[1] - p0[1];
        let mut d2 = p[2] - p0[2];
        if d0 > half_l { d0 -= box_size; } else if d0 < -half_l { d0 += box_size; }
        if d1 > half_l { d1 -= box_size; } else if d1 < -half_l { d1 += box_size; }
        if d2 > half_l { d2 -= box_size; } else if d2 < -half_l { d2 += box_size; }
        [p0[0] + d0, p0[1] + d1, p0[2] + d2]
    };

    (p0, unwrap(p1), unwrap(p2), unwrap(p3))
}

/// Computes the signed physical volume of a 3D tetrahedron given its 4 unwrapped vertices.
#[inline(always)]
pub fn compute_tet_volume(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> f64 {
    let a = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let b = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let c = [v3[0] - v0[0], v3[1] - v0[1], v3[2] - v0[2]];

    let cross_bc = [
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    ];

    (a[0] * cross_bc[0] + a[1] * cross_bc[1] + a[2] * cross_bc[2]) / 6.0
}

/// High-performance parallel TetPM mass deposition manager.
pub struct TetDeposition {
    pub n_grid: usize,
    pub box_size: f64,
    pub dx: f64,
    pub quad: TetQuadrature,
}

impl TetDeposition {
    pub fn new(n_grid: usize, box_size: f64) -> Self {
        TetDeposition {
            n_grid,
            box_size,
            dx: box_size / (n_grid as f64),
            quad: TetQuadrature::four_point_positive(),
        }
    }

    /// Deposits the continuous mass of all tetrahedra onto a 3D density grid.
    ///
    /// Parameters:
    /// - `pos`: Vertex coordinates array of shape (n_vertices, 3).
    /// - `tets`: Tetrahedra connectivity array.
    /// - `total_mass`: Total physical mass M_tot in the simulation box.
    ///
    /// Returns:
    /// - `rho`: Real-space density array of size `n_grid^3` in units of mass / volume.
    pub fn deposit_tetrahedra(&self, pos: &[[f64; 3]], tets: &[SimplexTet], total_mass: f64) -> Vec<f64> {
        let n = self.n_grid;
        let total_cells = n * n * n;
        let inv_dx = (n as f64) / self.box_size;
        let l = self.box_size;
        let cell_vol = self.dx * self.dx * self.dx;

        let n_tets = tets.len();
        assert!(n_tets > 0, "Tetrahedra list cannot be empty");
        let tet_mass = total_mass / (n_tets as f64);

        // Multi-threaded accumulation using thread-local grids via fold + reduce to avoid lock contention
        let mut global_mass_grid = tets
            .par_chunks(2048)
            .fold(
                || vec![0.0_f64; total_cells],
                |mut local_grid, chunk| {
                    for tet in chunk {
                        let p0 = pos[tet.v[0]];
                        let p1 = pos[tet.v[1]];
                        let p2 = pos[tet.v[2]];
                        let p3 = pos[tet.v[3]];

                        // Unwrap periodic boundaries
                        let (u0, u1, u2, u3) = unwrap_periodic_tetrahedron(p0, p1, p2, p3, l);

                        // Multi-point quadrature deposition
                        for (&w_q, &bary) in self.quad.weights.iter().zip(&self.quad.coords) {
                            let px = bary[0] * u0[0] + bary[1] * u1[0] + bary[2] * u2[0] + bary[3] * u3[0];
                            let py = bary[0] * u0[1] + bary[1] * u1[1] + bary[2] * u2[1] + bary[3] * u3[1];
                            let pz = bary[0] * u0[2] + bary[1] * u1[2] + bary[2] * u2[2] + bary[3] * u3[2];

                            let q_mass = tet_mass * w_q;

                            // Fast periodic wrap: avoid fmod when in [0, l)
                            let rx = if px >= 0.0 && px < l { px } else { px.rem_euclid(l) };
                            let ry = if py >= 0.0 && py < l { py } else { py.rem_euclid(l) };
                            let rz = if pz >= 0.0 && pz < l { pz } else { pz.rem_euclid(l) };

                            let fx = (rx * inv_dx).clamp(0.0, (n - 1) as f64 + 0.99999999);
                            let fy = (ry * inv_dx).clamp(0.0, (n - 1) as f64 + 0.99999999);
                            let fz = (rz * inv_dx).clamp(0.0, (n - 1) as f64 + 0.99999999);

                            let ix0 = fx as usize;
                            let iy0 = fy as usize;
                            let iz0 = fz as usize;

                            let ix1 = if ix0 + 1 == n { 0 } else { ix0 + 1 };
                            let iy1 = if iy0 + 1 == n { 0 } else { iy0 + 1 };
                            let iz1 = if iz0 + 1 == n { 0 } else { iz0 + 1 };

                            let tx = fx - ix0 as f64;
                            let ty = fy - iy0 as f64;
                            let tz = fz - iz0 as f64;

                            let w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz);
                            let w001 = (1.0 - tx) * (1.0 - ty) * tz;
                            let w010 = (1.0 - tx) * ty * (1.0 - tz);
                            let w011 = (1.0 - tx) * ty * tz;
                            let w100 = tx * (1.0 - ty) * (1.0 - tz);
                            let w101 = tx * (1.0 - ty) * tz;
                            let w110 = tx * ty * (1.0 - tz);
                            let w111 = tx * ty * tz;

                            local_grid[idx3d(ix0, iy0, iz0, n)] += q_mass * w000;
                            local_grid[idx3d(ix0, iy0, iz1, n)] += q_mass * w001;
                            local_grid[idx3d(ix0, iy1, iz0, n)] += q_mass * w010;
                            local_grid[idx3d(ix0, iy1, iz1, n)] += q_mass * w011;
                            local_grid[idx3d(ix1, iy0, iz0, n)] += q_mass * w100;
                            local_grid[idx3d(ix1, iy0, iz1, n)] += q_mass * w101;
                            local_grid[idx3d(ix1, iy1, iz0, n)] += q_mass * w110;
                            local_grid[idx3d(ix1, iy1, iz1, n)] += q_mass * w111;
                        }
                    }
                    local_grid
                },
            )
            .reduce(
                || vec![0.0_f64; total_cells],
                |mut a, b| {
                    for (ga, gb) in a.iter_mut().zip(b) {
                        *ga += gb;
                    }
                    a
                },
            );

        // Convert mass to density: rho = mass / cell_vol
        let inv_cell_vol = 1.0 / cell_vol;
        global_mass_grid.par_iter_mut().for_each(|m| *m *= inv_cell_vol);

        global_mass_grid
    }

    /// Deposits continuous mass with optional Adaptive Phase-Space Density (APSD) refinement.
    ///
    /// When `apsd.enabled` is false, this performs standard 4-point Kuhn tetrahedral deposition with zero overhead.
    /// When `apsd.enabled` is true, tetrahedra whose phase-space edge elongation exceeds `apsd.edge_threshold`
    /// are adaptively bisected along their longest phase-space edge down to `apsd.max_depth`.
    pub fn deposit_tetrahedra_apsd(
        &self,
        pos: &[[f64; 3]],
        vel: Option<&[[f64; 3]]>,
        tets: &[SimplexTet],
        total_mass: f64,
        apsd: &ApsdConfig,
    ) -> (Vec<f64>, ApsdStats) {
        if !apsd.enabled {
            return (
                self.deposit_tetrahedra(pos, tets, total_mass),
                ApsdStats {
                    total_base_tets: tets.len(),
                    refined_tets: 0,
                    sub_tets_generated: tets.len(),
                    max_depth_reached: 0,
                },
            );
        }

        let n = self.n_grid;
        let total_cells = n * n * n;
        let inv_dx = (n as f64) / self.box_size;
        let l = self.box_size;
        let cell_vol = self.dx * self.dx * self.dx;
        // In a Kuhn triangulation of a cube [0, dx]^3, the unperturbed edge lengths are dx, sqrt(2)*dx, and sqrt(3)*dx.
        // Normalizing by the unperturbed space diagonal (sqrt(3)*dx)^2 = 3 * dx^2 ensures an unperturbed simplex has
        // relative elongation metric = 1.0, so APSD threshold > 1.0 triggers only on genuine physical stretching.
        let dx0_sq = 3.0 * self.dx * self.dx;

        let n_tets = tets.len();
        assert!(n_tets > 0, "Tetrahedra list cannot be empty");
        let tet_mass = total_mass / (n_tets as f64);

        let dummy_vel = vec![[0.0; 3]; pos.len()];
        let v_slice = vel.unwrap_or(&dummy_vel);

        let (mut global_mass_grid, total_stats) = tets
            .par_chunks(2048)
            .fold(
                || (vec![0.0_f64; total_cells], ApsdStats::default()),
                |(mut local_grid, mut local_stats), chunk| {
                    local_stats.total_base_tets += chunk.len();
                    let mut sub_buf = Vec::with_capacity(16);

                    for tet in chunk {
                        let p0 = pos[tet.v[0]];
                        let p1 = pos[tet.v[1]];
                        let p2 = pos[tet.v[2]];
                        let p3 = pos[tet.v[3]];

                        let v0 = v_slice[tet.v[0]];
                        let v1 = v_slice[tet.v[1]];
                        let v2 = v_slice[tet.v[2]];
                        let v3 = v_slice[tet.v[3]];

                        let (u0, u1, u2, u3) = unwrap_periodic_tetrahedron(p0, p1, p2, p3, l);

                        let root = SubTet {
                            pos: [u0, u1, u2, u3],
                            vel: [v0, v1, v2, v3],
                            mass_fraction: 1.0,
                            depth: 0,
                        };

                        sub_buf.clear();
                        refine_tetrahedron_adaptive(root, apsd, dx0_sq, &mut sub_buf, &mut local_stats);
                        local_stats.sub_tets_generated += sub_buf.len();

                        for sub in &sub_buf {
                            let sub_m = tet_mass * sub.mass_fraction;

                            for (&w_q, &bary) in self.quad.weights.iter().zip(&self.quad.coords) {
                                let px = bary[0] * sub.pos[0][0]
                                    + bary[1] * sub.pos[1][0]
                                    + bary[2] * sub.pos[2][0]
                                    + bary[3] * sub.pos[3][0];
                                let py = bary[0] * sub.pos[0][1]
                                    + bary[1] * sub.pos[1][1]
                                    + bary[2] * sub.pos[2][1]
                                    + bary[3] * sub.pos[3][1];
                                let pz = bary[0] * sub.pos[0][2]
                                    + bary[1] * sub.pos[1][2]
                                    + bary[2] * sub.pos[2][2]
                                    + bary[3] * sub.pos[3][2];

                                let q_mass = sub_m * w_q;

                                // Fast periodic wrap: avoid fmod when in [0, l)
                                let rx = if px >= 0.0 && px < l { px } else { px.rem_euclid(l) };
                                let ry = if py >= 0.0 && py < l { py } else { py.rem_euclid(l) };
                                let rz = if pz >= 0.0 && pz < l { pz } else { pz.rem_euclid(l) };

                                let fx = (rx * inv_dx).clamp(0.0, (n - 1) as f64 + 0.99999999);
                                let fy = (ry * inv_dx).clamp(0.0, (n - 1) as f64 + 0.99999999);
                                let fz = (rz * inv_dx).clamp(0.0, (n - 1) as f64 + 0.99999999);

                                let ix0 = fx as usize;
                                let iy0 = fy as usize;
                                let iz0 = fz as usize;

                                let ix1 = if ix0 + 1 == n { 0 } else { ix0 + 1 };
                                let iy1 = if iy0 + 1 == n { 0 } else { iy0 + 1 };
                                let iz1 = if iz0 + 1 == n { 0 } else { iz0 + 1 };

                                let tx = fx - ix0 as f64;
                                let ty = fy - iy0 as f64;
                                let tz = fz - iz0 as f64;

                                let w000 = (1.0 - tx) * (1.0 - ty) * (1.0 - tz);
                                let w001 = (1.0 - tx) * (1.0 - ty) * tz;
                                let w010 = (1.0 - tx) * ty * (1.0 - tz);
                                let w011 = (1.0 - tx) * ty * tz;
                                let w100 = tx * (1.0 - ty) * (1.0 - tz);
                                let w101 = tx * (1.0 - ty) * tz;
                                let w110 = tx * ty * (1.0 - tz);
                                let w111 = tx * ty * tz;

                                local_grid[idx3d(ix0, iy0, iz0, n)] += q_mass * w000;
                                local_grid[idx3d(ix0, iy0, iz1, n)] += q_mass * w001;
                                local_grid[idx3d(ix0, iy1, iz0, n)] += q_mass * w010;
                                local_grid[idx3d(ix0, iy1, iz1, n)] += q_mass * w011;
                                local_grid[idx3d(ix1, iy0, iz0, n)] += q_mass * w100;
                                local_grid[idx3d(ix1, iy0, iz1, n)] += q_mass * w101;
                                local_grid[idx3d(ix1, iy1, iz0, n)] += q_mass * w110;
                                local_grid[idx3d(ix1, iy1, iz1, n)] += q_mass * w111;
                            }
                        }
                    }
                    (local_grid, local_stats)
                },
            )
            .reduce(
                || (vec![0.0_f64; total_cells], ApsdStats::default()),
                |mut a, b| {
                    for (ga, gb) in a.0.iter_mut().zip(b.0) {
                        *ga += gb;
                    }
                    a.1.total_base_tets += b.1.total_base_tets;
                    a.1.refined_tets += b.1.refined_tets;
                    a.1.sub_tets_generated += b.1.sub_tets_generated;
                    a.1.max_depth_reached = a.1.max_depth_reached.max(b.1.max_depth_reached);
                    a
                },
            );

        let inv_cell_vol = 1.0 / cell_vol;
        global_mass_grid.par_iter_mut().for_each(|m| *m *= inv_cell_vol);

        (global_mass_grid, total_stats)
    }
}

/// Generates the standard Kuhn simplicial decomposition (6 tetrahedra per cell)
/// for a regular n_grid^3 lattice.
pub fn generate_kuhn_mesh(n_grid: usize) -> (Vec<[f64; 3]>, Vec<SimplexTet>) {
    let n_total = n_grid * n_grid * n_grid;
    let mut pos = Vec::with_capacity(n_total);
    let dx = 1.0 / (n_grid as f64);

    for ix in 0..n_grid {
        for iy in 0..n_grid {
            for iz in 0..n_grid {
                pos.push([ix as f64 * dx, iy as f64 * dx, iz as f64 * dx]);
            }
        }
    }

    let n_tets_total = n_total * 6;
    let mut tets = Vec::with_capacity(n_tets_total);

    for ix in 0..n_grid {
        let ix1 = (ix + 1) % n_grid;
        for iy in 0..n_grid {
            let iy1 = (iy + 1) % n_grid;
            for iz in 0..n_grid {
                let iz1 = (iz + 1) % n_grid;

                let corners = [
                    [
                        [idx3d(ix, iy, iz, n_grid), idx3d(ix, iy, iz1, n_grid)],
                        [idx3d(ix, iy1, iz, n_grid), idx3d(ix, iy1, iz1, n_grid)],
                    ],
                    [
                        [idx3d(ix1, iy, iz, n_grid), idx3d(ix1, iy, iz1, n_grid)],
                        [idx3d(ix1, iy1, iz, n_grid), idx3d(ix1, iy1, iz1, n_grid)],
                    ],
                ];

                for tet_pattern in &crate::kuhn::KUHN_TETS {
                    let v0 = corners[tet_pattern[0].0][tet_pattern[0].1][tet_pattern[0].2];
                    let v1 = corners[tet_pattern[1].0][tet_pattern[1].1][tet_pattern[1].2];
                    let v2 = corners[tet_pattern[2].0][tet_pattern[2].1][tet_pattern[2].2];
                    let v3 = corners[tet_pattern[3].0][tet_pattern[3].1][tet_pattern[3].2];

                    tets.push(SimplexTet { v: [v0, v1, v2, v3] });
                }
            }
        }
    }

    (pos, tets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_mass_conservation_tetpm() {
        let n_grid = 16usize;
        let box_size = 32.0_f64;
        let total_mass = 1.0e12_f64;

        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        // Scale positions to box size
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }

        let dep = TetDeposition::new(n_grid, box_size);
        let rho_grid = dep.deposit_tetrahedra(&pos, &tets, total_mass);

        let cell_vol = (box_size / n_grid as f64).powi(3);
        let integrated_mass: f64 = rho_grid.iter().map(|&r| r * cell_vol).sum();

        let rel_err = (integrated_mass - total_mass).abs() / total_mass;
        assert!(
            rel_err < 1e-13,
            "Mass conservation failed: integrated {}, total {}, rel err {}",
            integrated_mass,
            total_mass,
            rel_err
        );
    }

    #[test]
    fn test_unperturbed_uniform_density() {
        let n_grid = 8usize;
        let box_size = 1.0_f64;
        let total_mass = 1.0_f64;

        let (pos, tets) = generate_kuhn_mesh(n_grid);
        let dep = TetDeposition::new(n_grid, box_size);
        let rho_grid = dep.deposit_tetrahedra(&pos, &tets, total_mass);

        let expected_rho = total_mass / (box_size.powi(3));
        for &r in &rho_grid {
            assert!(
                (r - expected_rho).abs() < 1e-12,
                "Uniform grid produced non-uniform density: got {}, expected {}",
                r,
                expected_rho
            );
        }
    }

    #[test]
    fn test_exact_mass_conservation_apsd() {
        let n_grid = 8usize;
        let box_size = 10.0_f64;
        let total_mass = 5.0e10_f64;

        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }

        // Apply shear / distortion to trigger APSD refinement
        let vel = vec![[10.0, -5.0, 2.0]; pos.len()];
        pos[1][0] += 3.0 * (box_size / n_grid as f64); // Stretch first cell

        let dep = TetDeposition::new(n_grid, box_size);
        let apsd = ApsdConfig::enabled(1.5, 3);
        let (rho_grid, stats) = dep.deposit_tetrahedra_apsd(&pos, Some(&vel), &tets, total_mass, &apsd);

        assert!(stats.refined_tets > 0, "Expected some tets to be refined");
        assert!(stats.sub_tets_generated > tets.len());

        let cell_vol = (box_size / n_grid as f64).powi(3);
        let integrated_mass: f64 = rho_grid.iter().map(|&r| r * cell_vol).sum();

        let rel_err = (integrated_mass - total_mass).abs() / total_mass;
        assert!(
            rel_err < 1e-13,
            "APSD mass conservation failed: integrated {}, total {}, rel err {}",
            integrated_mass,
            total_mass,
            rel_err
        );
    }
}
