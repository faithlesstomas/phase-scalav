//! Exact Lagrangian boundary surface integration on the Kuhn simplicial complex.
//! Implements Gauss-Stokes boundary 2-form integrals from Buchert, Ostrowski & Bovon (2026, Eqs. B.2, B.21)
//! to evaluate domain volumes V(D_k) and invariants <I>_k, <II>_k, <III>_k, Q_k
//! without Eulerian grid projection, without branch-cut ambiguity on T^3, and without
//! multi-stream |det(DX)| interior volume overcounting.

use rayon::prelude::*;
use crate::watershed::WatershedPartition;

/// Oriented boundary triangle separating `basin_out` (outward normal +dA)
/// and `basin_in` (outward normal -dA).
#[derive(Clone, Copy, Debug)]
pub struct BoundaryFace {
    /// Vertex indices [a, b, c] in the global n_grid^3 vertex array.
    pub v: [usize; 3],
    /// Basin ID for which [a, b, c] is positively (outward) oriented.
    pub basin_out: usize,
    /// Neighboring basin ID across this interface (for which normal points inward).
    pub basin_in: usize,
}

/// Precomputed boundary mesh for any Lagrangian domain partition (watershed basins or d^3 cubes) on T^3.
#[derive(Clone, Debug)]
pub struct LagrangianBoundaryMesh {
    pub n_grid: usize,
    pub n_basins: usize,
    pub box_size: f64,
    /// Initial Lagrangian coordinates q_i of all n_grid^3 vertices.
    pub q_lagrangian: Vec<[f64; 3]>,
    /// Shared interface triangles between distinct domains.
    pub faces: Vec<BoundaryFace>,
    /// Initial Lagrangian volume fraction w_k = V_k(t_i) / V_box (sum_k w_k = 1).
    pub w_lagrangian: Vec<f64>,
    /// Initial sign classification (true if expanding void <I>_k > 0).
    pub is_void: Vec<bool>,
    /// Vertex-to-basin lookup table for evaluating internal velocity dispersion Pi_k.
    pub vertex_basin_id: Vec<usize>,
}

/// Evaluated kinematic and volumetric state of a single Lagrangian domain at time t.
#[derive(Clone, Copy, Debug, Default)]
pub struct BasinBoundaryState {
    /// Positive-clamped Eulerian comoving volume `V_D = max(v_raw_signed, 1e-6 * v_lag)`.
    pub volume: f64,
    /// Unclamped signed Eulerian volume `V_lag + dV_flux` from the boundary 2-form integral
    /// (can become `<= 0` when a domain collapses and turns inside out across a caustic).
    pub v_raw_signed: f64,
    pub i_av: f64,
    pub ii_av: f64,
    pub iii_av: f64,
    /// Kinematical backreaction Q_D from boundary velocity gradients (BOB26 Eq. B.21).
    pub q_kin: f64,
    /// Internal velocity dispersion scalar Pi_D = (1/3) (<v^2>_D - |<v>_D|^2).
    pub pi_disp: f64,
    /// Fraction of the domain's Lagrangian boundary area whose triangles have flipped outward
    /// orientation (`(dx_ab x dx_ac) . (dq_ab x dq_ac) < 0`).
    pub folded_area_frac: f64,
    /// True when the signed Eulerian volume dropped below `1e-6 * v_lag` (multi-stream fold);
    /// singular boundary-averaged invariants (`i_av`, `ii_av`, `iii_av`, `q_kin`) are zeroed
    /// while `pi_disp` remains live for virial relaxation.
    pub caustic_folded: bool,
}

#[inline(always)]
fn idx3d(ix: usize, iy: usize, iz: usize, n: usize) -> usize {
    (ix * n + iy) * n + iz
}

#[inline(always)]
fn min_image_vec(a: [f64; 3], b: [f64; 3], box_size: f64, inv_box: f64) -> [f64; 3] {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    [
        dx - box_size * (dx * inv_box).round(),
        dy - box_size * (dy * inv_box).round(),
        dz - box_size * (dz * inv_box).round(),
    ]
}

#[inline(always)]
fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

#[inline(always)]
fn dot(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

impl LagrangianBoundaryMesh {
    /// Builds the boundary mesh for an arbitrary cell-to-domain assignment `cell_basin_id`.
    pub fn from_cell_partition(
        n_grid: usize,
        box_size: f64,
        n_basins: usize,
        cell_basin_id: Vec<usize>,
        w_lagrangian: Vec<f64>,
        is_void: Vec<bool>,
    ) -> Self {
        let n_total = n_grid * n_grid * n_grid;
        assert_eq!(cell_basin_id.len(), n_total);
        assert_eq!(w_lagrangian.len(), n_basins);
        assert_eq!(is_void.len(), n_basins);

        let dx = box_size / (n_grid as f64);
        let mut q_lagrangian = Vec::with_capacity(n_total);
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    q_lagrangian.push([qx, qy, qz]);
                }
            }
        }

        // Extract shared boundary triangles conforming to KUHN_TETS diagonal [v(0,0,0) -> v(1,1,1)]
        let mut faces = Vec::new();
        for ci in 0..n_grid {
            let ci1 = (ci + 1) % n_grid;
            for cj in 0..n_grid {
                let cj1 = (cj + 1) % n_grid;
                for ck in 0..n_grid {
                    let ck1 = (ck + 1) % n_grid;
                    let b_curr = cell_basin_id[idx3d(ci, cj, ck, n_grid)];

                    // 1. +X interface shared with (ci1, cj, ck)
                    let b_px = cell_basin_id[idx3d(ci1, cj, ck, n_grid)];
                    if b_curr != b_px {
                        let v100 = idx3d(ci1, cj, ck, n_grid);
                        let v110 = idx3d(ci1, cj1, ck, n_grid);
                        let v111 = idx3d(ci1, cj1, ck1, n_grid);
                        let v101 = idx3d(ci1, cj, ck1, n_grid);
                        faces.push(BoundaryFace {
                            v: [v100, v110, v111],
                            basin_out: b_curr,
                            basin_in: b_px,
                        });
                        faces.push(BoundaryFace {
                            v: [v100, v111, v101],
                            basin_out: b_curr,
                            basin_in: b_px,
                        });
                    }

                    // 2. +Y interface shared with (ci, cj1, ck)
                    let b_py = cell_basin_id[idx3d(ci, cj1, ck, n_grid)];
                    if b_curr != b_py {
                        let v010 = idx3d(ci, cj1, ck, n_grid);
                        let v011 = idx3d(ci, cj1, ck1, n_grid);
                        let v111 = idx3d(ci1, cj1, ck1, n_grid);
                        let v110 = idx3d(ci1, cj1, ck, n_grid);
                        faces.push(BoundaryFace {
                            v: [v010, v011, v111],
                            basin_out: b_curr,
                            basin_in: b_py,
                        });
                        faces.push(BoundaryFace {
                            v: [v010, v111, v110],
                            basin_out: b_curr,
                            basin_in: b_py,
                        });
                    }

                    // 3. +Z interface shared with (ci, cj, ck1)
                    let b_pz = cell_basin_id[idx3d(ci, cj, ck1, n_grid)];
                    if b_curr != b_pz {
                        let v001 = idx3d(ci, cj, ck1, n_grid);
                        let v101 = idx3d(ci1, cj, ck1, n_grid);
                        let v111 = idx3d(ci1, cj1, ck1, n_grid);
                        let v011 = idx3d(ci, cj1, ck1, n_grid);
                        faces.push(BoundaryFace {
                            v: [v001, v101, v111],
                            basin_out: b_curr,
                            basin_in: b_pz,
                        });
                        faces.push(BoundaryFace {
                            v: [v001, v111, v011],
                            basin_out: b_curr,
                            basin_in: b_pz,
                        });
                    }
                }
            }
        }

        LagrangianBoundaryMesh {
            n_grid,
            n_basins,
            box_size,
            q_lagrangian,
            faces,
            w_lagrangian,
            is_void,
            vertex_basin_id: cell_basin_id,
        }
    }

    /// Constructs the boundary mesh from a 3D topological watershed partition.
    pub fn from_watershed(n_grid: usize, box_size: f64, part: &WatershedPartition) -> Self {
        let n_basins = part.basins.len();
        let n_cells_tot = (n_grid * n_grid * n_grid) as f64;
        // Exact unperturbed Lagrangian volume fraction of each basin (prior to initial displacement)
        let w_lagrangian: Vec<f64> = part
            .basins
            .iter()
            .map(|b| (b.cell_count as f64) / n_cells_tot)
            .collect();
        let is_void: Vec<bool> = part.basins.iter().map(|b| b.is_void).collect();

        Self::from_cell_partition(
            n_grid,
            box_size,
            n_basins,
            part.cell_basin_id.clone(),
            w_lagrangian,
            is_void,
        )
    }

    /// Constructs the boundary mesh for a regular d^3 Lagrangian sub-cube partition.
    pub fn from_cubic_partition(
        n_grid: usize,
        box_size: f64,
        d: usize,
        initial_i_av: &[f64],
    ) -> Self {
        assert_eq!(n_grid % d, 0, "n_grid must be divisible by d");
        let n_basins = d * d * d;
        assert_eq!(initial_i_av.len(), n_basins);
        let cpd = n_grid / d;
        let mut cell_basin_id = Vec::with_capacity(n_grid * n_grid * n_grid);
        for ix in 0..n_grid {
            let dx_i = ix / cpd;
            for iy in 0..n_grid {
                let dy_i = iy / cpd;
                for iz in 0..n_grid {
                    let dz_i = iz / cpd;
                    cell_basin_id.push((dx_i * d + dy_i) * d + dz_i);
                }
            }
        }
        let w_lagrangian = vec![1.0 / (n_basins as f64); n_basins];
        let is_void: Vec<bool> = initial_i_av.iter().map(|&val| val > 0.0).collect();

        Self::from_cell_partition(
            n_grid,
            box_size,
            n_basins,
            cell_basin_id,
            w_lagrangian,
            is_void,
        )
    }

    /// Evaluates exact domain volumes V(D_k) and kinematic invariants <I>_k, <II>_k, <III>_k, Q_k
    /// purely from surface integrals over \partial D_k (BOB26 Eqs. B.2 & B.21), plus internal
    /// Lagrangian velocity dispersion Pi_k.
    pub fn evaluate_basins(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        unit_scale: f64,
    ) -> Vec<BasinBoundaryState> {
        let l = self.box_size;
        let inv_box = 1.0 / l;
        let nb = self.n_basins;

        // Parallel reduction over boundary triangles:
        // Each face updates `basin_out` (+flux) and `basin_in` (-flux), guaranteeing Stokes cancellation!
        // Accumulator per basin:
        // [delta_vol_flux, i_flux, ii_flux, iii_flux, lag_area, folded_lag_area]
        let flux_totals: Vec<[f64; 6]> = self
            .faces
            .par_chunks(4096)
            .fold(
                || vec![[0.0_f64; 6]; nb],
                |mut acc, chunk| {
                    for f in chunk {
                        let ia = f.v[0];
                        let ib = f.v[1];
                        let ic = f.v[2];

                        let qa = self.q_lagrangian[ia];
                        let qb = self.q_lagrangian[ib];
                        let qc = self.q_lagrangian[ic];

                        let pa = pos[ia];
                        let pb = pos[ib];
                        let pc = pos[ic];

                        // Periodic Lagrangian displacement Psi_i = min_image(q_i, p_i)
                        let psi_a = min_image_vec(qa, pa, l, inv_box);
                        let psi_b = min_image_vec(qb, pb, l, inv_box);
                        let psi_c = min_image_vec(qc, pc, l, inv_box);

                        // Local Lagrangian edge vectors
                        let dq_ab = min_image_vec(qa, qb, l, inv_box);
                        let dq_ac = min_image_vec(qa, qc, l, inv_box);

                        // Displacement difference vectors
                        let dpsi_ab = [psi_b[0] - psi_a[0], psi_b[1] - psi_a[1], psi_b[2] - psi_a[2]];
                        let dpsi_ac = [psi_c[0] - psi_a[0], psi_c[1] - psi_a[1], psi_c[2] - psi_a[2]];

                        // Physical Eulerian edge vectors: dx = dq + dpsi
                        let dx_ab = [dq_ab[0] + dpsi_ab[0], dq_ab[1] + dpsi_ab[1], dq_ab[2] + dpsi_ab[2]];
                        let dx_ac = [dq_ac[0] + dpsi_ac[0], dq_ac[1] + dpsi_ac[1], dq_ac[2] + dpsi_ac[2]];

                        // Exact volume deformation 2-form flux:
                        // dV = omega_I(Psi, dq) + omega_II(Psi, dq) + omega_III(Psi)
                        let psi_sum = [
                            psi_a[0] + psi_b[0] + psi_c[0],
                            psi_a[1] + psi_b[1] + psi_c[1],
                            psi_a[2] + psi_b[2] + psi_c[2],
                        ];
                        let two_daq = cross(dq_ab, dq_ac);
                        let dv_1 = (1.0 / 6.0) * dot(psi_sum, two_daq);

                        let cp1 = cross(dpsi_ab, dq_ac);
                        let cp2 = cross(dpsi_ac, dq_ab);
                        let diff_cp = [cp1[0] - cp2[0], cp1[1] - cp2[1], cp1[2] - cp2[2]];
                        let dv_2 = (1.0 / 12.0) * dot(psi_sum, diff_cp);

                        let dpsi_cross = cross(dpsi_ab, dpsi_ac);
                        let dv_3 = (1.0 / 6.0) * dot(psi_a, dpsi_cross);
                        let dvol_flux = dv_1 + dv_2 + dv_3;

                        // Velocity 2-form fluxes on Eulerian boundary element 2 * dA_f = dx_ab x dx_ac
                        let ua = vel[ia];
                        let ub = vel[ib];
                        let uc = vel[ic];
                        let du_ab = [ub[0] - ua[0], ub[1] - ua[1], ub[2] - ua[2]];
                        let du_ac = [uc[0] - ua[0], uc[1] - ua[1], uc[2] - ua[2]];

                        let mut two_da = cross(dx_ab, dx_ac);
                        let lag_area = dot(two_daq, two_daq).sqrt();
                        let tri_folded = dot(two_da, two_daq) < 0.0;
                        // Preserve outward normal orientation if boundary triangle folded across a caustic
                        if tri_folded {
                            two_da = [-two_da[0], -two_da[1], -two_da[2]];
                        }
                        let folded_lag_area = if tri_folded { lag_area } else { 0.0 };
                        let u_sum = [ua[0] + ub[0] + uc[0], ua[1] + ub[1] + uc[1], ua[2] + ub[2] + uc[2]];

                        // 1. First invariant flux: (1/6) u_sum . (dx_ab x dx_ac)
                        let di_flux = (1.0 / 6.0) * dot(u_sum, two_da);

                        // 2. Second invariant flux: (1/12) u_sum . (du_ab x dx_ac - du_ac x dx_ab)
                        let cu1 = cross(du_ab, dx_ac);
                        let cu2 = cross(du_ac, dx_ab);
                        let diff_cu = [cu1[0] - cu2[0], cu1[1] - cu2[1], cu1[2] - cu2[2]];
                        let dii_flux = (1.0 / 12.0) * dot(u_sum, diff_cu);

                        // 3. Third invariant flux: (1/6) ua . (du_ab x du_ac)
                        let du_cross = cross(du_ab, du_ac);
                        let diii_flux = (1.0 / 6.0) * dot(ua, du_cross);

                        acc[f.basin_out][0] += dvol_flux;
                        acc[f.basin_out][1] += di_flux;
                        acc[f.basin_out][2] += dii_flux;
                        acc[f.basin_out][3] += diii_flux;
                        acc[f.basin_out][4] += lag_area;
                        acc[f.basin_out][5] += folded_lag_area;

                        acc[f.basin_in][0] -= dvol_flux;
                        acc[f.basin_in][1] -= di_flux;
                        acc[f.basin_in][2] -= dii_flux;
                        acc[f.basin_in][3] -= diii_flux;
                        acc[f.basin_in][4] += lag_area;
                        acc[f.basin_in][5] += folded_lag_area;
                    }
                    acc
                },
            )
            .reduce(
                || vec![[0.0_f64; 6]; nb],
                |mut a, b| {
                    for k in 0..nb {
                        for m in 0..6 {
                            a[k][m] += b[k][m];
                        }
                    }
                    a
                },
            );

        // Internal Lagrangian velocity dispersion Pi_k = (1/3)(<v^2>_k - |<v>_k|^2)
        let mut v_stats = vec![[0.0_f64; 5]; nb];
        for (v_idx, &b_id) in self.vertex_basin_id.iter().enumerate() {
            let u = vel[v_idx];
            v_stats[b_id][0] += 1.0;
            v_stats[b_id][1] += u[0];
            v_stats[b_id][2] += u[1];
            v_stats[b_id][3] += u[2];
            v_stats[b_id][4] += u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        }

        let s1 = unit_scale;
        let s2 = s1 * s1;
        let s3 = s2 * s1;
        let box_vol = l * l * l;

        (0..nb)
            .map(|k| {
                let v_lag = self.w_lagrangian[k] * box_vol;
                let v_raw = v_lag + flux_totals[k][0];
                let caustic_folded = v_raw <= 1e-6 * v_lag;
                let vol = v_raw.max(1e-6 * v_lag);

                let lag_area = flux_totals[k][4];
                let folded_area_frac = if lag_area > 0.0 {
                    (flux_totals[k][5] / lag_area).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                // Zero singular boundary flux derivatives once the domain volume collapses across
                // a multi-stream caustic (preventing 1 / 1e-12 numerical spikes), while preserving
                // live particle velocity dispersion Pi_k for smooth virial relaxation.
                let (i_av, ii_av, iii_av, q_kin) = if caustic_folded {
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    let inv_vol = 1.0 / vol.max(1e-30);
                    let i_av = (flux_totals[k][1] * inv_vol) * s1;
                    let ii_av = (flux_totals[k][2] * inv_vol) * s2;
                    let iii_av = (flux_totals[k][3] * inv_vol) * s3;
                    let q_kin = 2.0 * ii_av - (2.0 / 3.0) * i_av * i_av;
                    (i_av, ii_av, iii_av, q_kin)
                };

                let cnt = v_stats[k][0].max(1.0);
                let vx_m = v_stats[k][1] / cnt;
                let vy_m = v_stats[k][2] / cnt;
                let vz_m = v_stats[k][3] / cnt;
                let v2_m = v_stats[k][4] / cnt;
                let pi_disp = ((v2_m - (vx_m * vx_m + vy_m * vy_m + vz_m * vz_m)).max(0.0)) / 3.0;

                BasinBoundaryState {
                    volume: vol,
                    v_raw_signed: v_raw,
                    i_av,
                    ii_av,
                    iii_av,
                    q_kin,
                    pi_disp,
                    folded_area_frac,
                    caustic_folded,
                }
            })
            .collect()
    }

    /// Evaluates exact domain boundary kinematics directly from `TetPM` comoving positions `x`
    /// and canonical supercomoving peculiar velocities `u = a_box^2 * dx/dt`.
    ///
    /// Converts `u` derivatives into cosmic-time peculiar gradients `d(dx_i/dt)/dx_j` via
    /// `unit_scale = 1.0 / a_box^2`, returning peculiar `<I>`, `<II>`, `<III>`, and the
    /// Hubble-invariant kinematical backreaction `Q_k = 2*<II> - (2/3)*<I>^2`.
    /// Raw particle dispersion `pi_disp` remains in squared `vel` units (`u^2`).
    pub fn evaluate_basins_tetpm(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        a_box: f64,
    ) -> Vec<BasinBoundaryState> {
        let a_safe = a_box.abs().max(1e-8);
        self.evaluate_basins(pos, vel, 1.0 / (a_safe * a_safe))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sheet::PhaseSpaceSheet;
    use crate::watershed::{compute_cell_quantities, compute_watershed_partition_full};
    use std::f64::consts::PI;

    #[test]
    fn test_boundary_gauss_stokes_matches_interior_kuhn_to_machine_zero() {
        let n_grid = 16usize;
        let box_size = 10.0_f64;
        let two_pi = 2.0 * PI / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let n_tot = n_grid * n_grid * n_grid;

        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            let dx = 0.05 * (two_pi * x + two_pi * y).sin();
            let dy = 0.04 * (two_pi * y - two_pi * z).cos();
            let dz = 0.05 * (two_pi * z + two_pi * x).sin();

            sheet.x[idx] = (x + dx).rem_euclid(box_size);
            sheet.y[idx] = (y + dy).rem_euclid(box_size);
            sheet.z[idx] = (z + dz).rem_euclid(box_size);

            sheet.vx[idx] = 15.0 * (two_pi * x).sin() + 10.0 * (two_pi * y + two_pi * z).cos();
            sheet.vy[idx] = 12.0 * (two_pi * y).cos() - 8.0 * (two_pi * x - two_pi * z).sin();
            sheet.vz[idx] = 14.0 * (two_pi * z).sin() + 9.0 * (two_pi * x + two_pi * y).cos();
        }

        let cells = compute_cell_quantities(&sheet, 1.0);
        let part = compute_watershed_partition_full(&sheet, &cells, 8);
        let bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &part);

        let pos: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.vx[i], sheet.vy[i], sheet.vz[i]]).collect();

        let b_states = bmesh.evaluate_basins(&pos, &vel, 1.0);

        let tot_vol_boundary: f64 = b_states.iter().map(|s| s.volume).sum();
        let expected_box_vol = box_size.powi(3);
        assert!(
            (tot_vol_boundary - expected_box_vol).abs() / expected_box_vol < 1e-14,
            "Total volume mismatch: got {}, expected {}",
            tot_vol_boundary,
            expected_box_vol
        );

        for (b, s) in part.basins.iter().zip(&b_states) {
            let rel_v_err = (s.volume - b.volume).abs() / b.volume;
            let abs_i_err = (s.i_av - b.i_av).abs();
            let abs_ii_err = (s.ii_av - b.ii_av).abs();
            let abs_iii_err = (s.iii_av - b.iii_av).abs();
            assert!(rel_v_err < 1e-13, "Basin {} volume err: {:e}", b.id, rel_v_err);
            assert!(abs_i_err < 1e-12, "Basin {} <I> err: {:e}", b.id, abs_i_err);
            assert!(abs_ii_err < 1e-12, "Basin {} <II> err: {:e}", b.id, abs_ii_err);
            assert!(abs_iii_err < 1e-12, "Basin {} <III> err: {:e}", b.id, abs_iii_err);
        }
    }

    #[test]
    fn test_evaluate_basins_tetpm_supercomoving_scaling() {
        let n_grid = 16usize;
        let box_size = 10.0_f64;
        let two_pi = 2.0 * PI / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let n_tot = n_grid * n_grid * n_grid;
        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            sheet.x[idx] = (x + 0.04 * (two_pi * x).sin()).rem_euclid(box_size);
            sheet.y[idx] = (y + 0.03 * (two_pi * y).cos()).rem_euclid(box_size);
            sheet.z[idx] = (z + 0.04 * (two_pi * z).sin()).rem_euclid(box_size);

            sheet.vx[idx] = 12.0 * (two_pi * x + two_pi * y).sin();
            sheet.vy[idx] = -9.0 * (two_pi * y - two_pi * z).cos();
            sheet.vz[idx] = 11.0 * (two_pi * z + two_pi * x).sin();
        }

        let cells = compute_cell_quantities(&sheet, 1.0);
        let part = compute_watershed_partition_full(&sheet, &cells, 8);
        let bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &part);

        let a_box = 0.25_f64;
        let a2 = a_box * a_box;
        let pos: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel_phys: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.vx[i], sheet.vy[i], sheet.vz[i]]).collect();
        let vel_supercomoving: Vec<[f64; 3]> = vel_phys
            .iter()
            .map(|v| [a2 * v[0], a2 * v[1], a2 * v[2]])
            .collect();

        let ref_states = bmesh.evaluate_basins(&pos, &vel_phys, 1.0);
        let tetpm_states = bmesh.evaluate_basins_tetpm(&pos, &vel_supercomoving, a_box);

        for (r, t) in ref_states.iter().zip(&tetpm_states) {
            assert!(!t.caustic_folded);
            assert!(t.folded_area_frac < 1e-15);
            assert!((t.volume - r.volume).abs() / r.volume < 1e-13);
            assert!((t.i_av - r.i_av).abs() < 1e-12);
            assert!((t.ii_av - r.ii_av).abs() < 1e-12);
            assert!((t.iii_av - r.iii_av).abs() < 1e-12);
            assert!((t.q_kin - r.q_kin).abs() < 1e-12);
            // pi_disp stays in squared `vel` units, scaling as a_box^4 between dx/dt and u = a^2 dx/dt.
            assert!((t.pi_disp - a2 * a2 * r.pi_disp).abs() < 1e-12);
        }
    }

    #[test]
    fn test_boundary_caustic_fold_regularization() {
        let n_grid = 8usize;
        let box_size = 10.0_f64;
        let n_tot = n_grid * n_grid * n_grid;

        let mut cell_basin_id = vec![1usize; n_tot];
        let mut inside_cells = 0usize;
        for ci in 0..n_grid {
            for cj in 0..n_grid {
                for ck in 0..n_grid {
                    if (2..6).contains(&ci) && (2..6).contains(&cj) && (2..6).contains(&ck) {
                        cell_basin_id[idx3d(ci, cj, ck, n_grid)] = 0;
                        inside_cells += 1;
                    }
                }
            }
        }
        let w0 = (inside_cells as f64) / (n_tot as f64);
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            cell_basin_id,
            vec![w0, 1.0 - w0],
            vec![false, true],
        );

        let dx = box_size / (n_grid as f64);
        let mut pos = vec![[0.0; 3]; n_tot];
        let mut vel = vec![[0.0; 3]; n_tot];
        for ix in 0..n_grid {
            for iy in 0..n_grid {
                for iz in 0..n_grid {
                    let id = idx3d(ix, iy, iz, n_grid);
                    let q = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                    // Collapse the inner cube along x through x = 5.0 so its signed volume
                    // turns negative and its y/z walls flip triangle orientation across a caustic.
                    if (2..=6).contains(&ix) && (2..=6).contains(&iy) && (2..=6).contains(&iz) {
                        pos[id] = [5.0 - 0.5 * (q[0] - 5.0), q[1], q[2]];
                    } else {
                        pos[id] = q;
                    }
                    let f = id as f64;
                    vel[id] = [80.0 * f.sin(), -60.0 * (0.7 * f).cos(), 40.0 * (1.3 * f).sin()];
                }
            }
        }

        let states = bmesh.evaluate_basins_tetpm(&pos, &vel, 0.5);
        let halo = &states[0];
        let v_lag0 = w0 * box_size.powi(3);

        assert!(halo.caustic_folded, "Expected caustic_folded=true for inverted halo");
        assert!(halo.v_raw_signed < 0.0, "Expected negative signed volume, got {}", halo.v_raw_signed);
        assert!((halo.volume - 1e-6 * v_lag0).abs() < 1e-12);
        assert!(
            halo.folded_area_frac > 0.5,
            "Expected >50% folded area fraction, got {}",
            halo.folded_area_frac
        );
        assert_eq!(halo.i_av, 0.0);
        assert_eq!(halo.ii_av, 0.0);
        assert_eq!(halo.iii_av, 0.0);
        assert_eq!(halo.q_kin, 0.0);
        assert!(halo.pi_disp.is_finite() && halo.pi_disp > 0.0);
    }
}
