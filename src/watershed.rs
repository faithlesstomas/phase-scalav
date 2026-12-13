//! Morphological watershed domain partition and multi-stream dispersion
//! for Lagrangian phase-space sheet cosmology (Morphological VQZA).
//!
//! Replaces the arbitrary cubic grid L_D with physically motivated,
//! volume-conserving topological basins (expanding void basins and collapsing halos)
//! via steepest gradient flow + sign-preserving saddle-ridge persistence merging,
//! and evaluates the Buchert (2001) velocity dispersion tensor.

use crate::kuhn::{KUHN_TETS, eval_tetrahedron};
use crate::poisson::{GravityUnits, PoissonSolver3D};
use crate::sheet::PhaseSpaceSheet;
use rayon::prelude::*;
use std::collections::HashMap;

/// Returns a Gaussian-coarse-grained copy of `sheet` at physical comoving scale `r_smooth_mpc`
/// (`W_G(k) = exp(-0.5 * k^2 * R_G^2)`) used exclusively to evaluate the smooth trace `I_{R_G}(q)`
/// for UV-convergent TWD watershed basin boundary identification. Both the 3D `TetPM` N-body sheet
/// and all initial RZA2 basin invariants (`<I>_{B_k}, <II>_{B_k}, <III>_{B_k}`) are evaluated on
/// the original unsmoothed `sheet`.
pub fn smooth_sheet_gaussian(sheet: &PhaseSpaceSheet, r_smooth_mpc: f64) -> PhaseSpaceSheet {
    let n = sheet.n_grid;
    let box_size = sheet.box_size;
    let dx_grid = box_size / (n as f64);
    let n_tot = n * n * n;

    let solver = PoissonSolver3D::new(n, box_size, GravityUnits::default());

    // Extract periodic minimum-image displacements relative to the regular Lagrangian lattice
    let mut disp_x = vec![0.0_f64; n_tot];
    let mut disp_y = vec![0.0_f64; n_tot];
    let mut disp_z = vec![0.0_f64; n_tot];
    let half_box = 0.5 * box_size;

    for i in 0..n {
        let qx = i as f64 * dx_grid;
        for j in 0..n {
            let qy = j as f64 * dx_grid;
            for k in 0..n {
                let qz = k as f64 * dx_grid;
                let idx = (i * n + j) * n + k;
                let mut d_x = sheet.x[idx] - qx;
                let mut d_y = sheet.y[idx] - qy;
                let mut d_z = sheet.z[idx] - qz;
                if d_x > half_box {
                    d_x -= box_size;
                } else if d_x < -half_box {
                    d_x += box_size;
                }
                if d_y > half_box {
                    d_y -= box_size;
                } else if d_y < -half_box {
                    d_y += box_size;
                }
                if d_z > half_box {
                    d_z -= box_size;
                } else if d_z < -half_box {
                    d_z += box_size;
                }
                disp_x[idx] = d_x;
                disp_y[idx] = d_y;
                disp_z[idx] = d_z;
            }
        }
    }

    let dx_s = solver.smooth_field_gaussian(&disp_x, r_smooth_mpc);
    let dy_s = solver.smooth_field_gaussian(&disp_y, r_smooth_mpc);
    let dz_s = solver.smooth_field_gaussian(&disp_z, r_smooth_mpc);
    let vx_s = solver.smooth_field_gaussian(&sheet.vx, r_smooth_mpc);
    let vy_s = solver.smooth_field_gaussian(&sheet.vy, r_smooth_mpc);
    let vz_s = solver.smooth_field_gaussian(&sheet.vz, r_smooth_mpc);

    let mut x_s = vec![0.0_f64; n_tot];
    let mut y_s = vec![0.0_f64; n_tot];
    let mut z_s = vec![0.0_f64; n_tot];
    for i in 0..n {
        let qx = i as f64 * dx_grid;
        for j in 0..n {
            let qy = j as f64 * dx_grid;
            for k in 0..n {
                let qz = k as f64 * dx_grid;
                let idx = (i * n + j) * n + k;
                x_s[idx] = (qx + dx_s[idx]).rem_euclid(box_size);
                y_s[idx] = (qy + dy_s[idx]).rem_euclid(box_size);
                z_s[idx] = (qz + dz_s[idx]).rem_euclid(box_size);
            }
        }
    }

    PhaseSpaceSheet {
        n_grid: n,
        box_size,
        x: x_s,
        y: y_s,
        z: z_s,
        vx: vx_s,
        vy: vy_s,
        vz: vz_s,
        psi_x: dx_s,
        psi_y: dy_s,
        psi_z: dz_s,
    }
}

/// Effective reference dimensionless Hubble constant h_eff = H_0^eff / 100
/// used in Roukema (2018) to report comoving scales in Mpc / h_eff.
pub const H_EFF_REF: f64 = 0.6774;

/// Default physical comoving cube-equivalent cleanup scale L_min (in Mpc) for Topological
/// Watershed Domains (TWD). It sets which basins are candidates for same-sign persistence
/// merging; it does not guarantee a final geometric basin diameter of at least L_min.
///
/// Why a minimum scale threshold is needed at all:
/// Unsmoothed discrete gradient flow on GRAFIC Gaussian initial conditions follows
/// fluctuations all the way down to the grid Nyquist frequency (k_Nyq = pi * N / L_box).
/// Without merging tiny sub-threshold fluctuations across same-sign saddles, raw basins
/// fragment into grid-scale (~dx) UV noise artifacts whose size collapses as N grows.
///
/// Why this is expressed as a fixed physical scale (Mpc) instead of a fixed cell count:
/// Previously, `min_cells` was hardcoded by grid size (16 for 64^3, 128 for 128^3,
/// 1024 for 256^3), which held `V_min / V_box = 1 / 16384` constant—so changing `L_box`
/// from 64 to 500 Mpc secretly changed the physical UV cutoff from 2.5 Mpc to 19.7 Mpc
/// (and broke for N = 512^3). Fixing L_min in Mpc makes the UV cutoff invariant across
/// both grid resolution N and box size L_box, while staying well below macro-void scales.
///
/// The default is `0.0` Mpc (no post-segmentation cell-count cleanup unless explicitly requested;
/// topological UV regularization is controlled via `--twd-smooth-mpc`).
pub const DEFAULT_TWD_MIN_SCALE_MPC: f64 = 0.0;

/// Converts a physical comoving cube-equivalent cleanup scale `min_scale_mpc` (in Mpc)
/// into the Lagrangian cell-count threshold `N_min = round((L_min / dx)^3)` for a simulation
/// box of size `box_size_mpc` at resolution `n_grid`. Sub-threshold basins are merge candidates,
/// not guaranteed to disappear if no eligible same-sign neighbor exists.
pub fn twd_min_cells_from_physical_scale(
    box_size_mpc: f64,
    n_grid: usize,
    min_scale_mpc: f64,
) -> usize {
    if n_grid == 0 || box_size_mpc <= 0.0 || min_scale_mpc <= 0.0 || !min_scale_mpc.is_finite() {
        return 1;
    }
    let dx = box_size_mpc / (n_grid as f64);
    let n_total = (n_grid * n_grid * n_grid) as f64;
    let raw = (min_scale_mpc / dx).powi(3).round();
    raw.clamp(1.0, n_total) as usize
}

/// Cell-level kinematic quantities computed from 6 Kuhn tetrahedra per cell.
#[derive(Clone, Copy, Debug)]
pub struct CellQuantities {
    pub volume: f64,
    pub i: f64,
    pub ii: f64,
    pub iii: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
}

/// Computes cell-averaged kinematic scalars by summing over the 6 Kuhn tetrahedra.
///
/// `volume` is the sum of absolute tetrahedron volumes on the supplied sheet slice. In the
/// watershed workflow that sheet is the initial GRAFIC slice, before the later TetPM evolution;
/// this is therefore an initial mapped spatial measure, not a basin's later Eulerian volume.
/// Signed Kuhn cofactors are used separately for the post-caustic boundary/Stokes evolution.
/// `unit_scale` converts the input velocity-gradient invariants to the dimensionless initial
/// deformation invariants; the EdS GRAFIC path passes `sqrt(a_start) / H0` for the growing mode.
pub fn compute_cell_quantities(sheet: &PhaseSpaceSheet, unit_scale: f64) -> Vec<CellQuantities> {
    let n = sheet.n_grid;
    let n_total = n * n * n;
    let inv_box = 1.0 / sheet.box_size;
    let s1 = unit_scale;
    let s2 = s1 * s1;
    let s3 = s2 * s1;

    (0..n_total)
        .into_par_iter()
        .map(|idx| {
            let ci = idx / (n * n);
            let cj = (idx / n) % n;
            let ck = idx % n;

            let ci_next = (ci + 1) % n;
            let cj_next = (cj + 1) % n;
            let ck_next = (ck + 1) % n;

            let corners = [
                [
                    [sheet.idx(ci, cj, ck), sheet.idx(ci, cj, ck_next)],
                    [sheet.idx(ci, cj_next, ck), sheet.idx(ci, cj_next, ck_next)],
                ],
                [
                    [sheet.idx(ci_next, cj, ck), sheet.idx(ci_next, cj, ck_next)],
                    [
                        sheet.idx(ci_next, cj_next, ck),
                        sheet.idx(ci_next, cj_next, ck_next),
                    ],
                ],
            ];

            let mut vol_sum = 0.0_f64;
            let mut i_sum = 0.0_f64;
            let mut ii_sum = 0.0_f64;
            let mut iii_sum = 0.0_f64;

            for tet in &KUHN_TETS {
                let v = [
                    corners[tet[0].0][tet[0].1][tet[0].2],
                    corners[tet[1].0][tet[1].1][tet[1].2],
                    corners[tet[2].0][tet[2].1][tet[2].2],
                    corners[tet[3].0][tet[3].1][tet[3].2],
                ];

                let pos = [
                    [sheet.x[v[0]], sheet.y[v[0]], sheet.z[v[0]]],
                    [sheet.x[v[1]], sheet.y[v[1]], sheet.z[v[1]]],
                    [sheet.x[v[2]], sheet.y[v[2]], sheet.z[v[2]]],
                    [sheet.x[v[3]], sheet.y[v[3]], sheet.z[v[3]]],
                ];

                let vel = [
                    [sheet.vx[v[0]], sheet.vy[v[0]], sheet.vz[v[0]]],
                    [sheet.vx[v[1]], sheet.vy[v[1]], sheet.vz[v[1]]],
                    [sheet.vx[v[2]], sheet.vy[v[2]], sheet.vz[v[2]]],
                    [sheet.vx[v[3]], sheet.vy[v[3]], sheet.vz[v[3]]],
                ];

                let (vol_signed, inv_i, inv_ii, inv_iii) =
                    eval_tetrahedron(&pos, &vel, sheet.box_size, inv_box);

                let w = vol_signed.abs();
                vol_sum += w;
                i_sum += w * inv_i;
                ii_sum += w * inv_ii;
                iii_sum += w * inv_iii;
            }

            let inv_vol = if vol_sum > 1e-30 { 1.0 / vol_sum } else { 0.0 };

            CellQuantities {
                volume: vol_sum,
                i: (i_sum * inv_vol) * s1,
                ii: (ii_sum * inv_vol) * s2,
                iii: (iii_sum * inv_vol) * s3,
                vx: sheet.vx[idx],
                vy: sheet.vy[idx],
                vz: sheet.vz[idx],
            }
        })
        .collect()
}

/// Computes only the cell-averaged dimensionless deformation trace `I` across the 6 Kuhn
/// tetrahedra per cell (`8 B/cell = 1.07 GiB` at `512^3`), allowing the Gaussian-smoothed
/// topological sheet to be freed before allocating full unsmoothed `CellQuantities`.
/// `unit_scale` has the same initial growing-mode conversion as in `compute_cell_quantities`.
pub fn compute_cell_trace_i(sheet: &PhaseSpaceSheet, unit_scale: f64) -> Vec<f64> {
    let n = sheet.n_grid;
    let n_total = n * n * n;
    let inv_box = 1.0 / sheet.box_size;

    (0..n_total)
        .into_par_iter()
        .map(|idx| {
            let ci = idx / (n * n);
            let cj = (idx / n) % n;
            let ck = idx % n;

            let ci_next = (ci + 1) % n;
            let cj_next = (cj + 1) % n;
            let ck_next = (ck + 1) % n;

            let corners = [
                [
                    [sheet.idx(ci, cj, ck), sheet.idx(ci, cj, ck_next)],
                    [sheet.idx(ci, cj_next, ck), sheet.idx(ci, cj_next, ck_next)],
                ],
                [
                    [sheet.idx(ci_next, cj, ck), sheet.idx(ci_next, cj, ck_next)],
                    [
                        sheet.idx(ci_next, cj_next, ck),
                        sheet.idx(ci_next, cj_next, ck_next),
                    ],
                ],
            ];

            let mut vol_sum = 0.0_f64;
            let mut i_sum = 0.0_f64;

            for tet in &KUHN_TETS {
                let v = [
                    corners[tet[0].0][tet[0].1][tet[0].2],
                    corners[tet[1].0][tet[1].1][tet[1].2],
                    corners[tet[2].0][tet[2].1][tet[2].2],
                    corners[tet[3].0][tet[3].1][tet[3].2],
                ];

                let pos = [
                    [sheet.x[v[0]], sheet.y[v[0]], sheet.z[v[0]]],
                    [sheet.x[v[1]], sheet.y[v[1]], sheet.z[v[1]]],
                    [sheet.x[v[2]], sheet.y[v[2]], sheet.z[v[2]]],
                    [sheet.x[v[3]], sheet.y[v[3]], sheet.z[v[3]]],
                ];

                let vel = [
                    [sheet.vx[v[0]], sheet.vy[v[0]], sheet.vz[v[0]]],
                    [sheet.vx[v[1]], sheet.vy[v[1]], sheet.vz[v[1]]],
                    [sheet.vx[v[2]], sheet.vy[v[2]], sheet.vz[v[2]]],
                    [sheet.vx[v[3]], sheet.vy[v[3]], sheet.vz[v[3]]],
                ];

                let (vol_signed, inv_i, _, _) =
                    eval_tetrahedron(&pos, &vel, sheet.box_size, inv_box);

                let w = vol_signed.abs();
                vol_sum += w;
                i_sum += w * inv_i;
            }

            let inv_vol = if vol_sum > 1e-30 { 1.0 / vol_sum } else { 0.0 };
            (i_sum * inv_vol) * unit_scale
        })
        .collect()
}

/// Morphological bi-scale partition: divides the universe strictly into
/// expanding void domains (I > 0) and collapsing halo domains (I <= 0).
#[derive(Debug, Clone)]
pub struct MorphologicalBiscale {
    pub volume_void: f64,
    pub volume_halo: f64,
    pub frac_void: f64,
    pub frac_halo: f64,

    // Invariants for void domain D^-
    pub i_void: f64,
    pub ii_void: f64,
    pub iii_void: f64,
    pub q_void: f64,
    pub sigma_v_void: f64,

    // Invariants for halo domain D^+
    pub i_halo: f64,
    pub ii_halo: f64,
    pub iii_halo: f64,
    pub q_halo: f64,
    pub sigma_v_halo: f64,

    // Global Stokes check
    pub stokes_i_box: f64,
    pub stokes_ii_box: f64,
}

impl MorphologicalBiscale {
    pub fn compute(cells: &[CellQuantities]) -> Self {
        let mut vol_v = 0.0_f64;
        let mut vol_h = 0.0_f64;
        let mut i_v = 0.0_f64;
        let mut i_h = 0.0_f64;
        let mut ii_v = 0.0_f64;
        let mut ii_h = 0.0_f64;
        let mut iii_v = 0.0_f64;
        let mut iii_h = 0.0_f64;

        let mut vx_v = 0.0_f64;
        let mut vy_v = 0.0_f64;
        let mut vz_v = 0.0_f64;
        let mut v2_v = 0.0_f64;

        let mut vx_h = 0.0_f64;
        let mut vy_h = 0.0_f64;
        let mut vz_h = 0.0_f64;
        let mut v2_h = 0.0_f64;

        for c in cells {
            let w = c.volume;
            let v_sq = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;

            if c.i > 0.0 {
                vol_v += w;
                i_v += w * c.i;
                ii_v += w * c.ii;
                iii_v += w * c.iii;
                vx_v += w * c.vx;
                vy_v += w * c.vy;
                vz_v += w * c.vz;
                v2_v += w * v_sq;
            } else {
                vol_h += w;
                i_h += w * c.i;
                ii_h += w * c.ii;
                iii_h += w * c.iii;
                vx_h += w * c.vx;
                vy_h += w * c.vy;
                vz_h += w * c.vz;
                v2_h += w * v_sq;
            }
        }

        let tot_vol = vol_v + vol_h;
        let f_v = vol_v / tot_vol;
        let f_h = vol_h / tot_vol;

        let mean_i_v = i_v / vol_v;
        let mean_ii_v = ii_v / vol_v;
        let mean_iii_v = iii_v / vol_v;
        let q_v = 2.0 * mean_ii_v - (2.0 / 3.0) * mean_i_v * mean_i_v;
        let sigma2_v = (v2_v / vol_v)
            - ((vx_v / vol_v).powi(2) + (vy_v / vol_v).powi(2) + (vz_v / vol_v).powi(2));

        let mean_i_h = i_h / vol_h;
        let mean_ii_h = ii_h / vol_h;
        let mean_iii_h = iii_h / vol_h;
        let q_h = 2.0 * mean_ii_h - (2.0 / 3.0) * mean_i_h * mean_i_h;
        let sigma2_h = (v2_h / vol_h)
            - ((vx_h / vol_h).powi(2) + (vy_h / vol_h).powi(2) + (vz_h / vol_h).powi(2));

        let stokes_i = (i_v + i_h) / tot_vol;
        let stokes_ii = (ii_v + ii_h) / tot_vol;

        MorphologicalBiscale {
            volume_void: vol_v,
            volume_halo: vol_h,
            frac_void: f_v,
            frac_halo: f_h,
            i_void: mean_i_v,
            ii_void: mean_ii_v,
            iii_void: mean_iii_v,
            q_void: q_v,
            sigma_v_void: sigma2_v.max(0.0).sqrt(),
            i_halo: mean_i_h,
            ii_halo: mean_ii_h,
            iii_halo: mean_iii_h,
            q_halo: q_h,
            sigma_v_halo: sigma2_h.max(0.0).sqrt(),
            stokes_i_box: stokes_i,
            stokes_ii_box: stokes_ii,
        }
    }
}

/// A topological basin defined by steepest gradient flow + saddle-ridge persistence merging.
#[derive(Debug, Clone)]
pub struct WatershedBasin {
    pub id: usize,
    /// True when the basin's unsmoothed, initial-slice spatial average `<I>_k` is positive.
    /// Basin membership itself is set by the sign of the filtered topology trace `I_R_G(q)`;
    /// these signs need not agree cell by cell or, after averaging, for every basin.
    pub is_void: bool,
    /// Number of Lagrangian grid cells assigned to this material basin.
    pub cell_count: usize,
    /// Volume of the mapped basin on the initial spatial slice, in comoving Mpc^3.
    /// This is integrated from the absolute Kuhn-tetrahedron volumes at the IC positions.
    pub volume: f64,
    /// Conserved Lagrangian mass/reference-volume fraction. For equal-mass IC cells this is
    /// `cell_count / N^3`; it is the weight used to assemble evolving material domains.
    pub w_lagrangian: f64,
    /// Fraction of the total mapped spatial volume on the initial slice. Use this when
    /// recombining the initial-slice volume averages below (for example, the Stokes checks).
    pub w_spatial_initial: f64,
    /// Initial-slice spatial-volume averages of the first three deformation invariants.
    pub i_av: f64,
    pub ii_av: f64,
    pub iii_av: f64,
    /// Initial kinematical backreaction formed from `i_av` and `ii_av`.
    pub q_backreaction: f64,
    /// Three-dimensional internal velocity dispersion, spatial-volume averaged at the IC slice (km/s).
    pub sigma_v: f64,
    /// Equivalent-sphere radius from the mapped initial spatial volume, in Mpc.
    pub r_eff: f64,
    /// The same initial-slice radius in the project's Mpc / h_eff reporting units.
    pub r_eff_mpch: f64,
    /// Effective Lagrangian cube scale `L_box * w_lagrangian^(1/3)`, in Mpc / h_eff.
    /// This is the mass-weighted basin scale used in the paper's basin distribution.
    pub l_eff_mpch: f64,
    /// Cube-root of the mapped initial spatial volume, in Mpc / h_eff.
    pub l_spatial_initial_mpch: f64,
}

/// Complete output of volume-conserving 3D watershed segmentation, including cell labels.
#[derive(Debug, Clone)]
pub struct WatershedPartition {
    pub basins: Vec<WatershedBasin>,
    /// Basin ID for each cell index in the regular Lagrangian `N^3` grid.
    pub cell_basin_id: Vec<usize>,
    /// Total mapped spatial volume on the initial slice, in comoving Mpc^3.
    pub total_volume: f64,
    /// Initial-slice spatial-volume averages, recombined with `w_spatial_initial`.
    /// Box average of `I` recombined with initial-slice spatial-volume weights.
    pub stokes_i_sum: f64,
    /// Box average of `II` recombined with initial-slice spatial-volume weights.
    pub stokes_ii_sum: f64,
}

impl WatershedPartition {
    /// Contracts basins according to a surjective merge remap `old_to_new[k] -> new_id` in
    /// `0..new_n_basins` (Stage 9, Task 9.6), updating `cell_basin_id` and recombining basin
    /// material weights, spatial volumes, and Stokes invariants exactly.
    pub fn contract_basins(&mut self, old_to_new: &[usize], new_n_basins: usize, box_size: f64) {
        let old_n = self.basins.len();
        assert_eq!(old_to_new.len(), old_n);
        assert!(new_n_basins > 0 && new_n_basins <= old_n);
        if new_n_basins == old_n {
            return;
        }

        for cid in &mut self.cell_basin_id {
            if *cid < old_n {
                *cid = old_to_new[*cid];
            }
        }

        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); new_n_basins];
        for (old_k, &new_c) in old_to_new.iter().enumerate() {
            groups[new_c].push(old_k);
        }

        let mut new_basins = Vec::with_capacity(new_n_basins);
        let mut stokes_i = 0.0_f64;
        let mut stokes_ii = 0.0_f64;
        let tot_vol = self.total_volume.max(1e-30);
        let inv_4pi_over_3 = 3.0 / (4.0 * std::f64::consts::PI);

        for (new_c, members) in groups.iter().enumerate() {
            if members.len() == 1 {
                let mut b = self.basins[members[0]].clone();
                b.id = new_c;
                stokes_i += b.w_spatial_initial * b.i_av;
                stokes_ii += b.w_spatial_initial * b.ii_av;
                new_basins.push(b);
                continue;
            }
            let mut cell_count = 0usize;
            let mut vol = 0.0_f64;
            let mut w_lag = 0.0_f64;
            let mut i_num = 0.0_f64;
            let mut ii_num = 0.0_f64;
            let mut iii_num = 0.0_f64;
            let mut sv2_num = 0.0_f64;

            for &k in members {
                let b = &self.basins[k];
                cell_count += b.cell_count;
                vol += b.volume;
                w_lag += b.w_lagrangian;
                i_num += b.volume * b.i_av;
                ii_num += b.volume * b.ii_av;
                iii_num += b.volume * b.iii_av;
                sv2_num += b.volume * b.sigma_v * b.sigma_v;
            }
            let inv_v = 1.0 / vol.max(1e-30);
            let i_av = i_num * inv_v;
            let ii_av = ii_num * inv_v;
            let iii_av = iii_num * inv_v;
            let q_back = 2.0 * ii_av - (2.0 / 3.0) * i_av * i_av;
            let sigma_v = (sv2_num * inv_v).max(0.0).sqrt();
            let w_sp = vol / tot_vol;
            let r_eff = (vol * inv_4pi_over_3).cbrt();
            let l_eff_mpch = box_size * w_lag.cbrt() * H_EFF_REF;
            let l_sp_mpch = vol.cbrt() * H_EFF_REF;

            stokes_i += w_sp * i_av;
            stokes_ii += w_sp * ii_av;

            new_basins.push(WatershedBasin {
                id: new_c,
                is_void: i_av > 0.0,
                cell_count,
                volume: vol,
                w_lagrangian: w_lag,
                w_spatial_initial: w_sp,
                i_av,
                ii_av,
                iii_av,
                q_backreaction: q_back,
                sigma_v,
                r_eff,
                r_eff_mpch: r_eff * H_EFF_REF,
                l_eff_mpch,
                l_spatial_initial_mpch: l_sp_mpch,
            });
        }

        self.basins = new_basins;
        self.stokes_i_sum = stokes_i;
        self.stokes_ii_sum = stokes_ii;
    }
}

#[inline]
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

/// Performs volume-conserving 3D gradient-flow watershed segmentation using the topological
/// scalar trace `trace_i_topo` (e.g. `I_{R_G}` smoothed at radius `R_G`) to define basin boundaries
/// `B_k`, while integrating basin volumes and initial-slice averages from `cells_kin` (evaluated
/// on the unsmoothed sheet). Every grid cell stays assigned, so the material weights sum to one.
/// `box_size` supplies the undeformed Lagrangian reference volume used to convert each basin's
/// equal-mass cell count into its conserved material weight and scale.
///
/// `trace_i_topo` and `cells_kin` must each contain one entry per Lagrangian grid cell. `box_size`
/// is the comoving side length in Mpc; `min_basin_cells` is the minimum material-cell count after
/// same-sign persistence merging.
pub fn compute_watershed_partition_from_trace_and_cells(
    n: usize,
    box_size: f64,
    trace_i_topo: &[f64],
    cells_kin: &[CellQuantities],
    min_basin_cells: usize,
) -> WatershedPartition {
    let n_total = n * n * n;
    assert_eq!(trace_i_topo.len(), n_total, "trace_i_topo length mismatch");
    assert_eq!(cells_kin.len(), n_total, "cells_kin length mismatch");

    // Step 1: Steepest gradient flow in periodic 26-neighborhood (strictly sign-preserving)
    let next_cell: Vec<usize> = (0..n_total)
        .into_par_iter()
        .map(|idx| {
            let ci = idx / (n * n);
            let cj = (idx / n) % n;
            let ck = idx % n;

            let val = trace_i_topo[idx];
            let is_void = val > 0.0;

            let mut best_target = idx;
            let mut best_diff = 0.0_f64;

            for di in [-1isize, 0, 1] {
                let ni = ((ci as isize + di).rem_euclid(n as isize)) as usize;
                for dj in [-1isize, 0, 1] {
                    let nj = ((cj as isize + dj).rem_euclid(n as isize)) as usize;
                    for dk in [-1isize, 0, 1] {
                        if di == 0 && dj == 0 && dk == 0 {
                            continue;
                        }
                        let nk = ((ck as isize + dk).rem_euclid(n as isize)) as usize;
                        let n_idx = (ni * n + nj) * n + nk;
                        let n_val = trace_i_topo[n_idx];

                        // Sign purity is automatic: if val > 0 and n_val > val then n_val > 0;
                        // if val <= 0 and n_val < val then n_val < 0.
                        if is_void {
                            let diff = n_val - val;
                            if diff > best_diff {
                                best_diff = diff;
                                best_target = n_idx;
                            }
                        } else {
                            let diff = val - n_val;
                            if diff > best_diff {
                                best_diff = diff;
                                best_target = n_idx;
                            }
                        }
                    }
                }
            }
            best_target
        })
        .collect();

    // Step 2: Trace trajectories to fixed-point attractors
    let mut raw_root = vec![usize::MAX; n_total];
    let mut attractors = Vec::new();
    let mut path = Vec::with_capacity(64);

    for idx in 0..n_total {
        if raw_root[idx] != usize::MAX {
            continue;
        }
        path.clear();
        let mut curr = idx;
        while raw_root[curr] == usize::MAX {
            path.push(curr);
            let nxt = next_cell[curr];
            if nxt == curr {
                break;
            }
            curr = nxt;
        }
        let root_cell = if raw_root[curr] != usize::MAX {
            raw_root[curr]
        } else {
            let new_id = attractors.len();
            attractors.push(curr);
            new_id
        };
        for &p in &path {
            raw_root[p] = root_cell;
        }
    }

    let n_raw = attractors.len();
    let mut uf_parent: Vec<usize> = (0..n_raw).collect();

    // Step 3: Sign-preserving saddle-ridge persistence merging for sub-threshold basins.
    // Every cell remains assigned to a basin so sum_A w_A = 1 identically!
    if min_basin_cells > 1 && n_raw > 1 {
        let mut comp_members: Vec<Vec<usize>> = vec![Vec::new(); n_raw];
        for (cell_idx, &b_id) in raw_root.iter().enumerate() {
            comp_members[b_id].push(cell_idx);
        }

        // Iteratively merge sub-threshold components across their strongest same-sign saddle
        // until convergence (at most n_raw merges are possible).
        for _pass in 0..n_raw {
            let mut merged_any = false;
            // Process smallest components first
            let mut order: Vec<usize> = (0..n_raw)
                .filter(|&b| {
                    uf_parent[b] == b
                        && !comp_members[b].is_empty()
                        && comp_members[b].len() < min_basin_cells
                })
                .collect();
            if order.is_empty() {
                break;
            }
            order.sort_by_key(|&b| comp_members[b].len());

            for b in order {
                let root_b = uf_find(&mut uf_parent, b);
                if root_b != b || comp_members[root_b].len() >= min_basin_cells {
                    continue;
                }
                let is_void = trace_i_topo[attractors[root_b]] > 0.0;

                // Search 26-neighbors of all cells in root_b for same-sign neighboring basins
                let mut best_neighbor_root = usize::MAX;
                let mut best_saddle_score = f64::NEG_INFINITY;

                for &c_idx in &comp_members[root_b] {
                    let ci = c_idx / (n * n);
                    let cj = (c_idx / n) % n;
                    let ck = c_idx % n;
                    let c_val = trace_i_topo[c_idx];

                    for di in [-1isize, 0, 1] {
                        let ni = ((ci as isize + di).rem_euclid(n as isize)) as usize;
                        for dj in [-1isize, 0, 1] {
                            let nj = ((cj as isize + dj).rem_euclid(n as isize)) as usize;
                            for dk in [-1isize, 0, 1] {
                                if di == 0 && dj == 0 && dk == 0 {
                                    continue;
                                }
                                let nk = ((ck as isize + dk).rem_euclid(n as isize)) as usize;
                                let n_idx = (ni * n + nj) * n + nk;
                                let n_val = trace_i_topo[n_idx];
                                let n_is_void = n_val > 0.0;
                                if n_is_void != is_void {
                                    continue;
                                }
                                let n_root = uf_find(&mut uf_parent, raw_root[n_idx]);
                                if n_root == root_b {
                                    continue;
                                }
                                // Saddle score: highest minimum I across void ridge, or deepest maximum -I across halo valley
                                let score = if is_void {
                                    c_val.min(n_val)
                                } else {
                                    (-c_val).min(-n_val)
                                };
                                if score > best_saddle_score {
                                    best_saddle_score = score;
                                    best_neighbor_root = n_root;
                                }
                            }
                        }
                    }
                }

                if best_neighbor_root != usize::MAX {
                    // Merge root_b into best_neighbor_root
                    uf_parent[root_b] = best_neighbor_root;
                    let moved = std::mem::take(&mut comp_members[root_b]);
                    comp_members[best_neighbor_root].extend(moved);
                    merged_any = true;
                }
            }

            if !merged_any {
                break;
            }
        }
    }

    // Compress final labels
    let mut final_groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for cell_idx in 0..n_total {
        let root = uf_find(&mut uf_parent, raw_root[cell_idx]);
        final_groups.entry(root).or_default().push(cell_idx);
    }

    // This is the mapped spatial volume on the initial IC slice. It is deliberately kept
    // separate from N^3 equal-mass Lagrangian cells and from the time-dependent basin volumes
    // evaluated later on the evolving phase-space sheet.
    let total_initial_spatial_volume: f64 = cells_kin.iter().map(|c| c.volume).sum();
    let four_pi_thirds = 4.0 * std::f64::consts::PI / 3.0;

    let mut basins_with_members: Vec<(WatershedBasin, Vec<usize>)> = final_groups
        .into_iter()
        .map(|(_root, member_indices)| {
            let mut initial_spatial_volume = 0.0_f64;
            let mut i_sum = 0.0_f64;
            let mut ii_sum = 0.0_f64;
            let mut iii_sum = 0.0_f64;

            let mut vx_sum = 0.0_f64;
            let mut vy_sum = 0.0_f64;
            let mut vz_sum = 0.0_f64;
            let mut v2_sum = 0.0_f64;

            for &c_idx in &member_indices {
                let c = &cells_kin[c_idx];
                let cell_spatial_volume = c.volume;
                initial_spatial_volume += cell_spatial_volume;
                i_sum += cell_spatial_volume * c.i;
                ii_sum += cell_spatial_volume * c.ii;
                iii_sum += cell_spatial_volume * c.iii;

                vx_sum += cell_spatial_volume * c.vx;
                vy_sum += cell_spatial_volume * c.vy;
                vz_sum += cell_spatial_volume * c.vz;
                v2_sum += cell_spatial_volume * (c.vx * c.vx + c.vy * c.vy + c.vz * c.vz);
            }

            let inv_vol = 1.0 / initial_spatial_volume;
            let i_av = i_sum * inv_vol;
            let ii_av = ii_sum * inv_vol;
            let iii_av = iii_sum * inv_vol;
            // Evolution/morphology statistics classify the basin by raw, unsmoothed <I>_k;
            // the filtered trace sign was used above only to assign its topological membership.
            let is_void = i_av > 0.0;
            let q_backreaction = 2.0 * ii_av - (2.0 / 3.0) * i_av * i_av;

            let vx_mean = vx_sum * inv_vol;
            let vy_mean = vy_sum * inv_vol;
            let vz_mean = vz_sum * inv_vol;
            let sigma2 =
                (v2_sum * inv_vol) - (vx_mean * vx_mean + vy_mean * vy_mean + vz_mean * vz_mean);

            let r_eff = (initial_spatial_volume / four_pi_thirds).powf(1.0 / 3.0);
            let cell_count = member_indices.len();
            let w_lagrangian = cell_count as f64 / n_total as f64;
            let w_spatial_initial = initial_spatial_volume / total_initial_spatial_volume;
            let l_lagrangian = (w_lagrangian * box_size.powi(3)).cbrt();
            let l_spatial_initial = initial_spatial_volume.powf(1.0 / 3.0);

            (
                WatershedBasin {
                    id: 0,
                    is_void,
                    cell_count,
                    volume: initial_spatial_volume,
                    w_lagrangian,
                    w_spatial_initial,
                    i_av,
                    ii_av,
                    iii_av,
                    q_backreaction,
                    sigma_v: sigma2.max(0.0).sqrt(),
                    r_eff,
                    r_eff_mpch: r_eff * H_EFF_REF,
                    l_eff_mpch: l_lagrangian * H_EFF_REF,
                    l_spatial_initial_mpch: l_spatial_initial * H_EFF_REF,
                },
                member_indices,
            )
        })
        .collect();

    // Sort by mapped initial spatial volume and assign deterministic IDs.
    basins_with_members.sort_by(|a, b| b.0.volume.partial_cmp(&a.0.volume).unwrap());

    let mut cell_basin_id = vec![0usize; n_total];
    let mut basins = Vec::with_capacity(basins_with_members.len());
    let mut stokes_i_sum = 0.0_f64;
    let mut stokes_ii_sum = 0.0_f64;

    for (new_id, (mut b, members)) in basins_with_members.into_iter().enumerate() {
        b.id = new_id;
        for c_idx in members {
            cell_basin_id[c_idx] = new_id;
        }
        stokes_i_sum += b.w_spatial_initial * b.i_av;
        stokes_ii_sum += b.w_spatial_initial * b.ii_av;
        basins.push(b);
    }

    WatershedPartition {
        basins,
        cell_basin_id,
        total_volume: total_initial_spatial_volume,
        stokes_i_sum,
        stokes_ii_sum,
    }
}

/// Performs volume-conserving 3D gradient-flow watershed segmentation on cell-centered `I`
/// with sign-preserving topological saddle-ridge persistence merging for basins smaller
/// than `min_basin_cells`.
pub fn compute_watershed_partition_full(
    sheet: &PhaseSpaceSheet,
    cells: &[CellQuantities],
    min_basin_cells: usize,
) -> WatershedPartition {
    let trace_i: Vec<f64> = cells.iter().map(|c| c.i).collect();
    compute_watershed_partition_from_trace_and_cells(
        sheet.n_grid,
        sheet.box_size,
        &trace_i,
        cells,
        min_basin_cells,
    )
}

/// Computes Topological Watershed Domains (TWD) using `r_smooth_mpc` (`R_G`) *exclusively*
/// to define the topological basin boundaries `{B_k}` via steepest gradient flow on `I_{R_G}(q)`,
/// while evaluating all basin RZA2 invariants (`<I>_{B_k}, <II>_{B_k}, <III>_{B_k}`), volumes,
/// and velocity dispersions directly on the 100% unsmoothed `sheet_raw`.
pub fn compute_watershed_partition_rg_topology_raw_invariants(
    sheet_raw: &PhaseSpaceSheet,
    unit_scale: f64,
    r_smooth_mpc: f64,
    min_basin_cells: usize,
) -> WatershedPartition {
    if r_smooth_mpc > 0.0 {
        let sheet_topo = smooth_sheet_gaussian(sheet_raw, r_smooth_mpc);
        let trace_i_topo = compute_cell_trace_i(&sheet_topo, unit_scale);
        drop(sheet_topo);
        let cells_raw = compute_cell_quantities(sheet_raw, unit_scale);
        compute_watershed_partition_from_trace_and_cells(
            sheet_raw.n_grid,
            sheet_raw.box_size,
            &trace_i_topo,
            &cells_raw,
            min_basin_cells,
        )
    } else {
        let cells_raw = compute_cell_quantities(sheet_raw, unit_scale);
        compute_watershed_partition_full(sheet_raw, &cells_raw, min_basin_cells)
    }
}

/// Backwards-compatible wrapper returning sorted morphological basins.
pub fn compute_watershed_partition(
    sheet: &PhaseSpaceSheet,
    cells: &[CellQuantities],
    min_basin_cells: usize,
) -> Vec<WatershedBasin> {
    compute_watershed_partition_full(sheet, cells, min_basin_cells).basins
}

/// Computes Topological Watershed Domains (TWD) using a physical comoving
/// minimum scale `min_scale_mpc` (in Mpc), converting it consistently to grid cells
/// so the physical basin threshold remains invariant across grid resolutions N.
pub fn compute_watershed_partition_physical(
    sheet: &PhaseSpaceSheet,
    cells: &[CellQuantities],
    min_scale_mpc: f64,
) -> WatershedPartition {
    let min_cells = twd_min_cells_from_physical_scale(sheet.box_size, sheet.n_grid, min_scale_mpc);
    compute_watershed_partition_full(sheet, cells, min_cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_twd_min_cells_physical_scale_scaling() {
        let box_mpc = 128.0;
        let l_min = 5.0;
        let c64 = twd_min_cells_from_physical_scale(box_mpc, 64, l_min);
        let c128 = twd_min_cells_from_physical_scale(box_mpc, 128, l_min);
        let c256 = twd_min_cells_from_physical_scale(box_mpc, 256, l_min);
        assert_eq!(c64, 16);
        assert_eq!(c128, 125);
        assert_eq!(c256, 1000);
        // Box size doubling at fixed N=64 halves resolution dx -> decreases cell threshold by 8x
        let c_big_box = twd_min_cells_from_physical_scale(256.0, 64, l_min);
        assert_eq!(c_big_box, 2);
    }

    #[test]
    fn test_twd_resolution_invariance_32_vs_64() {
        let box_size = 128.0;
        let l_min = 16.0;
        let k1 = 2.0 * std::f64::consts::PI / box_size;

        let make_sheet = |n_grid| {
            let mut s = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
            s.apply_sinusoidal_wave(k1, 0.0, 0.0, 0.02);
            s.apply_sinusoidal_wave(0.0, 2.0 * k1, 0.0, 0.015);
            s.apply_sinusoidal_wave(0.0, 0.0, k1, 0.01);
            s
        };

        let s32 = make_sheet(32);
        let c32 = compute_cell_quantities(&s32, 1.0);
        let p32 = compute_watershed_partition_physical(&s32, &c32, l_min);

        let s64 = make_sheet(64);
        let c64 = compute_cell_quantities(&s64, 1.0);
        let p64 = compute_watershed_partition_physical(&s64, &c64, l_min);

        assert!(p32.stokes_i_sum.abs() < 1e-12);
        assert!(p64.stokes_i_sum.abs() < 1e-12);
        let w32: f64 = p32.basins.iter().map(|b| b.w_lagrangian).sum();
        let w64: f64 = p64.basins.iter().map(|b| b.w_lagrangian).sum();
        assert!((w32 - 1.0).abs() < 1e-12);
        assert!((w64 - 1.0).abs() < 1e-12);

        let l_tb_32: f64 = p32
            .basins
            .iter()
            .map(|b| b.w_lagrangian * b.l_eff_mpch)
            .sum();
        let l_tb_64: f64 = p64
            .basins
            .iter()
            .map(|b| b.w_lagrangian * b.l_eff_mpch)
            .sum();
        let rel_diff = (l_tb_32 - l_tb_64).abs() / l_tb_64.max(1e-12);
        assert_eq!(p32.basins.len(), p64.basins.len());
        assert!(
            rel_diff < 0.05,
            "Expected L_TB invariance across N=32^3 ({:.3}) and N=64^3 ({:.3})",
            l_tb_32,
            l_tb_64
        );
    }

    #[test]
    fn test_watershed_merging_converges_past_eight_passes() {
        // Construct a 1D chain of small disjoint attractors inside a 16^3 box by superposing
        // high-frequency modes so merging genuinely requires >1 pass to consolidate.
        let box_size = 16.0;
        let mut s = PhaseSpaceSheet::new_unperturbed(16, box_size);
        let k = 2.0 * std::f64::consts::PI / box_size;
        s.apply_sinusoidal_wave(3.0 * k, 0.0, 0.0, 0.01);
        s.apply_sinusoidal_wave(0.0, 2.0 * k, 0.0, 0.01);
        let cells = compute_cell_quantities(&s, 1.0);
        // Set min_basin_cells large enough to force full merging per sign cluster
        let part = compute_watershed_partition_full(&s, &cells, 512);
        assert!(
            part.basins.len() <= 24,
            "Expected sub-threshold attractors to consolidate, got {} basins",
            part.basins.len()
        );
        let w_tot: f64 = part.basins.iter().map(|b| b.w_lagrangian).sum();
        assert!((w_tot - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_smooth_sheet_gaussian_preserves_stokes_and_damps_uv() {
        let box_size = 32.0;
        let mut s = PhaseSpaceSheet::new_unperturbed(16, box_size);
        let k0 = 2.0 * std::f64::consts::PI / box_size;
        s.apply_sinusoidal_wave(4.0 * k0, 0.0, 0.0, 0.01);

        let r_g = 2.0;
        let s_sm = smooth_sheet_gaussian(&s, r_g);
        let cells_raw = compute_cell_quantities(&s, 1.0);
        let cells_sm = compute_cell_quantities(&s_sm, 1.0);
        let part_sm = compute_watershed_partition_full(&s_sm, &cells_sm, 1);

        assert!(
            part_sm.stokes_i_sum.abs() < 1e-15,
            "Smoothed sheet violated Stokes theorem: <I> = {:e}",
            part_sm.stokes_i_sum
        );

        let var_raw: f64 =
            cells_raw.iter().map(|c| c.i * c.i).sum::<f64>() / cells_raw.len() as f64;
        let var_sm: f64 = cells_sm.iter().map(|c| c.i * c.i).sum::<f64>() / cells_sm.len() as f64;
        assert!(
            var_sm < 0.5 * var_raw && var_sm > 0.0,
            "Expected Gaussian smoothing to damp UV variance: raw={:e}, sm={:e}",
            var_raw,
            var_sm
        );
    }

    #[test]
    fn test_rg_topology_with_raw_invariants_preserves_stokes_and_unsmoothed_flux() {
        let box_size = 32.0;
        let mut s = PhaseSpaceSheet::new_unperturbed(16, box_size);
        let k0 = 2.0 * std::f64::consts::PI / box_size;
        // Macroscopic wave defining two large basins + aligned high-k harmonic adding boundary flux
        s.apply_sinusoidal_wave(k0, 0.0, 0.0, 0.02);
        s.apply_sinusoidal_wave(3.0 * k0, 0.0, 0.0, 0.008);

        let r_g = 2.5;
        let part_decoupled =
            compute_watershed_partition_rg_topology_raw_invariants(&s, 1.0, r_g, 8);
        let s_sm = smooth_sheet_gaussian(&s, r_g);
        let cells_sm = compute_cell_quantities(&s_sm, 1.0);
        let part_double_sm = compute_watershed_partition_full(&s_sm, &cells_sm, 8);

        // Identical basin topology (same basin count and identical cell equivalence classes, up to volume-sort ID permutation)
        assert_eq!(part_decoupled.basins.len(), part_double_sm.basins.len());
        let mut counts_dec: Vec<usize> =
            part_decoupled.basins.iter().map(|b| b.cell_count).collect();
        let mut counts_sm: Vec<usize> =
            part_double_sm.basins.iter().map(|b| b.cell_count).collect();
        counts_dec.sort_unstable();
        counts_sm.sort_unstable();
        assert_eq!(counts_dec, counts_sm);
        for i in 1..part_decoupled.cell_basin_id.len() {
            assert_eq!(
                part_decoupled.cell_basin_id[i] == part_decoupled.cell_basin_id[i - 1],
                part_double_sm.cell_basin_id[i] == part_double_sm.cell_basin_id[i - 1]
            );
        }

        // Exact Stokes closure on the unsmoothed invariants
        let w_tot: f64 = part_decoupled.basins.iter().map(|b| b.w_lagrangian).sum();
        let w_spatial_tot: f64 = part_decoupled
            .basins
            .iter()
            .map(|b| b.w_spatial_initial)
            .sum();
        assert!((w_tot - 1.0).abs() < 1e-14);
        assert!((w_spatial_tot - 1.0).abs() < 1e-14);
        for basin in &part_decoupled.basins {
            assert!(
                (basin.w_lagrangian - basin.cell_count as f64 / (16.0_f64.powi(3))).abs() < 1e-14
            );
            assert!(
                (basin.w_spatial_initial - basin.volume / part_decoupled.total_volume).abs()
                    < 1e-14
            );
        }
        assert!(part_decoupled.stokes_i_sum.abs() < 1e-15);
        assert!(part_decoupled.stokes_ii_sum.abs() < 1e-15);

        // Unsmoothed basin invariants retain the full physical harmonic flux rather than damped smoothed flux
        let max_i_raw = part_decoupled
            .basins
            .iter()
            .map(|b| b.i_av.abs())
            .fold(0.0_f64, f64::max);
        let max_i_sm = part_double_sm
            .basins
            .iter()
            .map(|b| b.i_av.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_i_raw > max_i_sm * 1.02,
            "Expected unsmoothed invariants ({:e}) to preserve full flux above double-smoothed ({:e})",
            max_i_raw,
            max_i_sm
        );
    }

    #[test]
    fn test_contract_basins_preserves_volume_and_stokes() {
        let box_size = 32.0;
        let mut s = PhaseSpaceSheet::new_unperturbed(12, box_size);
        let k0 = 2.0 * std::f64::consts::PI / box_size;
        s.apply_sinusoidal_wave(k0, k0, 0.0, 0.025);
        s.apply_sinusoidal_wave(0.0, k0, k0, -0.02);
        s.apply_sinusoidal_wave(2.0 * k0, 0.0, k0, 0.012);

        let cells = compute_cell_quantities(&s, 1.0);
        let mut part = compute_watershed_partition_full(&s, &cells, 8);
        let orig_n = part.basins.len();
        assert!(orig_n >= 4, "Need at least 4 basins to test contraction, got {}", orig_n);

        let orig_vol = part.total_volume;
        let orig_cells: usize = part.basins.iter().map(|b| b.cell_count).sum();
        let orig_stokes_i = part.stokes_i_sum;
        let orig_stokes_ii = part.stokes_ii_sum;

        // Pair up basins (0,1) -> 0, (2,3) -> 1, rest shifted down
        let mut old_to_new = vec![0usize; orig_n];
        old_to_new[0] = 0;
        old_to_new[1] = 0;
        old_to_new[2] = 1;
        old_to_new[3] = 1;
        for k in 4..orig_n {
            old_to_new[k] = k - 2;
        }
        let new_n = orig_n - 2;
        let exp_vol_0 = part.basins[0].volume + part.basins[1].volume;
        let exp_cells_0 = part.basins[0].cell_count + part.basins[1].cell_count;

        part.contract_basins(&old_to_new, new_n, box_size);

        assert_eq!(part.basins.len(), new_n);
        assert_eq!(part.basins[0].cell_count, exp_cells_0);
        assert!((part.basins[0].volume - exp_vol_0).abs() / orig_vol < 1e-14);
        assert!((part.total_volume - orig_vol).abs() / orig_vol < 1e-14);
        let new_cells: usize = part.basins.iter().map(|b| b.cell_count).sum();
        assert_eq!(new_cells, orig_cells);
        let w_sum: f64 = part.basins.iter().map(|b| b.w_lagrangian).sum();
        assert!((w_sum - 1.0).abs() < 1e-14);
        assert!((part.stokes_i_sum - orig_stokes_i).abs() < 1e-13);
        assert!((part.stokes_ii_sum - orig_stokes_ii).abs() < 1e-13);
        assert!(part.cell_basin_id.iter().all(|&b| b < new_n));
    }
}
