//! Morphological watershed domain partition and multi-stream dispersion
//! for Lagrangian phase-space sheet cosmology (Morphological VQZA).
//!
//! Replaces the arbitrary cubic grid L_D with physically motivated
//! topological basins (expanding void basins and collapsing halos)
//! and evaluates the Buchert (2001) velocity dispersion tensor.

use crate::kuhn::{eval_tetrahedron, KUHN_TETS};
use crate::sheet::PhaseSpaceSheet;
use rayon::prelude::*;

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
                    [sheet.idx(ci_next, cj_next, ck), sheet.idx(ci_next, cj_next, ck_next)],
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
        let sigma2_v = (v2_v / vol_v) - ((vx_v / vol_v).powi(2) + (vy_v / vol_v).powi(2) + (vz_v / vol_v).powi(2));

        let mean_i_h = i_h / vol_h;
        let mean_ii_h = ii_h / vol_h;
        let mean_iii_h = iii_h / vol_h;
        let q_h = 2.0 * mean_ii_h - (2.0 / 3.0) * mean_i_h * mean_i_h;
        let sigma2_h = (v2_h / vol_h) - ((vx_h / vol_h).powi(2) + (vy_h / vol_h).powi(2) + (vz_h / vol_h).powi(2));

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

/// A topological basin defined by steepest gradient flow on the expansion field.
#[derive(Debug, Clone)]
pub struct WatershedBasin {
    pub id: usize,
    pub is_void: bool,
    pub cell_count: usize,
    pub volume: f64,
    pub i_av: f64,
    pub ii_av: f64,
    pub iii_av: f64,
    pub q_backreaction: f64,
    pub sigma_v: f64, // velocity dispersion (km/s)
    pub r_eff: f64,   // effective physical radius: (3 V / 4 pi)^(1/3)
}

/// Performs 3D gradient flow watershed segmentation on cell-centered invariant I.
pub fn compute_watershed_partition(
    sheet: &PhaseSpaceSheet,
    cells: &[CellQuantities],
    min_basin_cells: usize,
) -> Vec<WatershedBasin> {
    let n = sheet.n_grid;
    let n_total = n * n * n;
    let dx = sheet.box_size / (n as f64);

    // Step 1: Compute step direction for each cell along steepest gradient
    // For cells with I > 0: steepest ascent (to void peak)
    // For cells with I <= 0: steepest descent (to halo sink)
    let mut next_cell = vec![0usize; n_total];

    for idx in 0..n_total {
        let ci = idx / (n * n);
        let cj = (idx / n) % n;
        let ck = idx % n;

        let val = cells[idx].i;
        let is_void = val > 0.0;

        let mut best_target = idx;
        let mut best_diff = 0.0_f64;

        // 26-neighborhood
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
                    let n_val = cells[n_idx].i;

                    if is_void {
                        // Ascend to higher expansion
                        let diff = n_val - val;
                        if diff > best_diff {
                            best_diff = diff;
                            best_target = n_idx;
                        }
                    } else {
                        // Descend to deeper gravitational collapse (lower I)
                        let diff = val - n_val;
                        if diff > best_diff {
                            best_diff = diff;
                            best_target = n_idx;
                        }
                    }
                }
            }
        }

        next_cell[idx] = best_target;
    }

    // Step 2: Trace paths to find attractors (fixed points where next_cell[idx] == idx)
    let mut basin_label = vec![usize::MAX; n_total];
    for idx in 0..n_total {
        if basin_label[idx] != usize::MAX {
            continue;
        }

        let mut path = Vec::with_capacity(64);
        let mut curr = idx;

        while basin_label[curr] == usize::MAX {
            path.push(curr);
            let nxt = next_cell[curr];
            if nxt == curr {
                // Found local attractor
                break;
            }
            curr = nxt;
        }

        let root = if basin_label[curr] != usize::MAX {
            basin_label[curr]
        } else {
            curr
        };

        for &p in &path {
            basin_label[p] = root;
        }
    }

    // Step 3: Count and group by attractor
    let mut attractor_map = std::collections::HashMap::new();
    for idx in 0..n_total {
        let root = basin_label[idx];
        attractor_map.entry(root).or_insert_with(Vec::new).push(idx);
    }

    // Step 4: Compute basin properties
    let mut basins = Vec::new();
    let four_pi_thirds = 4.0 * std::f64::consts::PI / 3.0;

    for (&_root, member_indices) in attractor_map.iter() {
        if member_indices.len() < min_basin_cells {
            continue;
        }

        let is_void = cells[member_indices[0]].i > 0.0;
        let mut vol_sum = 0.0_f64;
        let mut i_sum = 0.0_f64;
        let mut ii_sum = 0.0_f64;
        let mut iii_sum = 0.0_f64;

        let mut vx_sum = 0.0_f64;
        let mut vy_sum = 0.0_f64;
        let mut vz_sum = 0.0_f64;
        let mut v2_sum = 0.0_f64;

        for &c_idx in member_indices {
            let c = &cells[c_idx];
            let w = c.volume;
            vol_sum += w;
            i_sum += w * c.i;
            ii_sum += w * c.ii;
            iii_sum += w * c.iii;

            vx_sum += w * c.vx;
            vy_sum += w * c.vy;
            vz_sum += w * c.vz;
            v2_sum += w * (c.vx * c.vx + c.vy * c.vy + c.vz * c.vz);
        }

        let inv_vol = 1.0 / vol_sum;
        let i_av = i_sum * inv_vol;
        let ii_av = ii_sum * inv_vol;
        let iii_av = iii_sum * inv_vol;
        let q_backreaction = 2.0 * ii_av - (2.0 / 3.0) * i_av * i_av;

        let vx_mean = vx_sum * inv_vol;
        let vy_mean = vy_sum * inv_vol;
        let vz_mean = vz_sum * inv_vol;
        let sigma2 = (v2_sum * inv_vol) - (vx_mean * vx_mean + vy_mean * vy_mean + vz_mean * vz_mean);

        // Effective physical volume: cell_count * dx^3
        let phys_vol = (member_indices.len() as f64) * dx * dx * dx;
        let r_eff = (phys_vol / four_pi_thirds).powf(1.0 / 3.0);

        basins.push(WatershedBasin {
            id: basins.len(),
            is_void,
            cell_count: member_indices.len(),
            volume: vol_sum,
            i_av,
            ii_av,
            iii_av,
            q_backreaction,
            sigma_v: sigma2.max(0.0).sqrt(),
            r_eff,
        });
    }

    // Sort basins by volume descending
    basins.sort_by(|a, b| b.volume.partial_cmp(&a.volume).unwrap());
    for (i, b) in basins.iter_mut().enumerate() {
        b.id = i;
    }

    basins
}
