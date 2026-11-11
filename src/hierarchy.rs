//! 3-Level BOB26 Cosmological Backreaction Hierarchy Module
//!
//! Implements strict hierarchical nesting inside a toroidal $T^3$ N-body / phase-space
//! simulation box:
//!   - Level 0: Full periodic $T^3$ box (global boundary condition $\mathcal{Q}_{T^3}^{\mathrm{box}} = 0$)
//!   - Level 1: Regular $N_D^3$ regional Lagrangian cubic domains $\mathcal{D}_j$ ($j = 0 \dots N_D^3 - 1$)
//!   - Level 2: Topological watershed basins $\mathcal{F}_{j,k} \subset \mathcal{D}_j$ obtained by
//!              intersecting the global Lagrangian watershed segmentation with each $\mathcal{D}_j$
//!              and merging boundary slivers strictly within the same $(\mathcal{D}_j, \mathrm{sign})$ sector.
//!
//! Dynamical evolution of every $\mathcal{F}_{j,k}$ reuses [`crate::hybrid::DomainTracker`] and
//! [`crate::hybrid::advance_tracker_to_time`] identically, while aggregation from Level 2 -> Level 1 -> Level 0
//! is computed as a completely independent statistical analysis module without altering existing
//! flat `dom*` or global `watershed` trackers.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::boundary::{BasinBoundaryState, LagrangianBoundaryMesh};
use crate::hybrid::{advance_tracker_to_time, DomainTracker};
use crate::sheet::PhaseSpaceSheet;
use crate::vqza_native::{DomainInput, KMS_PER_MPCGYR};
use crate::watershed::{CellQuantities, WatershedPartition, H_EFF_REF};

/// Result of intersecting the global 3D watershed segmentation with an $N_D^3$ cubic domain partition.
#[derive(Clone, Debug)]
pub struct NestedWatershedPartition {
    pub d_size: usize,
    pub n_grid: usize,
    pub n_regions: usize,
    pub n_subbasins: usize,
    /// Per-cell Level-2 sub-basin index $k \in [0, n_{\mathrm{subbasins}})$.
    pub cell_subbasin_id: Vec<usize>,
    /// Per-sub-basin parent Level-1 regional domain index $j \in [0, N_D^3)$ (non-decreasing).
    pub sub_region_id: Vec<usize>,
    /// For each region $j$, index slice `(start, end)` into sub-basins `[0..n_subbasins)`.
    pub region_sub_ranges: Vec<(usize, usize)>,
    /// Number of grid cells in each surviving Level-2 sub-basin.
    pub sub_cell_count: Vec<usize>,
    /// Morphologic sign (`i_av > 0.0`, void vs halo) of each surviving Level-2 sub-basin.
    pub sub_is_void: Vec<bool>,
    /// Initial mean deformation invariant $\langle I \rangle_j$ of each Level-1 region $\mathcal{D}_j$.
    pub region_i_init: Vec<f64>,
    /// Initial Lagrangian void fraction of each Level-1 region $\mathcal{D}_j$.
    pub region_f_void_init: Vec<f64>,
    /// Number of grid cells per Level-1 region $(N_{\mathrm{grid}} / N_D)^3$.
    pub region_cell_count: Vec<usize>,
    /// Exact sub-basin inputs ready for [`DomainTracker::new`].
    pub dom_inputs: Vec<DomainInput>,
    /// Exact Stokes-canceling boundary mesh on the Level-2 sub-basin partition.
    pub boundary_mesh: LagrangianBoundaryMesh,
}

/// Computes the exact 3-level nested partition ($\text{Box} \supset \mathcal{D}_j \supset \mathcal{F}_{j,k}$).
///
/// Every cell inside cubic Lagrangian domain $\mathcal{D}_j$ stays inside $\mathcal{D}_j$.
/// Boundary slivers having fewer than `min_sub_cells` cells are merged only into contiguous
/// face-neighbors within the **same** $\mathcal{D}_j$ and the **same** morphological sign (`is_void`),
/// preserving exact regional volume conservation $\sum_{k \in j} w_{j,k} = 1 / N_D^3$.
pub fn build_nested_watershed_partition(
    sheet: &PhaseSpaceSheet,
    cells: &[CellQuantities],
    ws_part: &WatershedPartition,
    d_size: usize,
    min_sub_cells: usize,
) -> NestedWatershedPartition {
    let n_grid = sheet.n_grid;
    assert!(d_size >= 1, "d_size must be >= 1");
    assert_eq!(n_grid % d_size, 0, "n_grid must be divisible by d_size");
    let n_cells = n_grid * n_grid * n_grid;
    assert_eq!(cells.len(), n_cells);
    assert_eq!(ws_part.cell_basin_id.len(), n_cells);

    let cpd = n_grid / d_size;
    let n_regions = d_size * d_size * d_size;
    let box_vol = sheet.box_size.powi(3);

    // 1. Map every grid cell to its parent regional cube reg_id and raw intersection (reg_id, b_global).
    let mut cell_reg_id = vec![0usize; n_cells];
    let mut cell_raw_id = vec![0usize; n_cells];
    let mut raw_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut raw_reg: Vec<usize> = Vec::new();
    let mut raw_void: Vec<bool> = Vec::new();
    let mut raw_count: Vec<usize> = Vec::new();

    for ci in 0..n_grid {
        let di = ci / cpd;
        for cj in 0..n_grid {
            let dj = cj / cpd;
            for ck in 0..n_grid {
                let dk = ck / cpd;
                let idx = sheet.idx(ci, cj, ck);
                let reg_id = (di * d_size + dj) * d_size + dk;
                let b_global = ws_part.cell_basin_id[idx];
                let is_void = ws_part.basins[b_global].is_void;

                cell_reg_id[idx] = reg_id;
                let raw_id = if let Some(&rid) = raw_map.get(&(reg_id, b_global)) {
                    rid
                } else {
                    let rid = raw_reg.len();
                    raw_map.insert((reg_id, b_global), rid);
                    raw_reg.push(reg_id);
                    raw_void.push(is_void);
                    raw_count.push(0);
                    rid
                };
                cell_raw_id[idx] = raw_id;
                raw_count[raw_id] += 1;
            }
        }
    }

    // 2. Merge boundary slivers (< min_sub_cells) strictly inside same reg_id and same is_void.
    let n_raw = raw_reg.len();
    let mut parent: Vec<usize> = (0..n_raw).collect();

    fn find_root(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    if min_sub_cells > 1 {
        let mut reg_neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_raw];
        for idx in 0..n_cells {
            reg_neighbors[cell_raw_id[idx]].push(idx);
        }

        // Process smallest fragments first so chains merge naturally into larger siblings.
        let mut order: Vec<usize> = (0..n_raw).filter(|&r| raw_count[r] < min_sub_cells).collect();
        order.sort_by_key(|&r| raw_count[r]);

        let dirs: [(isize, isize, isize); 6] = [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ];

        for r in order {
            let root_r = find_root(&mut parent, r);
            if raw_count[root_r] >= min_sub_cells {
                continue;
            }
            let my_reg = raw_reg[root_r];
            let my_void = raw_void[root_r];

            let mut contact_counts: BTreeMap<usize, usize> = BTreeMap::new();
            for &cell_idx in &reg_neighbors[r] {
                let ci = cell_idx / (n_grid * n_grid);
                let cj = (cell_idx / n_grid) % n_grid;
                let ck = cell_idx % n_grid;

                for &(dx, dy, dz) in &dirs {
                    let ni = (ci as isize + dx).rem_euclid(n_grid as isize) as usize;
                    let nj = (cj as isize + dy).rem_euclid(n_grid as isize) as usize;
                    let nk = (ck as isize + dz).rem_euclid(n_grid as isize) as usize;
                    let n_idx = sheet.idx(ni, nj, nk);

                    if cell_reg_id[n_idx] != my_reg {
                        continue;
                    }
                    let nb_root = find_root(&mut parent, cell_raw_id[n_idx]);
                    if nb_root != root_r && raw_void[nb_root] == my_void {
                        *contact_counts.entry(nb_root).or_insert(0) += 1;
                    }
                }
            }

            if let Some((&best_nb, _)) = contact_counts
                .iter()
                .max_by_key(|&(&nb_root, &cnt)| (cnt, raw_count[nb_root]))
            {
                parent[root_r] = best_nb;
                raw_count[best_nb] += raw_count[root_r];
                raw_count[root_r] = 0;
            }
        }
    }

    // 3. Re-index surviving sub-basins sorted monotonically by (reg_id, root_id) so each region is contiguous.
    let mut surviving: Vec<(usize, usize)> = Vec::new();
    for r in 0..n_raw {
        if find_root(&mut parent, r) == r && raw_count[r] > 0 {
            surviving.push((raw_reg[r], r));
        }
    }
    surviving.sort_unstable();

    let n_subbasins = surviving.len();
    let mut root_to_sub = vec![0usize; n_raw];
    let mut sub_region_id = Vec::with_capacity(n_subbasins);
    let mut region_sub_ranges = vec![(0usize, 0usize); n_regions];

    for (sub_id, &(reg_id, root_r)) in surviving.iter().enumerate() {
        root_to_sub[root_r] = sub_id;
        sub_region_id.push(reg_id);
    }

    let mut cursor = 0usize;
    for reg_id in 0..n_regions {
        let start = cursor;
        while cursor < n_subbasins && sub_region_id[cursor] == reg_id {
            cursor += 1;
        }
        region_sub_ranges[reg_id] = (start, cursor);
    }

    // 4. Accumulate cell-level properties per surviving Level-2 sub-basin.
    let mut cell_subbasin_id = vec![0usize; n_cells];
    let mut sub_cell_count = vec![0usize; n_subbasins];
    let mut vol_acc = vec![0.0_f64; n_subbasins];
    let mut i_acc = vec![0.0_f64; n_subbasins];
    let mut ii_acc = vec![0.0_f64; n_subbasins];
    let mut iii_acc = vec![0.0_f64; n_subbasins];
    let mut vx_acc = vec![0.0_f64; n_subbasins];
    let mut vy_acc = vec![0.0_f64; n_subbasins];
    let mut vz_acc = vec![0.0_f64; n_subbasins];
    let mut v2_acc = vec![0.0_f64; n_subbasins];

    for idx in 0..n_cells {
        let root_r = find_root(&mut parent, cell_raw_id[idx]);
        let sub_id = root_to_sub[root_r];
        cell_subbasin_id[idx] = sub_id;

        let c = &cells[idx];
        let v = c.volume;
        let v2 = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;

        sub_cell_count[sub_id] += 1;
        vol_acc[sub_id] += v;
        i_acc[sub_id] += v * c.i;
        ii_acc[sub_id] += v * c.ii;
        iii_acc[sub_id] += v * c.iii;
        vx_acc[sub_id] += v * c.vx;
        vy_acc[sub_id] += v * c.vy;
        vz_acc[sub_id] += v * c.vz;
        v2_acc[sub_id] += v * v2;
    }

    let n_cells_f = n_cells as f64;
    let mut dom_inputs = Vec::with_capacity(n_subbasins);
    let mut w_lag_vec = Vec::with_capacity(n_subbasins);
    let mut sub_is_void = Vec::with_capacity(n_subbasins);

    for sub_id in 0..n_subbasins {
        let vol_sum = vol_acc[sub_id];
        let inv_vol = if vol_sum > 1e-30 { 1.0 / vol_sum } else { 0.0 };
        let i_av = i_acc[sub_id] * inv_vol;
        let ii_av = ii_acc[sub_id] * inv_vol;
        let iii_av = iii_acc[sub_id] * inv_vol;

        let sigma_v_kms = if sub_cell_count[sub_id] > 1 {
            let vxm = vx_acc[sub_id] * inv_vol;
            let vym = vy_acc[sub_id] * inv_vol;
            let vzm = vz_acc[sub_id] * inv_vol;
            let v2m = v2_acc[sub_id] * inv_vol;
            (v2m - (vxm * vxm + vym * vym + vzm * vzm)).max(0.0).sqrt()
        } else {
            0.0
        };

        // Exact unperturbed Lagrangian grid volume fraction:
        // guarantees sum_{k in D_j} w_{j,k} == 1 / N_D^3 identically and matches
        // LagrangianBoundaryMesh::evaluate_basins baseline volume.
        let w_lag = (sub_cell_count[sub_id] as f64) / n_cells_f;
        let l_eff_mpc = (w_lag * box_vol).cbrt();

        sub_is_void.push(i_av > 0.0);
        w_lag_vec.push(w_lag);
        dom_inputs.push(DomainInput {
            w_lagrangian: w_lag,
            i_av,
            ii_av,
            iii_av,
            sigma_v_kms,
            l_eff_mpc,
        });
    }

    // 5. Compute Level-1 regional initial diagnostics.
    let mut region_i_init = vec![0.0_f64; n_regions];
    let mut region_f_void_init = vec![0.0_f64; n_regions];
    let mut region_cell_count = vec![0usize; n_regions];

    for reg_id in 0..n_regions {
        let (s, e) = region_sub_ranges[reg_id];
        let mut w_tot_j = 0.0_f64;
        let mut w_void_j = 0.0_f64;
        let mut wi_j = 0.0_f64;
        let mut c_j = 0usize;
        for k in s..e {
            let w_k = w_lag_vec[k];
            w_tot_j += w_k;
            wi_j += w_k * dom_inputs[k].i_av;
            if sub_is_void[k] {
                w_void_j += w_k;
            }
            c_j += sub_cell_count[k];
        }
        region_cell_count[reg_id] = c_j;
        if w_tot_j > 1e-30 {
            region_i_init[reg_id] = wi_j / w_tot_j;
            region_f_void_init[reg_id] = (w_void_j / w_tot_j).clamp(0.0, 1.0);
        }
    }

    let boundary_mesh = LagrangianBoundaryMesh::from_cell_partition(
        n_grid,
        sheet.box_size,
        n_subbasins,
        cell_subbasin_id.clone(),
        w_lag_vec,
        sub_is_void.clone(),
    );

    NestedWatershedPartition {
        d_size,
        n_grid,
        n_regions,
        n_subbasins,
        cell_subbasin_id,
        sub_region_id,
        region_sub_ranges,
        sub_cell_count,
        sub_is_void,
        region_i_init,
        region_f_void_init,
        region_cell_count,
        dom_inputs,
        boundary_mesh,
    }
}

/// Level-2 -> Level-1 aggregated state of a single cubic regional domain $\mathcal{D}_j$ at one epoch.
#[derive(Clone, Debug, Default)]
pub struct RegionalDomainState {
    pub reg_id: usize,
    pub di: usize,
    pub dj: usize,
    pub dk: usize,
    pub n_subbasins: usize,
    pub n_voids: usize,
    pub n_halos: usize,
    pub n_cells: usize,
    pub w_lag: f64,
    pub lambda_vol: f64,
    pub i_init: f64,
    pub f_void_init: f64,
    pub a_nest: f64,
    pub adot_nest: f64,
    pub addot_a_nest_gyr2: f64,
    pub h_nest_inv_gyr: f64,
    pub h_nest_kmsmpc: f64,
    pub q_dec_nest: f64,
    pub om_m_nest: f64,
    pub om_r_nest: f64,
    pub om_q_nest: f64,
    pub q_nest_gyr2: f64,
    pub q_intra_internal_gyr2: f64,
    pub q_intra_var_gyr2: f64,
    pub r_curv_nest_gyr2: f64,
    pub sigma_h_intra_kmsmpc: f64,
    pub f_void_nest: f64,
    pub is_expanding: bool,
    pub is_accelerating: bool,
}

/// Summary statistics over a regional distribution (mean, std, and p16/p50/p84 quantiles).
#[derive(Clone, Copy, Debug, Default)]
struct EnsembleStats {
    mean: f64,
    std: f64,
    p16: f64,
    p50: f64,
    p84: f64,
}

fn compute_ensemble_stats(vals: &[f64]) -> EnsembleStats {
    let mut clean: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return EnsembleStats::default();
    }
    let n = clean.len() as f64;
    let mean = clean.iter().sum::<f64>() / n;
    let var = clean.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    clean.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| -> f64 {
        if clean.len() == 1 {
            return clean[0];
        }
        let pos = p * ((clean.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        clean[lo] * (1.0 - frac) + clean[hi] * frac
    };
    EnsembleStats {
        mean,
        std: var.max(0.0).sqrt(),
        p16: q(0.16),
        p50: q(0.50),
        p84: q(0.84),
    }
}

/// Time-evolution record for a 3-level hierarchical tracker (`_hier_dom{N_D}_history.csv`).
#[derive(Clone, Debug, Default)]
pub struct HierarchicalStepRecord {
    pub phase: &'static str,
    pub step: usize,
    pub t_gyr: f64,
    pub z: f64,
    pub a_eds: f64,
    pub a_box: f64,
    pub a_eff_hier: f64,
    pub h_eff_hier_kmsmpc: f64,
    pub q_eff_hier: f64,
    pub om_m_hier: f64,
    pub om_r_hier: f64,
    pub om_q_hier: f64,
    pub f_void_hier: f64,
    // Exact BOB26 multi-scale backreaction split:
    // Q_global^hier = Q_intra_mean + Q_inter_var = (Q_sub_internal + Q_sub_var) + Q_inter_var
    pub q_global_hier_gyr2: f64,
    pub q_intra_mean_gyr2: f64,
    pub q_inter_var_gyr2: f64,
    pub q_sub_internal_gyr2: f64,
    pub q_sub_var_gyr2: f64,
    pub om_q_intra: f64,
    pub om_q_inter: f64,
    pub frac_q_intra: f64,
    // Level-1 ensemble summary across N_D^3 regions
    pub n_regions: usize,
    pub n_subbasins_tot: usize,
    pub frac_regions_accelerating: f64,
    pub frac_regions_collapsing: f64,
    pub h_reg_mean_kmsmpc: f64,
    pub h_reg_std_kmsmpc: f64,
    pub h_reg_p16_kmsmpc: f64,
    pub h_reg_p50_kmsmpc: f64,
    pub h_reg_p84_kmsmpc: f64,
    pub q_dec_reg_mean: f64,
    pub q_dec_reg_std: f64,
    pub q_dec_reg_p16: f64,
    pub q_dec_reg_p50: f64,
    pub q_dec_reg_p84: f64,
    pub q_nest_reg_mean_gyr2: f64,
    pub q_nest_reg_std_gyr2: f64,
    pub q_nest_reg_p16_gyr2: f64,
    pub q_nest_reg_p50_gyr2: f64,
    pub q_nest_reg_p84_gyr2: f64,
    pub om_m_reg_p16: f64,
    pub om_m_reg_p50: f64,
    pub om_m_reg_p84: f64,
    pub om_q_reg_p16: f64,
    pub om_q_reg_p50: f64,
    pub om_q_reg_p84: f64,
    pub om_r_reg_p16: f64,
    pub om_r_reg_p50: f64,
    pub om_r_reg_p84: f64,
    pub f_void_reg_mean: f64,
    pub f_void_reg_std: f64,
    pub f_void_reg_p16: f64,
    pub f_void_reg_p50: f64,
    pub f_void_reg_p84: f64,
    pub lambda_vol_std: f64,
    pub sigma_h_intra_mean_kmsmpc: f64,
    pub sigma_h_inter_kmsmpc: f64,
}

/// Independent 3-level BOB26 tracker (`Box -> D_j -> F_{j,k}`).
///
/// Wraps a standard [`DomainTracker`] operating on the $n_{\mathrm{subbasins}}$ nested topological
/// regions and computes Level 2 -> Level 1 regional aggregation and Level 1 -> Level 0 ensemble &
/// inter/intra-domain statistics at each time step.
pub struct HierarchicalDomainTracker {
    pub label: String,
    pub d_size: usize,
    pub n_regions: usize,
    pub l_dom_mpch: f64,
    pub sub_region_id: Vec<usize>,
    pub region_sub_ranges: Vec<(usize, usize)>,
    pub sub_cell_count: Vec<usize>,
    pub region_i_init: Vec<f64>,
    pub region_f_void_init: Vec<f64>,
    pub region_cell_count: Vec<usize>,
    pub tracker: DomainTracker,
    pub current_regions: Vec<RegionalDomainState>,
    pub history: Vec<HierarchicalStepRecord>,
}

impl HierarchicalDomainTracker {
    /// Initializes an independent 3-level hierarchical tracker from a [`NestedWatershedPartition`].
    pub fn new(
        part: NestedWatershedPartition,
        a_init: f64,
        h0_inv_gyr: f64,
        box_size: f64,
    ) -> Self {
        let d_size = part.d_size;
        let label = format!("hier_dom{}", d_size);
        let l_dom_mpch = (box_size / (d_size as f64)) * H_EFF_REF;

        let tracker = DomainTracker::new(
            label.clone(),
            d_size,
            part.boundary_mesh,
            &part.dom_inputs,
            a_init,
            h0_inv_gyr,
            box_size,
        );

        let n_regions = part.n_regions;
        Self {
            label,
            d_size,
            n_regions,
            l_dom_mpch,
            sub_region_id: part.sub_region_id,
            region_sub_ranges: part.region_sub_ranges,
            sub_cell_count: part.sub_cell_count,
            region_i_init: part.region_i_init,
            region_f_void_init: part.region_f_void_init,
            region_cell_count: part.region_cell_count,
            tracker,
            current_regions: Vec::with_capacity(n_regions),
            history: Vec::new(),
        }
    }

    /// Evaluates Level-2 boundary integrals (Phase 2 only) and advances the hierarchical tracker.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_to_time(
        &mut self,
        pos_vel: Option<(&[[f64; 3]], &[[f64; 3]])>,
        phase: &'static str,
        step: usize,
        t_gyr: f64,
        z_curr: f64,
        a_eds: f64,
        a_box: f64,
        max_v_kms: f64,
        apsd_refined_tets: usize,
        apsd_sub_tets: usize,
        inverted_tets: usize,
    ) {
        let b_states: Option<Vec<BasinBoundaryState>> =
            pos_vel.map(|(pos, vel)| self.tracker.boundary_mesh.evaluate_basins(pos, vel, 1.0));

        advance_tracker_to_time(
            &mut self.tracker,
            b_states.as_deref(),
            phase,
            step,
            t_gyr,
            z_curr,
            a_eds,
            a_box,
            max_v_kms,
            apsd_refined_tets,
            apsd_sub_tets,
            inverted_tets,
        );

        self.aggregate_hierarchy(phase, step, t_gyr, z_curr, a_eds, a_box);
    }

    /// Computes exact Level 2 -> Level 1 regional aggregation and Level 1 -> Level 0 statistics
    /// from the latest state of `self.tracker`.
    pub(crate) fn aggregate_hierarchy(
        &mut self,
        phase: &'static str,
        step: usize,
        t_gyr: f64,
        z_curr: f64,
        a_eds: f64,
        a_box: f64,
    ) {
        let last = self
            .tracker
            .history
            .last()
            .cloned()
            .expect("tracker history must contain latest step");

        let v_tot_box = (last.a_eff * last.a_eff * last.a_eff).max(1e-30);
        let h_global_inv_gyr = last.h_eff_kmsmpc / KMS_PER_MPCGYR;

        let mut regions = Vec::with_capacity(self.n_regions);
        let mut q_intra_mean_gyr2 = 0.0_f64;
        let mut q_inter_var_gyr2 = 0.0_f64;
        let mut q_sub_internal_gyr2 = 0.0_f64;
        let mut q_sub_var_gyr2 = 0.0_f64;
        let mut sigma_h_intra_mean_kmsmpc = 0.0_f64;
        let mut accel_count = 0usize;
        let mut collapse_count = 0usize;

        for j in 0..self.n_regions {
            let (s, e) = self.region_sub_ranges[j];
            let di = j / (self.d_size * self.d_size);
            let dj = (j / self.d_size) % self.d_size;
            let dk = j % self.d_size;

            let mut w_j = 0.0_f64;
            let mut v_j = 0.0_f64;
            let mut v_dot_j = 0.0_f64;
            let mut v_void_j = 0.0_f64;
            let mut mass_a_const_sum = 0.0_f64;
            let mut n_voids = 0usize;
            let mut n_halos = 0usize;

            for k in s..e {
                let sub = &self.tracker.subdomains[k];
                let w_k = sub.w_lag;
                let a_k = self.tracker.a_sub[k];
                let adot_k = self.tracker.adot_sub[k];
                let a_k2 = a_k * a_k;
                let w_a3 = w_k * a_k2 * a_k;

                w_j += w_k;
                v_j += w_a3;
                v_dot_j += 3.0 * w_k * a_k2 * adot_k;
                mass_a_const_sum += w_k * sub.a_const;

                if sub.inv_i > 0.0 {
                    v_void_j += w_a3;
                    n_voids += 1;
                } else {
                    n_halos += 1;
                }
            }

            let w_j_safe = w_j.max(1e-30);
            let v_j_safe = v_j.max(1e-30);
            let lambda_vol = v_j / v_tot_box;
            let a_nest = (v_j_safe / w_j_safe).cbrt();
            let h_nest_inv_gyr = v_dot_j / (3.0 * v_j_safe);
            let adot_nest = h_nest_inv_gyr * a_nest;
            let h_nest_kmsmpc = h_nest_inv_gyr * KMS_PER_MPCGYR;
            let f_void_nest = (v_void_j / v_j_safe).clamp(0.0, 1.0);

            let mut q_intra_internal_j = 0.0_f64;
            let mut sigma_h_intra_sq_j = 0.0_f64;
            let mut r_curv_j = 0.0_f64;
            let mut addot_over_a_sum_j = 0.0_f64;

            for k in s..e {
                let w_k = self.tracker.subdomains[k].w_lag;
                let a_k = self.tracker.a_sub[k];
                let adot_k = self.tracker.adot_sub[k];
                let addot_k = self.tracker.addot_sub[k];
                let lambda_jk = (w_k * a_k * a_k * a_k) / v_j_safe;
                let h_k = adot_k / a_k.max(1e-30);
                let dh = h_k - h_nest_inv_gyr;

                q_intra_internal_j += lambda_jk * self.tracker.q_sub_gyr2[k];
                sigma_h_intra_sq_j += lambda_jk * dh * dh;
                r_curv_j += lambda_jk * self.tracker.r_curv_sub_gyr2[k];
                addot_over_a_sum_j += lambda_jk * (addot_k / a_k.max(1e-30));
            }

            let q_intra_var_j = 6.0 * sigma_h_intra_sq_j;
            let q_nest_j = q_intra_internal_j + q_intra_var_j;
            // Exact BOB26 second time-derivative of regional scale factor a_j = (V_j / w_j)^{1/3}:
            // addot_j / a_j = sum_{k in j} lambda_{j,k} (addot_k / a_k) + 2 sum_{k in j} lambda_{j,k} (H_k - H_j)^2
            let addot_a_nest_gyr2 = addot_over_a_sum_j + 2.0 * sigma_h_intra_sq_j;
            let sigma_h_intra_kmsmpc = sigma_h_intra_sq_j.max(0.0).sqrt() * KMS_PER_MPCGYR;

            // Dimensionless regional cosmological parameters: protect H_j^2 near turnaround (H_j = 0)
            let is_expanding = h_nest_inv_gyr > 1e-4;
            let is_accelerating = is_expanding && (addot_a_nest_gyr2 > 0.0);
            if is_accelerating {
                accel_count += 1;
            }
            if h_nest_inv_gyr < 0.0 {
                collapse_count += 1;
            }

            let (q_dec_nest, om_m_nest, om_r_nest, om_q_nest) = if is_expanding {
                let h2 = h_nest_inv_gyr * h_nest_inv_gyr;
                let six_h2 = 6.0 * h2;
                let om_m = ((2.0 / 3.0) * mass_a_const_sum) / (h2 * v_j_safe);
                let om_r = -r_curv_j / six_h2;
                let om_q = -q_nest_j / six_h2;
                let q_dec = -addot_a_nest_gyr2 / h2;
                (q_dec, om_m, om_r, om_q)
            } else {
                (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
            };

            let dh_global = h_nest_inv_gyr - h_global_inv_gyr;
            q_intra_mean_gyr2 += lambda_vol * q_nest_j;
            q_inter_var_gyr2 += 6.0 * lambda_vol * dh_global * dh_global;
            q_sub_internal_gyr2 += lambda_vol * q_intra_internal_j;
            q_sub_var_gyr2 += lambda_vol * q_intra_var_j;
            sigma_h_intra_mean_kmsmpc += lambda_vol * sigma_h_intra_kmsmpc;

            regions.push(RegionalDomainState {
                reg_id: j,
                di,
                dj,
                dk,
                n_subbasins: e - s,
                n_voids,
                n_halos,
                n_cells: self.region_cell_count[j],
                w_lag: w_j,
                lambda_vol,
                i_init: self.region_i_init[j],
                f_void_init: self.region_f_void_init[j],
                a_nest,
                adot_nest,
                addot_a_nest_gyr2,
                h_nest_inv_gyr,
                h_nest_kmsmpc,
                q_dec_nest,
                om_m_nest,
                om_r_nest,
                om_q_nest,
                q_nest_gyr2: q_nest_j,
                q_intra_internal_gyr2: q_intra_internal_j,
                q_intra_var_gyr2: q_intra_var_j,
                r_curv_nest_gyr2: r_curv_j,
                sigma_h_intra_kmsmpc,
                f_void_nest,
                is_expanding,
                is_accelerating,
            });
        }

        let q_global_hier_gyr2 = q_intra_mean_gyr2 + q_inter_var_gyr2;
        let inv_6_hglobal_sq = 1.0 / (6.0 * h_global_inv_gyr * h_global_inv_gyr).max(1e-30);
        let om_q_intra = -q_intra_mean_gyr2 * inv_6_hglobal_sq;
        let om_q_inter = -q_inter_var_gyr2 * inv_6_hglobal_sq;
        let frac_q_intra = if q_global_hier_gyr2.abs() > 1e-30 {
            q_intra_mean_gyr2 / q_global_hier_gyr2
        } else {
            0.0
        };
        let sigma_h_inter_kmsmpc = (q_inter_var_gyr2 / 6.0).max(0.0).sqrt() * KMS_PER_MPCGYR;

        // Ensemble summary statistics across the N_D^3 regions
        let h_vals: Vec<f64> = regions.iter().map(|r| r.h_nest_kmsmpc).collect();
        let q_nest_vals: Vec<f64> = regions.iter().map(|r| r.q_nest_gyr2).collect();
        let f_void_vals: Vec<f64> = regions.iter().map(|r| r.f_void_nest).collect();
        let lambda_vals: Vec<f64> = regions.iter().map(|r| r.lambda_vol).collect();

        // Dimensionless parameters computed cleanly on expanding regions (is_expanding == true)
        let q_dec_vals: Vec<f64> = regions
            .iter()
            .filter(|r| r.is_expanding)
            .map(|r| r.q_dec_nest)
            .collect();
        let om_m_vals: Vec<f64> = regions
            .iter()
            .filter(|r| r.is_expanding)
            .map(|r| r.om_m_nest)
            .collect();
        let om_q_vals: Vec<f64> = regions
            .iter()
            .filter(|r| r.is_expanding)
            .map(|r| r.om_q_nest)
            .collect();
        let om_r_vals: Vec<f64> = regions
            .iter()
            .filter(|r| r.is_expanding)
            .map(|r| r.om_r_nest)
            .collect();

        let h_stats = compute_ensemble_stats(&h_vals);
        let q_dec_stats = compute_ensemble_stats(&q_dec_vals);
        let q_nest_stats = compute_ensemble_stats(&q_nest_vals);
        let om_m_stats = compute_ensemble_stats(&om_m_vals);
        let om_q_stats = compute_ensemble_stats(&om_q_vals);
        let om_r_stats = compute_ensemble_stats(&om_r_vals);
        let f_void_stats = compute_ensemble_stats(&f_void_vals);
        let lambda_stats = compute_ensemble_stats(&lambda_vals);

        let n_reg_f = (self.n_regions as f64).max(1.0);

        self.current_regions = regions;
        self.history.push(HierarchicalStepRecord {
            phase,
            step,
            t_gyr,
            z: z_curr,
            a_eds,
            a_box,
            a_eff_hier: last.a_eff,
            h_eff_hier_kmsmpc: last.h_eff_kmsmpc,
            q_eff_hier: last.q_eff,
            om_m_hier: last.om_m_eff,
            om_r_hier: last.om_r_eff,
            om_q_hier: last.om_q_eff,
            f_void_hier: last.f_void,
            q_global_hier_gyr2,
            q_intra_mean_gyr2,
            q_inter_var_gyr2,
            q_sub_internal_gyr2,
            q_sub_var_gyr2,
            om_q_intra,
            om_q_inter,
            frac_q_intra,
            n_regions: self.n_regions,
            n_subbasins_tot: self.tracker.subdomains.len(),
            frac_regions_accelerating: (accel_count as f64) / n_reg_f,
            frac_regions_collapsing: (collapse_count as f64) / n_reg_f,
            h_reg_mean_kmsmpc: h_stats.mean,
            h_reg_std_kmsmpc: h_stats.std,
            h_reg_p16_kmsmpc: h_stats.p16,
            h_reg_p50_kmsmpc: h_stats.p50,
            h_reg_p84_kmsmpc: h_stats.p84,
            q_dec_reg_mean: q_dec_stats.mean,
            q_dec_reg_std: q_dec_stats.std,
            q_dec_reg_p16: q_dec_stats.p16,
            q_dec_reg_p50: q_dec_stats.p50,
            q_dec_reg_p84: q_dec_stats.p84,
            q_nest_reg_mean_gyr2: q_nest_stats.mean,
            q_nest_reg_std_gyr2: q_nest_stats.std,
            q_nest_reg_p16_gyr2: q_nest_stats.p16,
            q_nest_reg_p50_gyr2: q_nest_stats.p50,
            q_nest_reg_p84_gyr2: q_nest_stats.p84,
            om_m_reg_p16: om_m_stats.p16,
            om_m_reg_p50: om_m_stats.p50,
            om_m_reg_p84: om_m_stats.p84,
            om_q_reg_p16: om_q_stats.p16,
            om_q_reg_p50: om_q_stats.p50,
            om_q_reg_p84: om_q_stats.p84,
            om_r_reg_p16: om_r_stats.p16,
            om_r_reg_p50: om_r_stats.p50,
            om_r_reg_p84: om_r_stats.p84,
            f_void_reg_mean: f_void_stats.mean,
            f_void_reg_std: f_void_stats.std,
            f_void_reg_p16: f_void_stats.p16,
            f_void_reg_p50: f_void_stats.p50,
            f_void_reg_p84: f_void_stats.p84,
            lambda_vol_std: lambda_stats.std,
            sigma_h_intra_mean_kmsmpc,
            sigma_h_inter_kmsmpc,
        });
    }

    /// Exports the full hierarchical time-evolution CSV (`{tag}_hier_dom{N_D}_history.csv`).
    pub fn write_history_csv(&self, path: &Path) -> Result<(), String> {
        let file = File::create(path)
            .map_err(|e| format!("Failed to create hierarchy history CSV {:?}: {}", path, e))?;
        let mut w = BufWriter::new(file);
        writeln!(
            w,
            "phase,step,t_gyr,z,a_eds,a_box,a_eff_hier,h_eff_hier_kmsmpc,q_eff_hier,\
             om_m_hier,om_r_hier,om_q_hier,f_void_hier,\
             q_global_hier_gyr2,q_intra_mean_gyr2,q_inter_var_gyr2,q_sub_internal_gyr2,q_sub_var_gyr2,\
             om_q_intra,om_q_inter,frac_q_intra,\
             n_regions,n_subbasins_tot,frac_regions_accelerating,frac_regions_collapsing,\
             h_reg_mean_kmsmpc,h_reg_std_kmsmpc,h_reg_p16_kmsmpc,h_reg_p50_kmsmpc,h_reg_p84_kmsmpc,\
             q_dec_reg_mean,q_dec_reg_std,q_dec_reg_p16,q_dec_reg_p50,q_dec_reg_p84,\
             q_nest_reg_mean_gyr2,q_nest_reg_std_gyr2,q_nest_reg_p16_gyr2,q_nest_reg_p50_gyr2,q_nest_reg_p84_gyr2,\
             om_m_reg_p16,om_m_reg_p50,om_m_reg_p84,\
             om_q_reg_p16,om_q_reg_p50,om_q_reg_p84,\
             om_r_reg_p16,om_r_reg_p50,om_r_reg_p84,\
             f_void_reg_mean,f_void_reg_std,f_void_reg_p16,f_void_reg_p50,f_void_reg_p84,\
             lambda_vol_std,sigma_h_intra_mean_kmsmpc,sigma_h_inter_kmsmpc"
        )
        .map_err(|e| e.to_string())?;

        for r in &self.history {
            writeln!(
                w,
                "{},{},{:.8},{:.6},{:.8},{:.8},{:.8},{:.6},{:.6},\
                 {:.6},{:.6},{:.6},{:.6},\
                 {:.8e},{:.8e},{:.8e},{:.8e},{:.8e},\
                 {:.6},{:.6},{:.6},\
                 {},{},{:.6},{:.6},\
                 {:.6},{:.6},{:.6},{:.6},{:.6},\
                 {:.6},{:.6},{:.6},{:.6},{:.6},\
                 {:.8e},{:.8e},{:.8e},{:.8e},{:.8e},\
                 {:.6},{:.6},{:.6},\
                 {:.6},{:.6},{:.6},\
                 {:.6},{:.6},{:.6},\
                 {:.6},{:.6},{:.6},{:.6},{:.6},\
                 {:.8e},{:.6},{:.6}",
                r.phase,
                r.step,
                r.t_gyr,
                r.z,
                r.a_eds,
                r.a_box,
                r.a_eff_hier,
                r.h_eff_hier_kmsmpc,
                r.q_eff_hier,
                r.om_m_hier,
                r.om_r_hier,
                r.om_q_hier,
                r.f_void_hier,
                r.q_global_hier_gyr2,
                r.q_intra_mean_gyr2,
                r.q_inter_var_gyr2,
                r.q_sub_internal_gyr2,
                r.q_sub_var_gyr2,
                r.om_q_intra,
                r.om_q_inter,
                r.frac_q_intra,
                r.n_regions,
                r.n_subbasins_tot,
                r.frac_regions_accelerating,
                r.frac_regions_collapsing,
                r.h_reg_mean_kmsmpc,
                r.h_reg_std_kmsmpc,
                r.h_reg_p16_kmsmpc,
                r.h_reg_p50_kmsmpc,
                r.h_reg_p84_kmsmpc,
                r.q_dec_reg_mean,
                r.q_dec_reg_std,
                r.q_dec_reg_p16,
                r.q_dec_reg_p50,
                r.q_dec_reg_p84,
                r.q_nest_reg_mean_gyr2,
                r.q_nest_reg_std_gyr2,
                r.q_nest_reg_p16_gyr2,
                r.q_nest_reg_p50_gyr2,
                r.q_nest_reg_p84_gyr2,
                r.om_m_reg_p16,
                r.om_m_reg_p50,
                r.om_m_reg_p84,
                r.om_q_reg_p16,
                r.om_q_reg_p50,
                r.om_q_reg_p84,
                r.om_r_reg_p16,
                r.om_r_reg_p50,
                r.om_r_reg_p84,
                r.f_void_reg_mean,
                r.f_void_reg_std,
                r.f_void_reg_p16,
                r.f_void_reg_p50,
                r.f_void_reg_p84,
                r.lambda_vol_std,
                r.sigma_h_intra_mean_kmsmpc,
                r.sigma_h_inter_kmsmpc,
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())
    }

    /// Exports the per-region $z=0$ comparison CSV (`{tag}_hier_dom{N_D}_regions_z0.csv`),
    /// pairing each nested region $\mathcal{D}_j$ side-by-side with its corresponding flat
    /// homogeneous `dom{N_D}` tracker domain if present in `flat_tracker`.
    pub fn write_regions_comparison_csv(
        &self,
        path: &Path,
        flat_tracker: Option<&DomainTracker>,
    ) -> Result<(), String> {
        let file = File::create(path)
            .map_err(|e| format!("Failed to create regions CSV {:?}: {}", path, e))?;
        let mut w = BufWriter::new(file);
        writeln!(
            w,
            "reg_id,di,dj,dk,n_subbasins,n_voids,n_halos,n_cells,w_lag,lambda_vol,i_init,f_void_init,\
             a_nest,h_nest_kmsmpc,addot_a_nest_gyr2,q_dec_nest,om_m_nest,om_r_nest,om_q_nest,\
             q_nest_gyr2,q_intra_internal_gyr2,q_intra_var_gyr2,r_curv_nest_gyr2,\
             sigma_h_intra_kmsmpc,f_void_nest,is_expanding,is_accelerating,\
             a_flat,h_flat_kmsmpc,q_dec_flat,om_r_flat,q_flat_gyr2,\
             delta_h_kmsmpc,delta_q_gyr2,delta_q_dec"
        )
        .map_err(|e| e.to_string())?;

        for (j, reg) in self.current_regions.iter().enumerate() {
            let (
                a_flat,
                h_flat_kmsmpc,
                q_dec_flat,
                om_r_flat,
                q_flat_gyr2,
                delta_h,
                delta_q,
                delta_q_dec,
            ) = if let Some(ft) = flat_tracker {
                if j < ft.a_sub.len() {
                    let af = ft.a_sub[j];
                    let hf_inv = ft.adot_sub[j] / af.max(1e-30);
                    let hf_kms = hf_inv * KMS_PER_MPCGYR;
                    let qf = ft.q_sub_gyr2[j];
                    let rf = ft.r_curv_sub_gyr2[j];
                    let (qdf, omrf, dqdec) = if hf_inv > 1e-4 {
                        let h2 = hf_inv * hf_inv;
                        let qdec_f = -(ft.addot_sub[j] / af.max(1e-30)) / h2;
                        let omr_f = -rf / (6.0 * h2);
                        let dqdec = if reg.q_dec_nest.is_finite() {
                            reg.q_dec_nest - qdec_f
                        } else {
                            f64::NAN
                        };
                        (qdec_f, omr_f, dqdec)
                    } else {
                        (f64::NAN, f64::NAN, f64::NAN)
                    };
                    (
                        af,
                        hf_kms,
                        qdf,
                        omrf,
                        qf,
                        reg.h_nest_kmsmpc - hf_kms,
                        reg.q_nest_gyr2 - qf,
                        dqdec,
                    )
                } else {
                    (
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                    )
                }
            } else {
                (
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                )
            };

            writeln!(
                w,
                "{},{},{},{},{},{},{},{},{:.8e},{:.8e},{:.8e},{:.6},\
                 {:.8},{:.6},{:.8e},{:.6},{:.6},{:.6},{:.6},\
                 {:.8e},{:.8e},{:.8e},{:.8e},\
                 {:.6},{:.6},{},{},\
                 {:.8},{:.6},{:.6},{:.6},{:.8e},\
                 {:.6},{:.8e},{:.6}",
                reg.reg_id,
                reg.di,
                reg.dj,
                reg.dk,
                reg.n_subbasins,
                reg.n_voids,
                reg.n_halos,
                reg.n_cells,
                reg.w_lag,
                reg.lambda_vol,
                reg.i_init,
                reg.f_void_init,
                reg.a_nest,
                reg.h_nest_kmsmpc,
                reg.addot_a_nest_gyr2,
                reg.q_dec_nest,
                reg.om_m_nest,
                reg.om_r_nest,
                reg.om_q_nest,
                reg.q_nest_gyr2,
                reg.q_intra_internal_gyr2,
                reg.q_intra_var_gyr2,
                reg.r_curv_nest_gyr2,
                reg.sigma_h_intra_kmsmpc,
                reg.f_void_nest,
                if reg.is_expanding { 1 } else { 0 },
                if reg.is_accelerating { 1 } else { 0 },
                a_flat,
                h_flat_kmsmpc,
                q_dec_flat,
                om_r_flat,
                q_flat_gyr2,
                delta_h,
                delta_q,
                delta_q_dec,
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vqza_native::COSM_H_0_INV_GYR;
    use crate::watershed::{compute_cell_quantities, compute_watershed_partition_full};
    use std::f64::consts::PI;

    #[test]
    fn test_nested_watershed_exact_conservation_and_sign_purity() {
        let n_grid = 16usize;
        let box_size = 64.0_f64;
        let d_size = 4usize;
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let k1 = 2.0 * PI / box_size;
        let k2 = 4.0 * PI / box_size;
        sheet.apply_sinusoidal_wave(k1, k2, k1, 0.008);

        let cells = compute_cell_quantities(&sheet, 1.0);
        let ws_part = compute_watershed_partition_full(&sheet, &cells, 8);
        let nested = build_nested_watershed_partition(&sheet, &cells, &ws_part, d_size, 4);

        let n_regions = d_size * d_size * d_size;
        assert_eq!(nested.n_regions, n_regions);
        assert_eq!(nested.cell_subbasin_id.len(), n_grid * n_grid * n_grid);

        let expected_w_reg = 1.0 / (n_regions as f64);
        let cpd = n_grid / d_size;
        let mut total_w = 0.0_f64;

        for j in 0..n_regions {
            let (s, e) = nested.region_sub_ranges[j];
            assert!(s < e, "Region {} should contain at least one sub-basin", j);
            let mut w_reg_sum = 0.0_f64;
            let mut count_sum = 0usize;
            for k in s..e {
                assert_eq!(nested.sub_region_id[k], j);
                assert_eq!(
                    nested.sub_is_void[k],
                    nested.dom_inputs[k].i_av > 0.0,
                    "Sign mismatch on sub-basin {}",
                    k
                );
                w_reg_sum += nested.dom_inputs[k].w_lagrangian;
                count_sum += nested.sub_cell_count[k];
            }
            assert_eq!(count_sum, cpd * cpd * cpd);
            assert!(
                (w_reg_sum - expected_w_reg).abs() < 1e-12,
                "Region {} Lagrangian volume sum {} != {}",
                j,
                w_reg_sum,
                expected_w_reg
            );
            total_w += w_reg_sum;
        }
        assert!((total_w - 1.0).abs() < 1e-12);

        // Verify every cell strictly lies inside its declared parent cubic region
        for ci in 0..n_grid {
            let di = ci / cpd;
            for cj in 0..n_grid {
                let dj = cj / cpd;
                for ck in 0..n_grid {
                    let dk = ck / cpd;
                    let expected_reg = (di * d_size + dj) * d_size + dk;
                    let idx = sheet.idx(ci, cj, ck);
                    let sub_id = nested.cell_subbasin_id[idx];
                    assert_eq!(nested.sub_region_id[sub_id], expected_reg);
                }
            }
        }
    }

    #[test]
    fn test_hierarchy_bob26_composition_and_regional_hamiltonian() {
        let n_grid = 16usize;
        let box_size = 64.0_f64;
        let d_size = 2usize;
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let k1 = 2.0 * PI / box_size;
        sheet.apply_sinusoidal_wave(k1, k1, 0.0, 0.01);

        let a_init = 0.01_f64;
        let h0_inv_gyr = 0.5 * COSM_H_0_INV_GYR;
        let cells = compute_cell_quantities(&sheet, 1.0);
        let ws_part = compute_watershed_partition_full(&sheet, &cells, 8);
        let nested = build_nested_watershed_partition(&sheet, &cells, &ws_part, d_size, 4);

        let mut htracker = HierarchicalDomainTracker::new(nested, a_init, h0_inv_gyr, box_size);
        let t1_gyr = htracker.tracker.t1_gyr;
        let t_eval = 0.25 * t1_gyr;
        let a_eds_eval = (t_eval / t1_gyr).powf(2.0 / 3.0);
        let z_eval = (1.0 / a_eds_eval) - 1.0;

        htracker.advance_to_time(
            None,
            "Phase1_RZA",
            1,
            t_eval,
            z_eval,
            a_eds_eval,
            a_eds_eval,
            0.0,
            0,
            0,
            0,
        );

        let rec = htracker.history.last().expect("expected hierarchy record");
        // 1. Exact BOB26 two-level backreaction decomposition
        let comp = rec.q_intra_mean_gyr2 + rec.q_inter_var_gyr2;
        assert!(
            (rec.q_global_hier_gyr2 - comp).abs() < 1e-12,
            "Global Q {} != Q_intra + Q_inter {}",
            rec.q_global_hier_gyr2,
            comp
        );
        let intra_comp = rec.q_sub_internal_gyr2 + rec.q_sub_var_gyr2;
        assert!(
            (rec.q_intra_mean_gyr2 - intra_comp).abs() < 1e-12,
            "Q_intra {} != Q_sub_internal + Q_sub_var {}",
            rec.q_intra_mean_gyr2,
            intra_comp
        );

        // 2. Compare against global tracker history Q_D = -6 * H^2 * Om_Q
        let global_q_from_omega =
            -rec.om_q_hier * 6.0 * (rec.h_eff_hier_kmsmpc / KMS_PER_MPCGYR).powi(2);
        let denom = rec.q_global_hier_gyr2.abs().max(1e-10);
        assert!(
            (rec.q_global_hier_gyr2 - global_q_from_omega).abs() / denom < 1e-9,
            "Q_hier {} deviates from global Omega_Q*6H^2 {}",
            rec.q_global_hier_gyr2,
            global_q_from_omega
        );

        // 3. Exact Hamiltonian constraint inside EVERY regional domain D_j
        let mut lambda_sum = 0.0_f64;
        for reg in &htracker.current_regions {
            lambda_sum += reg.lambda_vol;
            if reg.is_expanding {
                let h_sum = reg.om_m_nest + reg.om_r_nest + reg.om_q_nest;
                assert!(
                    (h_sum - 1.0).abs() < 1e-9,
                    "Region {} Hamiltonian sum {} != 1.0",
                    reg.reg_id,
                    h_sum
                );
                let qdec_identity = 0.5 * reg.om_m_nest + 2.0 * reg.om_q_nest;
                assert!(
                    (reg.q_dec_nest - qdec_identity).abs() < 1e-9,
                    "Region {} q_dec {} != 0.5*Om_m + 2*Om_Q ({})",
                    reg.reg_id,
                    reg.q_dec_nest,
                    qdec_identity
                );
            }
        }
        assert!((lambda_sum - 1.0).abs() < 1e-12);
    }
}
