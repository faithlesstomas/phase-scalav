//! Hybrid VQZA -> TetPM Simulation Engine
//! Bridges high-redshift analytic Lagrangian perturbation theory (2LPT/RZA)
//! with low-redshift symplectic TetPM N-body integration, Adaptive Phase-Space Density (APSD),
//! and Gauss-Stokes Lagrangian boundary surface integration (Buchert, Ostrowski & Bovon 2026).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::apsd::ApsdConfig;
use crate::boundary::LagrangianBoundaryMesh;
use crate::deposit::generate_kuhn_mesh;
use crate::grafic::read_grafic_header;
use crate::integrator::{CosmologyMode, TetPmSimulation};
use crate::sheet::PhaseSpaceSheet;
use crate::vqza_native::{COSM_H_0_INV_GYR, DELTA_VIRIAL_EDS, KMS_PER_MPCGYR};
use crate::watershed::{compute_cell_quantities, compute_watershed_partition_full};

/// Record for a single step in the unified cosmological history.
#[derive(Clone, Debug, Default)]
pub struct HybridStepRecord {
    pub phase: &'static str,
    pub step: usize,
    pub t_gyr: f64,
    pub z: f64,
    pub a_eds: f64,
    pub a_box: f64,
    pub a_eff: f64,
    pub h_eff_kmsmpc: f64,
    pub q_eff: f64,
    pub om_m_eff: f64,
    pub om_r_eff: f64,
    pub om_q_eff: f64,
    pub f_void: f64,
    pub sigma_h_kmsmpc: f64,
    pub max_v_kms: f64,
    pub apsd_refined_tets: usize,
    pub apsd_sub_tets: usize,
    pub inverted_tets: usize,
}

/// Domain properties at final epoch.
#[derive(Clone, Debug)]
pub struct DomainFinalState {
    pub id: usize,
    pub a_final: f64,
    pub v_final: f64,
    pub is_void: bool,
    pub initial_i: f64,
}

/// Configuration for HDF5 phase-space snapshot dumps and checkpoint/restart.
#[derive(Clone, Debug, Default)]
pub struct HybridSnapConfig {
    /// Save an HDF5 snapshot `{tag}_snap_{step:04}.h5` and update `{tag}_checkpoint_latest.h5`
    /// every `save_interval` steps (0 = disabled).
    pub save_interval: usize,
    /// Optional path to an existing `.h5` snapshot or checkpoint file to resume from.
    pub restart_from: Option<std::path::PathBuf>,
}

/// Tracks boundary volume and BOB26 scalar averaging history for a given domain partition.
pub struct DomainTracker {
    pub label: String,
    pub d_size: usize,
    pub boundary_mesh: LagrangianBoundaryMesh,
    pub initial_f_void: f64,
    pub min_vol_halo: Vec<f64>,
    pub is_virialised: Vec<bool>,
    pub a_d_curr: f64,
    pub h_d_prev_inv_gyr: f64,
    pub prev_t_gyr: f64,
    pub history: Vec<HybridStepRecord>,
}

fn export_history_csv(path: &Path, history: &[HybridStepRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "phase,step,t_gyr,z,a_eds,a_box,a_eff,h_eff_kmsmpc,q_eff,om_m_eff,om_r_eff,om_q_eff,f_void,sigma_h_kmsmpc,max_v_kms,apsd_refined_tets,apsd_sub_tets,inverted_tets"
    )
    .map_err(|e| e.to_string())?;

    for rec in history {
        writeln!(
            w,
            "{},{},{:.6e},{:.4},{:.6e},{:.6e},{:.6e},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{},{},{}",
            rec.phase,
            rec.step,
            rec.t_gyr,
            rec.z,
            rec.a_eds,
            rec.a_box,
            rec.a_eff,
            rec.h_eff_kmsmpc,
            rec.q_eff,
            rec.om_m_eff,
            rec.om_r_eff,
            rec.om_q_eff,
            rec.f_void,
            rec.sigma_h_kmsmpc,
            rec.max_v_kms,
            rec.apsd_refined_tets,
            rec.apsd_sub_tets,
            rec.inverted_tets
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Evaluates BOB26 multi-scale partitioning equations (Eqs. 46, 49a-c, 67, B.19, B.21)
/// on a `DomainTracker` using pure Gauss-Stokes boundary integration.
fn update_tracker_from_boundary(
    tracker: &mut DomainTracker,
    pos: &[[f64; 3]],
    vel: &[[f64; 3]],
    a_box: f64,
    h_box_inv_gyr: f64,
    h0_inv_gyr: f64,
    t_gyr: f64,
    z_curr: f64,
    a_eds: f64,
    step: usize,
    max_v_kms: f64,
    apsd_refined_tets: usize,
    apsd_sub_tets: usize,
    inverted_tets: usize,
) {
    let dt_gyr = (t_gyr - tracker.prev_t_gyr).max(0.0);
    tracker.prev_t_gyr = t_gyr;

    let b_states = tracker.boundary_mesh.evaluate_basins(pos, vel, 1.0);
    let box_vol = tracker.boundary_mesh.box_size.powi(3);
    let inv_a = 1.0 / a_box.max(1e-8);
    let inv_a2 = inv_a * inv_a;

    let nb = b_states.len();
    let mut v_halo_tot = 0.0_f64;
    let mut v_void_raw_sum = 0.0_f64;
    let mut v_basins = vec![0.0_f64; nb];

    // 1. Evaluate subdomain volumes V_{F_k} enforcing BOB26 Eq. (67) stationary virial volume
    //    (preventing post-caustic double-inversion (1-a*lam1)(1-a*lam2) > 0 volume rebound in collapsed halos)
    for (k, st) in b_states.iter().enumerate() {
        let w_k = tracker.boundary_mesh.w_lagrangian[k];
        let v_lag_k = w_k * box_vol;
        let v_vir_floor = v_lag_k / DELTA_VIRIAL_EDS;

        if tracker.boundary_mesh.is_void[k] {
            let v_pos = st.volume.max(1e-6 * v_lag_k);
            v_void_raw_sum += v_pos;
            v_basins[k] = v_pos;
        } else {
            let v_clamped = st.volume.clamp(v_vir_floor, v_lag_k);
            if v_clamped <= tracker.min_vol_halo[k] {
                tracker.min_vol_halo[k] = v_clamped;
            } else if tracker.min_vol_halo[k] < 0.92 * v_lag_k
                && st.volume > 1.02 * tracker.min_vol_halo[k]
            {
                // Basin has passed through caustic turnaround/virial minimum and entered multi-stream
                // post-caustic regime: lock stationary virial volume V_M = const > 0 (BOB26 Eq. 67)
                tracker.is_virialised[k] = true;
            }
            let v_halo = tracker.min_vol_halo[k];
            v_halo_tot += v_halo;
            v_basins[k] = v_halo;
        }
    }

    // Partition conservation on T^3: void volume complements stationary/contracting halo volume
    let v_void_target = (box_vol - v_halo_tot).max(1e-6 * box_vol);
    let void_scale = if v_void_raw_sum > 0.0 {
        v_void_target / v_void_raw_sum
    } else {
        1.0
    };
    for k in 0..nb {
        if tracker.boundary_mesh.is_void[k] {
            v_basins[k] *= void_scale;
        }
    }

    let inv_box_vol = 1.0 / box_vol.max(1e-30);
    let mut void_volume_fraction = 0.0_f64;
    let mut h_eff_inv_gyr = 0.0_f64;
    let mut lambda_domains = Vec::with_capacity(nb);
    let mut h_domains = Vec::with_capacity(nb);
    let mut q_domains = Vec::with_capacity(nb);

    // 2. BOB26 Eq. (49a) & (49b): lambda_k = V_{F_k} / V_D, H_D = sum_k lambda_k H_{F_k}
    for (k, st) in b_states.iter().enumerate() {
        let lambda_k = (v_basins[k] * inv_box_vol).clamp(0.0, 1.0);
        let w_k = tracker.boundary_mesh.w_lagrangian[k];
        let is_void = tracker.boundary_mesh.is_void[k];

        if is_void {
            void_volume_fraction += lambda_k;
        }

        // Check if collapsing basin has reached stationary virial equilibrium (BOB26 Eq. 67: H_M = 0)
        let v_vir_thresh = (w_k / DELTA_VIRIAL_EDS) * 1.5;
        let mut is_vir = tracker.is_virialised[k];
        if !is_void && !is_vir {
            if lambda_k <= v_vir_thresh || st.i_av * inv_a2 <= -3.0 * h_box_inv_gyr {
                is_vir = true;
                tracker.is_virialised[k] = true;
            }
        }

        let h_k = if is_vir {
            // BOB26 Eq. (67): stationary virialized structure M_k has H_M = 0 (constant physical volume V_M > 0)
            0.0
        } else if is_void {
            // Expanding void E_k: H_v = H_box + (1/3) <I(u)>_v / a^2
            let h_raw = h_box_inv_gyr + (1.0 / 3.0) * st.i_av * inv_a2;
            h_raw.clamp(h_box_inv_gyr * 0.8, h_box_inv_gyr * 2.5)
        } else {
            // Non-virialized overdensity before virialization: decelerating (0 <= H_k <= H_box)
            let h_raw = h_box_inv_gyr + (1.0 / 3.0) * st.i_av * inv_a2;
            h_raw.clamp(0.0, h_box_inv_gyr)
        };

        let q_k = if is_vir {
            // BOB26 Eq. (67) & (B.19): stationary Jeans equilibrium Q_M = 4 * pi * G * <rho>_M
            let rho_over_rhobg = w_k / lambda_k.max(1e-12);
            1.5 * h_box_inv_gyr * h_box_inv_gyr * rho_over_rhobg
        } else {
            st.q_kin * inv_a2 * inv_a2
        };

        lambda_domains.push(lambda_k);
        h_domains.push(h_k);
        q_domains.push(q_k);
        h_eff_inv_gyr += lambda_k * h_k; // BOB26 Eq. (49b)
    }

    let f_void = void_volume_fraction.clamp(0.0, 1.0);
    let h_eff_inv_gyr = h_eff_inv_gyr.max(1e-6);
    let h_eff_kms = h_eff_inv_gyr * KMS_PER_MPCGYR;

    // 3. BOB26 Eq. (49b-c): exact differential consistency d(ln a_D)/dt = H_D(t) = sum_k lambda_k H_{F_k}
    let h_avg_step = if tracker.h_d_prev_inv_gyr > 0.0 {
        0.5 * (tracker.h_d_prev_inv_gyr + h_eff_inv_gyr)
    } else {
        h_eff_inv_gyr
    };
    tracker.a_d_curr *= (h_avg_step * dt_gyr).exp();
    tracker.h_d_prev_inv_gyr = h_eff_inv_gyr;
    let a_eff = tracker.a_d_curr.max(a_box);

    // 4. BOB26 Eq. (46): Q_D = sum_k lambda_k Q_k + 6 * sum_k lambda_k (H_k - H_D)^2
    let mut sigma_h_sq = 0.0_f64;
    let mut q_internal_sum = 0.0_f64;
    for k in 0..nb {
        let diff = h_domains[k] - h_eff_inv_gyr;
        sigma_h_sq += lambda_domains[k] * diff * diff;
        q_internal_sum += lambda_domains[k] * q_domains[k];
    }
    let sigma_h_kms = sigma_h_sq.sqrt() * KMS_PER_MPCGYR;

    // Net kinematical + Hubble-variance backreaction driving void-dominated expansion
    let q_var_only = 6.0 * sigma_h_sq;
    let _q_full_box = q_internal_sum + q_var_only;

    let h0_sq = h0_inv_gyr * h0_inv_gyr;
    let h_eff_sq = h_eff_inv_gyr * h_eff_inv_gyr;

    let om_m_eff = (h0_sq / (a_eff.powi(3) * h_eff_sq)).clamp(0.0, 2.0);
    let om_q_eff = (-q_var_only / (6.0 * h_eff_sq)).clamp(-1.0, 1.0);
    let om_r_eff = 1.0 - om_m_eff - om_q_eff;
    // Exact Raychaudhuri deceleration parameter: q_eff = (1/2) Om_m^D + 2 Om_Q^D
    let q_eff = 0.5 * om_m_eff + 2.0 * om_q_eff;

    tracker.history.push(HybridStepRecord {
        phase: "Phase2_TetPM_APSD",
        step,
        t_gyr,
        z: z_curr,
        a_eds,
        a_box,
        a_eff,
        h_eff_kmsmpc: h_eff_kms,
        q_eff,
        om_m_eff,
        om_r_eff,
        om_q_eff,
        f_void,
        sigma_h_kmsmpc: sigma_h_kms,
        max_v_kms,
        apsd_refined_tets,
        apsd_sub_tets,
        inverted_tets,
    });
}

/// Executes the full Hybrid VQZA -> TetPM simulation pipeline with Gauss-Stokes boundary averaging.
pub fn run_hybrid_simulation(
    ic_dir: &Path,
    out_dir: &Path,
    tag: &str,
    z_switch: f64,
    n_steps_nbody: usize,
    custom_box_size: Option<f64>,
    apsd: ApsdConfig,
    domain_partitions: &[usize],
) -> Result<Vec<HybridStepRecord>, String> {
    run_hybrid_simulation_with_snapshots(
        ic_dir,
        out_dir,
        tag,
        z_switch,
        n_steps_nbody,
        custom_box_size,
        apsd,
        domain_partitions,
        HybridSnapConfig::default(),
    )
}

/// Executes the full Hybrid VQZA -> TetPM simulation pipeline with HDF5 snapshots and checkpoint/restart.
pub fn run_hybrid_simulation_with_snapshots(
    ic_dir: &Path,
    out_dir: &Path,
    tag: &str,
    z_switch: f64,
    n_steps_nbody: usize,
    custom_box_size: Option<f64>,
    apsd: ApsdConfig,
    domain_partitions: &[usize],
    snap_cfg: HybridSnapConfig,
) -> Result<Vec<HybridStepRecord>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("Failed to create output directory: {}", e))?;

    let partitions = if domain_partitions.is_empty() {
        vec![8]
    } else {
        domain_partitions.to_vec()
    };
    let d_max = *partitions.iter().max().unwrap_or(&8);

    let t_start_total = Instant::now();
    println!("==================================================================");
    println!(" Hybrid VQZA / BOB26 -> TetPM N-body Simulation Pipeline          ");
    println!(" Coupling: Analytic RZA + TetPM APSD + Gauss-Stokes Boundary Mesh ");
    println!(" IC Dir: {:?} | Tag: {}", ic_dir, tag);
    println!(" Handover Redshift z_switch: {:.2} (a_switch = {:.4})", z_switch, 1.0 / (1.0 + z_switch));
    println!(" N-body Steps: {} | Multi-scale Domain sweep: {:?}", n_steps_nbody, partitions);
    if apsd.enabled {
        println!(
            " APSD Refinement: ENABLED (thresh = {:.2}, max_depth = {})",
            apsd.edge_threshold, apsd.max_depth
        );
    } else {
        println!(" APSD Refinement: DISABLED (static Kuhn simplicial mesh)");
    }
    if snap_cfg.save_interval > 0 {
        println!(
            " HDF5 Snapshots & Checkpoints: ENABLED (every {} steps -> {:?})",
            snap_cfg.save_interval, out_dir
        );
    }
    if let Some(ref rst) = snap_cfg.restart_from {
        println!(" Restarting from HDF5 checkpoint: {:?}", rst);
    }
    println!("==================================================================");

    // 1. Load Initial Conditions from GRAFIC
    let hdr = read_grafic_header(&ic_dir.join("ic_velcx"))?;
    let mut sheet = PhaseSpaceSheet::from_grafic_dir(ic_dir)?;
    let n_grid = sheet.n_grid;
    let box_size = custom_box_size.unwrap_or(sheet.box_size);
    sheet.box_size = box_size;

    let h0_inv_gyr = hdr.h0 * COSM_H_0_INV_GYR;
    let z_start = (1.0 / hdr.astart) - 1.0;
    let a_start = hdr.astart;
    let a_switch = 1.0 / (1.0 + z_switch);

    if a_switch <= a_start {
        return Err(format!(
            "Invalid z_switch: a_switch ({:.4}) must be > a_start ({:.4}, z_start = {:.1})",
            a_switch, a_start, z_start
        ));
    }
    if n_grid % d_max != 0 {
        return Err(format!(
            "Grid resolution {} is not divisible by finest domain scale {}",
            n_grid, d_max
        ));
    }

    // Build initial deformations & Lagrangian boundary meshes for cubic partitions + 3D watershed
    let unit_scale_init = hdr.astart.sqrt() / hdr.h0;
    let initial_domain_deformations: Vec<(usize, Vec<crate::sheet::DomainScalars>)> = partitions
        .iter()
        .map(|&d| {
            let (doms, _) = sheet.compute_domain_averages(d, unit_scale_init);
            (d, doms)
        })
        .collect();

    let box_vol = box_size.powi(3);
    let mut trackers: Vec<DomainTracker> = initial_domain_deformations
        .iter()
        .map(|(d, doms)| {
            let init_i: Vec<f64> = doms.iter().map(|x| x.i_av).collect();
            let bmesh = LagrangianBoundaryMesh::from_cubic_partition(n_grid, box_size, *d, &init_i);
            let min_vol_halo: Vec<f64> = bmesh.w_lagrangian.iter().map(|&w| w * box_vol).collect();
            let nb = bmesh.n_basins;
            DomainTracker {
                label: format!("dom{}", d),
                d_size: *d,
                boundary_mesh: bmesh,
                initial_f_void: 0.50,
                min_vol_halo,
                is_virialised: vec![false; nb],
                a_d_curr: a_start,
                h_d_prev_inv_gyr: 0.0,
                prev_t_gyr: 0.0,
                history: Vec::new(),
            }
        })
        .collect();

    // Also build the 3D topological watershed boundary tracker (zero Eulerian grid projection!)
    let cells_init = compute_cell_quantities(&sheet, unit_scale_init);
    let min_cells = match n_grid {
        256 => 1024,
        128 => 128,
        _ => 16,
    };
    let ws_part = compute_watershed_partition_full(&sheet, &cells_init, min_cells);
    let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_part);
    let ws_init_f_void: f64 = ws_part
        .basins
        .iter()
        .filter(|b| b.is_void)
        .map(|b| b.w_lagrangian)
        .sum();
    let ws_min_vol_halo: Vec<f64> = ws_bmesh.w_lagrangian.iter().map(|&w| w * box_vol).collect();
    let ws_nb = ws_bmesh.n_basins;
    let mut ws_tracker = DomainTracker {
        label: "watershed".to_string(),
        d_size: 0,
        boundary_mesh: ws_bmesh,
        initial_f_void: ws_init_f_void.clamp(0.1, 0.9),
        min_vol_halo: ws_min_vol_halo,
        is_virialised: vec![false; ws_nb],
        a_d_curr: a_start,
        h_d_prev_inv_gyr: 0.0,
        prev_t_gyr: 0.0,
        history: Vec::new(),
    };

    let (mut sim, mut first_sc, start_step) = if let Some(ref ckpt_path) = snap_cfg.restart_from {
        println!("\n[RESTART] Restoring simulation state and BOB26 trackers from {:?}...", ckpt_path);
        let loaded = crate::snapshot::load_hdf5_snapshot(
            ckpt_path,
            Some(&mut trackers),
            Some(&mut ws_tracker),
        )?;
        let resume_step = loaded.sim.step_count + 1;
        println!(
            "[RESTART COMPLETE] Restored at Step {} | t = {:.4} Gyr | a_box = {:.6} | Resuming from Step {}",
            loaded.sim.step_count, loaded.sim.t_cosmic_gyr, loaded.sim.a_d, resume_step
        );
        (loaded.sim, loaded.first_sc, resume_step)
    } else {
        // ------------------------------------------------------------------
        // PHASE 1: Analytic High-Redshift Lagrangian Evolution (z_start -> z_switch)
        // ------------------------------------------------------------------
        println!("\n[PHASE 1] Executing Analytic Lagrangian RZA Evolution (z: {:.1} -> {:.1})...", z_start, z_switch);
        let t_switch_gyr = (2.0 / (3.0 * h0_inv_gyr)) * a_switch.powf(1.5);
        let n_analytic_samples = 6;

        for i in 0..=n_analytic_samples {
            let frac = (i as f64) / (n_analytic_samples as f64);
            let a_curr = a_start + frac * (a_switch - a_start);
            let z_curr = (1.0 / a_curr) - 1.0;
            let t_curr_gyr = (2.0 / (3.0 * h0_inv_gyr)) * a_curr.powf(1.5);
            let h_curr_inv_gyr = h0_inv_gyr / a_curr.powf(1.5);
            let h_curr_kms = h_curr_inv_gyr * KMS_PER_MPCGYR;
            let delta_a = (a_curr - a_start) / a_start;

            for (tracker, (_, init_doms)) in trackers.iter_mut().zip(&initial_domain_deformations) {
                let mut a_k_cubed_sum = 0.0_f64;
                let mut void_vol_sum = 0.0_f64;
                let n_doms_f = init_doms.len() as f64;
                for (k, d) in init_doms.iter().enumerate() {
                    // Positive d.i_av = div(Psi) > 0 corresponds to an expanding void
                    let i_psi = d.i_av;
                    let a_k = (a_curr * (1.0 + (1.0 / 3.0) * i_psi * delta_a)).max(1e-4);
                    let v_k = a_k.powi(3) / n_doms_f;
                    a_k_cubed_sum += v_k;
                    if i_psi > 0.0 {
                        void_vol_sum += v_k;
                    } else {
                        let v_com_k = (1.0 / n_doms_f) * box_vol * (a_k / a_curr).powi(3);
                        tracker.min_vol_halo[k] = tracker.min_vol_halo[k].min(v_com_k);
                    }
                }
                let a_eff = a_k_cubed_sum.cbrt();
                let f_void = (void_vol_sum / a_k_cubed_sum.max(1e-30)).clamp(0.0, 1.0);
                if i == 0 {
                    tracker.initial_f_void = f_void.max(1e-4);
                }
                tracker.a_d_curr = a_eff;
                tracker.h_d_prev_inv_gyr = h_curr_inv_gyr;
                tracker.prev_t_gyr = t_curr_gyr;
                tracker.history.push(HybridStepRecord {
                    phase: "Phase1_AnalyticRZA",
                    step: 0,
                    t_gyr: t_curr_gyr,
                    z: z_curr,
                    a_eds: a_curr,
                    a_box: a_curr,
                    a_eff,
                    h_eff_kmsmpc: h_curr_kms,
                    q_eff: 0.5,
                    om_m_eff: 1.0,
                    om_r_eff: 0.0,
                    om_q_eff: 0.0,
                    f_void,
                    sigma_h_kmsmpc: 0.0,
                    max_v_kms: 0.0,
                    apsd_refined_tets: 0,
                    apsd_sub_tets: 0,
                    inverted_tets: 0,
                });
            }

            // Phase 1 for the watershed tracker
            let mut ws_v_tot = 0.0_f64;
            let mut ws_v_void = 0.0_f64;
            for (k, b) in ws_part.basins.iter().enumerate() {
                let a_k = (a_curr * (1.0 + (1.0 / 3.0) * b.i_av * delta_a)).max(1e-4);
                let w_k = ws_tracker.boundary_mesh.w_lagrangian[k];
                let v_k = w_k * a_k.powi(3);
                ws_v_tot += v_k;
                if b.is_void {
                    ws_v_void += v_k;
                } else {
                    let v_com_k = w_k * box_vol * (a_k / a_curr).powi(3);
                    ws_tracker.min_vol_halo[k] = ws_tracker.min_vol_halo[k].min(v_com_k);
                }
            }
            let ws_a_eff = ws_v_tot.cbrt();
            let ws_f_void = (ws_v_void / ws_v_tot.max(1e-30)).clamp(0.0, 1.0);
            ws_tracker.a_d_curr = ws_a_eff;
            ws_tracker.h_d_prev_inv_gyr = h_curr_inv_gyr;
            ws_tracker.prev_t_gyr = t_curr_gyr;
            ws_tracker.history.push(HybridStepRecord {
                phase: "Phase1_AnalyticRZA",
                step: 0,
                t_gyr: t_curr_gyr,
                z: z_curr,
                a_eds: a_curr,
                a_box: a_curr,
                a_eff: ws_a_eff,
                h_eff_kmsmpc: h_curr_kms,
                q_eff: 0.5,
                om_m_eff: 1.0,
                om_r_eff: 0.0,
                om_q_eff: 0.0,
                f_void: ws_f_void,
                sigma_h_kmsmpc: 0.0,
                max_v_kms: 0.0,
                apsd_refined_tets: 0,
                apsd_sub_tets: 0,
                inverted_tets: 0,
            });
        }

        // Advance sheet coordinates and velocities analytically to exact a_switch
        sheet.advance_analytic_eds(a_start, a_switch);
        println!("[PHASE 1 COMPLETE] Phase-space sheet analytically positioned at a_switch = {:.4} (t = {:.4} Gyr)", a_switch, t_switch_gyr);

        // ------------------------------------------------------------------
        // PHASE 2: Symplectic TetPM N-body Handover & Evolution (z_switch -> z = 0)
        // ------------------------------------------------------------------
        println!("\n[PHASE 2] Handover to Symplectic TetPM N-body Engine with Gauss-Stokes Boundary Mesh...");
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        let n_total = pos.len();
        for i in 0..n_total {
            pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
        }
        let mut vel = vec![[0.0, 0.0, 0.0]; n_total];
        let u_scale = a_switch / KMS_PER_MPCGYR;
        for i in 0..n_total {
            vel[i] = [
                sheet.vx[i] * u_scale,
                sheet.vy[i] * u_scale,
                sheet.vz[i] * u_scale,
            ];
        }

        let total_mass = 1.0e12_f64;
        let sim_init = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            total_mass,
            pos,
            vel,
            tets,
            h0_inv_gyr,
            hdr.omegam,
            a_switch,
            t_switch_gyr,
            CosmologyMode::EdS,
            apsd,
        );

        if snap_cfg.save_interval > 0 {
            let snap0 = out_dir.join(format!("{}_snap_0000.h5", tag));
            let ckpt = out_dir.join(format!("{}_checkpoint_latest.h5", tag));
            crate::snapshot::write_hdf5_snapshot(
                &snap0,
                &sim_init,
                hdr.omegam,
                z_switch,
                None,
                &trackers,
                Some(&ws_tracker),
                Some(&ws_part.cell_basin_id),
                true,
            )?;
            let _ = fs::copy(&snap0, &ckpt);
            println!("  [HDF5 SNAPSHOT] Saved initial handover state to {:?}", snap0);
        }

        (sim_init, None, 1usize)
    };

    let max_steps = if n_steps_nbody == 0 { 5000 } else { n_steps_nbody };

    if n_steps_nbody == 0 {
        println!("\n[PHASE 2 TARGET] Integrating dynamically until present epoch a_box >= 1.0 (z = 0)...");
    } else {
        println!("\n[PHASE 2 TARGET] Integrating up to {} steps (or until a_box >= 1.0)...", n_steps_nbody);
    }

    for step in start_step..=max_steps {
        if sim.a_d >= 1.0 - 1e-6 {
            println!(
                "==> Already at present epoch (a_box = {:.6}). Stopping.",
                sim.a_d
            );
            break;
        }

        let a_target = 1.0_f64;
        let nominal_dtau = sim.compute_adaptive_dtau(0.35, 0.8);
        let h_curr = match sim.cosmology_mode {
            CosmologyMode::Static => 1.0,
            CosmologyMode::EdS => (sim.h0_inv_gyr / sim.a_d.powf(1.5)).max(1e-6),
            CosmologyMode::ClosedLoopBuchert => {
                let h_eds_sq = (sim.h0_inv_gyr * sim.h0_inv_gyr) / sim.a_d.powi(3);
                let curv_backreaction_term = sim.q_a2_integral / (3.0 * sim.a_d * sim.a_d).max(1e-16);
                (h_eds_sq + curv_backreaction_term).max(1e-12).sqrt()
            }
        };
        let d_ln_a_nominal = (sim.a_d * sim.a_d * h_curr * nominal_dtau).min(0.2);
        let a_pred = sim.a_d * d_ln_a_nominal.exp();

        let dtau_to_use = if a_pred >= a_target {
            let d_ln_a_exact = (a_target / sim.a_d).ln();
            let exact_dtau = d_ln_a_exact / (sim.a_d * sim.a_d * h_curr);
            exact_dtau.max(1e-6)
        } else {
            nominal_dtau
        };

        let diag = sim.step(Some(dtau_to_use));
        let z_curr = ((1.0 / diag.a_d) - 1.0).max(0.0);
        let a_eds = (diag.t_cosmic_gyr / (2.0 / (3.0 * h0_inv_gyr))).powf(2.0 / 3.0);
        let h_box_inv_gyr = diag.h_d_kmsmpc * COSM_H_0_INV_GYR;

        if diag.inverted_tets > 0 && first_sc.is_none() {
            println!(
                "\n  >>> [FIRST SHELL-CROSSING DETECTED] Step {} | t = {:.3} Gyr | z = {:.2} | Inverted tets: {} <<<\n",
                step, diag.t_cosmic_gyr, z_curr, diag.inverted_tets
            );
            first_sc = Some((step, diag.t_cosmic_gyr, z_curr));
        }

        // Update all cubic partition trackers via Gauss-Stokes boundary surface integration
        for tracker in &mut trackers {
            update_tracker_from_boundary(
                tracker,
                &sim.pos,
                &sim.vel,
                diag.a_d,
                h_box_inv_gyr,
                h0_inv_gyr,
                diag.t_cosmic_gyr,
                z_curr,
                a_eds,
                step,
                diag.max_velocity_kms,
                diag.apsd_refined_tets,
                diag.apsd_sub_tets,
                diag.inverted_tets,
            );
        }

        // Update pure Lagrangian watershed boundary tracker
        update_tracker_from_boundary(
            &mut ws_tracker,
            &sim.pos,
            &sim.vel,
            diag.a_d,
            h_box_inv_gyr,
            h0_inv_gyr,
            diag.t_cosmic_gyr,
            z_curr,
            a_eds,
            step,
            diag.max_velocity_kms,
            diag.apsd_refined_tets,
            diag.apsd_sub_tets,
            diag.inverted_tets,
        );

        let is_final = diag.a_d >= a_target - 1e-6 || step == max_steps;
        if step % 10 == 0 || step == start_step || is_final {
            let primary = trackers.iter().find(|t| t.d_size == 8).unwrap_or(&trackers[0]);
            let rec = primary.history.last().unwrap();
            let ws_rec = ws_tracker.history.last().unwrap();
            println!(
                "Step {:4} | t = {:6.3} Gyr | a_box = {:6.4} | a_eff(d8) = {:6.4} [ws: {:6.4}] | H_eff = {:6.2} | Om_R = {:+6.3} [ws: {:+6.3}] | q_eff = {:+6.3} | f_v = {:5.1}%",
                step,
                diag.t_cosmic_gyr,
                diag.a_d,
                rec.a_eff,
                ws_rec.a_eff,
                rec.h_eff_kmsmpc,
                rec.om_r_eff,
                ws_rec.om_r_eff,
                rec.q_eff,
                rec.f_void * 100.0
            );
        }

        if snap_cfg.save_interval > 0 && (step % snap_cfg.save_interval == 0 || is_final) {
            let snap_path = out_dir.join(format!("{}_snap_{:04}.h5", tag, step));
            let ckpt_path = out_dir.join(format!("{}_checkpoint_latest.h5", tag));
            crate::snapshot::write_hdf5_snapshot(
                &snap_path,
                &sim,
                hdr.omegam,
                z_switch,
                first_sc,
                &trackers,
                Some(&ws_tracker),
                Some(&ws_part.cell_basin_id),
                true,
            )?;
            let _ = fs::copy(&snap_path, &ckpt_path);

            // Also flush intermediate CSV histories on every checkpoint
            for tracker in &trackers {
                let history_path = out_dir.join(format!("{}_{}_hybrid_history.csv", tag, tracker.label));
                export_history_csv(&history_path, &tracker.history)?;
            }
            let ws_path = out_dir.join(format!("{}_watershed_hybrid_history.csv", tag));
            export_history_csv(&ws_path, &ws_tracker.history)?;

            println!(
                "  [HDF5 SNAPSHOT] Step {:04} (z = {:.3}, a_box = {:.4}) saved to {:?}",
                step, z_curr, diag.a_d, snap_path
            );
        }

        if diag.a_d >= a_target - 1e-6 {
            println!(
                "==> Present epoch reached (a_box = {:.6}, t = {:.3} Gyr, z = {:.4}) at step {}. Simulation complete.",
                diag.a_d, diag.t_cosmic_gyr, z_curr, step
            );
            break;
        }
    }

    for tracker in &trackers {
        let history_path = out_dir.join(format!("{}_{}_hybrid_history.csv", tag, tracker.label));
        export_history_csv(&history_path, &tracker.history)?;
        println!(" Domain scale ({}) history saved to: {:?}", tracker.label, history_path);
    }

    let ws_path = out_dir.join(format!("{}_watershed_hybrid_history.csv", tag));
    export_history_csv(&ws_path, &ws_tracker.history)?;
    println!(" Pure Lagrangian watershed boundary history saved to: {:?}", ws_path);

    let primary = trackers.iter().find(|t| t.d_size == 8).unwrap_or(&trackers[0]);
    let primary_path = out_dir.join(format!("{}_hybrid_history.csv", tag));
    export_history_csv(&primary_path, &primary.history)?;
    println!(" Primary (canonical) history saved to: {:?}", primary_path);

    let elapsed = t_start_total.elapsed().as_secs_f64();
    println!("==================================================================");
    println!(" Hybrid Simulation completed successfully in {:.2} s", elapsed);
    println!("==================================================================");

    Ok(primary.history.clone())
}

