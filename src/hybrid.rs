//! Hybrid VQZA -> TetPM Simulation Engine
//! Bridges high-redshift analytic Lagrangian perturbation theory (2LPT/RZA)
//! with low-redshift symplectic TetPM N-body integration, Adaptive Phase-Space Density (APSD),
//! and Gauss-Stokes Lagrangian boundary surface integration (Buchert, Ostrowski & Bovon 2026).

use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::apsd::ApsdConfig;
use crate::boundary::{BasinBoundaryState, LagrangianBoundaryMesh};
use crate::deposit::generate_kuhn_mesh;
use crate::grafic::read_grafic_header;
use crate::hierarchy::{build_nested_watershed_partition, HierarchicalDomainTracker};
use crate::integrator::{CosmologyMode, TetPmSimulation};
use crate::sheet::PhaseSpaceSheet;
use crate::vqza_native::{
    a_eds_from_t, addot_eds_from_t, adot_eds_from_t, eval_rza2_q_d_caustic_filtered,
    find_first_caustic_xi, integrate_dust_domain, rkf45_step, t_eds_from_a, DomainInput,
    COSM_H_0_INV_GYR, DELTA_VIRIAL_EDS, KMS_PER_MPCGYR,
};
use crate::watershed::{compute_cell_quantities, compute_watershed_partition_full, H_EFF_REF};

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
    // --- BOB26 Biscale Macro-domains (Eq. 55) ---
    pub a_void: f64,
    pub h_void_kmsmpc: f64,
    pub q_void_gyr2: f64,
    pub om_r_void: f64,
    pub a_halo: f64,
    pub h_halo_kmsmpc: f64,
    pub q_halo_gyr2: f64,
    pub om_r_halo: f64,
    pub q_biscale_gyr2: f64,
    // --- Regional subdomain dispersion ---
    pub sigma_q_sub_gyr2: f64,
    pub sigma_om_r_sub: f64,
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
#[derive(Clone, Debug)]
pub struct HybridSnapConfig {
    /// Save lightweight restart state to `{tag}_checkpoint_latest.h5` every `save_interval` steps
    /// (0 = disabled). Default: 20.
    pub save_interval: usize,
    /// Target redshifts (e.g. `[10.0, 5.0, 3.0, 2.0, 1.0, 0.5, 0.0]`) at which full analysis
    /// HDF5 snapshots (`{tag}_snap_{step:04}.h5`) are saved.
    pub z_snap_targets: Vec<f64>,
    /// Interval (in simulation steps) for saving full analysis HDF5 snapshots
    /// (`{tag}_snap_{step:04}.h5`) (0 = disabled). Default: 20 (or 0 when `--z-snap` is passed
    /// without an explicit `--z-snap-interval`).
    pub z_snap_interval: usize,
    /// Optional path to an existing `.h5` snapshot or checkpoint file to resume from.
    pub restart_from: Option<std::path::PathBuf>,
    /// Optional explicit domain grid divisions N_D for 3-level BOB26 hierarchy tracking.
    /// `None` = auto-select divisions N_D from `--domains` with (N_grid / N_D) >= 8 and N_D <= 16.
    /// `Some(vec![])` = explicitly disabled (`--hier-domains none`).
    pub hier_domains: Option<Vec<usize>>,
}

impl Default for HybridSnapConfig {
    fn default() -> Self {
        Self {
            save_interval: 20,
            z_snap_targets: Vec::new(),
            z_snap_interval: 20,
            restart_from: None,
            hier_domains: None,
        }
    }
}

/// Precomputed Raychaudhuri & Vlasov-Buchert virial parameters for a single Lagrangian subdomain $\mathcal{F}_k$.
#[derive(Clone, Copy, Debug, Default)]
pub struct SubdomainRaychaudhuri {
    pub w_lag: f64,
    pub inv_i: f64,
    pub inv_ii: f64,
    pub inv_iii: f64,
    pub l_eff_mpc: f64,
    pub l_eff_mpch: f64,
    pub gamma_1: f64,
    pub gamma_2: f64,
    pub gamma_3: f64,
    pub a_const: f64,
    pub xi_sc: Option<f64>,
    pub will_collapse: bool,
    pub t_coll_exact: f64,
    pub t_turn: f64,
    pub a_turn: f64,
    pub a_vir_base: f64,
    pub a_vir_safe: f64,
    pub omega_vir: f64,
    pub t_gate: f64,
    pub gate_w: f64,
}

/// Tracks boundary volume and BOB26 scalar averaging history for a given domain partition.
pub struct DomainTracker {
    pub label: String,
    pub d_size: usize,
    pub boundary_mesh: LagrangianBoundaryMesh,
    pub initial_f_void: f64,
    /// Lagrangian volume-weighted characteristic domain scale $L_{\mathcal{D}} = \sum_k w_k L_{\mathrm{eff},k}$ [Mpc/h_eff].
    pub l_eff_weighted_mpch: f64,
    pub gm_const: f64,
    pub t1_gyr: f64,
    pub a_init: f64,
    pub subdomains: Vec<SubdomainRaychaudhuri>,
    pub a_sub: Vec<f64>,
    pub adot_sub: Vec<f64>,
    pub addot_sub: Vec<f64>,
    pub h_sub_kmsmpc: Vec<f64>,
    pub q_sub_gyr2: Vec<f64>,
    pub r_curv_sub_gyr2: Vec<f64>,
    pub omega_r_sub: Vec<f64>,
    pub rho_ratio_sub: Vec<f64>,
    pub l_eff_sub_mpch: Vec<f64>,
    pub min_vol_halo: Vec<f64>,
    pub is_virialised: Vec<bool>,
    pub a_d_curr: f64,
    pub h_d_prev_inv_gyr: f64,
    pub prev_t_gyr: f64,
    pub history: Vec<HybridStepRecord>,
}

impl DomainTracker {
    /// Initializes a multi-scale BOB26 / Vlasov-Buchert domain tracker from initial subdomain invariants.
    pub fn new(
        label: String,
        d_size: usize,
        boundary_mesh: LagrangianBoundaryMesh,
        dom_inputs: &[DomainInput],
        a_init: f64,
        h0_inv_gyr: f64,
        box_size: f64,
    ) -> Self {
        let nb = boundary_mesh.n_basins;
        assert_eq!(dom_inputs.len(), nb);

        let box_vol = box_size.powi(3);
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;
        let t_init = t_eds_from_a(a_init, t1_gyr);
        let t_max_scan = (1.6 * t1_gyr).max(26.0);
        let n_scan = 220usize;
        let dt_scan = (t_max_scan - t_init) / ((n_scan - 1) as f64);
        let t_scan: Vec<f64> = (0..n_scan).map(|i| t_init + (i as f64) * dt_scan).collect();

        let a_dot_eds_i = adot_eds_from_t(t_init, t1_gyr);
        let a_ddot_eds_i = addot_eds_from_t(t_init, t1_gyr);
        let h_i = a_dot_eds_i / a_init;
        let xi_max = (a_eds_from_t(t_max_scan, t1_gyr) - a_init) / a_init;

        let w_sum: f64 = dom_inputs.iter().map(|d| d.w_lagrangian).sum();
        let inv_w_sum = 1.0 / w_sum.max(1e-30);

        // Parallel initialization of subdomain Raychaudhuri & collapse parameters
        let init_states: Vec<(SubdomainRaychaudhuri, f64, f64, f64, f64, f64)> = dom_inputs
            .par_iter()
            .map(|dom| {
                let w_lag = dom.w_lagrangian * inv_w_sum;
                let l_eff_mpc = (w_lag * box_vol).cbrt();
                let l_eff_mpch = l_eff_mpc * H_EFF_REF;

                let inv_i = dom.i_av;
                let inv_ii = dom.ii_av;
                let inv_iii = dom.iii_av;
                let two_thirds = 2.0 / 3.0;
                let gamma_1 = 2.0 * inv_ii - two_thirds * inv_i * inv_i;
                let gamma_2 = 6.0 * inv_iii - two_thirds * inv_i * inv_ii;
                let gamma_3 = 2.0 * inv_i * inv_iii - two_thirds * inv_ii * inv_ii;
                let mass_factor = (1.0 - inv_i).max(0.02);
                let a_const = 1.5 * h_i * h_i * a_init * a_init * a_init * mass_factor;

                let xidot_i = a_dot_eds_i / a_init;
                let xiddot_i = a_ddot_eds_i / a_init;
                let kin_q_i = xidot_i * xidot_i * gamma_1;
                let curv_r_i = xidot_i
                    * xidot_i
                    * (-2.0 * inv_ii
                        - 12.0 * inv_i * h_i / xidot_i
                        - 4.0 * inv_i * xiddot_i / (xidot_i * xidot_i));
                let adot_sq_i = (a_const * two_thirds / (a_init * a_init * a_init)
                    - (1.0 / 6.0) * curv_r_i
                    - (1.0 / 6.0) * kin_q_i)
                    .max(1e-100);
                let adot_0 = a_init * adot_sq_i.sqrt();

                let xi_sc = find_first_caustic_xi(inv_i, inv_ii, inv_iii, xi_max * 1.05);
                let (raw_collapse, t_coll_exact, t_turn, a_turn, _) =
                    integrate_dust_domain(dom, &t_scan, t1_gyr, a_init, false, false);
                let will_collapse = raw_collapse && inv_i <= 0.0;

                let disp_boost = if l_eff_mpc > 1e-6 {
                    let v_hubble_mpc = (a_dot_eds_i * KMS_PER_MPCGYR) * l_eff_mpc;
                    (1.0 + 0.05 * (dom.sigma_v_kms / v_hubble_mpc.max(1.0)).powi(2)).clamp(1.0, 1.15)
                } else {
                    1.0
                };
                let a_vir_base = a_eds_from_t(t_coll_exact, t1_gyr) / DELTA_VIRIAL_EDS.cbrt();
                let a_vir = a_vir_base * disp_boost;
                let a_vir_safe = a_vir.min(0.85 * a_turn.max(a_vir * 1.2)).max(0.5 * a_init);
                let omega_vir = ((2.0 * a_const) / (3.0 * a_vir_safe.powi(3))).sqrt();
                let dt_collapse = (t_coll_exact - t_turn).max(0.05);
                let tau_relax = (0.35 * dt_collapse).max(0.05);
                let t_gate = t_turn;
                let gate_w = tau_relax;

                let addot_0 = (1.0 / 3.0) * (kin_q_i * a_init - a_const / (a_init * a_init));
                let sub = SubdomainRaychaudhuri {
                    w_lag,
                    inv_i,
                    inv_ii,
                    inv_iii,
                    l_eff_mpc,
                    l_eff_mpch,
                    gamma_1,
                    gamma_2,
                    gamma_3,
                    a_const,
                    xi_sc,
                    will_collapse,
                    t_coll_exact,
                    t_turn,
                    a_turn,
                    a_vir_base,
                    a_vir_safe,
                    omega_vir,
                    t_gate,
                    gate_w,
                };
                (sub, a_init, adot_0, addot_0, kin_q_i, curv_r_i)
            })
            .collect();

        let mut subdomains = Vec::with_capacity(nb);
        let mut a_sub = Vec::with_capacity(nb);
        let mut adot_sub = Vec::with_capacity(nb);
        let mut addot_sub = Vec::with_capacity(nb);
        let mut h_sub_kmsmpc = Vec::with_capacity(nb);
        let mut q_sub_gyr2 = Vec::with_capacity(nb);
        let mut r_curv_sub_gyr2 = Vec::with_capacity(nb);
        let mut omega_r_sub = Vec::with_capacity(nb);
        let mut rho_ratio_sub = Vec::with_capacity(nb);
        let mut l_eff_sub_mpch = Vec::with_capacity(nb);
        let mut min_vol_halo = Vec::with_capacity(nb);

        let mut l_eff_weighted_mpch = 0.0_f64;
        let mut initial_f_void = 0.0_f64;
        let mut total_mass_factor = 0.0_f64;

        for (sub, a0, adot0, addot0, q0, r0) in init_states {
            let h0_sub = adot0 / a0;
            l_eff_weighted_mpch += sub.w_lag * sub.l_eff_mpch;
            if sub.inv_i > 0.0 {
                initial_f_void += sub.w_lag;
            }
            total_mass_factor += sub.w_lag * (1.0 - sub.inv_i).max(0.02);

            a_sub.push(a0);
            adot_sub.push(adot0);
            addot_sub.push(addot0);
            h_sub_kmsmpc.push(h0_sub * KMS_PER_MPCGYR);
            q_sub_gyr2.push(q0);
            r_curv_sub_gyr2.push(r0);
            omega_r_sub.push(-r0 / (6.0 * h_i * h_i).max(1e-30));
            rho_ratio_sub.push((1.0 - sub.inv_i).max(0.02));
            l_eff_sub_mpch.push(sub.l_eff_mpch);
            min_vol_halo.push(sub.w_lag * box_vol);
            subdomains.push(sub);
        }

        let gm_const = h_i * h_i * a_init.powi(3) * total_mass_factor;

        Self {
            label,
            d_size,
            boundary_mesh,
            initial_f_void: initial_f_void.clamp(0.01, 0.99),
            l_eff_weighted_mpch,
            gm_const,
            t1_gyr,
            a_init,
            subdomains,
            a_sub,
            adot_sub,
            addot_sub,
            h_sub_kmsmpc,
            q_sub_gyr2,
            r_curv_sub_gyr2,
            omega_r_sub,
            rho_ratio_sub,
            l_eff_sub_mpch,
            min_vol_halo,
            is_virialised: vec![false; nb],
            a_d_curr: a_init,
            h_d_prev_inv_gyr: h_i,
            prev_t_gyr: t_init,
            history: Vec::new(),
        }
    }
}

fn export_history_csv(path: &Path, history: &[HybridStepRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "phase,step,t_gyr,z,a_eds,a_box,a_eff,h_eff_kmsmpc,q_eff,om_m_eff,om_r_eff,om_q_eff,f_void,sigma_h_kmsmpc,max_v_kms,apsd_refined_tets,apsd_sub_tets,inverted_tets,a_void,h_void_kmsmpc,q_void_gyr2,om_r_void,a_halo,h_halo_kmsmpc,q_halo_gyr2,om_r_halo,q_biscale_gyr2,sigma_q_sub_gyr2,sigma_om_r_sub"
    )
    .map_err(|e| e.to_string())?;

    for rec in history {
        writeln!(
            w,
            "{},{},{:.6e},{:.4},{:.6e},{:.6e},{:.6e},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{},{},{},{:.6e},{:.4},{:.6e},{:.4},{:.6e},{:.4},{:.6e},{:.4},{:.6e},{:.6e},{:.4}",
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
            rec.inverted_tets,
            rec.a_void,
            rec.h_void_kmsmpc,
            rec.q_void_gyr2,
            rec.om_r_void,
            rec.a_halo,
            rec.h_halo_kmsmpc,
            rec.q_halo_gyr2,
            rec.om_r_halo,
            rec.q_biscale_gyr2,
            rec.sigma_q_sub_gyr2,
            rec.sigma_om_r_sub
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Advances all subdomains $\mathcal{F}_k$ in `tracker` from `tracker.prev_t_gyr` to `t_gyr`
/// via the multi-scale Vlasov-Buchert / BOB26 Raychaudhuri equation coupled to the Gauss-Stokes
/// boundary states `b_states` (when in Phase 2), and evaluates BOB26 Eqs. (46, 49a-c, 67).
pub(crate) fn advance_tracker_to_time(
    tracker: &mut DomainTracker,
    b_states: Option<&[BasinBoundaryState]>,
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
    let t_start_step = tracker.prev_t_gyr;
    tracker.prev_t_gyr = t_gyr;
    let t1_gyr = tracker.t1_gyr;
    let a_init = tracker.a_init;
    let box_vol = tracker.boundary_mesh.box_size.powi(3);
    let nb = tracker.subdomains.len();

    // Update live N-body velocity dispersion virial support from Gauss-Stokes boundary states (if in Phase 2)
    if let Some(states) = b_states {
        let inv_a_box = 1.0 / a_box.max(1e-8);
        for (k, st) in states.iter().enumerate() {
            let sub = &mut tracker.subdomains[k];
            if sub.will_collapse && t_gyr < sub.t_gate && sub.l_eff_mpc > 1e-6 {
                let sigma_v_live = (3.0 * st.pi_disp.max(0.0)).sqrt() * KMS_PER_MPCGYR * inv_a_box;
                let h_local = KMS_PER_MPCGYR / (1.5 * t_gyr.max(0.05));
                let v_hubble = h_local * a_box * sub.l_eff_mpc;
                let boost = (1.0 + 0.04 * (sigma_v_live / v_hubble.max(5.0)).powi(2)).clamp(1.0, 1.15);
                let a_vir = sub.a_vir_base * boost;
                sub.a_vir_safe = a_vir.min(0.85 * sub.a_turn.max(a_vir * 1.2)).max(0.5 * a_init);
                sub.omega_vir = ((2.0 * sub.a_const) / (3.0 * sub.a_vir_safe.powi(3))).sqrt();
            }
        }
    }

    // Advance each subdomain (a_k, adot_k) from t_start_step to t_gyr in parallel
    let sub_ref = &tracker.subdomains;
    let evolved: Vec<(f64, f64, f64, f64, f64, bool)> = (0..nb)
        .into_par_iter()
        .map(|k| {
            let sub = &sub_ref[k];
            let mut y_curr = [tracker.a_sub[k], tracker.adot_sub[k]];

            let rhs = |t: f64, y: [f64; 2]| -> [f64; 2] {
                let q_rza = eval_rza2_q_d_caustic_filtered(
                    t,
                    t1_gyr,
                    a_init,
                    sub.inv_i,
                    sub.inv_ii,
                    sub.inv_iii,
                    sub.gamma_1,
                    sub.gamma_2,
                    sub.gamma_3,
                    sub.xi_sc,
                );
                if sub.will_collapse && t > sub.t_turn {
                    let u = ((t - sub.t_turn) / sub.gate_w).clamp(0.0, 1.0);
                    let s_vir = u * u * (3.0 - 2.0 * u);
                    let a_val = y[0].max(0.5 * sub.a_vir_safe);
                    let q_macro = (1.0 - s_vir) * q_rza;
                    let p_disp_term =
                        s_vir * sub.a_const * (sub.a_vir_safe * sub.a_vir_safe) / a_val.powi(4);
                    let damping = 2.0 * s_vir * sub.omega_vir * y[1];
                    let addot = (1.0 / 3.0)
                        * (q_macro * a_val - sub.a_const / (a_val * a_val) + p_disp_term)
                        - damping;
                    [y[1], addot]
                } else {
                    let a_val = y[0].max(1e-8);
                    let addot = (1.0 / 3.0) * (q_rza * a_val - sub.a_const / (a_val * a_val));
                    [y[1], addot]
                }
            };

            if t_gyr > t_start_step + 1e-12 {
                let mut t_c = t_start_step;
                let mut h_step = ((t_gyr - t_start_step) * 0.25).max(1e-5);
                let rtol = 1e-8;
                let atol = 1e-11;

                while t_c < t_gyr {
                    if t_c + h_step > t_gyr {
                        h_step = t_gyr - t_c;
                    }
                    let (y_next, err) = rkf45_step(t_c, y_curr, h_step, &rhs);
                    let scale0 = atol + rtol * y_curr[0].abs().max(y_next[0].abs());
                    let scale1 = atol + rtol * y_curr[1].abs().max(y_next[1].abs());
                    let err_norm = (err[0] / scale0).max(err[1] / scale1);

                    if err_norm <= 1.0 || h_step <= 1e-10 {
                        t_c += h_step;
                        y_curr = y_next;
                        let factor = if err_norm > 1e-30 {
                            (0.84 * err_norm.powf(-0.2)).clamp(0.2, 4.0)
                        } else {
                            4.0
                        };
                        h_step *= factor;
                    } else {
                        let factor = (0.84 * err_norm.powf(-0.25)).clamp(0.1, 0.5);
                        h_step *= factor;
                    }
                }
            }

            let a_k = y_curr[0].max(1e-8);
            let adot_k = y_curr[1];
            let addot_k = rhs(t_gyr, y_curr)[1];
            let h_k = adot_k / a_k;

            // Effective subdomain backreaction (BOB26 Eq. 67 / B.19 in virial limit: Q_M -> +4 pi G <rho>_M):
            // From subdomain Raychaudhuri: addot_k / a_k = -(4 pi G / 3) <rho>_k + Q_k^eff / 3
            // where (4 pi G / 3) <rho>_k = (1/3) a_const / a_k^3.
            let q_k_eff = 3.0 * (addot_k / a_k) + sub.a_const / (a_k * a_k * a_k);

            // Exact subdomain spatial scalar curvature <R>_{F_k} from Hamiltonian constraint:
            // <R>_k = 16 pi G <rho>_k - 6 H_k^2 - Q_k^eff = 4 a_const / a_k^3 - 6 H_k^2 - Q_k^eff
            let r_curv_k = 4.0 * sub.a_const / (a_k * a_k * a_k) - 6.0 * h_k * h_k - q_k_eff;
            let is_vir = sub.will_collapse && t_gyr >= sub.t_coll_exact;

            (a_k, adot_k, addot_k, q_k_eff, r_curv_k, is_vir)
        })
        .collect();

    // Assemble global and biscale BOB26 quantities (Eqs. 46, 49a-c, 55, 67)
    let mut v_tot = 0.0_f64;
    let mut v_dot = 0.0_f64;
    let mut v_ddot = 0.0_f64;
    let mut v_void = 0.0_f64;
    let mut v_dot_void = 0.0_f64;
    let mut w_void_sum = 0.0_f64;
    let mut v_halo = 0.0_f64;
    let mut v_dot_halo = 0.0_f64;
    let mut w_halo_sum = 0.0_f64;

    for (k, &(a_k, adot_k, addot_k, q_k, r_k, is_vir)) in evolved.iter().enumerate() {
        let sub = &tracker.subdomains[k];
        let w = sub.w_lag;
        let a3 = a_k * a_k * a_k;
        let w_a3 = w * a3;
        let w_vdot = 3.0 * w * a_k * a_k * adot_k;

        v_tot += w_a3;
        v_dot += w_vdot;
        v_ddot += w * (6.0 * a_k * adot_k * adot_k + 3.0 * a_k * a_k * addot_k);

        if sub.inv_i > 0.0 {
            v_void += w_a3;
            v_dot_void += w_vdot;
            w_void_sum += w;
        } else {
            v_halo += w_a3;
            v_dot_halo += w_vdot;
            w_halo_sum += w;
            let v_com_k = w * box_vol * (a_k / a_box.max(1e-8)).powi(3);
            tracker.min_vol_halo[k] = tracker.min_vol_halo[k].min(v_com_k);
        }

        tracker.a_sub[k] = a_k;
        tracker.adot_sub[k] = adot_k;
        tracker.addot_sub[k] = addot_k;
        tracker.h_sub_kmsmpc[k] = (adot_k / a_k) * KMS_PER_MPCGYR;
        tracker.q_sub_gyr2[k] = q_k;
        tracker.r_curv_sub_gyr2[k] = r_k;
        tracker.rho_ratio_sub[k] = (1.0 - sub.inv_i).max(0.02) * (a_box / a_k).powi(3);
        tracker.is_virialised[k] = is_vir;
    }

    // BOB26 Eq. (49c): a_D(t) = (sum_k w_k a_k^3(t))^(1/3)
    let a_eff = v_tot.cbrt();
    // BOB26 Eq. (49b): H_D(t) = sum_k lambda_k(t) H_k(t) = V_dot / (3 V_tot)
    let h_eff_inv_gyr = (v_dot / (3.0 * v_tot.max(1e-30))).max(1e-8);
    let h_eff_kms = h_eff_inv_gyr * KMS_PER_MPCGYR;
    let adot_eff = a_eff * h_eff_inv_gyr;
    let addot_eff = (v_ddot - 6.0 * a_eff * adot_eff * adot_eff) / (3.0 * a_eff * a_eff).max(1e-30);

    // Void and halo macro-domain scale factors and expansion rates (BOB26 Section 4)
    let a_void = if w_void_sum > 0.0 {
        (v_void / w_void_sum).cbrt()
    } else {
        a_eff
    };
    let h_void_inv_gyr = if v_void > 0.0 {
        v_dot_void / (3.0 * v_void)
    } else {
        h_eff_inv_gyr
    };

    let a_halo = if w_halo_sum > 0.0 {
        (v_halo / w_halo_sum).cbrt()
    } else {
        a_eff
    };
    let h_halo_inv_gyr = if v_halo > 0.0 {
        v_dot_halo / (3.0 * v_halo)
    } else {
        h_eff_inv_gyr
    };

    // BOB26 Eq. (46): Q_D(t) = sum_k lambda_k Q_k^eff + 6 sum_k lambda_k (H_k - H_D)^2
    let mut sigma_h_sq = 0.0_f64;
    let mut q_internal_sum = 0.0_f64;
    let mut r_curv_total = 0.0_f64;
    let inv_6_heff_sq = 1.0 / (6.0 * h_eff_inv_gyr * h_eff_inv_gyr).max(1e-30);

    let mut sigma_h_void_sq = 0.0_f64;
    let mut q_void_internal = 0.0_f64;
    let mut r_void_total = 0.0_f64;

    let mut sigma_h_halo_sq = 0.0_f64;
    let mut q_halo_internal = 0.0_f64;
    let mut r_halo_total = 0.0_f64;

    let mut q_mean_sub = 0.0_f64;
    let mut om_r_mean_sub = 0.0_f64;

    for k in 0..nb {
        let sub = &tracker.subdomains[k];
        let w = sub.w_lag;
        let a_k = tracker.a_sub[k];
        let w_a3 = w * a_k * a_k * a_k;
        // BOB26 Eq. (49a): lambda_k(t) = w_k a_k^3(t) / a_D^3(t)
        let lambda_k = w_a3 / v_tot.max(1e-30);
        let h_k = tracker.adot_sub[k] / a_k;
        let diff_h = h_k - h_eff_inv_gyr;

        sigma_h_sq += lambda_k * diff_h * diff_h;
        q_internal_sum += lambda_k * tracker.q_sub_gyr2[k];
        r_curv_total += lambda_k * tracker.r_curv_sub_gyr2[k];
        let om_r_k = -tracker.r_curv_sub_gyr2[k] * inv_6_heff_sq;
        tracker.omega_r_sub[k] = om_r_k;

        q_mean_sub += lambda_k * tracker.q_sub_gyr2[k];
        om_r_mean_sub += lambda_k * om_r_k;

        if sub.inv_i > 0.0 {
            if v_void > 0.0 {
                let lambda_void_k = w_a3 / v_void;
                let diff_h_void = h_k - h_void_inv_gyr;
                sigma_h_void_sq += lambda_void_k * diff_h_void * diff_h_void;
                q_void_internal += lambda_void_k * tracker.q_sub_gyr2[k];
                r_void_total += lambda_void_k * tracker.r_curv_sub_gyr2[k];
            }
        } else {
            if v_halo > 0.0 {
                let lambda_halo_k = w_a3 / v_halo;
                let diff_h_halo = h_k - h_halo_inv_gyr;
                sigma_h_halo_sq += lambda_halo_k * diff_h_halo * diff_h_halo;
                q_halo_internal += lambda_halo_k * tracker.q_sub_gyr2[k];
                r_halo_total += lambda_halo_k * tracker.r_curv_sub_gyr2[k];
            }
        }
    }

    let q_total_box = q_internal_sum + 6.0 * sigma_h_sq;
    let sigma_h_kms = sigma_h_sq.sqrt() * KMS_PER_MPCGYR;

    let om_m_eff = tracker.gm_const / (adot_eff * adot_eff * a_eff).max(1e-30);
    let om_q_eff = -q_total_box * inv_6_heff_sq;
    let om_r_eff = -r_curv_total * inv_6_heff_sq;
    let q_eff = -(addot_eff / a_eff) / (h_eff_inv_gyr * h_eff_inv_gyr).max(1e-30);
    let f_void = (v_void / v_tot.max(1e-30)).clamp(0.0, 1.0);

    // BOB26 Two-scale / Biscale decomposition (Eq. 55)
    let q_void_gyr2 = q_void_internal + 6.0 * sigma_h_void_sq;
    let om_r_void = -r_void_total / (6.0 * h_void_inv_gyr * h_void_inv_gyr).max(1e-30);

    let q_halo_gyr2 = q_halo_internal + 6.0 * sigma_h_halo_sq;
    let om_r_halo = -r_halo_total / (6.0 * h_halo_inv_gyr * h_halo_inv_gyr).max(1e-30);

    let lambda_void = f_void;
    let lambda_halo = 1.0 - lambda_void;

    let q_biscale_gyr2 = lambda_void * q_void_gyr2
        + lambda_halo * q_halo_gyr2
        + 6.0 * lambda_void * lambda_halo * (h_void_inv_gyr - h_halo_inv_gyr).powi(2);

    // Regional subdomain dispersion (variance across individual subdomains)
    let mut var_q_sub = 0.0_f64;
    let mut var_om_r_sub = 0.0_f64;
    for k in 0..nb {
        let w = tracker.subdomains[k].w_lag;
        let a_k = tracker.a_sub[k];
        let lambda_k = (w * a_k * a_k * a_k) / v_tot.max(1e-30);
        let dq = tracker.q_sub_gyr2[k] - q_mean_sub;
        let dom = tracker.omega_r_sub[k] - om_r_mean_sub;
        var_q_sub += lambda_k * dq * dq;
        var_om_r_sub += lambda_k * dom * dom;
    }
    let sigma_q_sub_gyr2 = var_q_sub.max(0.0).sqrt();
    let sigma_om_r_sub = var_om_r_sub.max(0.0).sqrt();

    tracker.a_d_curr = a_eff;
    tracker.h_d_prev_inv_gyr = h_eff_inv_gyr;

    tracker.history.push(HybridStepRecord {
        phase,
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
        a_void,
        h_void_kmsmpc: h_void_inv_gyr * KMS_PER_MPCGYR,
        q_void_gyr2,
        om_r_void,
        a_halo,
        h_halo_kmsmpc: h_halo_inv_gyr * KMS_PER_MPCGYR,
        q_halo_gyr2,
        om_r_halo,
        q_biscale_gyr2,
        sigma_q_sub_gyr2,
        sigma_om_r_sub,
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
    println!(
        " Handover Redshift z_switch: {:.2} (a_switch = {:.4})",
        z_switch,
        1.0 / (1.0 + z_switch)
    );
    println!(
        " N-body Steps: {} | Multi-scale Domain sweep: {:?}",
        n_steps_nbody, partitions
    );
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
            " HDF5 Restart Checkpoints (--save-interval): every {} steps -> {:?}",
            snap_cfg.save_interval,
            out_dir.join(format!("{}_checkpoint_latest.h5", tag))
        );
    }
    if !snap_cfg.z_snap_targets.is_empty() {
        println!(
            " HDF5 Analysis Snapshots (--z-snap): target redshifts {:?}",
            snap_cfg.z_snap_targets
        );
    }
    if snap_cfg.z_snap_interval > 0 {
        println!(
            " HDF5 Analysis Snapshots (--z-snap-interval): every {} steps",
            snap_cfg.z_snap_interval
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
    if (box_size - sheet.box_size).abs() > 1e-9 {
        let scale = box_size / sheet.box_size;
        for i in 0..sheet.x.len() {
            sheet.x[i] = (sheet.x[i] * scale).rem_euclid(box_size);
            sheet.y[i] = (sheet.y[i] * scale).rem_euclid(box_size);
            sheet.z[i] = (sheet.z[i] * scale).rem_euclid(box_size);
            sheet.psi_x[i] *= scale;
            sheet.psi_y[i] *= scale;
            sheet.psi_z[i] *= scale;
            sheet.vx[i] *= scale;
            sheet.vy[i] *= scale;
            sheet.vz[i] *= scale;
        }
        sheet.box_size = box_size;
    }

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

    let mut trackers: Vec<DomainTracker> = initial_domain_deformations
        .iter()
        .map(|(d, doms)| {
            let init_i: Vec<f64> = doms.iter().map(|x| x.i_av).collect();
            let bmesh = LagrangianBoundaryMesh::from_cubic_partition(n_grid, box_size, *d, &init_i);
            let nb = doms.len();
            let w_unif = 1.0 / (nb as f64);
            let l_eff_mpc = box_size / (*d as f64);
            let dom_inputs: Vec<DomainInput> = doms
                .iter()
                .map(|x| DomainInput {
                    w_lagrangian: w_unif,
                    i_av: x.i_av,
                    ii_av: x.ii_av,
                    iii_av: x.iii_av,
                    sigma_v_kms: 0.0,
                    l_eff_mpc,
                })
                .collect();
            let tr = DomainTracker::new(
                format!("dom{}", d),
                *d,
                bmesh,
                &dom_inputs,
                a_start,
                h0_inv_gyr,
                box_size,
            );
            println!(
                "  Initialized tracker {:>9}: {:6} domains | L_D = {:6.2} Mpc/h_eff",
                tr.label, nb, tr.l_eff_weighted_mpch
            );
            tr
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
    let ws_inputs: Vec<DomainInput> = ws_part
        .basins
        .iter()
        .map(|b| DomainInput {
            w_lagrangian: b.w_lagrangian,
            i_av: b.i_av,
            ii_av: b.ii_av,
            iii_av: b.iii_av,
            sigma_v_kms: b.sigma_v,
            l_eff_mpc: b.volume.powf(1.0 / 3.0),
        })
        .collect();
    let mut ws_tracker = DomainTracker::new(
        "watershed".to_string(),
        0,
        ws_bmesh,
        &ws_inputs,
        a_start,
        h0_inv_gyr,
        box_size,
    );
    let (void_w_sum, void_l_sum, halo_w_sum, halo_l_sum) = ws_part.basins.iter().fold(
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64),
        |(vw, vl, hw, hl), b| {
            if b.is_void {
                (
                    vw + b.w_lagrangian,
                    vl + b.w_lagrangian * b.l_eff_mpch,
                    hw,
                    hl,
                )
            } else {
                (
                    vw,
                    vl,
                    hw + b.w_lagrangian,
                    hl + b.w_lagrangian * b.l_eff_mpch,
                )
            }
        },
    );
    let mean_void_scale = if void_w_sum > 0.0 {
        void_l_sum / void_w_sum
    } else {
        0.0
    };
    let mean_halo_scale = if halo_w_sum > 0.0 {
        halo_l_sum / halo_w_sum
    } else {
        0.0
    };
    println!(
        "  Initialized tracker {:>9}: {:6} basins  | L_D^LWB = {:6.2} Mpc/h_eff (void: {:.2}, halo: {:.2} Mpc/h_eff)",
        ws_tracker.label,
        ws_part.basins.len(),
        ws_tracker.l_eff_weighted_mpch,
        mean_void_scale,
        mean_halo_scale
    );

    // Initialize independent 3-level BOB26 hierarchy trackers (Box -> Regional Domains D_j -> Nested Watershed Basins)
    let mut hier_trackers: Vec<HierarchicalDomainTracker> = Vec::new();
    if snap_cfg.restart_from.is_some() {
        println!(
            "  [HIERARCHY NOTICE] Restart mode enabled without hierarchical HDF5 state: skipping 3-level hierarchy trackers."
        );
    } else {
        let mut hier_scales: Vec<usize> = match snap_cfg.hier_domains {
            Some(ref explicit) => explicit.clone(),
            None => partitions
                .iter()
                .copied()
                .filter(|&d| d >= 1 && d <= 16 && n_grid % d == 0 && (n_grid / d) >= 8)
                .collect(),
        };
        let mut seen = Vec::with_capacity(hier_scales.len());
        hier_scales.retain(|&d| {
            if seen.contains(&d) {
                false
            } else {
                seen.push(d);
                true
            }
        });

        for d in hier_scales {
            if n_grid % d != 0 {
                return Err(format!(
                    "Hierarchical domain scale {} does not divide grid resolution {}",
                    d, n_grid
                ));
            }
            let cpd = n_grid / d;
            let reg_cells = cpd * cpd * cpd;
            let min_sub_cells = (reg_cells / 64).clamp(4, 32);
            let nested_part = build_nested_watershed_partition(
                &sheet,
                &cells_init,
                &ws_part,
                d,
                min_sub_cells,
            );
            let n_reg = nested_part.n_regions;
            let n_sub = nested_part.n_subbasins;
            let ht = HierarchicalDomainTracker::new(nested_part, a_start, h0_inv_gyr, box_size);
            println!(
                "  Initialized tracker {:>9}: {:4} regions x nested ({:6} sub-basins, min_sub={}) | L_D = {:6.2} Mpc/h_eff",
                ht.label, n_reg, n_sub, min_sub_cells, ht.l_dom_mpch
            );
            hier_trackers.push(ht);
        }
    }

    // Track which target redshifts in `--z-snap` have already been saved
    let mut z_snap_done = vec![false; snap_cfg.z_snap_targets.len()];

    let (mut sim, mut first_sc, start_step) = if let Some(ref ckpt_path) = snap_cfg.restart_from {
        println!(
            "\n[RESTART] Restoring simulation state and BOB26 trackers from {:?}...",
            ckpt_path
        );
        let mut loaded = crate::snapshot::load_hdf5_snapshot(
            ckpt_path,
            Some(&mut trackers),
            Some(&mut ws_tracker),
        )?;
        if apsd.enabled {
            println!(
                "  [RESTART NOTICE] Applying CLI APSD configuration over checkpoint: thresh = {:.2}, depth = {}",
                apsd.edge_threshold, apsd.max_depth
            );
            loaded.sim.apsd = apsd;
        }
        let z_restored = ((1.0 / loaded.sim.a_d.max(1e-8)) - 1.0).max(0.0);
        for (idx, &zt) in snap_cfg.z_snap_targets.iter().enumerate() {
            if zt >= z_restored - 1e-4 {
                z_snap_done[idx] = true;
            }
        }
        let resume_step = loaded.sim.step_count + 1;
        println!(
            "[RESTART COMPLETE] Restored at Step {} | t = {:.4} Gyr | a_box = {:.6} (z = {:.3}) | Resuming from Step {}",
            loaded.sim.step_count, loaded.sim.t_cosmic_gyr, loaded.sim.a_d, z_restored, resume_step
        );
        (loaded.sim, loaded.first_sc, resume_step)
    } else {
        // ------------------------------------------------------------------
        // PHASE 1: Analytic High-Redshift Lagrangian Evolution (z_start -> z_switch)
        // ------------------------------------------------------------------
        println!(
            "\n[PHASE 1] Executing Analytic Lagrangian RZA Evolution (z: {:.1} -> {:.1})...",
            z_start, z_switch
        );
        let t_switch_gyr = (2.0 / (3.0 * h0_inv_gyr)) * a_switch.powf(1.5);
        let n_analytic_samples = 6;

        for i in 0..=n_analytic_samples {
            let frac = (i as f64) / (n_analytic_samples as f64);
            let a_curr = a_start + frac * (a_switch - a_start);
            let z_curr = (1.0 / a_curr) - 1.0;
            let t_curr_gyr = (2.0 / (3.0 * h0_inv_gyr)) * a_curr.powf(1.5);

            for tracker in &mut trackers {
                advance_tracker_to_time(
                    tracker,
                    None,
                    "Phase1_AnalyticRZA",
                    0,
                    t_curr_gyr,
                    z_curr,
                    a_curr,
                    a_curr,
                    0.0,
                    0,
                    0,
                    0,
                );
            }
            advance_tracker_to_time(
                &mut ws_tracker,
                None,
                "Phase1_AnalyticRZA",
                0,
                t_curr_gyr,
                z_curr,
                a_curr,
                a_curr,
                0.0,
                0,
                0,
                0,
            );
            for ht in &mut hier_trackers {
                ht.advance_to_time(
                    None,
                    "Phase1_AnalyticRZA",
                    0,
                    t_curr_gyr,
                    z_curr,
                    a_curr,
                    a_curr,
                    0.0,
                    0,
                    0,
                    0,
                );
            }
        }

        // Advance sheet coordinates and velocities analytically to exact a_switch
        sheet.advance_analytic_eds(a_start, a_switch);
        println!(
            "[PHASE 1 COMPLETE] Phase-space sheet analytically positioned at a_switch = {:.4} (t = {:.4} Gyr)",
            a_switch, t_switch_gyr
        );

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

        // Check if initial handover state (step 0, z = z_switch) triggers a full analysis snapshot
        let mut trigger_snap0 = snap_cfg.z_snap_interval > 0;
        for (idx, &zt) in snap_cfg.z_snap_targets.iter().enumerate() {
            if zt >= z_switch - 1e-3 {
                trigger_snap0 = true;
                z_snap_done[idx] = true;
            }
        }
        if trigger_snap0 {
            let snap0 = out_dir.join(format!("{}_snap_0000.h5", tag));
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
            println!(
                "  [HDF5 ANALYSIS SNAPSHOT] Saved handover snapshot (z = {:.2}) to {:?}",
                z_switch, snap0
            );
        }
        if snap_cfg.save_interval > 0 {
            let ckpt = out_dir.join(format!("{}_checkpoint_latest.h5", tag));
            crate::snapshot::write_hdf5_checkpoint(
                &ckpt,
                &sim_init,
                hdr.omegam,
                z_switch,
                None,
                &trackers,
                Some(&ws_tracker),
            )?;
        }

        (sim_init, None, 1usize)
    };

    let max_steps = if n_steps_nbody == 0 { 5000 } else { n_steps_nbody };

    if n_steps_nbody == 0 {
        println!("\n[PHASE 2 TARGET] Integrating dynamically until present epoch a_box >= 1.0 (z = 0)...");
    } else {
        println!(
            "\n[PHASE 2 TARGET] Integrating up to {} steps (or until a_box >= 1.0)...",
            n_steps_nbody
        );
    }

    for step in start_step..=max_steps {
        if sim.a_d >= 1.0 - 1e-6 {
            println!(
                "==> Already at present epoch (a_box = {:.6}). Stopping.",
                sim.a_d
            );
            break;
        }

        let z_prev = ((1.0 / sim.a_d.max(1e-8)) - 1.0).max(0.0);
        let a_target = 1.0_f64;
        let nominal_dtau = sim.compute_adaptive_dtau(0.35, 0.8);
        let h_curr = match sim.cosmology_mode {
            CosmologyMode::Static => 1.0,
            CosmologyMode::EdS => (sim.h0_inv_gyr / sim.a_d.powf(1.5)).max(1e-6),
            CosmologyMode::ClosedLoopBuchert => {
                let h_eds_sq = (sim.h0_inv_gyr * sim.h0_inv_gyr) / sim.a_d.powi(3);
                let curv_backreaction_term =
                    sim.q_a2_integral / (3.0 * sim.a_d * sim.a_d).max(1e-16);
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

        if diag.inverted_tets > 0 && first_sc.is_none() {
            println!(
                "\n  >>> [FIRST SHELL-CROSSING DETECTED] Step {} | t = {:.3} Gyr | z = {:.2} | Inverted tets: {} <<<\n",
                step, diag.t_cosmic_gyr, z_curr, diag.inverted_tets
            );
            first_sc = Some((step, diag.t_cosmic_gyr, z_curr));
        }

        // Update all cubic partition trackers via Gauss-Stokes boundary surface integration + Raychaudhuri ODE
        for tracker in &mut trackers {
            let b_states = tracker.boundary_mesh.evaluate_basins(&sim.pos, &sim.vel, 1.0);
            advance_tracker_to_time(
                tracker,
                Some(&b_states),
                "Phase2_TetPM_APSD",
                step,
                diag.t_cosmic_gyr,
                z_curr,
                a_eds,
                diag.a_d,
                diag.max_velocity_kms,
                diag.apsd_refined_tets,
                diag.apsd_sub_tets,
                diag.inverted_tets,
            );
        }

        // Update pure Lagrangian watershed boundary tracker
        let ws_b_states = ws_tracker
            .boundary_mesh
            .evaluate_basins(&sim.pos, &sim.vel, 1.0);
        advance_tracker_to_time(
            &mut ws_tracker,
            Some(&ws_b_states),
            "Phase2_TetPM_APSD",
            step,
            diag.t_cosmic_gyr,
            z_curr,
            a_eds,
            diag.a_d,
            diag.max_velocity_kms,
            diag.apsd_refined_tets,
            diag.apsd_sub_tets,
            diag.inverted_tets,
        );
        for ht in &mut hier_trackers {
            ht.advance_to_time(
                Some((&sim.pos, &sim.vel)),
                "Phase2_TetPM_APSD",
                step,
                diag.t_cosmic_gyr,
                z_curr,
                a_eds,
                diag.a_d,
                diag.max_velocity_kms,
                diag.apsd_refined_tets,
                diag.apsd_sub_tets,
                diag.inverted_tets,
            );
        }

        let is_final = diag.a_d >= a_target - 1e-6 || step == max_steps;
        if step % 10 == 0 || step == start_step || is_final {
            let primary = trackers
                .iter()
                .find(|t| t.d_size == 8)
                .unwrap_or(&trackers[0]);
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

        // 1. Check if a full analysis snapshot (`--z-snap` or `--z-snap-interval`) should be written
        let mut write_analysis_snap = false;
        let mut matched_z_target: Option<f64> = None;
        for (idx, &zt) in snap_cfg.z_snap_targets.iter().enumerate() {
            if !z_snap_done[idx] && ((z_prev >= zt && z_curr <= zt + 1e-4) || (is_final && zt <= 1e-3))
            {
                write_analysis_snap = true;
                z_snap_done[idx] = true;
                matched_z_target = Some(zt);
            }
        }
        if snap_cfg.z_snap_interval > 0 && (step % snap_cfg.z_snap_interval == 0 || is_final) {
            write_analysis_snap = true;
        }

        if write_analysis_snap {
            let snap_path = out_dir.join(format!("{}_snap_{:04}.h5", tag, step));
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
            if let Some(zt) = matched_z_target {
                println!(
                    "  [HDF5 ANALYSIS SNAPSHOT] Step {:04} (target z = {:.2}, actual z = {:.3}, a_box = {:.4}) -> {:?}",
                    step, zt, z_curr, diag.a_d, snap_path
                );
            } else {
                println!(
                    "  [HDF5 ANALYSIS SNAPSHOT] Step {:04} (z = {:.3}, a_box = {:.4}) -> {:?}",
                    step, z_curr, diag.a_d, snap_path
                );
            }
        }

        // 2. Check if lightweight restart checkpoint (`--save-interval`) should be updated
        if snap_cfg.save_interval > 0 && (step % snap_cfg.save_interval == 0 || is_final) {
            let ckpt_path = out_dir.join(format!("{}_checkpoint_latest.h5", tag));
            crate::snapshot::write_hdf5_checkpoint(
                &ckpt_path,
                &sim,
                hdr.omegam,
                z_switch,
                first_sc,
                &trackers,
                Some(&ws_tracker),
            )?;

            // Also flush intermediate CSV histories on every checkpoint
            for tracker in &trackers {
                let history_path =
                    out_dir.join(format!("{}_{}_hybrid_history.csv", tag, tracker.label));
                export_history_csv(&history_path, &tracker.history)?;
            }
            let ws_path = out_dir.join(format!("{}_watershed_hybrid_history.csv", tag));
            export_history_csv(&ws_path, &ws_tracker.history)?;
            for ht in &hier_trackers {
                let h_hist_path =
                    out_dir.join(format!("{}_hier_dom{}_history.csv", tag, ht.d_size));
                ht.write_history_csv(&h_hist_path)?;
                let flat_match = trackers.iter().find(|t| t.d_size == ht.d_size);
                let h_reg_path =
                    out_dir.join(format!("{}_hier_dom{}_regions_latest.csv", tag, ht.d_size));
                ht.write_regions_comparison_csv(&h_reg_path, flat_match)?;
            }

            println!(
                "  [HDF5 CHECKPOINT] Updated restart state at Step {:04} (z = {:.3}) -> {:?}",
                step, z_curr, ckpt_path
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
        println!(
            " Domain scale ({:>5}, L_D = {:5.1} Mpc/h_eff) final a_eff = {:.4} | saved to: {:?}",
            tracker.label,
            tracker.l_eff_weighted_mpch,
            tracker.a_d_curr,
            history_path
        );
    }

    let ws_path = out_dir.join(format!("{}_watershed_hybrid_history.csv", tag));
    export_history_csv(&ws_path, &ws_tracker.history)?;
    println!(
        " Pure Lagrangian watershed (L_D^LWB = {:5.1} Mpc/h_eff) final a_eff = {:.4} | saved to: {:?}",
        ws_tracker.l_eff_weighted_mpch,
        ws_tracker.a_d_curr,
        ws_path
    );

    for ht in &hier_trackers {
        let h_hist_path = out_dir.join(format!("{}_hier_dom{}_history.csv", tag, ht.d_size));
        ht.write_history_csv(&h_hist_path)?;
        let flat_match = trackers.iter().find(|t| t.d_size == ht.d_size);
        let h_reg_path = out_dir.join(format!("{}_hier_dom{}_regions_z0.csv", tag, ht.d_size));
        ht.write_regions_comparison_csv(&h_reg_path, flat_match)?;
        if let Some(last) = ht.history.last() {
            println!(
                " 3-Level Hierarchy (hier_dom{:>2}, L_D = {:5.1} Mpc/h_eff, {} regions -> {} basins): a_eff = {:.4} | Om_Q(intra/inter) = {:.3}/{:.3} | f_acc = {:.1}% | saved to: {:?}",
                ht.d_size,
                ht.l_dom_mpch,
                last.n_regions,
                last.n_subbasins_tot,
                last.a_eff_hier,
                last.om_q_intra,
                last.om_q_inter,
                100.0 * last.frac_regions_accelerating,
                h_hist_path
            );
        }
    }

    let primary = trackers
        .iter()
        .find(|t| t.d_size == 8)
        .unwrap_or(&trackers[0]);
    let primary_path = out_dir.join(format!("{}_hybrid_history.csv", tag));
    export_history_csv(&primary_path, &primary.history)?;
    println!(" Primary (canonical) history saved to: {:?}", primary_path);

    let elapsed = t_start_total.elapsed().as_secs_f64();
    println!("==================================================================");
    println!(
        " Hybrid Simulation completed successfully in {:.2} s",
        elapsed
    );
    println!("==================================================================");

    Ok(primary.history.clone())
}
