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
#[cfg(test)]
use crate::deposit::generate_kuhn_mesh;
use crate::grafic::read_grafic_header;
use crate::integrator::{CosmologyMode, TetPmSimulation};
use crate::sheet::PhaseSpaceSheet;
use crate::vqza_native::{
    COSM_H_0_INV_GYR, DELTA_VIRIAL_EDS, DomainInput, KMS_PER_MPCGYR, a_eds_from_t,
    addot_eds_from_t, adot_eds_from_t, eval_rza2_q_d_caustic_filtered, find_first_caustic_xi,
    integrate_dust_domain, rkf45_step, t_eds_from_a,
};
use crate::watershed::{
    DEFAULT_TWD_MIN_SCALE_MPC, H_EFF_REF, compute_watershed_partition_rg_topology_raw_invariants,
    twd_min_cells_from_physical_scale,
};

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
    pub q_total_gyr2: f64,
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

/// Subdomain cosmological evolution backend during Phase 2 (`TetPM`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainEvolutionMode {
    /// Measure subdomain kinematics `(a_k, H_k, ddot{a}_k, Q_k, <R>_k)` directly from evolving
    /// `TetPM` particles via Gauss-Stokes boundary 2-form surface integrals, transitioning collapsed
    /// or caustic-folded halos smoothly into dispersion-driven virial relaxation.
    TetpmDirect,
    /// Evolve each domain scale factor from its initial RZA2 invariants, with the post-turnaround
    /// Jeans–Buchert virial gate. In the backreaction path, live TetPM boundary measurements set
    /// the virial inputs. This is the RZA2 domain route used by the paper's production command.
    Rza2,
}

impl Default for DomainEvolutionMode {
    fn default() -> Self {
        Self::TetpmDirect
    }
}

/// Partition source feeding scalar backreaction `Q_D` when `cosmology_mode == CosmologyMode::Backreaction`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackreactionSource {
    /// Topological Watershed Domains (TWD) at natural basin scale L_TB.
    Twd,
    /// Cubic Lagrangian Domains (CLD) of 1D grid division `D` (scale L_D = L_box / D).
    Cld(usize),
}

impl Default for BackreactionSource {
    fn default() -> Self {
        Self::Twd
    }
}

impl std::fmt::Display for BackreactionSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackreactionSource::Twd => write!(f, "twd"),
            BackreactionSource::Cld(d) => write!(f, "cld:{}", d),
        }
    }
}

impl std::str::FromStr for BackreactionSource {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase();
        if norm == "twd" || norm == "watershed" {
            return Ok(Self::Twd);
        }
        let rest = norm
            .strip_prefix("cld:")
            .or_else(|| norm.strip_prefix("cld="))
            .or_else(|| norm.strip_prefix("cld"))
            .or_else(|| norm.strip_prefix("dom"));
        if let Some(num_str) = rest {
            let d = num_str.parse::<usize>().map_err(|_| {
                format!(
                    "Invalid CLD division '{}' in backreaction source '{}'; expected 'twd' or 'cld:<D>' (e.g. 'cld:16')",
                    num_str, s
                )
            })?;
            if d == 0 {
                return Err("CLD division D must be >= 1".to_string());
            }
            return Ok(Self::Cld(d));
        }
        Err(format!(
            "Invalid backreaction source '{}'; expected 'twd' or 'cld:<D>' (e.g. 'cld:16')",
            s
        ))
    }
}

/// Estimator variant for `Q_D` fed back into the global expansion law in `Backreaction` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackreactionEstimator {
    /// Full BOB26 Eq. (46) multiscale backreaction: sum_k lambda_k Q_k^eff + 6 sum_k lambda_k (H_k - H_D)^2.
    Total,
    /// Two-scale void/halo morphological decomposition Q_biscale (BOB26 Eq. 55).
    Biscale,
}

impl Default for BackreactionEstimator {
    fn default() -> Self {
        Self::Total
    }
}

/// Phase-1 -> Phase-2 handover redshift specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZSwitchSpec {
    /// Detect earliest Lagrangian Zel'dovich caustic across Kuhn tetrahedra and hand over just prior to shell crossing.
    Auto,
    /// Fixed user-specified handover redshift `z_switch`.
    Manual(f64),
}

impl Default for ZSwitchSpec {
    fn default() -> Self {
        Self::Auto
    }
}

impl std::fmt::Display for ZSwitchSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Manual(z) => write!(f, "{:.4}", z),
        }
    }
}

impl std::str::FromStr for ZSwitchSpec {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let z: f64 = trimmed.parse().map_err(|_| {
            format!(
                "Invalid z-switch '{}': expected 'auto' or a non-negative redshift number (e.g. 10.0)",
                trimmed
            )
        })?;
        if !z.is_finite() || z < 0.0 {
            return Err(format!(
                "Invalid z-switch '{}': redshift must be finite and >= 0",
                trimmed
            ));
        }
        Ok(Self::Manual(z))
    }
}

/// Configuration for HDF5 phase-space snapshot dumps, checkpoint/restart, TWD scale, and physics modes.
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
    /// Interval (in simulation steps) for saving compact 2D morphological mid-plane slices
    /// (`morph_slices/{tag}_slice_{step:04}.h5`, `f32`) for animations (0 = disabled).
    pub morph_slice_interval: usize,
    /// Optional path to an existing `.h5` snapshot or checkpoint file to resume from.
    pub restart_from: Option<std::path::PathBuf>,
    /// Physical comoving cube-equivalent cleanup scale L_min (in Mpc) for TWD's same-sign
    /// persistence-merging threshold. It is not a lower bound on final basin diameter.
    /// Default: `DEFAULT_TWD_MIN_SCALE_MPC` (2.0 Mpc).
    pub twd_min_scale_mpc: f64,
    /// Optional explicit cell-count threshold override (if `Some`, overrides `twd_min_scale_mpc`).
    pub twd_min_cells_override: Option<usize>,
    /// Optional physical Gaussian topological filter radius R_G (Mpc) applied exclusively to the
    /// initial trace field `I_{R_G}(q)` to define TWD watershed basin boundaries `{B_k}` (0.0 = disabled).
    /// Both 3D `TetPM` N-body initial conditions and initial RZA2 basin invariants (`<I>, <II>, <III>`)
    /// are evaluated on the 100% unsmoothed initial phase-space sheet.
    pub twd_smooth_mpc: f64,
    /// Background cosmology mode for Phase 2 `TetPM` integration.
    /// Default: `CosmologyMode::EdS`.
    pub cosmology_mode: CosmologyMode,
    /// Subdomain evolution backend during Phase 2 (`TetpmDirect` default vs `Rza2` reference).
    pub evolution_mode: DomainEvolutionMode,
    /// Domain partition providing `Q_D` feedback when `cosmology_mode == CosmologyMode::Backreaction`.
    pub backreaction_source: BackreactionSource,
    /// Backreaction estimator (`Total` Eq. 46 vs `Biscale` Eq. 55) used in `Backreaction` mode.
    pub backreaction_estimator: BackreactionEstimator,
    /// When true, export `{tag}_virial_gate_diag.csv` with per-step subdomain virial diagnostics.
    pub virial_diag: bool,
    /// When true, enable Stokes-preserving hierarchical domain merging for late-time (z <= 4)
    /// cosmic-web assembly (decoupled from virial gate/damping settings).
    pub hierarchical_merge: bool,
    /// When true, enable reversible state-modulated virial gate `s_vir_live` (decoupled from merging).
    pub live_virial_gate: bool,
    /// Virial relaxation damping coefficient in Eq. (20) (`2.0` = critical damping zeta=1.0; `1.0` = zeta=0.5).
    pub virial_damp_coeff: f64,
    /// Upper clamp for live Clausius virial ratio `2K/|W|` in Eq. (19) (baseline v0.9.9 = `2.0`).
    pub virial_q_max: f64,
}

impl Default for HybridSnapConfig {
    fn default() -> Self {
        Self {
            save_interval: 20,
            z_snap_targets: Vec::new(),
            z_snap_interval: 20,
            morph_slice_interval: 0,
            restart_from: None,
            twd_min_scale_mpc: DEFAULT_TWD_MIN_SCALE_MPC,
            twd_min_cells_override: None,
            twd_smooth_mpc: 0.0,
            cosmology_mode: CosmologyMode::EdS,
            evolution_mode: DomainEvolutionMode::TetpmDirect,
            backreaction_source: BackreactionSource::Twd,
            backreaction_estimator: BackreactionEstimator::Total,
            virial_diag: false,
            hierarchical_merge: false,
            live_virial_gate: false,
            virial_damp_coeff: 2.0,
            virial_q_max: 2.0,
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
    /// Scale factor at the subdomain turnaround, used by the paper's live virial-radius relation (Eq. 19).
    pub a_turn: f64,
    /// Fallback virial scale from the isolated-domain collapse estimate. The live Eq. (19) closure
    /// uses `a_turn` directly; this field is retained for the no-live-virial fallback and bounds.
    pub a_vir_base: f64,
    pub a_vir_safe: f64,
    pub omega_vir: f64,
    pub t_gate: f64,
    pub gate_w: f64,
    pub pi_trace_pec: f64,
    pub pi_aniso: f64,
    pub virial_ratio_2k_w: f64,
    pub phi_well_depth: f64,
    pub has_live_virial: bool,
    pub potential_energy_spec: f64,
    pub folded_area_frac: f64,
    pub caustic_folded: bool,
    pub r_gyr_init: f64,
    pub r_gyr_curr: f64,
    pub prev_bound_state: i8,
    pub bound_flip_count: u32,
    pub use_live_gate: bool,
    pub s_vir_live: f64,
    /// Transient backreaction memory ΔQ_merge [Gyr^-2] absorbed on hierarchical merge so that
    /// `3 a''_c / a_c + A_c / a_c^3` is C^0-continuous across `t_merge -> t_merge + dt`.
    pub q_merge_mem: f64,
    pub t_merge: f64,
    pub tau_merge_mem: f64,
    /// Per-subdomain virial damping coefficient (2.0 baseline critical zeta=1.0, 1.0 underdamped zeta=0.5).
    pub damp_coeff: f64,
}

/// Tracks boundary volume and BOB26 scalar averaging history for a given domain partition.
#[derive(Clone)]
pub struct DomainTracker {
    pub label: String,
    pub d_size: usize,
    pub boundary_mesh: LagrangianBoundaryMesh,
    pub initial_f_void: f64,
    /// Lagrangian mass-weighted characteristic domain scale $\sum_k w_k L_{\mathrm{eff},k}$ [Mpc/h_eff].
    pub l_eff_weighted_mpch: f64,
    pub gm_const: f64,
    /// Exact uniform Lagrangian subdomain gravity constant 4*pi*G*rho_bar_com = 1.5 * H_i^2 * a_init^3 (for TetpmDirect where a_k = a_box * (V_k/V_lag)^(1/3)).
    pub a_const_lag: f64,
    /// Exact global conserved matter constant 8*pi*G*rho_bar_com / 3 = H_i^2 * a_init^3 (for TetpmDirect).
    pub gm_const_lag: f64,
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
    pub hierarchical_merge: bool,
    pub live_virial_gate: bool,
    pub virial_damp_coeff: f64,
    pub virial_q_max: f64,
    pub cumulative_merges: usize,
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
        let lag_r_gyr = boundary_mesh.lagrangian_gyration_radii();

        // Parallel initialization of subdomain Raychaudhuri & collapse parameters
        let init_states: Vec<(SubdomainRaychaudhuri, f64, f64, f64, f64, f64)> = dom_inputs
            .par_iter()
            .enumerate()
            .map(|(k, dom)| {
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
                // Any domain that turns around and collapses in RZA2 (including shear-driven
                // tidal collapse with inv_i > 0, gamma_1 < 0) must activate kinetic dispersion
                // virialization rather than collapsing to the numerical floor.
                let will_collapse = raw_collapse;

                let disp_boost = if l_eff_mpc > 1e-6 {
                    let v_hubble_mpc = (a_dot_eds_i * KMS_PER_MPCGYR) * l_eff_mpc;
                    (1.0 + 0.05 * (dom.sigma_v_kms / v_hubble_mpc.max(1.0)).powi(2))
                        .clamp(1.0, 1.15)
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
                    pi_trace_pec: 0.0,
                    pi_aniso: 0.0,
                    virial_ratio_2k_w: 2.0,
                    phi_well_depth: 0.0,
                    has_live_virial: false,
                    potential_energy_spec: 0.0,
                    folded_area_frac: 0.0,
                    caustic_folded: false,
                    r_gyr_init: lag_r_gyr[k],
                    r_gyr_curr: 0.0,
                    prev_bound_state: 0,
                    bound_flip_count: 0,
                    use_live_gate: false,
                    s_vir_live: 0.0,
                    q_merge_mem: 0.0,
                    t_merge: t_init,
                    tau_merge_mem: 0.5,
                    damp_coeff: 2.0,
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

        let gm_const_lag = h_i * h_i * a_init.powi(3);
        let a_const_lag = 1.5 * gm_const_lag;
        let gm_const = gm_const_lag * total_mass_factor;

        Self {
            label,
            d_size,
            boundary_mesh,
            initial_f_void: initial_f_void.clamp(0.01, 0.99),
            l_eff_weighted_mpch,
            gm_const,
            a_const_lag,
            gm_const_lag,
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
            hierarchical_merge: false,
            live_virial_gate: false,
            virial_damp_coeff: 2.0,
            virial_q_max: 2.0,
            cumulative_merges: 0,
            history: Vec::new(),
        }
    }

    /// Applies a Stokes-preserving hierarchical domain merge map `old_to_new[k] -> new_id`,
    /// conserving total Lagrangian mass (`sum w_k`), total Eulerian volume (`sum w_k a_k^3`),
    /// and global Buchert Hubble rate (`H_D`) identically across the merge event.
    pub fn apply_hierarchical_merge(
        &mut self,
        old_to_new: &[usize],
        new_n: usize,
        t_curr: f64,
        evolution_mode: DomainEvolutionMode,
    ) {
        let old_n = self.subdomains.len();
        assert_eq!(old_to_new.len(), old_n);
        assert!(new_n > 0 && new_n <= old_n);
        if new_n == old_n {
            return;
        }

        self.boundary_mesh.merge_basins(old_to_new, new_n);
        let lag_r_gyr = self.boundary_mesh.lagrangian_gyration_radii();

        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); new_n];
        for (old_k, &new_c) in old_to_new.iter().enumerate() {
            groups[new_c].push(old_k);
        }

        let box_vol = self.boundary_mesh.box_size.powi(3);
        let a_init = self.a_init;
        let a_const_lag = self.a_const_lag;
        let t_max_scan = (1.6 * self.t1_gyr).max(26.0);
        let xi_max = (a_eds_from_t(t_max_scan, self.t1_gyr) - a_init) / a_init;

        let mut new_subdomains = Vec::with_capacity(new_n);
        let mut new_a_sub = Vec::with_capacity(new_n);
        let mut new_adot_sub = Vec::with_capacity(new_n);
        let mut new_addot_sub = Vec::with_capacity(new_n);
        let mut new_h_sub = Vec::with_capacity(new_n);
        let mut new_q_sub = Vec::with_capacity(new_n);
        let mut new_r_curv_sub = Vec::with_capacity(new_n);
        let mut new_omega_r_sub = Vec::with_capacity(new_n);
        let mut new_rho_ratio_sub = Vec::with_capacity(new_n);
        let mut new_l_eff_sub = Vec::with_capacity(new_n);
        let mut new_min_vol_halo = Vec::with_capacity(new_n);
        let mut new_is_vir = Vec::with_capacity(new_n);

        let mut l_eff_weighted_mpch = 0.0_f64;

        for (new_c, members) in groups.iter().enumerate() {
            if members.len() == 1 {
                let k = members[0];
                let sub = self.subdomains[k];
                l_eff_weighted_mpch += sub.w_lag * sub.l_eff_mpch;
                new_subdomains.push(sub);
                new_a_sub.push(self.a_sub[k]);
                new_adot_sub.push(self.adot_sub[k]);
                new_addot_sub.push(self.addot_sub[k]);
                new_h_sub.push(self.h_sub_kmsmpc[k]);
                new_q_sub.push(self.q_sub_gyr2[k]);
                new_r_curv_sub.push(self.r_curv_sub_gyr2[k]);
                new_omega_r_sub.push(self.omega_r_sub[k]);
                new_rho_ratio_sub.push(self.rho_ratio_sub[k]);
                new_l_eff_sub.push(self.l_eff_sub_mpch[k]);
                new_min_vol_halo.push(self.min_vol_halo[k]);
                new_is_vir.push(self.is_virialised[k]);
                continue;
            }

            let mut w_c = 0.0_f64;
            let mut v_rel_c = 0.0_f64;
            let mut vh_sum = 0.0_f64;
            let mut vq_sum = 0.0_f64;
            let mut vr_sum = 0.0_f64;
            let mut wt_turn_sum = 0.0_f64;
            let mut wa_turn_sum = 0.0_f64;
            let mut wt_coll_sum = 0.0_f64;
            let mut wa_vir_base_sum = 0.0_f64;
            let mut wa_vir_safe_sum = 0.0_f64;
            let mut w_gate_w_sum = 0.0_f64;
            let mut w_turn_weight = 0.0_f64;
            let mut wt_gate_vir_sum = 0.0_f64;
            let mut w_vir_weight = 0.0_f64;
            let mut w_invi = 0.0_f64;
            let mut w_invii = 0.0_f64;
            let mut w_inviii = 0.0_f64;
            let mut w_aconst = 0.0_f64;
            let mut v_svir_sum = 0.0_f64;
            let mut addot_num = 0.0_f64;
            let mut any_vir = false;
            let mut all_vir = true;
            let mut any_coll = false;
            let mut any_caustic_folded = false;
            let mut min_vol_sum = 0.0_f64;

            for &k in members {
                let s = &self.subdomains[k];
                let wk = s.w_lag;
                let ak = self.a_sub[k].max(1e-8);
                let vk = wk * ak * ak * ak;
                let hk = self.adot_sub[k] / ak;
                w_c += wk;
                v_rel_c += vk;
                vh_sum += vk * hk;
                vq_sum += vk * self.q_sub_gyr2[k];
                vr_sum += vk * self.r_curv_sub_gyr2[k];
                addot_num += wk * ak * ak * self.addot_sub[k];
                w_invi += wk * s.inv_i;
                w_invii += wk * s.inv_ii;
                w_inviii += wk * s.inv_iii;
                w_aconst += wk * s.a_const;
                v_svir_sum += vk * s.s_vir_live;
                if s.caustic_folded {
                    any_caustic_folded = true;
                }
                if s.will_collapse {
                    any_coll = true;
                    wt_turn_sum += wk * s.t_turn;
                    wa_turn_sum += wk * s.a_turn;
                    wt_coll_sum += wk * s.t_coll_exact;
                    wa_vir_base_sum += wk * s.a_vir_base;
                    wa_vir_safe_sum += wk * s.a_vir_safe;
                    w_gate_w_sum += wk * s.gate_w;
                    w_turn_weight += wk;
                }
                if self.is_virialised[k] {
                    any_vir = true;
                    wt_gate_vir_sum += wk * s.t_gate;
                    w_vir_weight += wk;
                } else {
                    all_vir = false;
                }
                min_vol_sum += self.min_vol_halo[k];
            }

            let inv_wc = 1.0 / w_c.max(1e-30);
            let a_c = (v_rel_c * inv_wc).cbrt().max(1e-8);
            let h_c = vh_sum / v_rel_c.max(1e-30);
            let adot_c = a_c * h_c;

            // Exact Buchert-Carfora multiscale identity:
            //   Q_c = sum lambda_k Q_k + 6 sum lambda_k (H_k - H_c)^2
            //   a''_c = (sum w_k a_k^2 a''_k + (1/3) * v_shear_sum) / (w_c a_c^2)
            let mut v_shear_sum = 0.0_f64;
            for &k in members {
                let wk = self.subdomains[k].w_lag;
                let ak = self.a_sub[k].max(1e-8);
                let vk = wk * ak * ak * ak;
                let hk = self.adot_sub[k] / ak;
                let dh = hk - h_c;
                v_shear_sum += vk * 6.0 * dh * dh;
            }
            let q_c = (vq_sum + v_shear_sum) / v_rel_c.max(1e-30);
            let addot_c = (addot_num + (1.0 / 3.0) * v_shear_sum) / (w_c * a_c * a_c).max(1e-30);
            let r_curv_c = vr_sum / v_rel_c.max(1e-30);

            let inv_i = w_invi * inv_wc;
            let inv_ii = w_invii * inv_wc;
            let inv_iii = w_inviii * inv_wc;
            let two_thirds = 2.0 / 3.0;
            let gamma_1 = 2.0 * inv_ii - two_thirds * inv_i * inv_i;
            let gamma_2 = 6.0 * inv_iii - two_thirds * inv_i * inv_ii;
            let gamma_3 = 2.0 * inv_i * inv_iii - two_thirds * inv_ii * inv_ii;
            let a_const = w_aconst * inv_wc;
            let xi_sc = find_first_caustic_xi(inv_i, inv_ii, inv_iii, xi_max * 1.05);
            let l_eff_mpc = (w_c * box_vol).cbrt();
            let l_eff_mpch = l_eff_mpc * H_EFF_REF;

            let will_collapse = any_coll || any_vir || h_c < 0.0 || inv_i < 0.0;
            let t_turn = if w_turn_weight > 0.0 {
                let t_mean = wt_turn_sum / w_turn_weight;
                if any_vir || h_c <= 0.0 {
                    t_mean.min(t_curr)
                } else {
                    t_mean
                }
            } else if any_vir || h_c <= 0.0 {
                t_curr
            } else {
                // Still expanding without pre-computed turnaround: do not fire gate prematurely
                t_curr + 1e3
            };
            let a_turn_mean = if w_turn_weight > 0.0 {
                wa_turn_sum / w_turn_weight
            } else {
                a_c * 1.05
            };
            let a_turn = a_turn_mean.max(a_c).max(0.6 * a_init);
            let a_vir_base = if w_turn_weight > 0.0 {
                (wa_vir_base_sum / w_turn_weight).max(0.5 * a_init)
            } else {
                (0.5 * a_turn).max(0.5 * a_init)
            };
            let a_vir_safe = if w_turn_weight > 0.0 {
                (wa_vir_safe_sum / w_turn_weight)
                    .clamp(0.35 * a_init, 1.25 * a_turn.max(a_vir_base * 1.5))
            } else {
                a_vir_base.clamp(0.35 * a_init, 0.85 * a_turn)
            };
            let a_const_eff = match evolution_mode {
                DomainEvolutionMode::TetpmDirect => a_const_lag,
                DomainEvolutionMode::Rza2 => a_const,
            };
            let omega_vir = ((2.0 * a_const_eff) / (3.0 * a_vir_safe.powi(3))).sqrt();
            let gate_w = if w_turn_weight > 0.0 {
                (w_gate_w_sum / w_turn_weight).max(0.05)
            } else {
                (0.5 / omega_vir.max(0.25)).clamp(0.15, 1.2)
            };
            let t_gate = if w_vir_weight > 0.0 {
                wt_gate_vir_sum / w_vir_weight
            } else if any_vir {
                t_turn
            } else {
                t_curr
            };
            let t_coll_exact = if w_turn_weight > 0.0 {
                wt_coll_sum / w_turn_weight
            } else if all_vir {
                t_curr
            } else {
                t_curr + 0.5 * gate_w
            };

            // Smooth volume-weighted gate value (no discontinuous 0.5 clamp jump)
            let s_vir_live = (v_svir_sum / v_rel_c.max(1e-30)).clamp(0.0, 1.0);
            let damp_coeff = self.virial_damp_coeff;
            let tau_merge_mem = (1.0 / omega_vir.max(0.25)).clamp(0.15, 1.5);

            // Compute exact bare ODE effective Q at t_curr^+ so that q_merge_mem restores
            // C^0 continuity of both Q_c and a''_c across t_merge -> t_merge + dt.
            let (a_val_ode, q_bare) = match evolution_mode {
                DomainEvolutionMode::TetpmDirect => {
                    let a_val = a_c.max(0.2 * a_vir_safe).max(1e-6);
                    if any_vir {
                        let s_eff = if self.live_virial_gate {
                            s_vir_live
                        } else {
                            let u = ((t_curr - t_gate) / gate_w.max(0.05)).clamp(0.0, 1.0);
                            u * u * (3.0 - 2.0 * u)
                        };
                        let p_disp_bare =
                            s_eff * a_const_lag * (a_vir_safe * a_vir_safe) / a_val.powi(4);
                        let damp_bare = damp_coeff * s_eff * omega_vir * adot_c;
                        let addot_bare =
                            (1.0 / 3.0) * (-a_const_lag / (a_val * a_val) + p_disp_bare)
                                - damp_bare;
                        let q_b = 3.0 * (addot_bare / a_c) + a_const_lag / (a_c * a_c * a_c);
                        (a_val, q_b)
                    } else {
                        // Non-virial TetpmDirect uses live Stokes, no ODE memory needed
                        (a_val, q_c)
                    }
                }
                DomainEvolutionMode::Rza2 => {
                    let q_rza_now = eval_rza2_q_d_caustic_filtered(
                        t_curr,
                        self.t1_gyr,
                        a_init,
                        inv_i,
                        inv_ii,
                        inv_iii,
                        gamma_1,
                        gamma_2,
                        gamma_3,
                        xi_sc,
                    );
                    if will_collapse
                        && (t_curr > t_turn || (self.live_virial_gate && s_vir_live > 1e-6))
                    {
                        let u_mono = ((t_curr - t_turn) / gate_w.max(0.05)).clamp(0.0, 1.0);
                        let s_mono = u_mono * u_mono * (3.0 - 2.0 * u_mono);
                        let s_eff = if self.live_virial_gate {
                            s_vir_live
                        } else {
                            s_mono
                        };
                        let s_rza_fade = if any_caustic_folded {
                            1.0
                        } else {
                            s_mono.max(s_eff)
                        };
                        let a_val = a_c.max(0.5 * a_vir_safe);
                        let p_disp_bare =
                            s_eff * a_const * (a_vir_safe * a_vir_safe) / a_val.powi(4);
                        let damp_bare = damp_coeff * s_eff * omega_vir * adot_c;
                        let addot_bare = (1.0 / 3.0)
                            * ((1.0 - s_rza_fade) * q_rza_now * a_val
                                - a_const / (a_val * a_val)
                                + p_disp_bare)
                            - damp_bare;
                        let q_b = 3.0 * (addot_bare / a_c) + a_const / (a_c * a_c * a_c);
                        (a_val, q_b)
                    } else {
                        let a_val = a_c.max(1e-8);
                        let addot_bare =
                            (1.0 / 3.0) * (q_rza_now * a_val - a_const / (a_val * a_val));
                        let q_b = 3.0 * (addot_bare / a_c) + a_const / (a_c * a_c * a_c);
                        (a_val, q_b)
                    }
                }
            };
            let q_merge_mem = if q_c.is_finite() && q_bare.is_finite() {
                (q_c - q_bare) * (a_c / a_val_ode.max(1e-30))
            } else {
                0.0
            };

            let sub_c = SubdomainRaychaudhuri {
                w_lag: w_c,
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
                pi_trace_pec: 0.0,
                pi_aniso: 0.0,
                virial_ratio_2k_w: 1.0,
                phi_well_depth: 0.0,
                has_live_virial: false,
                potential_energy_spec: 0.0,
                folded_area_frac: 0.0,
                caustic_folded: any_caustic_folded,
                r_gyr_init: lag_r_gyr[new_c],
                r_gyr_curr: 0.0,
                prev_bound_state: 0,
                bound_flip_count: 0,
                use_live_gate: self.live_virial_gate,
                s_vir_live,
                q_merge_mem,
                t_merge: t_curr,
                tau_merge_mem,
                damp_coeff,
            };

            l_eff_weighted_mpch += w_c * l_eff_mpch;
            new_subdomains.push(sub_c);
            new_a_sub.push(a_c);
            new_adot_sub.push(adot_c);
            new_addot_sub.push(addot_c);
            new_h_sub.push(h_c * KMS_PER_MPCGYR);
            new_q_sub.push(q_c);
            new_r_curv_sub.push(r_curv_c);
            new_omega_r_sub.push(-r_curv_c / (6.0 * self.h_d_prev_inv_gyr.powi(2)).max(1e-30));
            new_rho_ratio_sub.push((1.0 - inv_i).max(0.02) * (self.a_d_curr / a_c).powi(3));
            new_l_eff_sub.push(l_eff_mpch);
            new_min_vol_halo.push(min_vol_sum);
            // In TetpmDirect, keep any merged domain containing a virialized core in ODE mode
            // to prevent discontinuous jumps back to folded/negative raw Stokes volumes.
            let is_vir_new = match evolution_mode {
                DomainEvolutionMode::TetpmDirect => any_vir,
                DomainEvolutionMode::Rza2 => all_vir,
            };
            new_is_vir.push(is_vir_new);
        }

        self.cumulative_merges += old_n - new_n;
        self.l_eff_weighted_mpch = l_eff_weighted_mpch;
        self.subdomains = new_subdomains;
        self.a_sub = new_a_sub;
        self.adot_sub = new_adot_sub;
        self.addot_sub = new_addot_sub;
        self.h_sub_kmsmpc = new_h_sub;
        self.q_sub_gyr2 = new_q_sub;
        self.r_curv_sub_gyr2 = new_r_curv_sub;
        self.omega_r_sub = new_omega_r_sub;
        self.rho_ratio_sub = new_rho_ratio_sub;
        self.l_eff_sub_mpch = new_l_eff_sub;
        self.min_vol_halo = new_min_vol_halo;
        self.is_virialised = new_is_vir;
    }

    /// Evaluates live 3D `TetPM` hierarchical merging eligibility and contracts bound non-void
    /// neighbor pairs into parent domains while strictly protecting expanding cosmological voids.
    /// Returns the number of merged domain pairs (`0` if none).
    #[allow(clippy::too_many_arguments)]
    pub fn try_hierarchical_merge(
        &mut self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        forces: &[[f64; 3]],
        phi_grid: &[f64],
        poisson: &crate::poisson::PoissonSolver3D,
        a_box: f64,
        h_box_inv_gyr: f64,
        h0_inv_gyr: f64,
        omega_m: f64,
        t_curr: f64,
        evolution_mode: DomainEvolutionMode,
    ) -> usize {
        let nb = self.subdomains.len();
        if nb <= 2 {
            return 0;
        }
        let _h_box_kms = h_box_inv_gyr * KMS_PER_MPCGYR;
        // Strictly protect cosmological voids from merging into bound halos/groups:
        // only initial overdensities (inv_i < 0 / !is_void) or deeply compressed caustic-folded
        // patches may participate in hierarchical halo/group assembly.
        let eligible: Vec<bool> = (0..nb)
            .map(|k| {
                let s = &self.subdomains[k];
                // Strictly protect expanding voids: in Rza2 mode voids never merge;
                // in TetpmDirect a former void cell may join a group ONLY if it is both
                // caustic-folded AND actually compressed (rho_ratio >= 2.0).
                let is_protected_void = self.boundary_mesh.is_void[k]
                    && (evolution_mode == DomainEvolutionMode::Rza2
                        || !s.caustic_folded
                        || self.rho_ratio_sub[k] < 2.0);
                if is_protected_void {
                    return false;
                }
                self.is_virialised[k]
                    || s.will_collapse
                    || s.inv_i < 0.0
                    || s.caustic_folded
            })
            .collect();

        let Some((old_to_new, new_n, n_merges)) = self.boundary_mesh.compute_hierarchical_merge_map(
            pos,
            vel,
            forces,
            phi_grid,
            poisson,
            a_box,
            h_box_inv_gyr,
            h0_inv_gyr,
            omega_m,
            &eligible,
            2.0,  // exact two-body bound threshold 2K_{A U B}/|W_{A U B}| <= 2.0
            0.05, // anti-percolation ceiling: max 5% of box mass per cluster
        ) else {
            return 0;
        };

        self.apply_hierarchical_merge(&old_to_new, new_n, t_curr, evolution_mode);
        n_merges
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

/// Writes a unified step-by-step comparison CSV confronting Topological Watershed Domains (TWD)
/// directly against every Cubic Lagrangian Domain (CLD) scale $L_{\mathcal{D}} = L_{\mathrm{box}}/N_D$.
fn export_twd_vs_cld_comparison_csv(
    path: &Path,
    box_size_mpc: f64,
    twd_tracker: &DomainTracker,
    cld_trackers: &[DomainTracker],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "phase,step,t_gyr,z,a_box,cld_d_size,cld_l_dom_mpc,cld_l_dom_mpch,twd_l_tb_mpch,twd_a_eff,cld_a_eff,delta_a_eff,rel_diff_a_eff,twd_h_eff_kmsmpc,cld_h_eff_kmsmpc,delta_h_eff_kmsmpc,twd_q_eff,cld_q_eff,delta_q_eff,twd_om_m_eff,cld_om_m_eff,twd_om_r_eff,cld_om_r_eff,delta_om_r_eff,twd_om_q_eff,cld_om_q_eff,twd_f_void,cld_f_void"
    )
    .map_err(|e| e.to_string())?;

    let twd_l_tb_mpch = twd_tracker.l_eff_weighted_mpch;
    for cld in cld_trackers {
        let cld_l_dom_mpc = box_size_mpc / (cld.d_size.max(1) as f64);
        let cld_l_dom_mpch = cld_l_dom_mpc * H_EFF_REF;
        let n_rows = twd_tracker.history.len().min(cld.history.len());
        for idx in 0..n_rows {
            let tw = &twd_tracker.history[idx];
            let cl = &cld.history[idx];
            let delta_a = tw.a_eff - cl.a_eff;
            let rel_a = delta_a / cl.a_eff.max(1e-12);
            writeln!(
                w,
                "{},{},{:.6e},{:.4},{:.6e},{},{:.4},{:.4},{:.4},{:.6e},{:.6e},{:+.6e},{:+.6e},{:.4},{:.4},{:+.4},{:.4},{:.4},{:+.4},{:.4},{:.4},{:.4},{:.4},{:+.4},{:.4},{:.4},{:.4},{:.4}",
                tw.phase,
                tw.step,
                tw.t_gyr,
                tw.z,
                tw.a_box,
                cld.d_size,
                cld_l_dom_mpc,
                cld_l_dom_mpch,
                twd_l_tb_mpch,
                tw.a_eff,
                cl.a_eff,
                delta_a,
                rel_a,
                tw.h_eff_kmsmpc,
                cl.h_eff_kmsmpc,
                tw.h_eff_kmsmpc - cl.h_eff_kmsmpc,
                tw.q_eff,
                cl.q_eff,
                tw.q_eff - cl.q_eff,
                tw.om_m_eff,
                cl.om_m_eff,
                tw.om_r_eff,
                cl.om_r_eff,
                tw.om_r_eff - cl.om_r_eff,
                tw.om_q_eff,
                cl.om_q_eff,
                tw.f_void,
                cl.f_void
            )
            .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Exports simultaneous TWD & CLD CSV histories (canonical + legacy plot-compatible names)
/// and, when both TWD and CLD are present, the combined TWD-vs-CLD comparison CSV.
fn write_hybrid_csv_outputs(
    out_dir: &Path,
    tag: &str,
    box_size_mpc: f64,
    cld_trackers: &[DomainTracker],
    twd_tracker: Option<&DomainTracker>,
) -> Result<(), String> {
    for tracker in cld_trackers {
        let cld_path = out_dir.join(format!(
            "{}_cld_d{}_hybrid_history.csv",
            tag, tracker.d_size
        ));
        export_history_csv(&cld_path, &tracker.history)?;
        // Compatibility filename expected by existing plotting scripts
        let legacy_path = out_dir.join(format!("{}_{}_hybrid_history.csv", tag, tracker.label));
        export_history_csv(&legacy_path, &tracker.history)?;
    }

    if let Some(twd) = twd_tracker {
        let twd_path = out_dir.join(format!("{}_twd_hybrid_history.csv", tag));
        export_history_csv(&twd_path, &twd.history)?;
        // Compatibility filename expected by existing plotting scripts
        let legacy_ws_path = out_dir.join(format!("{}_watershed_hybrid_history.csv", tag));
        export_history_csv(&legacy_ws_path, &twd.history)?;

        if !cld_trackers.is_empty() {
            let cmp_path = out_dir.join(format!("{}_twd_vs_cld_comparison.csv", tag));
            export_twd_vs_cld_comparison_csv(&cmp_path, box_size_mpc, twd, cld_trackers)?;
        }
    }

    Ok(())
}

/// Per-step global torus (T^3) Buchert, backreaction feedback, and multi-stream volume audit record.
#[derive(Clone, Copy, Debug)]
struct BoxBuchertAuditRecord {
    step: usize,
    t_gyr: f64,
    z: f64,
    a_eds: f64,
    a_box: f64,
    h_box_kmsmpc: f64,
    vol_signed_rel_err: f64,
    vol_abs_ratio: f64,
    q_signed_gyr2: f64,
    q_abs_gyr2: f64,
    q_a2_integral: f64,
    om_m_box: f64,
    om_r_box: f64,
    om_q_box: f64,
    inverted_tets: usize,
    twd_a_eff: f64,
    twd_h_eff_kmsmpc: f64,
    twd_q_eff: f64,
    twd_om_r_eff: f64,
    q_feedback_gyr2: f64,
    src_a_eff: f64,
    src_h_eff_kmsmpc: f64,
    src_q_eff: f64,
    src_om_r_eff: f64,
    src_virial_domains: usize,
    src_mean_virial_2k_w: f64,
    src_mean_pi_aniso: f64,
}

fn summarize_tracker_virial_state(tracker: &DomainTracker) -> (usize, f64, f64) {
    let mut vir_cnt = 0usize;
    let mut w_vir_sum = 0.0_f64;
    let mut q2kw_vir_sum = 0.0_f64;
    let mut w_over_sum = 0.0_f64;
    let mut q2kw_over_sum = 0.0_f64;
    let mut aniso_sum = 0.0_f64;
    let mut w_tot = 0.0_f64;

    for (k, sub) in tracker.subdomains.iter().enumerate() {
        let w = sub.w_lag;
        w_tot += w;
        aniso_sum += w * sub.pi_aniso;
        if tracker.is_virialised[k] {
            vir_cnt += 1;
            if sub.has_live_virial {
                w_vir_sum += w;
                q2kw_vir_sum += w * sub.virial_ratio_2k_w;
            }
        } else if sub.has_live_virial && sub.inv_i <= 0.0 {
            w_over_sum += w;
            q2kw_over_sum += w * sub.virial_ratio_2k_w;
        }
    }

    let mean_2k_w = if w_vir_sum > 0.0 {
        q2kw_vir_sum / w_vir_sum
    } else if w_over_sum > 0.0 {
        q2kw_over_sum / w_over_sum
    } else {
        f64::NAN
    };
    let mean_aniso = if w_tot > 0.0 { aniso_sum / w_tot } else { 0.0 };
    (vir_cnt, mean_2k_w, mean_aniso)
}

fn export_box_buchert_audit_csv(path: &Path, rows: &[BoxBuchertAuditRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "step,t_gyr,z,a_eds,a_box,h_box_kmsmpc,vol_signed_rel_err,vol_abs_ratio,q_signed_gyr2,q_abs_gyr2,q_a2_integral,om_m_box,om_r_box,om_q_box,inverted_tets,twd_a_eff,twd_h_eff_kmsmpc,twd_q_eff,twd_om_r_eff,q_feedback_gyr2,src_a_eff,src_h_eff_kmsmpc,src_q_eff,src_om_r_eff,src_virial_domains,src_mean_virial_2k_w,src_mean_pi_aniso"
    )
    .map_err(|e| e.to_string())?;
    for r in rows {
        writeln!(
            w,
            "{},{:.6e},{:.4},{:.6e},{:.6e},{:.4},{:.6e},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.6e},{:.6e},{},{:.6e},{:.4},{:.4},{:.4},{:.6e},{:.6e},{:.4},{:.4},{:.4},{},{:.4},{:.4}",
            r.step,
            r.t_gyr,
            r.z,
            r.a_eds,
            r.a_box,
            r.h_box_kmsmpc,
            r.vol_signed_rel_err,
            r.vol_abs_ratio,
            r.q_signed_gyr2,
            r.q_abs_gyr2,
            r.q_a2_integral,
            r.om_m_box,
            r.om_r_box,
            r.om_q_box,
            r.inverted_tets,
            r.twd_a_eff,
            r.twd_h_eff_kmsmpc,
            r.twd_q_eff,
            r.twd_om_r_eff,
            r.q_feedback_gyr2,
            r.src_a_eff,
            r.src_h_eff_kmsmpc,
            r.src_q_eff,
            r.src_om_r_eff,
            r.src_virial_domains,
            r.src_mean_virial_2k_w,
            r.src_mean_pi_aniso
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct VirialGateDiagRecord {
    step: usize,
    t_gyr: f64,
    z: f64,
    a_box: f64,
    a_eff: f64,
    h_eff_kmsmpc: f64,
    om_q_eff: f64,
    om_r_eff: f64,
    n_total: usize,
    n_vir: usize,
    w_vir: f64,
    frac_vir_bound_cold: f64,
    frac_vir_bound_eq: f64,
    frac_vir_bound_hot: f64,
    frac_vir_unbound_kin: f64,
    frac_vir_pos_w: f64,
    frac_vir_phi_well_pos: f64,
    frac_vir_caustic_folded: f64,
    mean_vir_folded_area: f64,
    q_vir_p10: f64,
    q_vir_p25: f64,
    q_vir_p50: f64,
    q_vir_p75: f64,
    q_vir_p90: f64,
    frac_vir_flipped_ge1: f64,
    frac_vir_flipped_ge2: f64,
    mean_vir_flips: f64,
    ratio_agyr_aode_p10: f64,
    ratio_agyr_aode_p50: f64,
    ratio_agyr_aode_p90: f64,
    n_nonvir_bound_folded: usize,
    w_nonvir_bound_folded: f64,
    l_tb_mpch: f64,
    cum_merges: usize,
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize_virial_gate_diag(
    tracker: &DomainTracker,
    step: usize,
    t_gyr: f64,
    z: f64,
    a_box: f64,
) -> VirialGateDiagRecord {
    let rec = tracker.history.last();
    let a_eff = rec.map_or(f64::NAN, |r| r.a_eff);
    let h_eff_kmsmpc = rec.map_or(f64::NAN, |r| r.h_eff_kmsmpc);
    let om_q_eff = rec.map_or(f64::NAN, |r| r.om_q_eff);
    let om_r_eff = rec.map_or(f64::NAN, |r| r.om_r_eff);

    let n_total = tracker.subdomains.len();
    let mut n_vir = 0usize;
    let mut w_vir = 0.0_f64;
    let mut c_cold = 0usize;
    let mut c_eq = 0usize;
    let mut c_hot = 0usize;
    let mut c_ub_kin = 0usize;
    let mut c_pos_w = 0usize;
    let mut c_phi_pos = 0usize;
    let mut c_folded = 0usize;
    let mut fold_area_sum = 0.0_f64;
    let mut c_flip1 = 0usize;
    let mut c_flip2 = 0usize;
    let mut flip_sum = 0.0_f64;
    let mut q_vals: Vec<f64> = Vec::new();
    let mut ratio_vals: Vec<f64> = Vec::new();
    let mut n_nonvir_bound_folded = 0usize;
    let mut w_nonvir_bound_folded = 0.0_f64;

    for (k, sub) in tracker.subdomains.iter().enumerate() {
        if tracker.is_virialised[k] {
            n_vir += 1;
            w_vir += sub.w_lag;
            if sub.has_live_virial {
                let q = sub.virial_ratio_2k_w;
                q_vals.push(q);
                if sub.potential_energy_spec >= -1e-24 {
                    c_pos_w += 1;
                } else if q < 0.5 {
                    c_cold += 1;
                } else if q <= 1.5 {
                    c_eq += 1;
                } else if q <= 2.0 {
                    c_hot += 1;
                } else {
                    c_ub_kin += 1;
                }
                if sub.phi_well_depth >= 0.0 {
                    c_phi_pos += 1;
                }
            }
            if sub.caustic_folded {
                c_folded += 1;
            }
            fold_area_sum += sub.folded_area_frac;
            if sub.bound_flip_count >= 1 {
                c_flip1 += 1;
            }
            if sub.bound_flip_count >= 2 {
                c_flip2 += 1;
            }
            flip_sum += sub.bound_flip_count as f64;
            if sub.r_gyr_init > 0.0 && sub.r_gyr_curr > 0.0 && tracker.a_sub[k] > 1e-8 {
                let a_gyr = a_box * (sub.r_gyr_curr / sub.r_gyr_init);
                ratio_vals.push(a_gyr / tracker.a_sub[k]);
            }
        } else if sub.has_live_virial
            && (sub.caustic_folded
                || (sub.potential_energy_spec < -1e-24
                    && sub.virial_ratio_2k_w <= 2.0
                    && sub.folded_area_frac >= 0.25))
        {
            n_nonvir_bound_folded += 1;
            w_nonvir_bound_folded += sub.w_lag;
        }
    }

    q_vals.sort_by(|a, b| a.total_cmp(b));
    ratio_vals.sort_by(|a, b| a.total_cmp(b));
    let inv_nv = if n_vir > 0 { 1.0 / (n_vir as f64) } else { 0.0 };
    let inv_nq = if !q_vals.is_empty() {
        1.0 / (q_vals.len() as f64)
    } else {
        0.0
    };

    VirialGateDiagRecord {
        step,
        t_gyr,
        z,
        a_box,
        a_eff,
        h_eff_kmsmpc,
        om_q_eff,
        om_r_eff,
        n_total,
        n_vir,
        w_vir,
        frac_vir_bound_cold: (c_cold as f64) * inv_nq,
        frac_vir_bound_eq: (c_eq as f64) * inv_nq,
        frac_vir_bound_hot: (c_hot as f64) * inv_nq,
        frac_vir_unbound_kin: (c_ub_kin as f64) * inv_nq,
        frac_vir_pos_w: (c_pos_w as f64) * inv_nq,
        frac_vir_phi_well_pos: (c_phi_pos as f64) * inv_nq,
        frac_vir_caustic_folded: (c_folded as f64) * inv_nv,
        mean_vir_folded_area: fold_area_sum * inv_nv,
        q_vir_p10: quantile_sorted(&q_vals, 0.10),
        q_vir_p25: quantile_sorted(&q_vals, 0.25),
        q_vir_p50: quantile_sorted(&q_vals, 0.50),
        q_vir_p75: quantile_sorted(&q_vals, 0.75),
        q_vir_p90: quantile_sorted(&q_vals, 0.90),
        frac_vir_flipped_ge1: (c_flip1 as f64) * inv_nv,
        frac_vir_flipped_ge2: (c_flip2 as f64) * inv_nv,
        mean_vir_flips: flip_sum * inv_nv,
        ratio_agyr_aode_p10: quantile_sorted(&ratio_vals, 0.10),
        ratio_agyr_aode_p50: quantile_sorted(&ratio_vals, 0.50),
        ratio_agyr_aode_p90: quantile_sorted(&ratio_vals, 0.90),
        n_nonvir_bound_folded,
        w_nonvir_bound_folded,
        l_tb_mpch: tracker.l_eff_weighted_mpch,
        cum_merges: tracker.cumulative_merges,
    }
}

fn export_virial_gate_diag_csv(
    path: &Path,
    rows: &[VirialGateDiagRecord],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "step,t_gyr,z,a_box,a_eff,h_eff_kmsmpc,om_q_eff,om_r_eff,n_total,n_vir,w_vir,frac_vir_bound_cold,frac_vir_bound_eq,frac_vir_bound_hot,frac_vir_unbound_kin,frac_vir_pos_w,frac_vir_phi_well_pos,frac_vir_caustic_folded,mean_vir_folded_area,q_vir_p10,q_vir_p25,q_vir_p50,q_vir_p75,q_vir_p90,frac_vir_flipped_ge1,frac_vir_flipped_ge2,mean_vir_flips,ratio_agyr_aode_p10,ratio_agyr_aode_p50,ratio_agyr_aode_p90,n_nonvir_bound_folded,w_nonvir_bound_folded,l_tb_mpch,cum_merges"
    )
    .map_err(|e| e.to_string())?;
    for r in rows {
        writeln!(
            w,
            "{},{:.6e},{:.4},{:.6e},{:.6e},{:.4},{:.5},{:.5},{},{},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.4},{:.4},{:.4},{:.4},{},{:.5},{:.4},{}",
            r.step,
            r.t_gyr,
            r.z,
            r.a_box,
            r.a_eff,
            r.h_eff_kmsmpc,
            r.om_q_eff,
            r.om_r_eff,
            r.n_total,
            r.n_vir,
            r.w_vir,
            r.frac_vir_bound_cold,
            r.frac_vir_bound_eq,
            r.frac_vir_bound_hot,
            r.frac_vir_unbound_kin,
            r.frac_vir_pos_w,
            r.frac_vir_phi_well_pos,
            r.frac_vir_caustic_folded,
            r.mean_vir_folded_area,
            r.q_vir_p10,
            r.q_vir_p25,
            r.q_vir_p50,
            r.q_vir_p75,
            r.q_vir_p90,
            r.frac_vir_flipped_ge1,
            r.frac_vir_flipped_ge2,
            r.mean_vir_flips,
            r.ratio_agyr_aode_p10,
            r.ratio_agyr_aode_p50,
            r.ratio_agyr_aode_p90,
            r.n_nonvir_bound_folded,
            r.w_nonvir_bound_folded,
            r.l_tb_mpch,
            r.cum_merges,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Advances all subdomains $\mathcal{F}_k$ in `tracker` from `tracker.prev_t_gyr` to `t_gyr`
/// via the multi-scale Vlasov-Buchert / BOB26 Raychaudhuri equation coupled to the Gauss-Stokes
/// boundary states `b_states` (when available), and evaluates BOB26 Eqs. (46, 49a-c, 67).
#[inline]
pub(crate) fn box_hubble_inv_gyr(sim: &TetPmSimulation) -> f64 {
    sim.hubble_inv_gyr()
}

#[derive(Clone, Copy)]
enum SubdomainOdeKind {
    /// Phase 1 / `Rza2` mode: analytic RZA2 backreaction with gated virial relaxation.
    Rza2WithVirialGate,
    /// Post-collapse damped Jeans-Buchert virial relaxation in `TetpmDirect` mode,
    /// anchored to live `TetPM` velocity dispersion and exact Lagrangian mass `a_const_lag`.
    DirectPostCollapseVirial { a_const_lag: f64 },
}

#[inline]
fn q_merge_memory_at(sub: &SubdomainRaychaudhuri, t: f64) -> f64 {
    if sub.q_merge_mem.abs() <= 1e-30 {
        0.0
    } else {
        let dt = (t - sub.t_merge).max(0.0);
        sub.q_merge_mem * (-dt / sub.tau_merge_mem.max(0.05)).exp()
    }
}

/// Integrates `[a_k, adot_k]` from `t_start` to `t_end` using adaptive RK45 for either
/// the RZA2+virial system or post-collapse direct virial relaxation.
#[allow(clippy::too_many_arguments)]
fn evolve_subdomain_ode(
    sub: &SubdomainRaychaudhuri,
    kind: SubdomainOdeKind,
    t_start: f64,
    t_end: f64,
    t1_gyr: f64,
    a_init: f64,
    y_init: [f64; 2],
) -> (f64, f64, f64) {
    let mut y_curr = y_init;

    let rhs = |t: f64, y: [f64; 2]| -> [f64; 2] {
        let q_mem = q_merge_memory_at(sub, t);
        match kind {
            SubdomainOdeKind::Rza2WithVirialGate => {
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
                if sub.will_collapse
                    && (t > sub.t_turn || (sub.use_live_gate && sub.s_vir_live > 1e-6))
                {
                    let u_mono = ((t - sub.t_turn) / sub.gate_w.max(0.05)).clamp(0.0, 1.0);
                    let s_mono = u_mono * u_mono * (3.0 - 2.0 * u_mono);
                    let s_vir = if sub.use_live_gate {
                        sub.s_vir_live.clamp(0.0, 1.0)
                    } else {
                        s_mono
                    };
                    // Never re-expose singular post-caustic RZA2 when live gate dips on merger heating
                    let s_rza_fade = if sub.caustic_folded {
                        1.0
                    } else {
                        s_mono.max(s_vir)
                    };
                    let a_val = y[0].max(0.5 * sub.a_vir_safe);
                    let q_macro = (1.0 - s_rza_fade) * q_rza + q_mem;
                    let p_disp_term =
                        s_vir * sub.a_const * (sub.a_vir_safe * sub.a_vir_safe) / a_val.powi(4);
                    let damping = sub.damp_coeff * s_vir * sub.omega_vir * y[1];
                    // Paper Eq. (20): RZA2 kinematical backreaction fades through S_vir;
                    // the a^-4 term is the dispersion support and the final term damps relaxation.
                    let addot = (1.0 / 3.0)
                        * (q_macro * a_val - sub.a_const / (a_val * a_val) + p_disp_term)
                        - damping;
                    [y[1], addot]
                } else {
                    let a_val = y[0].max(1e-8);
                    let addot =
                        (1.0 / 3.0) * ((q_rza + q_mem) * a_val - sub.a_const / (a_val * a_val));
                    [y[1], addot]
                }
            }
            SubdomainOdeKind::DirectPostCollapseVirial { a_const_lag } => {
                let s_gate = if sub.use_live_gate {
                    sub.s_vir_live.clamp(0.0, 1.0)
                } else {
                    let u = ((t - sub.t_gate) / sub.gate_w.max(0.05)).clamp(0.0, 1.0);
                    u * u * (3.0 - 2.0 * u)
                };
                // Ensure deeply compressed halo cores receive dispersion support immediately
                // so a_k cannot plunge below the virial floor while gate_w ramps up.
                let s_comp = if sub.a_vir_safe > 1e-8 {
                    ((0.8 * sub.a_vir_safe - y[0]) / (0.4 * sub.a_vir_safe)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let s_vir = s_gate.max(s_comp);
                let a_val = y[0].max(0.2 * sub.a_vir_safe).max(1e-6);
                let p_disp_term =
                    s_vir * a_const_lag * (sub.a_vir_safe * sub.a_vir_safe) / a_val.powi(4);
                let damping = sub.damp_coeff * s_vir * sub.omega_vir * y[1];
                let addot = (1.0 / 3.0)
                    * (-a_const_lag / (a_val * a_val) + q_mem * a_val + p_disp_term)
                    - damping;
                [y[1], addot]
            }
        }
    };

    if t_end > t_start + 1e-12 {
        let mut t_c = t_start;
        let mut h_step = ((t_end - t_start) * 0.25).max(1e-5);
        let rtol = 1e-8;
        let atol = 1e-11;
        const MAX_SUBSTEPS: usize = 4096;
        let mut n_substeps = 0usize;

        while t_c < t_end && n_substeps < MAX_SUBSTEPS {
            n_substeps += 1;
            if t_c + h_step > t_end {
                h_step = t_end - t_c;
            }
            let (y_next, err) = rkf45_step(t_c, y_curr, h_step, &rhs);
            let finite_ok = y_next[0].is_finite()
                && y_next[1].is_finite()
                && err[0].is_finite()
                && err[1].is_finite();
            if !finite_ok {
                h_step *= 0.25;
                if !h_step.is_finite() || h_step <= 1e-10 {
                    break;
                }
                continue;
            }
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

    let a_min_out = match kind {
        SubdomainOdeKind::DirectPostCollapseVirial { .. } => (0.2 * sub.a_vir_safe).max(1e-6),
        SubdomainOdeKind::Rza2WithVirialGate => 1e-8,
    };
    let a_k = y_curr[0].max(a_min_out);
    let adot_k = if y_curr[0] <= a_min_out && y_curr[1] < 0.0 {
        0.0
    } else {
        y_curr[1]
    };
    let addot_k = rhs(t_end, [a_k, adot_k])[1];
    (a_k, adot_k, addot_k)
}

/// Updates subdomain collapse triggers, live virial parameters, and dispersion tensor
/// support once per step from `b_states`, returning `use_virial_direct` flags.
fn prepare_virial_and_triggers(
    tracker: &mut DomainTracker,
    b_states: Option<&[BasinBoundaryState]>,
    t_start_step: f64,
    t_gyr: f64,
    a_box: f64,
    h_box_inv_gyr: f64,
    evolution_mode: DomainEvolutionMode,
) -> Vec<bool> {
    let nb = tracker.subdomains.len();
    let a_init = tracker.a_init;
    let a_const_lag = tracker.a_const_lag;
    let box_vol = tracker.boundary_mesh.box_size.powi(3);
    let mut use_virial_direct = vec![false; nb];

    if let Some(states) = b_states {
        let inv_a_box = 1.0 / a_box.max(1e-8);
        for (k, st) in states.iter().enumerate() {
            let v_lag = tracker.boundary_mesh.w_lagrangian[k] * box_vol;
            let was_vir = tracker.is_virialised[k];
            let sub = &mut tracker.subdomains[k];
            let sigma_v_live = (3.0 * st.pi_disp.max(0.0)).sqrt() * KMS_PER_MPCGYR * inv_a_box;

            sub.pi_trace_pec = (3.0 * st.pi_disp.max(0.0)) * inv_a_box * inv_a_box;
            sub.pi_aniso = st.pi_aniso;
            if st.potential_energy_spec.abs() > 0.0 || st.kinetic_energy_spec > 0.0 {
                sub.virial_ratio_2k_w = st.virial_ratio_2k_w;
                sub.phi_well_depth = st.phi_well_depth;
                sub.potential_energy_spec = st.potential_energy_spec;
                sub.has_live_virial = true;
                let curr_bound: i8 =
                    if st.potential_energy_spec < 0.0 && st.virial_ratio_2k_w <= 2.0 {
                        1
                    } else {
                        -1
                    };
                if sub.prev_bound_state != 0 && sub.prev_bound_state != curr_bound {
                    sub.bound_flip_count = sub.bound_flip_count.saturating_add(1);
                }
                sub.prev_bound_state = curr_bound;
            }
            sub.folded_area_frac = st.folded_area_frac;
            sub.caustic_folded = st.caustic_folded;
            if st.r_gyr_comoving > 0.0 {
                if sub.r_gyr_init <= 0.0 {
                    sub.r_gyr_init = st.r_gyr_comoving * (a_box / tracker.a_sub[k].max(1e-8));
                }
                sub.r_gyr_curr = st.r_gyr_comoving;
            }

            // In TetpmDirect, V_lag is unperturbed Lagrangian volume carrying uniform cell mass,
            // so rho_k / rho_bar = V_lag / V_k directly (without double-counting (1 - I_i)).
            let rho_ratio_live = match evolution_mode {
                DomainEvolutionMode::TetpmDirect => v_lag / st.volume.max(1e-30),
                DomainEvolutionMode::Rza2 => {
                    (1.0 - sub.inv_i).max(0.02) * (v_lag / st.volume.max(1e-30))
                }
            };

            let collapse_trigger = if evolution_mode == DomainEvolutionMode::TetpmDirect {
                let is_compressed = st.v_raw_signed < 0.5 * v_lag;
                if tracker.live_virial_gate {
                    // Require genuine post-caustic folding or virial overdensity so cold turnaround
                    // patches follow exact 3D Gauss-Stokes boundary volume until shell crossing.
                    st.caustic_folded
                        || (is_compressed
                            && (st.folded_area_frac >= 0.15
                                || rho_ratio_live >= 0.5 * DELTA_VIRIAL_EDS))
                } else {
                    let bound_and_collapsing = if sub.has_live_virial {
                        // Energy-negative criterion 2K/|W| <= 1.75 (bound even before strict 1.0)
                        // paired with overdensity backup for PM-softened inner halo cores.
                        (st.phi_well_depth < 0.0
                            && st.potential_energy_spec < 0.0
                            && st.virial_ratio_2k_w <= 1.75)
                            || rho_ratio_live >= 0.35 * DELTA_VIRIAL_EDS
                    } else {
                        rho_ratio_live >= 0.5 * DELTA_VIRIAL_EDS
                    };
                    st.caustic_folded
                        || st.v_raw_signed <= 1e-2 * v_lag
                        || (is_compressed && (bound_and_collapsing || st.folded_area_frac >= 0.25))
                }
            } else {
                false
            };
            // Allow release back to direct Stokes ONLY when live Stokes volume is positive
            // and already continuous with ODE scale factor (< 5% mismatch).
            let a_stokes_live = if st.v_raw_signed > 0.0 {
                a_box * (st.v_raw_signed / v_lag.max(1e-30)).cbrt()
            } else {
                0.0
            };
            let stokes_ode_continuous = a_stokes_live > 0.0
                && ((a_stokes_live - tracker.a_sub[k]).abs() / tracker.a_sub[k].max(1e-8)) < 0.05;

            let release_to_direct = tracker.live_virial_gate
                && evolution_mode == DomainEvolutionMode::TetpmDirect
                && was_vir
                && stokes_ode_continuous
                && !st.caustic_folded
                && st.folded_area_frac < 0.10
                && sub.has_live_virial
                && (st.potential_energy_spec >= 0.0 || st.virial_ratio_2k_w > 2.2);
            use_virial_direct[k] = (was_vir && !release_to_direct) || collapse_trigger;

            let entered_virial_now =
                evolution_mode == DomainEvolutionMode::TetpmDirect && collapse_trigger && !was_vir;

            if entered_virial_now {
                let a_k_curr = tracker.a_sub[k].max(0.5 * a_init);
                if !sub.will_collapse {
                    // Latch live collapse scale from current contraction when 3D tidal
                    // infall collapses a subdomain not flagged by isolated 1D RZA at z_start.
                    sub.a_turn = a_k_curr.max(0.6 * a_init);
                    sub.a_vir_base = (0.5 * sub.a_turn).max(0.5 * a_init);
                    sub.will_collapse = true;
                } else if a_k_curr < 0.75 * sub.a_vir_base {
                    // Anchor virial equilibrium radius to live 3D collapse scale if stale 1D
                    // RZA estimate sits above the compressed halo radius, preventing rebound spikes.
                    sub.a_turn = (1.5 * a_k_curr).max(0.6 * a_init);
                    sub.a_vir_base = a_k_curr.max(0.5 * a_init);
                }
                sub.t_gate = t_start_step;
            }

            if evolution_mode == DomainEvolutionMode::Rza2
                && !sub.will_collapse
                && tracker.adot_sub[k] < 0.0
            {
                // Catch any late dynamic turnaround in Rza2 so kinetic dispersion virialization
                // activates smoothly before the domain can reach small radii.
                sub.will_collapse = true;
                sub.t_turn = t_start_step;
                sub.t_gate = t_start_step;
                sub.a_turn = tracker.a_sub[k].max(0.6 * a_init);
                sub.a_vir_base = (0.5 * sub.a_turn).max(0.5 * a_init);
                sub.a_vir_safe = sub.a_vir_base;
                sub.omega_vir = ((2.0 * sub.a_const) / (3.0 * sub.a_vir_safe.powi(3))).sqrt();
                sub.gate_w = (0.5 / sub.omega_vir.max(0.25)).clamp(0.15, 1.2);
            }

            let update_virial = match evolution_mode {
                DomainEvolutionMode::Rza2 => sub.will_collapse && sub.l_eff_mpc > 1e-6,
                DomainEvolutionMode::TetpmDirect => {
                    (use_virial_direct[k] || (sub.will_collapse && t_gyr < sub.t_gate))
                        && sub.l_eff_mpc > 1e-6
                }
            };

            if update_virial {
                let a_const_eff = match evolution_mode {
                    DomainEvolutionMode::TetpmDirect => a_const_lag,
                    DomainEvolutionMode::Rza2 => sub.a_const,
                };
                if sub.has_live_virial {
                    // Stage 4 physical virial equilibrium (shared by TetpmDirect and Rza2):
                    // Combine live Clausius virial ratio (2K/|W|) with triaxial dispersion isotropy
                    // f_iso = 1 - beta_aniso^2 / 3 (in [2/3, 1]).
                    let q_max = tracker.virial_q_max.max(0.25);
                    let q_vir = st.virial_ratio_2k_w.clamp(0.25, q_max);
                    let f_iso = (1.0 - (st.pi_aniso * st.pi_aniso) / 3.0).clamp(2.0 / 3.0, 1.0);
                    // Paper Eq. (19): a_vir = (1/2) a_turn (1/2 + q_vir/2) f_iso.
                    // `a_vir_base` is an isolated-collapse fallback, not the live turnaround scale.
                    let a_vir = if (q_max - 2.0).abs() <= 1e-12 {
                        live_virial_scale_from_eq19(sub.a_turn, q_vir, f_iso)
                    } else {
                        0.5 * sub.a_turn * (0.5 + 0.5 * q_vir) * f_iso
                    };
                    sub.a_vir_safe =
                        a_vir.clamp(0.35 * a_init, 1.25 * sub.a_turn.max(sub.a_vir_base * 1.5));
                    sub.omega_vir = ((2.0 * a_const_eff) / (3.0 * sub.a_vir_safe.powi(3))).sqrt();
                } else {
                    let h_local = h_box_inv_gyr * KMS_PER_MPCGYR;
                    let v_hubble = h_local * a_box * sub.l_eff_mpc;
                    let boost =
                        (1.0 + 0.04 * (sigma_v_live / v_hubble.max(5.0)).powi(2)).clamp(1.0, 1.15);
                    let a_vir = sub.a_vir_base * boost;
                    sub.a_vir_safe = a_vir
                        .min(0.85 * sub.a_turn.max(a_vir * 1.2))
                        .max(0.5 * a_init);
                    sub.omega_vir = ((2.0 * a_const_eff) / (3.0 * sub.a_vir_safe.powi(3))).sqrt();
                }

                if entered_virial_now {
                    sub.gate_w = (0.5 / sub.omega_vir.max(0.25)).clamp(0.15, 1.2);
                }
            }

            sub.damp_coeff = tracker.virial_damp_coeff;

            // State-modulated reversible virial gate relaxation when live_virial_gate is active:
            if tracker.live_virial_gate {
                sub.use_live_gate = true;
                let dt_step = (t_gyr - t_start_step).max(0.0);
                let tau_dyn = (1.0 / sub.omega_vir.max(0.25)).clamp(0.15, 1.5);
                let is_bound_live =
                    sub.has_live_virial && st.potential_energy_spec < 0.0 && st.virial_ratio_2k_w <= 2.0;
                let is_folded_live = st.caustic_folded || st.folded_area_frac >= 0.25;
                let past_turn = match evolution_mode {
                    DomainEvolutionMode::Rza2 => sub.will_collapse && t_gyr > sub.t_turn,
                    DomainEvolutionMode::TetpmDirect => use_virial_direct[k],
                };
                let is_compressed_core = tracker.a_sub[k] <= 0.85 * sub.a_vir_safe;
                let s_target = if !past_turn {
                    0.0
                } else if is_bound_live || is_folded_live || is_compressed_core {
                    // Keep kinetic dispersion support active for bound, caustic-folded, or already-compressed
                    // halo cores so tidal W > 0 perturbations cannot collapse the ODE down to the 1e-8 floor.
                    1.0
                } else {
                    0.0
                };
                if dt_step > 0.0 {
                    let alpha = 1.0 - (-dt_step / tau_dyn).exp();
                    sub.s_vir_live = (sub.s_vir_live + (s_target - sub.s_vir_live) * alpha).clamp(0.0, 1.0);
                }
            }
        }
    }

    use_virial_direct
}

/// Live virial radius from the paper's Eq. (19), with the bounded observables used there.
#[inline]
fn live_virial_scale_from_eq19(a_turn: f64, q_vir: f64, f_iso: f64) -> f64 {
    let q_vir = q_vir.clamp(0.25, 2.0);
    let f_iso = f_iso.clamp(2.0 / 3.0, 1.0);
    0.5 * a_turn * (0.5 + 0.5 * q_vir) * f_iso
}

/// Integrates all subdomain states `(a_k, adot_k, addot_k, q_k_eff, r_curv_k, is_vir)` in parallel
/// without mutating `tracker`, so predictor-corrector backreaction steps share the exact kinematics.
#[allow(clippy::too_many_arguments)]
fn integrate_subdomain_states(
    tracker: &DomainTracker,
    b_states: Option<&[BasinBoundaryState]>,
    use_virial_direct: &[bool],
    t_start_step: f64,
    t_gyr: f64,
    a_box: f64,
    h_box_inv_gyr: f64,
    evolution_mode: DomainEvolutionMode,
) -> Vec<(f64, f64, f64, f64, f64, bool)> {
    let nb = tracker.subdomains.len();
    let t1_gyr = tracker.t1_gyr;
    let a_init = tracker.a_init;
    let a_const_lag = tracker.a_const_lag;
    let box_vol = tracker.boundary_mesh.box_size.powi(3);
    let sub_ref = &tracker.subdomains;
    let w_lag_ref = &tracker.boundary_mesh.w_lagrangian;
    let a_sub_ref = &tracker.a_sub;
    let adot_sub_ref = &tracker.adot_sub;

    (0..nb)
        .into_par_iter()
        .map(|k| {
            let sub = &sub_ref[k];
            if evolution_mode == DomainEvolutionMode::TetpmDirect {
                if let Some(states) = b_states {
                    let st = &states[k];
                    if use_virial_direct[k] {
                        let (a_k, adot_k, addot_k) = evolve_subdomain_ode(
                            sub,
                            SubdomainOdeKind::DirectPostCollapseVirial { a_const_lag },
                            t_start_step,
                            t_gyr,
                            t1_gyr,
                            a_init,
                            [a_sub_ref[k], adot_sub_ref[k]],
                        );
                        let h_k = adot_k / a_k;
                        let q_k_eff = 3.0 * (addot_k / a_k) + a_const_lag / (a_k * a_k * a_k);
                        let r_curv_k =
                            4.0 * a_const_lag / (a_k * a_k * a_k) - 6.0 * h_k * h_k - q_k_eff;
                        return (a_k, adot_k, addot_k, q_k_eff, r_curv_k, true);
                    }

                    // Direct Gauss-Stokes measurement on evolving TetPM subdomain boundaries:
                    //   a_k = a_box * (V_k / V_lag)^(1/3),  H_k = H_box + <I_pec>_k / 3
                    // With a_k normalized to unperturbed V_lag carrying uniform Lagrangian mass,
                    // 4*pi*G*<rho>_k = a_const_lag / a_k^3 cleanly without double-counting (1 - I_i).
                    let v_lag = w_lag_ref[k] * box_vol;
                    let a_k = (a_box * (st.volume / v_lag.max(1e-30)).cbrt()).max(0.5 * a_init);
                    let h_k = h_box_inv_gyr + st.i_av / 3.0;
                    let adot_k = a_k * h_k;
                    let q_k_eff = st.q_kin;
                    let addot_k = (1.0 / 3.0) * (q_k_eff * a_k - a_const_lag / (a_k * a_k));
                    let r_curv_k =
                        4.0 * a_const_lag / (a_k * a_k * a_k) - 6.0 * h_k * h_k - q_k_eff;
                    return (a_k, adot_k, addot_k, q_k_eff, r_curv_k, false);
                }
            }

            let (a_k, adot_k, addot_k) = evolve_subdomain_ode(
                sub,
                SubdomainOdeKind::Rza2WithVirialGate,
                t_start_step,
                t_gyr,
                t1_gyr,
                a_init,
                [a_sub_ref[k], adot_sub_ref[k]],
            );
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
        .collect()
}

struct Bob26Aggregate {
    a_eff: f64,
    h_eff_inv_gyr: f64,
    q_eff: f64,
    q_total_box: f64,
    om_m_eff: f64,
    om_r_eff: f64,
    om_q_eff: f64,
    f_void: f64,
    sigma_h_kms: f64,
    a_void: f64,
    h_void_inv_gyr: f64,
    q_void_gyr2: f64,
    om_r_void: f64,
    a_halo: f64,
    h_halo_inv_gyr: f64,
    q_halo_gyr2: f64,
    om_r_halo: f64,
    q_biscale_gyr2: f64,
    sigma_q_sub_gyr2: f64,
    sigma_om_r_sub: f64,
    v_tot: f64,
}

/// Evaluates BOB26 global & biscale averages (Eqs. 46, 49a-c, 55, 67) from evolved subdomain states.
fn aggregate_bob26_domains(
    subdomains: &[SubdomainRaychaudhuri],
    gm_const: f64,
    evolved: &[(f64, f64, f64, f64, f64, bool)],
) -> Bob26Aggregate {
    let mut v_tot = 0.0_f64;
    let mut v_dot = 0.0_f64;
    let mut v_ddot = 0.0_f64;
    let mut v_void = 0.0_f64;
    let mut v_dot_void = 0.0_f64;
    let mut w_void_sum = 0.0_f64;
    let mut v_halo = 0.0_f64;
    let mut v_dot_halo = 0.0_f64;
    let mut w_halo_sum = 0.0_f64;

    for (k, &(a_k, adot_k, addot_k, _, _, _)) in evolved.iter().enumerate() {
        let sub = &subdomains[k];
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
        }
    }

    // BOB26 Eq. (49c), paper Eq. (21): a_D(t) = (sum_k w_k a_k^3(t))^(1/3).
    // The evolving volume fractions are lambda_k = w_k a_k^3 / sum_j(w_j a_j^3).
    let a_eff = v_tot.cbrt();
    // BOB26 Eq. (49b): H_D(t) = sum_k lambda_k(t) H_k(t) = V_dot / (3 V_tot)
    let h_eff_inv_gyr = (v_dot / (3.0 * v_tot.max(1e-30))).max(1e-8);
    let adot_eff = a_eff * h_eff_inv_gyr;
    let addot_eff = (v_ddot - 6.0 * a_eff * adot_eff * adot_eff) / (3.0 * a_eff * a_eff).max(1e-30);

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

    for (k, &(a_k, adot_k, _, q_k, r_k, _)) in evolved.iter().enumerate() {
        let sub = &subdomains[k];
        let w = sub.w_lag;
        let w_a3 = w * a_k * a_k * a_k;
        let lambda_k = w_a3 / v_tot.max(1e-30);
        let h_k = adot_k / a_k;
        let diff_h = h_k - h_eff_inv_gyr;

        sigma_h_sq += lambda_k * diff_h * diff_h;
        q_internal_sum += lambda_k * q_k;
        r_curv_total += lambda_k * r_k;
        let om_r_k = -r_k * inv_6_heff_sq;

        q_mean_sub += lambda_k * q_k;
        om_r_mean_sub += lambda_k * om_r_k;

        if sub.inv_i > 0.0 {
            if v_void > 0.0 {
                let lambda_void_k = w_a3 / v_void;
                let diff_h_void = h_k - h_void_inv_gyr;
                sigma_h_void_sq += lambda_void_k * diff_h_void * diff_h_void;
                q_void_internal += lambda_void_k * q_k;
                r_void_total += lambda_void_k * r_k;
            }
        } else if v_halo > 0.0 {
            let lambda_halo_k = w_a3 / v_halo;
            let diff_h_halo = h_k - h_halo_inv_gyr;
            sigma_h_halo_sq += lambda_halo_k * diff_h_halo * diff_h_halo;
            q_halo_internal += lambda_halo_k * q_k;
            r_halo_total += lambda_halo_k * r_k;
        }
    }

    let q_total_box = q_internal_sum + 6.0 * sigma_h_sq;
    let sigma_h_kms = sigma_h_sq.sqrt() * KMS_PER_MPCGYR;

    let om_m_eff = gm_const / (adot_eff * adot_eff * a_eff).max(1e-30);
    let om_q_eff = -q_total_box * inv_6_heff_sq;
    let om_r_eff = -r_curv_total * inv_6_heff_sq;
    let q_eff = -(addot_eff / a_eff) / (h_eff_inv_gyr * h_eff_inv_gyr).max(1e-30);
    let f_void = (v_void / v_tot.max(1e-30)).clamp(0.0, 1.0);

    let q_void_gyr2 = q_void_internal + 6.0 * sigma_h_void_sq;
    let om_r_void = -r_void_total / (6.0 * h_void_inv_gyr * h_void_inv_gyr).max(1e-30);

    let q_halo_gyr2 = q_halo_internal + 6.0 * sigma_h_halo_sq;
    let om_r_halo = -r_halo_total / (6.0 * h_halo_inv_gyr * h_halo_inv_gyr).max(1e-30);

    let lambda_void = f_void;
    let lambda_halo = 1.0 - lambda_void;
    let q_biscale_gyr2 = lambda_void * q_void_gyr2
        + lambda_halo * q_halo_gyr2
        + 6.0 * lambda_void * lambda_halo * (h_void_inv_gyr - h_halo_inv_gyr).powi(2);

    let mut var_q_sub = 0.0_f64;
    let mut var_om_r_sub = 0.0_f64;
    for (k, &(a_k, _, _, q_k, r_k, _)) in evolved.iter().enumerate() {
        let w = subdomains[k].w_lag;
        let lambda_k = (w * a_k * a_k * a_k) / v_tot.max(1e-30);
        let dq = q_k - q_mean_sub;
        let dom = (-r_k * inv_6_heff_sq) - om_r_mean_sub;
        var_q_sub += lambda_k * dq * dq;
        var_om_r_sub += lambda_k * dom * dom;
    }

    Bob26Aggregate {
        a_eff,
        h_eff_inv_gyr,
        q_eff,
        q_total_box,
        om_m_eff,
        om_r_eff,
        om_q_eff,
        f_void,
        sigma_h_kms,
        a_void,
        h_void_inv_gyr,
        q_void_gyr2,
        om_r_void,
        a_halo,
        h_halo_inv_gyr,
        q_halo_gyr2,
        om_r_halo,
        q_biscale_gyr2,
        sigma_q_sub_gyr2: var_q_sub.max(0.0).sqrt(),
        sigma_om_r_sub: var_om_r_sub.max(0.0).sqrt(),
        v_tot,
    }
}

/// Pure predictor helper: computes `q_total` or `q_biscale` from pre-prepared triggers and
/// current `h_box_inv_gyr` without committing `tracker` state or history.
#[allow(clippy::too_many_arguments)]
fn preview_backreaction_q_from_prepared(
    tracker: &DomainTracker,
    b_states: Option<&[BasinBoundaryState]>,
    use_virial_direct: &[bool],
    t_start_step: f64,
    t_gyr: f64,
    a_box: f64,
    h_box_inv_gyr: f64,
    evolution_mode: DomainEvolutionMode,
    estimator: BackreactionEstimator,
) -> f64 {
    let evolved = integrate_subdomain_states(
        tracker,
        b_states,
        use_virial_direct,
        t_start_step,
        t_gyr,
        a_box,
        h_box_inv_gyr,
        evolution_mode,
    );
    let gm_const_eff = if evolution_mode == DomainEvolutionMode::TetpmDirect && b_states.is_some() {
        tracker.gm_const_lag
    } else {
        tracker.gm_const
    };
    let agg = aggregate_bob26_domains(&tracker.subdomains, gm_const_eff, &evolved);
    match estimator {
        BackreactionEstimator::Total => agg.q_total_box,
        BackreactionEstimator::Biscale => agg.q_biscale_gyr2,
    }
}

/// Commits pre-prepared subdomain kinematics and BOB26 history record to `tracker`.
#[allow(clippy::too_many_arguments)]
fn commit_tracker_step(
    tracker: &mut DomainTracker,
    b_states: Option<&[BasinBoundaryState]>,
    use_virial_direct: &[bool],
    phase: &'static str,
    step: usize,
    t_start_step: f64,
    t_gyr: f64,
    z_curr: f64,
    a_eds: f64,
    a_box: f64,
    h_box_inv_gyr: f64,
    evolution_mode: DomainEvolutionMode,
    max_v_kms: f64,
    apsd_refined_tets: usize,
    apsd_sub_tets: usize,
    inverted_tets: usize,
) {
    tracker.prev_t_gyr = t_gyr;
    let evolved = integrate_subdomain_states(
        tracker,
        b_states,
        use_virial_direct,
        t_start_step,
        t_gyr,
        a_box,
        h_box_inv_gyr,
        evolution_mode,
    );
    let use_direct_lag = evolution_mode == DomainEvolutionMode::TetpmDirect && b_states.is_some();
    let gm_const_eff = if use_direct_lag {
        tracker.gm_const_lag
    } else {
        tracker.gm_const
    };
    let agg = aggregate_bob26_domains(&tracker.subdomains, gm_const_eff, &evolved);
    let inv_6_heff_sq = 1.0 / (6.0 * agg.h_eff_inv_gyr * agg.h_eff_inv_gyr).max(1e-30);
    let box_vol = tracker.boundary_mesh.box_size.powi(3);

    for (k, &(a_k, adot_k, addot_k, q_k, r_k, is_vir)) in evolved.iter().enumerate() {
        let sub = &tracker.subdomains[k];
        if sub.inv_i <= 0.0 {
            let v_com_k = sub.w_lag * box_vol * (a_k / a_box.max(1e-8)).powi(3);
            tracker.min_vol_halo[k] = tracker.min_vol_halo[k].min(v_com_k);
        }
        tracker.a_sub[k] = a_k;
        tracker.adot_sub[k] = adot_k;
        tracker.addot_sub[k] = addot_k;
        tracker.h_sub_kmsmpc[k] = (adot_k / a_k) * KMS_PER_MPCGYR;
        tracker.q_sub_gyr2[k] = q_k;
        tracker.r_curv_sub_gyr2[k] = r_k;
        tracker.omega_r_sub[k] = -r_k * inv_6_heff_sq;
        tracker.rho_ratio_sub[k] = if use_direct_lag {
            (a_box / a_k).powi(3)
        } else {
            (1.0 - sub.inv_i).max(0.02) * (a_box / a_k).powi(3)
        };
        tracker.is_virialised[k] = is_vir;
    }
    let _ = agg.v_tot;

    tracker.a_d_curr = agg.a_eff;
    tracker.h_d_prev_inv_gyr = agg.h_eff_inv_gyr;

    tracker.history.push(HybridStepRecord {
        phase,
        step,
        t_gyr,
        z: z_curr,
        a_eds,
        a_box,
        a_eff: agg.a_eff,
        h_eff_kmsmpc: agg.h_eff_inv_gyr * KMS_PER_MPCGYR,
        q_eff: agg.q_eff,
        q_total_gyr2: agg.q_total_box,
        om_m_eff: agg.om_m_eff,
        om_r_eff: agg.om_r_eff,
        om_q_eff: agg.om_q_eff,
        f_void: agg.f_void,
        sigma_h_kmsmpc: agg.sigma_h_kms,
        max_v_kms,
        apsd_refined_tets,
        apsd_sub_tets,
        inverted_tets,
        a_void: agg.a_void,
        h_void_kmsmpc: agg.h_void_inv_gyr * KMS_PER_MPCGYR,
        q_void_gyr2: agg.q_void_gyr2,
        om_r_void: agg.om_r_void,
        a_halo: agg.a_halo,
        h_halo_kmsmpc: agg.h_halo_inv_gyr * KMS_PER_MPCGYR,
        q_halo_gyr2: agg.q_halo_gyr2,
        om_r_halo: agg.om_r_halo,
        q_biscale_gyr2: agg.q_biscale_gyr2,
        sigma_q_sub_gyr2: agg.sigma_q_sub_gyr2,
        sigma_om_r_sub: agg.sigma_om_r_sub,
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_tracker_to_time(
    tracker: &mut DomainTracker,
    b_states: Option<&[BasinBoundaryState]>,
    phase: &'static str,
    step: usize,
    t_gyr: f64,
    z_curr: f64,
    a_eds: f64,
    a_box: f64,
    h_box_inv_gyr: f64,
    evolution_mode: DomainEvolutionMode,
    max_v_kms: f64,
    apsd_refined_tets: usize,
    apsd_sub_tets: usize,
    inverted_tets: usize,
) {
    let t_start_step = tracker.prev_t_gyr;
    let use_virial_direct = prepare_virial_and_triggers(
        tracker,
        b_states,
        t_start_step,
        t_gyr,
        a_box,
        h_box_inv_gyr,
        evolution_mode,
    );
    commit_tracker_step(
        tracker,
        b_states,
        &use_virial_direct,
        phase,
        step,
        t_start_step,
        t_gyr,
        z_curr,
        a_eds,
        a_box,
        h_box_inv_gyr,
        evolution_mode,
        max_v_kms,
        apsd_refined_tets,
        apsd_sub_tets,
        inverted_tets,
    );
}

#[inline]
fn extract_backreaction_q(rec: &HybridStepRecord, estimator: BackreactionEstimator) -> f64 {
    match estimator {
        BackreactionEstimator::Total => rec.q_total_gyr2,
        BackreactionEstimator::Biscale => rec.q_biscale_gyr2,
    }
}

/// Resolves active CLD divisions and whether TWD watershed tracking is enabled.
///
/// In `Backreaction` mode, defaults to running ONLY the selected `--backreaction-source`
/// partition (`Twd` -> no CLDs, `Cld(d)` -> `[d]` without TWD) unless explicit CLD divisions
/// are provided via `--domains`.
pub fn resolve_active_partitions(
    requested_domains: &[usize],
    cosmology_mode: CosmologyMode,
    backreaction_source: BackreactionSource,
) -> (Vec<usize>, bool) {
    if cosmology_mode == CosmologyMode::FlatLcdm {
        return (requested_domains.to_vec(), true);
    }
    if cosmology_mode != CosmologyMode::Backreaction {
        let partitions = if requested_domains.is_empty() {
            vec![8]
        } else {
            requested_domains.to_vec()
        };
        return (partitions, true);
    }

    match backreaction_source {
        BackreactionSource::Twd => (requested_domains.to_vec(), true),
        BackreactionSource::Cld(d_src) => {
            let mut partitions = requested_domains.to_vec();
            if !partitions.contains(&d_src) {
                partitions.push(d_src);
            }
            (partitions, false)
        }
    }
}

fn select_source_tracker<'a>(
    trackers: &'a [DomainTracker],
    ws_tracker: Option<&'a DomainTracker>,
    cosmology_mode: CosmologyMode,
    backreaction_source: BackreactionSource,
) -> Option<&'a DomainTracker> {
    if cosmology_mode == CosmologyMode::Backreaction {
        match backreaction_source {
            BackreactionSource::Twd => ws_tracker,
            BackreactionSource::Cld(d) => trackers.iter().find(|t| t.d_size == d),
        }
    } else {
        ws_tracker
            .or_else(|| trackers.iter().find(|t| t.d_size == 8))
            .or_else(|| trackers.first())
    }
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
        ZSwitchSpec::Manual(z_switch),
        n_steps_nbody,
        custom_box_size,
        apsd,
        domain_partitions,
        HybridSnapConfig::default(),
    )
}

/// Executes the full Hybrid TB-VQZA -> TetPM simulation pipeline with HDF5 snapshots and checkpoint/restart.
pub fn run_hybrid_simulation_with_snapshots(
    ic_dir: &Path,
    out_dir: &Path,
    tag: &str,
    z_switch_spec: ZSwitchSpec,
    n_steps_nbody: usize,
    custom_box_size: Option<f64>,
    apsd: ApsdConfig,
    domain_partitions: &[usize],
    snap_cfg: HybridSnapConfig,
) -> Result<Vec<HybridStepRecord>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("Failed to create output directory: {}", e))?;

    let (partitions, enable_twd) = resolve_active_partitions(
        domain_partitions,
        snap_cfg.cosmology_mode,
        snap_cfg.backreaction_source,
    );

    let t_start_total = Instant::now();
    println!("===================================================================");
    println!(" Hybrid TB-VQZA (RZA2 -> TetPM) N-body Simulation Pipeline         ");
    println!(" Coupling: Analytic RZA2 + TetPM APSD + Gauss-Stokes Boundary Mesh ");
    println!(" IC Dir: {:?} | Tag: {}", ic_dir, tag);
    match z_switch_spec {
        ZSwitchSpec::Auto => {
            println!(" Handover Redshift z_switch: AUTO (pre-caustic Zel'dovich detection)");
        }
        ZSwitchSpec::Manual(z) => {
            println!(
                " Handover Redshift z_switch: {:.2} (a_switch = {:.4}, manual)",
                z,
                1.0 / (1.0 + z)
            );
        }
    }
    println!(
        " N-body Steps: {} | CLD Partitions: {:?} | TWD: {}",
        n_steps_nbody,
        partitions,
        if enable_twd { "ENABLED" } else { "DISABLED" }
    );
    println!(
        " Background Cosmology: {:?} | Phase-2 Domain Evolution: {:?}",
        snap_cfg.cosmology_mode, snap_cfg.evolution_mode
    );
    if snap_cfg.cosmology_mode == CosmologyMode::Backreaction {
        println!(
            " Backreaction Coupling: source = {} | estimator = {:?}",
            snap_cfg.backreaction_source, snap_cfg.backreaction_estimator
        );
    }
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

    let (z_switch, a_switch) = match z_switch_spec {
        ZSwitchSpec::Manual(z) => {
            let a_sw = 1.0 / (1.0 + z);
            if a_sw <= a_start {
                return Err(format!(
                    "Invalid z_switch: a_switch ({:.4}) must be > a_start ({:.4}, z_start = {:.1})",
                    a_sw, a_start, z_start
                ));
            }
            (z, a_sw)
        }
        ZSwitchSpec::Auto => {
            let est = sheet.predict_analytic_shell_crossing(a_start);
            let total_tets = n_grid * n_grid * n_grid * 6;
            match (est.first_caustic_a, est.first_caustic_z) {
                (Some(ac), Some(zc)) => {
                    println!(
                        "  [AUTO HANDOVER] Scanned {} Kuhn tets: min J(z_start={:.1}) = {:.4} (inv_start = {}), first caustic at z = {:.2} (a = {:.4}), z=0 crossed = {:.2}%",
                        total_tets,
                        z_start,
                        est.min_jacobian_at_start,
                        est.inverted_at_start,
                        zc,
                        ac,
                        100.0 * est.shell_crossed_frac_z0
                    );
                }
                _ => {
                    println!(
                        "  [AUTO HANDOVER] Scanned {} Kuhn tets: min J(z_start={:.1}) = {:.4}, no analytic Zel'dovich caustic before z = 0",
                        total_tets, z_start, est.min_jacobian_at_start
                    );
                }
            }
            println!(
                "  [AUTO HANDOVER] Selected pre-caustic handover z_switch = {:.2} (a_switch = {:.4})",
                est.recommended_z_switch, est.recommended_a_switch
            );
            (est.recommended_z_switch, est.recommended_a_switch)
        }
    };
    for &d in &partitions {
        if d == 0 || n_grid % d != 0 {
            return Err(format!(
                "Grid resolution {} is not divisible by domain scale {}",
                n_grid, d
            ));
        }
    }

    // Build initial deformations & Lagrangian boundary meshes for cubic partitions + optional 3D watershed
    // For FlatLcdm (omega_m0 < 1), high-z matter Hubble normalization is H0 * sqrt(omega_m0) (identical to H0 when omega_m0 == 1)
    let h0_matter_kmsmpc = if snap_cfg.cosmology_mode == CosmologyMode::FlatLcdm {
        hdr.h0 * hdr.omegam.clamp(1e-6, 1.0).sqrt()
    } else {
        hdr.h0
    };
    let h0_matter_inv_gyr = h0_matter_kmsmpc * COSM_H_0_INV_GYR;
    let unit_scale_init = hdr.astart.sqrt() / h0_matter_kmsmpc;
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
                h0_matter_inv_gyr,
                box_size,
            );
            println!(
                "  Initialized CLD tracker {:>9}: {:6} domains | L_D = {:6.2} Mpc/h_eff",
                tr.label, nb, tr.l_eff_weighted_mpch
            );
            tr
        })
        .collect();

    let (ws_part, mut ws_tracker) = if enable_twd {
        if snap_cfg.twd_smooth_mpc > 0.0 {
            println!(
                "  [TWD TOPOLOGICAL PARTITION] Gaussian filter R_G = {:.4} Mpc ({:.4} Mpc/h_eff) applied EXCLUSIVELY to watershed basin topology (both 3D TetPM N-body ICs and RZA2 basin invariants remain 100% unsmoothed)",
                snap_cfg.twd_smooth_mpc,
                snap_cfg.twd_smooth_mpc * H_EFF_REF
            );
        }
        let min_cells = snap_cfg.twd_min_cells_override.unwrap_or_else(|| {
            twd_min_cells_from_physical_scale(box_size, n_grid, snap_cfg.twd_min_scale_mpc)
        });
        let ws_p = compute_watershed_partition_rg_topology_raw_invariants(
            &sheet,
            unit_scale_init,
            snap_cfg.twd_smooth_mpc,
            min_cells,
        );
        let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_p);
        let ws_inputs: Vec<DomainInput> = ws_p
            .basins
            .iter()
            .map(|b| DomainInput {
                w_lagrangian: b.w_lagrangian,
                i_av: b.i_av,
                ii_av: b.ii_av,
                iii_av: b.iii_av,
                sigma_v_kms: b.sigma_v,
                l_eff_mpc: b.l_eff_mpch / H_EFF_REF,
            })
            .collect();
        let ws_tr = DomainTracker::new(
            "watershed".to_string(),
            0,
            ws_bmesh,
            &ws_inputs,
            a_start,
            h0_matter_inv_gyr,
            box_size,
        );
        let (void_w_sum, void_l_sum, halo_w_sum, halo_l_sum) = ws_p.basins.iter().fold(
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
            "  Initialized TWD tracker {:>9}: {:6} basins  | L_TB = {:6.2} Mpc/h_eff (void: {:.2}, halo: {:.2} Mpc/h_eff, min_L={:.2} Mpc -> min_cells={})",
            ws_tr.label,
            ws_p.basins.len(),
            ws_tr.l_eff_weighted_mpch,
            mean_void_scale,
            mean_halo_scale,
            snap_cfg.twd_min_scale_mpc,
            min_cells
        );
        let keep_ws_part = !snap_cfg.z_snap_targets.is_empty()
            || snap_cfg.z_snap_interval > 0
            || snap_cfg.morph_slice_interval > 0;
        let ws_part_ret = if keep_ws_part { Some(ws_p) } else { None };
        (ws_part_ret, Some(ws_tr))
    } else {
        println!(
            "  Skipped TWD tracker (Backreaction source: {})",
            snap_cfg.backreaction_source
        );
        (None, None)
    };

    // Track which target redshifts in `--z-snap` have already been saved
    let mut z_snap_done = vec![false; snap_cfg.z_snap_targets.len()];

    let (mut sim, mut first_sc, start_step) = if let Some(ref ckpt_path) = snap_cfg.restart_from {
        // Free initial PhaseSpaceSheet (72 B/cell = 9.7 GiB at 512^3) before loading HDF5 snapshot!
        drop(sheet);
        println!(
            "\n[RESTART] Restoring simulation state and BOB26 trackers from {:?}...",
            ckpt_path
        );
        let mut loaded = crate::snapshot::load_hdf5_snapshot(
            ckpt_path,
            Some(&mut trackers),
            ws_tracker.as_mut(),
        )?;
        if apsd.enabled {
            println!(
                "  [RESTART NOTICE] Applying CLI APSD configuration over checkpoint: thresh = {:.2}, depth = {}",
                apsd.edge_threshold, apsd.max_depth
            );
            loaded.sim.apsd = apsd;
        }
        if loaded.sim.cosmology_mode != snap_cfg.cosmology_mode {
            println!(
                "  [RESTART NOTICE] Preserving checkpoint cosmology {:?} (CLI configured {:?})",
                loaded.sim.cosmology_mode, snap_cfg.cosmology_mode
            );
        }
        if loaded.sim.cosmology_mode == CosmologyMode::Backreaction
            && snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect
        {
            if let Some(src_tracker) = select_source_tracker(
                &trackers,
                ws_tracker.as_ref(),
                loaded.sim.cosmology_mode,
                snap_cfg.backreaction_source,
            ) {
                loaded.sim.update_local_curvature_fields(
                    &src_tracker.boundary_mesh.vertex_basin_id,
                    &src_tracker.a_sub,
                    &src_tracker.r_curv_sub_gyr2,
                );
                loaded.sim.recompute_forces();
            }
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
        let eval_bg_t_and_h = |a_val: f64| -> (f64, f64) {
            if snap_cfg.cosmology_mode == CosmologyMode::FlatLcdm
                && hdr.omegam > 1e-6
                && hdr.omegam < 1.0 - 1e-6
            {
                let om_m = hdr.omegam;
                let om_l = 1.0 - om_m;
                let t_g = (2.0 / (3.0 * h0_inv_gyr * om_l.sqrt()))
                    * ((om_l / om_m).sqrt() * a_val.powf(1.5)).asinh();
                let h_g = h0_inv_gyr * (om_m / a_val.powi(3) + om_l).sqrt();
                (t_g, h_g.max(1e-6))
            } else {
                let t_g = (2.0 / (3.0 * h0_inv_gyr)) * a_val.powf(1.5);
                let h_g = (h0_inv_gyr / a_val.powf(1.5)).max(1e-6);
                (t_g, h_g)
            }
        };
        let (t_switch_gyr, _) = eval_bg_t_and_h(a_switch);
        let n_analytic_samples = 6;
        let n_total_sheet = n_grid * n_grid * n_grid;
        let dx_sheet = box_size / (n_grid as f64);
        let mut phase1_pos = if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect {
            vec![[0.0_f64; 3]; n_total_sheet]
        } else {
            Vec::new()
        };
        let mut phase1_vel = if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect {
            vec![[0.0_f64; 3]; n_total_sheet]
        } else {
            Vec::new()
        };

        for i in 0..=n_analytic_samples {
            let frac = (i as f64) / (n_analytic_samples as f64);
            let a_curr = a_start + frac * (a_switch - a_start);
            let z_curr = (1.0 / a_curr) - 1.0;
            let (t_curr_gyr, h_curr_inv_gyr) = eval_bg_t_and_h(a_curr);

            let max_v_kms_curr = if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect {
                let f_grow = a_curr / a_start;
                let v_grow = (a_curr / a_start).sqrt();
                let u_scale_curr = a_curr / KMS_PER_MPCGYR;
                let mut max_v2 = 0.0_f64;
                for ix in 0..n_grid {
                    let qx = (ix as f64) * dx_sheet;
                    for iy in 0..n_grid {
                        let qy = (iy as f64) * dx_sheet;
                        for iz in 0..n_grid {
                            let qz = (iz as f64) * dx_sheet;
                            let idx = sheet.idx(ix, iy, iz);
                            phase1_pos[idx] = [
                                (qx + f_grow * sheet.psi_x[idx]).rem_euclid(box_size),
                                (qy + f_grow * sheet.psi_y[idx]).rem_euclid(box_size),
                                (qz + f_grow * sheet.psi_z[idx]).rem_euclid(box_size),
                            ];
                            let vx_p = sheet.vx[idx] * v_grow;
                            let vy_p = sheet.vy[idx] * v_grow;
                            let vz_p = sheet.vz[idx] * v_grow;
                            let v2 = vx_p * vx_p + vy_p * vy_p + vz_p * vz_p;
                            if v2 > max_v2 {
                                max_v2 = v2;
                            }
                            phase1_vel[idx] = [
                                vx_p * u_scale_curr,
                                vy_p * u_scale_curr,
                                vz_p * u_scale_curr,
                            ];
                        }
                    }
                }
                max_v2.sqrt()
            } else {
                0.0
            };

            for tracker in &mut trackers {
                let b_states_opt = if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect {
                    Some(tracker.boundary_mesh.evaluate_basins_tetpm(
                        &phase1_pos,
                        &phase1_vel,
                        a_curr,
                    ))
                } else {
                    None
                };
                advance_tracker_to_time(
                    tracker,
                    b_states_opt.as_deref(),
                    "Phase1_AnalyticRZA",
                    0,
                    t_curr_gyr,
                    z_curr,
                    a_curr,
                    a_curr,
                    h_curr_inv_gyr,
                    snap_cfg.evolution_mode,
                    max_v_kms_curr,
                    0,
                    0,
                    0,
                );
            }
            if let Some(ref mut ws) = ws_tracker {
                let ws_b_states_opt = if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect
                {
                    Some(
                        ws.boundary_mesh
                            .evaluate_basins_tetpm(&phase1_pos, &phase1_vel, a_curr),
                    )
                } else {
                    None
                };
                advance_tracker_to_time(
                    ws,
                    ws_b_states_opt.as_deref(),
                    "Phase1_AnalyticRZA",
                    0,
                    t_curr_gyr,
                    z_curr,
                    a_curr,
                    a_curr,
                    h_curr_inv_gyr,
                    snap_cfg.evolution_mode,
                    max_v_kms_curr,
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
        println!(
            "\n[PHASE 2] Handover to Symplectic TetPM N-body Engine with Gauss-Stokes Boundary Mesh..."
        );
        let n_total = n_grid * n_grid * n_grid;
        let mut pos = Vec::with_capacity(n_total);
        for i in 0..n_total {
            pos.push([sheet.x[i], sheet.y[i], sheet.z[i]]);
        }
        let u_scale = a_switch / KMS_PER_MPCGYR;
        let mut vel = Vec::with_capacity(n_total);
        for i in 0..n_total {
            vel.push([
                sheet.vx[i] * u_scale,
                sheet.vy[i] * u_scale,
                sheet.vz[i] * u_scale,
            ]);
        }
        // Release PhaseSpaceSheet (72 B/cell) before allocating Phase 2 TetPM + FFT buffers.
        drop(sheet);

        let total_mass = 1.0e12_f64;
        // Pass empty tets vec to use zero-allocation implicit regular Kuhn lattice (saves 192 B/cell).
        let mut sim_init = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            total_mass,
            pos,
            vel,
            Vec::new(),
            h0_inv_gyr,
            hdr.omegam,
            a_switch,
            t_switch_gyr,
            snap_cfg.cosmology_mode,
            apsd,
        );

        if snap_cfg.cosmology_mode == CosmologyMode::Backreaction {
            if let Some(src_tracker) = select_source_tracker(
                &trackers,
                ws_tracker.as_ref(),
                snap_cfg.cosmology_mode,
                snap_cfg.backreaction_source,
            ) {
                let mut q_a2_phase1 = 0.0_f64;
                for w in src_tracker.history.windows(2) {
                    let q0 = extract_backreaction_q(&w[0], snap_cfg.backreaction_estimator);
                    let q1 = extract_backreaction_q(&w[1], snap_cfg.backreaction_estimator);
                    let da2 = w[1].a_box * w[1].a_box - w[0].a_box * w[0].a_box;
                    q_a2_phase1 += 0.5 * (q0 + q1) * da2;
                }
                if let Some(last) = src_tracker.history.last() {
                    let q_last = extract_backreaction_q(last, snap_cfg.backreaction_estimator);
                    sim_init.q_a2_integral = q_a2_phase1;
                    sim_init.q_prev = q_last;
                    sim_init.q_feedback_gyr2 = q_last;
                    if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect {
                        sim_init.update_local_curvature_fields(
                            &src_tracker.boundary_mesh.vertex_basin_id,
                            &src_tracker.a_sub,
                            &src_tracker.r_curv_sub_gyr2,
                        );
                        sim_init.recompute_forces();
                    }
                    println!(
                        "  [BACKREACTION HANDOVER] Seeded from {} ({:?}): I_Q(z_switch) = {:+.3e}, Q_fb = {:+.3e} Gyr^-2{}",
                        src_tracker.label,
                        snap_cfg.backreaction_estimator,
                        q_a2_phase1,
                        q_last,
                        if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect {
                            " | local domain curvature coupling ENABLED"
                        } else {
                            ""
                        }
                    );
                }
            }
        }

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
                ws_tracker.as_ref(),
                ws_tracker
                    .as_ref()
                    .map(|ws| ws.boundary_mesh.vertex_basin_id.as_slice())
                    .or_else(|| ws_part.as_ref().map(|p| p.cell_basin_id.as_slice())),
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
                ws_tracker.as_ref(),
            )?;
        }

        (sim_init, None, 1usize)
    };

    let max_steps = if n_steps_nbody == 0 {
        5000
    } else {
        n_steps_nbody
    };
    let use_aeff_stop = snap_cfg.cosmology_mode == CosmologyMode::Backreaction
        && snap_cfg.evolution_mode == DomainEvolutionMode::Rza2;
    let stop_label = if use_aeff_stop { "a_eff" } else { "a_box" };

    if n_steps_nbody == 0 {
        println!(
            "\n[PHASE 2 TARGET] Integrating dynamically until present epoch {} >= 1.0 (z = 0)...",
            stop_label
        );
    } else {
        println!(
            "\n[PHASE 2 TARGET] Integrating up to {} steps (or until {} >= 1.0)...",
            n_steps_nbody, stop_label
        );
    }

    let mut box_audit_rows: Vec<BoxBuchertAuditRecord> = Vec::new();
    let mut virial_diag_rows: Vec<VirialGateDiagRecord> = Vec::new();
    for tr in trackers.iter_mut() {
        tr.live_virial_gate = snap_cfg.live_virial_gate;
        tr.virial_damp_coeff = snap_cfg.virial_damp_coeff;
        tr.virial_q_max = snap_cfg.virial_q_max;
        for sub in &mut tr.subdomains {
            sub.use_live_gate = snap_cfg.live_virial_gate;
            sub.damp_coeff = snap_cfg.virial_damp_coeff;
        }
    }
    if let Some(ws) = ws_tracker.as_mut() {
        ws.hierarchical_merge = snap_cfg.hierarchical_merge;
        ws.live_virial_gate = snap_cfg.live_virial_gate;
        ws.virial_damp_coeff = snap_cfg.virial_damp_coeff;
        ws.virial_q_max = snap_cfg.virial_q_max;
        for sub in &mut ws.subdomains {
            sub.use_live_gate = snap_cfg.live_virial_gate;
            sub.damp_coeff = snap_cfg.virial_damp_coeff;
        }
    }
    let mut last_merge_a_box = 0.0_f64;

    for step in start_step..=max_steps {
        let (a_stop_prev, h_stop_prev) = if use_aeff_stop {
            select_source_tracker(
                &trackers,
                ws_tracker.as_ref(),
                snap_cfg.cosmology_mode,
                snap_cfg.backreaction_source,
            )
            .map_or((sim.a_d, box_hubble_inv_gyr(&sim)), |src| {
                (src.a_d_curr, src.h_d_prev_inv_gyr.max(1e-6))
            })
        } else {
            (sim.a_d, box_hubble_inv_gyr(&sim))
        };

        if a_stop_prev >= 1.0 - 1e-6 {
            println!(
                "==> Already at present epoch ({} = {:.6}, a_box = {:.6}). Stopping.",
                stop_label, a_stop_prev, sim.a_d
            );
            break;
        }

        let z_prev = ((1.0 / a_stop_prev.max(1e-8)) - 1.0).max(0.0);
        let a_target = 1.0_f64;
        let mut a_step_target = a_target;
        for (idx, &zt) in snap_cfg.z_snap_targets.iter().enumerate() {
            if !z_snap_done[idx] && zt > 1e-6 {
                let at = 1.0 / (1.0 + zt);
                if at > a_stop_prev + 1e-5 && at < a_step_target {
                    a_step_target = at;
                }
            }
        }
        let nominal_dtau = sim.compute_adaptive_dtau(0.35, 0.8);
        let h_curr = box_hubble_inv_gyr(&sim);
        let dt_nominal = sim.a_d * sim.a_d * nominal_dtau;
        let d_ln_a_nominal = (h_stop_prev * dt_nominal).min(0.2);
        let a_pred = a_stop_prev * d_ln_a_nominal.exp();

        let dtau_to_use = if a_pred >= a_step_target {
            let d_ln_a_exact = (a_step_target / a_stop_prev).ln();
            let exact_dtau = d_ln_a_exact / (sim.a_d * sim.a_d * h_stop_prev.max(h_curr * 0.5));
            exact_dtau.max(1e-6)
        } else {
            nominal_dtau
        };

        let diag = sim.step(Some(dtau_to_use));
        let h_box_inv_gyr = box_hubble_inv_gyr(&sim);
        let z_curr = ((1.0 / diag.a_d) - 1.0).max(0.0);
        let a_eds = (diag.t_cosmic_gyr / (2.0 / (3.0 * h0_inv_gyr))).powf(2.0 / 3.0);

        if diag.inverted_tets > 0 && first_sc.is_none() {
            println!(
                "\n  >>> [FIRST SHELL-CROSSING DETECTED] Step {} | t = {:.3} Gyr | z = {:.2} | Inverted tets: {} <<<\n",
                step, diag.t_cosmic_gyr, z_curr, diag.inverted_tets
            );
            first_sc = Some((step, diag.t_cosmic_gyr, z_curr));
        }

        let (
            h_box_eff_inv_gyr,
            q_a2_eff,
            om_m_eff_box,
            om_r_eff_box,
            om_q_eff_box,
            q_feedback_curr,
        ) = if snap_cfg.cosmology_mode == CosmologyMode::Backreaction {
            let (mut h_sync, q_pred) = match snap_cfg.backreaction_source {
                BackreactionSource::Twd => {
                    let ws = ws_tracker.as_mut().ok_or_else(|| {
                        "Active backreaction source TWD tracker was not initialized".to_string()
                    })?;
                    let t_start_step = ws.prev_t_gyr;
                    let src_b_states = ws.boundary_mesh.evaluate_basins_tetpm_with_virial(
                        &sim.pos,
                        &sim.vel,
                        &sim.forces,
                        &sim.last_phi_grid,
                        &sim.poisson,
                        diag.a_d,
                        h_box_inv_gyr,
                        sim.h0_inv_gyr,
                        sim.omega_m,
                    );
                    let src_use_vir = prepare_virial_and_triggers(
                        ws,
                        Some(&src_b_states),
                        t_start_step,
                        diag.t_cosmic_gyr,
                        diag.a_d,
                        h_box_inv_gyr,
                        snap_cfg.evolution_mode,
                    );
                    let q_p = preview_backreaction_q_from_prepared(
                        ws,
                        Some(&src_b_states),
                        &src_use_vir,
                        t_start_step,
                        diag.t_cosmic_gyr,
                        diag.a_d,
                        h_box_inv_gyr,
                        snap_cfg.evolution_mode,
                        snap_cfg.backreaction_estimator,
                    );
                    let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_p);
                    commit_tracker_step(
                        ws,
                        Some(&src_b_states),
                        &src_use_vir,
                        "Phase2_TetPM_APSD",
                        step,
                        t_start_step,
                        diag.t_cosmic_gyr,
                        z_curr,
                        a_eds,
                        diag.a_d,
                        h_r,
                        snap_cfg.evolution_mode,
                        diag.max_velocity_kms,
                        diag.apsd_refined_tets,
                        diag.apsd_sub_tets,
                        diag.inverted_tets,
                    );
                    (h_r, q_p)
                }
                BackreactionSource::Cld(d_src) => {
                    let src_idx = trackers.iter().position(|t| t.d_size == d_src).ok_or_else(
                        || {
                            format!(
                                "Active backreaction source CLD(d={}) tracker was not initialized",
                                d_src
                            )
                        },
                    )?;
                    let src = &mut trackers[src_idx];
                    let t_start_step = src.prev_t_gyr;
                    let src_b_states = src.boundary_mesh.evaluate_basins_tetpm_with_virial(
                        &sim.pos,
                        &sim.vel,
                        &sim.forces,
                        &sim.last_phi_grid,
                        &sim.poisson,
                        diag.a_d,
                        h_box_inv_gyr,
                        sim.h0_inv_gyr,
                        sim.omega_m,
                    );
                    let src_use_vir = prepare_virial_and_triggers(
                        src,
                        Some(&src_b_states),
                        t_start_step,
                        diag.t_cosmic_gyr,
                        diag.a_d,
                        h_box_inv_gyr,
                        snap_cfg.evolution_mode,
                    );
                    let q_p = preview_backreaction_q_from_prepared(
                        src,
                        Some(&src_b_states),
                        &src_use_vir,
                        t_start_step,
                        diag.t_cosmic_gyr,
                        diag.a_d,
                        h_box_inv_gyr,
                        snap_cfg.evolution_mode,
                        snap_cfg.backreaction_estimator,
                    );
                    let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_p);
                    commit_tracker_step(
                        src,
                        Some(&src_b_states),
                        &src_use_vir,
                        "Phase2_TetPM_APSD",
                        step,
                        t_start_step,
                        diag.t_cosmic_gyr,
                        z_curr,
                        a_eds,
                        diag.a_d,
                        h_r,
                        snap_cfg.evolution_mode,
                        diag.max_velocity_kms,
                        diag.apsd_refined_tets,
                        diag.apsd_sub_tets,
                        diag.inverted_tets,
                    );
                    (h_r, q_p)
                }
            };
            let _ = q_pred;

            // Update remaining passive trackers using the synchronized background Hubble rate h_sync
            for tracker in &mut trackers {
                if tracker.history.last().is_some_and(|r| r.step == step) {
                    continue;
                }
                let b_states = tracker.boundary_mesh.evaluate_basins_tetpm_with_virial(
                    &sim.pos,
                    &sim.vel,
                    &sim.forces,
                    &sim.last_phi_grid,
                    &sim.poisson,
                    diag.a_d,
                    h_sync,
                    sim.h0_inv_gyr,
                    sim.omega_m,
                );
                advance_tracker_to_time(
                    tracker,
                    Some(&b_states),
                    "Phase2_TetPM_APSD",
                    step,
                    diag.t_cosmic_gyr,
                    z_curr,
                    a_eds,
                    diag.a_d,
                    h_sync,
                    snap_cfg.evolution_mode,
                    diag.max_velocity_kms,
                    diag.apsd_refined_tets,
                    diag.apsd_sub_tets,
                    diag.inverted_tets,
                );
            }
            if let Some(ref mut ws) = ws_tracker {
                if !ws.history.last().is_some_and(|r| r.step == step) {
                    let ws_b_states = ws.boundary_mesh.evaluate_basins_tetpm_with_virial(
                        &sim.pos,
                        &sim.vel,
                        &sim.forces,
                        &sim.last_phi_grid,
                        &sim.poisson,
                        diag.a_d,
                        h_sync,
                        sim.h0_inv_gyr,
                        sim.omega_m,
                    );
                    advance_tracker_to_time(
                        ws,
                        Some(&ws_b_states),
                        "Phase2_TetPM_APSD",
                        step,
                        diag.t_cosmic_gyr,
                        z_curr,
                        a_eds,
                        diag.a_d,
                        h_sync,
                        snap_cfg.evolution_mode,
                        diag.max_velocity_kms,
                        diag.apsd_refined_tets,
                        diag.apsd_sub_tets,
                        diag.inverted_tets,
                    );
                }
            }

            // Lock in exact trapezoidal closure for the committed source record.
            let src_tracker = select_source_tracker(
                &trackers,
                ws_tracker.as_ref(),
                snap_cfg.cosmology_mode,
                snap_cfg.backreaction_source,
            )
            .ok_or_else(|| {
                format!(
                    "Active backreaction source {} tracker was not initialized",
                    snap_cfg.backreaction_source
                )
            })?;
            let src_rec = src_tracker.history.last().unwrap();
            let q_final = extract_backreaction_q(src_rec, snap_cfg.backreaction_estimator);
            let (h_ref, iq_ref, om_m_ref, om_r_ref, om_q_ref) =
                sim.refine_backreaction_step(q_final);
            if snap_cfg.evolution_mode == DomainEvolutionMode::TetpmDirect {
                sim.update_local_curvature_fields(
                    &src_tracker.boundary_mesh.vertex_basin_id,
                    &src_tracker.a_sub,
                    &src_tracker.r_curv_sub_gyr2,
                );
            }
            h_sync = h_ref;
            (h_sync, iq_ref, om_m_ref, om_r_ref, om_q_ref, q_final)
        } else {
            // Non-Backreaction modes: update all CLD and TWD trackers cleanly
            for tracker in &mut trackers {
                let b_states = tracker.boundary_mesh.evaluate_basins_tetpm_with_virial(
                    &sim.pos,
                    &sim.vel,
                    &sim.forces,
                    &sim.last_phi_grid,
                    &sim.poisson,
                    diag.a_d,
                    h_box_inv_gyr,
                    sim.h0_inv_gyr,
                    sim.omega_m,
                );
                advance_tracker_to_time(
                    tracker,
                    Some(&b_states),
                    "Phase2_TetPM_APSD",
                    step,
                    diag.t_cosmic_gyr,
                    z_curr,
                    a_eds,
                    diag.a_d,
                    h_box_inv_gyr,
                    snap_cfg.evolution_mode,
                    diag.max_velocity_kms,
                    diag.apsd_refined_tets,
                    diag.apsd_sub_tets,
                    diag.inverted_tets,
                );
            }
            if let Some(ref mut ws) = ws_tracker {
                let ws_b_states = ws.boundary_mesh.evaluate_basins_tetpm_with_virial(
                    &sim.pos,
                    &sim.vel,
                    &sim.forces,
                    &sim.last_phi_grid,
                    &sim.poisson,
                    diag.a_d,
                    h_box_inv_gyr,
                    sim.h0_inv_gyr,
                    sim.omega_m,
                );
                advance_tracker_to_time(
                    ws,
                    Some(&ws_b_states),
                    "Phase2_TetPM_APSD",
                    step,
                    diag.t_cosmic_gyr,
                    z_curr,
                    a_eds,
                    diag.a_d,
                    h_box_inv_gyr,
                    snap_cfg.evolution_mode,
                    diag.max_velocity_kms,
                    diag.apsd_refined_tets,
                    diag.apsd_sub_tets,
                    diag.inverted_tets,
                );
            }
            (
                h_box_inv_gyr,
                diag.q_a2_integral,
                diag.om_m,
                diag.om_r,
                diag.om_q,
                0.0,
            )
        };

        let v_box = box_size * box_size * box_size;
        let twd_rec_opt = ws_tracker.as_ref().and_then(|w| w.history.last());
        let src_tracker_opt = select_source_tracker(
            &trackers,
            ws_tracker.as_ref(),
            snap_cfg.cosmology_mode,
            snap_cfg.backreaction_source,
        );
        let src_rec_opt = src_tracker_opt.and_then(|t| t.history.last());
        let (src_virial_domains, src_mean_virial_2k_w, src_mean_pi_aniso) = src_tracker_opt
            .or(ws_tracker.as_ref())
            .or_else(|| trackers.first())
            .map_or((0, f64::NAN, 0.0), summarize_tracker_virial_state);

        box_audit_rows.push(BoxBuchertAuditRecord {
            step,
            t_gyr: diag.t_cosmic_gyr,
            z: z_curr,
            a_eds,
            a_box: diag.a_d,
            h_box_kmsmpc: h_box_eff_inv_gyr * crate::vqza_native::KMS_PER_MPCGYR,
            vol_signed_rel_err: (diag.total_volume - v_box) / v_box,
            vol_abs_ratio: diag.vol_abs / v_box,
            q_signed_gyr2: diag.q_torus_signed_gyr2,
            q_abs_gyr2: diag.q_abs_gyr2,
            q_a2_integral: q_a2_eff,
            om_m_box: om_m_eff_box,
            om_r_box: om_r_eff_box,
            om_q_box: om_q_eff_box,
            inverted_tets: diag.inverted_tets,
            twd_a_eff: twd_rec_opt.map_or(f64::NAN, |r| r.a_eff),
            twd_h_eff_kmsmpc: twd_rec_opt.map_or(f64::NAN, |r| r.h_eff_kmsmpc),
            twd_q_eff: twd_rec_opt.map_or(f64::NAN, |r| r.q_eff),
            twd_om_r_eff: twd_rec_opt.map_or(f64::NAN, |r| r.om_r_eff),
            q_feedback_gyr2: q_feedback_curr,
            src_a_eff: src_rec_opt.map_or(f64::NAN, |r| r.a_eff),
            src_h_eff_kmsmpc: src_rec_opt.map_or(f64::NAN, |r| r.h_eff_kmsmpc),
            src_q_eff: src_rec_opt.map_or(f64::NAN, |r| r.q_eff),
            src_om_r_eff: src_rec_opt.map_or(f64::NAN, |r| r.om_r_eff),
            src_virial_domains,
            src_mean_virial_2k_w,
            src_mean_pi_aniso,
        });
        if snap_cfg.virial_diag {
            if let Some(tr) = src_tracker_opt
                .or(ws_tracker.as_ref())
                .or_else(|| trackers.first())
            {
                virial_diag_rows.push(summarize_virial_gate_diag(
                    tr,
                    step,
                    diag.t_cosmic_gyr,
                    z_curr,
                    diag.a_d,
                ));
            }
        }

        let a_stop_curr = if use_aeff_stop {
            src_rec_opt.map_or(diag.a_d, |r| r.a_eff)
        } else {
            diag.a_d
        };
        let z_stop_curr = ((1.0 / a_stop_curr.max(1e-8)) - 1.0).max(0.0);
        let is_final = a_stop_curr >= a_target - 1e-6 || step == max_steps;
        if step % 10 == 0 || step == start_step || is_final {
            let primary_cld = trackers
                .iter()
                .find(|t| t.d_size == 8)
                .or_else(|| trackers.first());
            match (primary_cld, ws_tracker.as_ref()) {
                (Some(primary), Some(ws)) => {
                    let rec = primary.history.last().unwrap();
                    let ws_rec = ws.history.last().unwrap();
                    println!(
                        "Step {:4} | t = {:6.3} Gyr | a_box = {:6.4} | a_eff CLD(d{}) = {:6.4} [TWD: {:6.4}] | H_eff = {:6.2} | Om_R = {:+6.3} [TWD: {:+6.3}] | q_eff = {:+6.3} | f_v = {:5.1}%",
                        step,
                        diag.t_cosmic_gyr,
                        diag.a_d,
                        primary.d_size,
                        rec.a_eff,
                        ws_rec.a_eff,
                        rec.h_eff_kmsmpc,
                        rec.om_r_eff,
                        ws_rec.om_r_eff,
                        rec.q_eff,
                        rec.f_void * 100.0
                    );
                }
                (None, Some(ws)) => {
                    let ws_rec = ws.history.last().unwrap();
                    println!(
                        "Step {:4} | t = {:6.3} Gyr | a_box = {:6.4} | a_eff TWD = {:6.4} | H_eff = {:6.2} | Om_R = {:+6.3} | q_eff = {:+6.3} | Q_fb = {:+.3e} | f_v = {:5.1}%",
                        step,
                        diag.t_cosmic_gyr,
                        diag.a_d,
                        ws_rec.a_eff,
                        ws_rec.h_eff_kmsmpc,
                        ws_rec.om_r_eff,
                        ws_rec.q_eff,
                        q_feedback_curr,
                        ws_rec.f_void * 100.0
                    );
                }
                (Some(primary), None) => {
                    let rec = primary.history.last().unwrap();
                    println!(
                        "Step {:4} | t = {:6.3} Gyr | a_box = {:6.4} | a_eff CLD(d{}) = {:6.4} | H_eff = {:6.2} | Om_R = {:+6.3} | q_eff = {:+6.3} | Q_fb = {:+.3e} | f_v = {:5.1}%",
                        step,
                        diag.t_cosmic_gyr,
                        diag.a_d,
                        primary.d_size,
                        rec.a_eff,
                        rec.h_eff_kmsmpc,
                        rec.om_r_eff,
                        rec.q_eff,
                        q_feedback_curr,
                        rec.f_void * 100.0
                    );
                }
                (None, None) => {}
            }
        }

        // 1. Check if a full analysis snapshot (`--z-snap` or `--z-snap-interval`) should be written
        let mut write_analysis_snap = false;
        let mut matched_z_target: Option<f64> = None;
        for (idx, &zt) in snap_cfg.z_snap_targets.iter().enumerate() {
            if !z_snap_done[idx]
                && ((z_prev >= zt - 1e-4 && z_stop_curr <= zt + 2e-3) || (is_final && zt <= 1e-3))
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
                ws_tracker.as_ref(),
                ws_tracker
                    .as_ref()
                    .map(|ws| ws.boundary_mesh.vertex_basin_id.as_slice())
                    .or_else(|| ws_part.as_ref().map(|p| p.cell_basin_id.as_slice())),
                true,
            )?;
            if let Some(zt) = matched_z_target {
                println!(
                    "  [HDF5 ANALYSIS SNAPSHOT] Step {:04} (target z = {:.2}, actual z_eff = {:.4}, a_stop = {:.4}, a_box = {:.4}) -> {:?}",
                    step, zt, z_stop_curr, a_stop_curr, diag.a_d, snap_path
                );
            } else {
                println!(
                    "  [HDF5 ANALYSIS SNAPSHOT] Step {:04} (z_eff = {:.4}, a_stop = {:.4}, a_box = {:.4}) -> {:?}",
                    step, z_stop_curr, a_stop_curr, diag.a_d, snap_path
                );
            }
        }

        // 1b. High-cadence 2D morphological mid-plane slices (`--morph-slice-interval`)
        if snap_cfg.morph_slice_interval > 0
            && (step == start_step
                || step % snap_cfg.morph_slice_interval == 0
                || write_analysis_snap
                || is_final)
        {
            let slice_path = out_dir
                .join("morph_slices")
                .join(format!("{}_slice_{:04}.h5", tag, step));
            let (h_slice, omm_s, omr_s, omq_s, fv_s) = if use_aeff_stop {
                if let Some(r) = src_rec_opt {
                    (r.h_eff_kmsmpc, r.om_m_eff, r.om_r_eff, r.om_q_eff, r.f_void)
                } else {
                    (
                        h_box_eff_inv_gyr * KMS_PER_MPCGYR,
                        om_m_eff_box,
                        om_r_eff_box,
                        om_q_eff_box,
                        0.0,
                    )
                }
            } else {
                let fv_p = twd_rec_opt.map_or(0.0, |r| r.f_void);
                (
                    h_box_eff_inv_gyr * KMS_PER_MPCGYR,
                    om_m_eff_box,
                    om_r_eff_box,
                    om_q_eff_box,
                    fv_p,
                )
            };
            crate::snapshot::write_hdf5_morph_slice(
                &slice_path,
                &sim,
                z_stop_curr,
                a_stop_curr,
                h_slice,
                omm_s,
                omr_s,
                omq_s,
                fv_s,
                ws_tracker.as_ref(),
                ws_tracker
                    .as_ref()
                    .map(|ws| ws.boundary_mesh.vertex_basin_id.as_slice())
                    .or_else(|| ws_part.as_ref().map(|p| p.cell_basin_id.as_slice())),
            )?;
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
                ws_tracker.as_ref(),
            )?;

            // Also flush intermediate TWD/CLD CSV histories and box audit on every checkpoint
            write_hybrid_csv_outputs(out_dir, tag, box_size, &trackers, ws_tracker.as_ref())?;
            let audit_path = out_dir.join(format!("{}_box_buchert_audit.csv", tag));
            export_box_buchert_audit_csv(&audit_path, &box_audit_rows)?;

            println!(
                "  [HDF5 CHECKPOINT] Updated restart state at Step {:04} (z = {:.3}) -> {:?}",
                step, z_curr, ckpt_path
            );
        }

        if a_stop_curr >= a_target - 1e-6 {
            println!(
                "==> Present epoch reached ({} = {:.6}, a_box = {:.6}, t = {:.3} Gyr, z = {:.4}) at step {}. Simulation complete.",
                stop_label, a_stop_curr, diag.a_d, diag.t_cosmic_gyr, z_curr, step
            );
            break;
        }

        if snap_cfg.hierarchical_merge
            && z_curr <= 4.0
            && (last_merge_a_box <= 0.0 || (diag.a_d / last_merge_a_box).ln() >= 0.04)
        {
            if let Some(ws) = ws_tracker.as_mut() {
                let n_merged = ws.try_hierarchical_merge(
                    &sim.pos,
                    &sim.vel,
                    &sim.forces,
                    &sim.last_phi_grid,
                    &sim.poisson,
                    diag.a_d,
                    h_box_eff_inv_gyr,
                    sim.h0_inv_gyr,
                    sim.omega_m,
                    diag.t_cosmic_gyr,
                    snap_cfg.evolution_mode,
                );
                if n_merged > 0 {
                    println!(
                        "  [HIERARCHICAL MERGE] Step {:4} (z = {:.2}) | merged {} pairs -> {} domains (L_TB = {:.2} Mpc/h, cum={})",
                        step,
                        z_curr,
                        n_merged,
                        ws.subdomains.len(),
                        ws.l_eff_weighted_mpch,
                        ws.cumulative_merges
                    );
                }
            }
            last_merge_a_box = diag.a_d;
        }
    }

    write_hybrid_csv_outputs(out_dir, tag, box_size, &trackers, ws_tracker.as_ref())?;
    let audit_path = out_dir.join(format!("{}_box_buchert_audit.csv", tag));
    export_box_buchert_audit_csv(&audit_path, &box_audit_rows)?;
    if snap_cfg.virial_diag && !virial_diag_rows.is_empty() {
        let vdiag_path = out_dir.join(format!("{}_virial_gate_diag.csv", tag));
        export_virial_gate_diag_csv(&vdiag_path, &virial_diag_rows)?;
    }

    println!("\n---------------- TWD vs CLD Summary (Final Epoch) ----------------");
    println!(
        " Method | Scale (L_D / L_TB) |   a_eff  | H_eff [km/s/Mpc] |  q_eff  |  Om_R  |  f_v   | d_a(TWD-CLD)"
    );
    let twd_last_opt = ws_tracker.as_ref().and_then(|ws| ws.history.last());
    if let (Some(ws), Some(twd_last)) = (ws_tracker.as_ref(), twd_last_opt) {
        println!(
            " TWD    | L_TB = {:6.2} Mpc/h | {:8.5} | {:16.2} | {:+7.4} | {:+6.3} | {:5.1}% |     (ref)",
            ws.l_eff_weighted_mpch,
            twd_last.a_eff,
            twd_last.h_eff_kmsmpc,
            twd_last.q_eff,
            twd_last.om_r_eff,
            twd_last.f_void * 100.0
        );
    }
    for tracker in &trackers {
        if let Some(cl) = tracker.history.last() {
            let da_col = twd_last_opt
                .map(|tw| format!("{:+11.5}", tw.a_eff - cl.a_eff))
                .unwrap_or_else(|| "        n/a".to_string());
            println!(
                " CLD-{:<2} | L_D  = {:6.2} Mpc/h | {:8.5} | {:16.2} | {:+7.4} | {:+6.3} | {:5.1}% | {}",
                tracker.d_size,
                tracker.l_eff_weighted_mpch,
                cl.a_eff,
                cl.h_eff_kmsmpc,
                cl.q_eff,
                cl.om_r_eff,
                cl.f_void * 100.0,
                da_col
            );
        }
    }
    println!(" Hybrid CSV outputs & box audit saved in {:?}", out_dir);

    let primary = if snap_cfg.cosmology_mode == CosmologyMode::Backreaction {
        select_source_tracker(
            &trackers,
            ws_tracker.as_ref(),
            snap_cfg.cosmology_mode,
            snap_cfg.backreaction_source,
        )
        .ok_or_else(|| "Missing active backreaction tracker at final export".to_string())?
    } else {
        trackers
            .iter()
            .find(|t| t.d_size == 8)
            .or_else(|| trackers.first())
            .or(ws_tracker.as_ref())
            .ok_or_else(|| "No active domain tracker available for primary export".to_string())?
    };
    let primary_path = out_dir.join(format!("{}_hybrid_history.csv", tag));
    export_history_csv(&primary_path, &primary.history)?;
    println!(
        " Primary ({}) history saved to: {:?}",
        primary.label, primary_path
    );

    let elapsed = t_start_total.elapsed().as_secs_f64();
    println!("==================================================================");
    println!(
        " Hybrid Simulation completed successfully in {:.2} s",
        elapsed
    );
    println!("==================================================================");

    Ok(primary.history.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::LagrangianBoundaryMesh;

    #[test]
    fn test_live_virial_scale_matches_paper_eq19() {
        let a_turn = 0.4;
        assert!((live_virial_scale_from_eq19(a_turn, 1.0, 1.0) - 0.5 * a_turn).abs() < 1e-15);
        assert!(
            (live_virial_scale_from_eq19(a_turn, 0.25, 2.0 / 3.0)
                - (0.5 * a_turn * 0.625 * (2.0 / 3.0)))
                .abs()
                < 1e-15
        );
        assert!((live_virial_scale_from_eq19(a_turn, 2.0, 1.0) - 0.75 * a_turn).abs() < 1e-15);
    }

    fn make_single_cell_cube_partition(
        n_grid: usize,
        box_size: f64,
        inv_i_inner: f64,
        inv_i_outer: f64,
    ) -> (LagrangianBoundaryMesh, Vec<DomainInput>) {
        let n_tot = n_grid * n_grid * n_grid;
        let mut cell_basin_id = vec![1usize; n_tot];
        let mut inside_cells = 0usize;
        for ci in 0..n_grid {
            for cj in 0..n_grid {
                for ck in 0..n_grid {
                    if (2..6).contains(&ci) && (2..6).contains(&cj) && (2..6).contains(&ck) {
                        cell_basin_id[(ci * n_grid + cj) * n_grid + ck] = 0;
                        inside_cells += 1;
                    }
                }
            }
        }
        let w0 = (inside_cells as f64) / (n_tot as f64);
        let w1 = 1.0 - w0;
        let l0 = (w0 * box_size.powi(3)).cbrt();
        let l1 = (w1 * box_size.powi(3)).cbrt();

        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            cell_basin_id,
            vec![w0, w1],
            vec![inv_i_inner > 0.0, inv_i_outer > 0.0],
        );

        let isotropic = |w_lag: f64, l_eff_mpc: f64, inv_i: f64| DomainInput {
            w_lagrangian: w_lag,
            i_av: inv_i,
            ii_av: (inv_i * inv_i) / 3.0,
            iii_av: (inv_i * inv_i * inv_i) / 27.0,
            sigma_v_kms: 0.0,
            l_eff_mpc,
        };
        (
            bmesh,
            vec![
                isotropic(w0, l0, inv_i_inner),
                isotropic(w1, l1, inv_i_outer),
            ],
        )
    }

    #[test]
    fn test_tetpm_direct_homogeneous_eds_identity() {
        let n_grid = 8usize;
        let box_size = 64.0_f64;
        let d_part = 2usize;
        let nb = d_part * d_part * d_part;
        let a_init = 0.1_f64;
        let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

        let init_i = vec![0.0_f64; nb];
        let bmesh = LagrangianBoundaryMesh::from_cubic_partition(n_grid, box_size, d_part, &init_i);
        let w_unif = 1.0 / (nb as f64);
        let l_eff = box_size / (d_part as f64);
        let dom_inputs = vec![
            DomainInput {
                w_lagrangian: w_unif,
                i_av: 0.0,
                ii_av: 0.0,
                iii_av: 0.0,
                sigma_v_kms: 0.0,
                l_eff_mpc: l_eff,
            };
            nb
        ];

        let mut tracker = DomainTracker::new(
            "tetpm_eds_id".to_string(),
            d_part,
            bmesh,
            &dom_inputs,
            a_init,
            h0_inv_gyr,
            box_size,
        );

        let a_box = 0.5_f64;
        let t_gyr = t_eds_from_a(a_box, t1_gyr);
        let h_box = h0_inv_gyr / a_box.powf(1.5);
        let pos = tracker.boundary_mesh.q_lagrangian.clone();
        let vel = vec![[0.0_f64; 3]; pos.len()];

        let states = tracker
            .boundary_mesh
            .evaluate_basins_tetpm(&pos, &vel, a_box);
        advance_tracker_to_time(
            &mut tracker,
            Some(&states),
            "Phase2_TetPM_APSD",
            1,
            t_gyr,
            1.0 / a_box - 1.0,
            a_box,
            a_box,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            0.0,
            0,
            0,
            0,
        );

        let rec = tracker.history.last().expect("expected step record");
        assert!(
            (rec.a_eff - a_box).abs() < 1e-12,
            "a_eff mismatch: {}",
            rec.a_eff
        );
        assert!(
            (rec.h_eff_kmsmpc - h_box * KMS_PER_MPCGYR).abs() < 1e-10,
            "H_eff mismatch: {}",
            rec.h_eff_kmsmpc
        );
        assert!((rec.om_m_eff - 1.0).abs() < 1e-12, "om_m: {}", rec.om_m_eff);
        assert!(rec.om_r_eff.abs() < 1e-12, "om_r: {}", rec.om_r_eff);
        assert!(rec.om_q_eff.abs() < 1e-12, "om_q: {}", rec.om_q_eff);
        assert!((rec.q_eff - 0.5).abs() < 1e-12, "q_eff: {}", rec.q_eff);
        assert!(
            rec.sigma_h_kmsmpc.abs() < 1e-12,
            "sigma_h: {}",
            rec.sigma_h_kmsmpc
        );
    }

    #[test]
    fn test_tetpm_direct_void_vs_halo_separation_and_hamiltonian() {
        let n_grid = 8usize;
        let box_size = 40.0_f64;
        let a_init = 0.1_f64;
        let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

        let (bmesh, dom_inputs) = make_single_cell_cube_partition(n_grid, box_size, -0.02, 0.02);
        let mut tracker = DomainTracker::new(
            "tetpm_sep".to_string(),
            0,
            bmesh,
            &dom_inputs,
            a_init,
            h0_inv_gyr,
            box_size,
        );

        let a_box = 0.4_f64;
        let t_gyr = t_eds_from_a(a_box, t1_gyr);
        let h_box = h0_inv_gyr / a_box.powf(1.5);
        let dx = box_size / (n_grid as f64);

        let mut pos = Vec::with_capacity(tracker.boundary_mesh.q_lagrangian.len());
        let mut vel = Vec::with_capacity(tracker.boundary_mesh.q_lagrangian.len());
        let a2 = a_box * a_box;

        for &q in &tracker.boundary_mesh.q_lagrangian {
            let ix = (q[0] / dx).round() as usize;
            let iy = (q[1] / dx).round() as usize;
            let iz = (q[2] / dx).round() as usize;
            if (2..=6).contains(&ix) && (2..=6).contains(&iy) && (2..=6).contains(&iz) {
                let p = [
                    20.0 + 0.65 * (q[0] - 20.0),
                    20.0 + 0.65 * (q[1] - 20.0),
                    20.0 + 0.65 * (q[2] - 20.0),
                ];
                pos.push(p);
                // Inward radial peculiar velocity in supercomoving u = a_box^2 dx/dt units
                vel.push([
                    -0.15 * a2 * (p[0] - 20.0),
                    -0.15 * a2 * (p[1] - 20.0),
                    -0.15 * a2 * (p[2] - 20.0),
                ]);
            } else {
                pos.push(q);
                vel.push([0.0, 0.0, 0.0]);
            }
        }

        let states = tracker
            .boundary_mesh
            .evaluate_basins_tetpm(&pos, &vel, a_box);
        assert!(!states[0].caustic_folded);
        assert!(!states[1].caustic_folded);

        advance_tracker_to_time(
            &mut tracker,
            Some(&states),
            "Phase2_TetPM_APSD",
            1,
            t_gyr,
            1.0 / a_box - 1.0,
            a_box,
            a_box,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            0.0,
            0,
            0,
            0,
        );

        let rec = tracker.history.last().expect("expected record");
        assert!(tracker.a_sub[0] < a_box, "Halo must compress below a_box");
        assert!(
            tracker.a_sub[1] > a_box,
            "Outer void must expand above a_box"
        );
        assert!(
            tracker.h_sub_kmsmpc[0] < tracker.h_sub_kmsmpc[1],
            "Compressed inflowing halo must expand slower than void"
        );
        assert!(rec.sigma_h_kmsmpc > 0.0);
        let hamiltonian_sum = rec.om_m_eff + rec.om_r_eff + rec.om_q_eff;
        assert!(
            (hamiltonian_sum - 1.0).abs() < 1e-11,
            "Hamiltonian constraint sum mismatch: {}",
            hamiltonian_sum
        );
    }

    #[test]
    fn test_tetpm_direct_caustic_fold_smooth_virial_relaxation() {
        let n_grid = 8usize;
        let box_size = 40.0_f64;
        let a_init = 0.1_f64;
        let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

        let (bmesh, dom_inputs) = make_single_cell_cube_partition(n_grid, box_size, -0.25, 0.02);
        let mut tracker = DomainTracker::new(
            "tetpm_fold".to_string(),
            0,
            bmesh,
            &dom_inputs,
            a_init,
            h0_inv_gyr,
            box_size,
        );

        let dx = box_size / (n_grid as f64);
        let n_tot = tracker.boundary_mesh.q_lagrangian.len();

        for step in 1..=5usize {
            let a_box = 0.25 + 0.05 * (step as f64);
            let t_gyr = t_eds_from_a(a_box, t1_gyr);
            let h_box = h0_inv_gyr / a_box.powf(1.5);

            let mut pos = Vec::with_capacity(n_tot);
            let mut vel = Vec::with_capacity(n_tot);
            for (id, &q) in tracker.boundary_mesh.q_lagrangian.iter().enumerate() {
                let ix = (q[0] / dx).round() as usize;
                let iy = (q[1] / dx).round() as usize;
                let iz = (q[2] / dx).round() as usize;
                if (2..=6).contains(&ix) && (2..=6).contains(&iy) && (2..=6).contains(&iz) {
                    pos.push([20.0 - 0.5 * (q[0] - 20.0), q[1], q[2]]);
                } else {
                    pos.push(q);
                }
                let f = id as f64;
                vel.push([
                    25.0 * f.sin(),
                    -20.0 * (0.7 * f).cos(),
                    15.0 * (1.3 * f).sin(),
                ]);
            }

            let states = tracker
                .boundary_mesh
                .evaluate_basins_tetpm(&pos, &vel, a_box);
            assert!(states[0].caustic_folded);

            advance_tracker_to_time(
                &mut tracker,
                Some(&states),
                "Phase2_TetPM_APSD",
                step,
                t_gyr,
                1.0 / a_box - 1.0,
                a_box,
                a_box,
                h_box,
                DomainEvolutionMode::TetpmDirect,
                500.0,
                0,
                0,
                step,
            );
        }

        let rec = tracker.history.last().expect("expected final record");
        assert!(
            tracker.is_virialised[0],
            "Folded halo must enter virial branch"
        );
        assert!(
            !tracker.is_virialised[1],
            "Outer expanding void must stay unfolded"
        );
        assert!(tracker.a_sub[0].is_finite() && tracker.a_sub[0] > 0.0);
        assert!(tracker.q_sub_gyr2[0].is_finite() && tracker.q_sub_gyr2[0] > 0.0);
        assert!(rec.a_eff.is_finite() && rec.q_eff.is_finite());
        let hamiltonian_sum = rec.om_m_eff + rec.om_r_eff + rec.om_q_eff;
        assert!(
            (hamiltonian_sum - 1.0).abs() < 1e-11,
            "Hamiltonian sum mismatch in virialized mode: {}",
            hamiltonian_sum
        );
    }

    #[test]
    fn test_backreaction_source_parsing_and_partition_resolution() {
        assert_eq!(
            "twd".parse::<BackreactionSource>().unwrap(),
            BackreactionSource::Twd
        );
        assert_eq!(
            "watershed".parse::<BackreactionSource>().unwrap(),
            BackreactionSource::Twd
        );
        assert_eq!(
            "cld:16".parse::<BackreactionSource>().unwrap(),
            BackreactionSource::Cld(16)
        );
        assert_eq!(
            "cld8".parse::<BackreactionSource>().unwrap(),
            BackreactionSource::Cld(8)
        );
        assert!("cld:0".parse::<BackreactionSource>().is_err());
        assert!("invalid".parse::<BackreactionSource>().is_err());

        // Non-backreaction modes keep TWD + default CLD-[8]
        assert_eq!(
            resolve_active_partitions(&[], CosmologyMode::EdS, BackreactionSource::Twd),
            (vec![8], true)
        );
        assert_eq!(
            resolve_active_partitions(
                &[4, 8],
                CosmologyMode::ClosedLoopBuchert,
                BackreactionSource::Twd
            ),
            (vec![4, 8], true)
        );

        // Backreaction + TWD runs ONLY TWD when --domains is omitted
        assert_eq!(
            resolve_active_partitions(&[], CosmologyMode::Backreaction, BackreactionSource::Twd),
            (vec![], true)
        );
        // Backreaction + TWD respects explicit passive --domains
        assert_eq!(
            resolve_active_partitions(&[8], CosmologyMode::Backreaction, BackreactionSource::Twd),
            (vec![8], true)
        );
        // Backreaction + CLD(16) runs ONLY CLD-16 without TWD when --domains is omitted
        assert_eq!(
            resolve_active_partitions(
                &[],
                CosmologyMode::Backreaction,
                BackreactionSource::Cld(16)
            ),
            (vec![16], false)
        );
        // Backreaction + CLD(16) appends 16 if omitted from explicit --domains
        assert_eq!(
            resolve_active_partitions(
                &[8],
                CosmologyMode::Backreaction,
                BackreactionSource::Cld(16)
            ),
            (vec![8, 16], false)
        );
    }

    #[test]
    fn test_stage4_live_virial_and_anisotropic_pi_tensor() {
        use crate::poisson::{GravityUnits, PoissonSolver3D};

        let n_grid = 8usize;
        let box_size = 40.0_f64;
        let a_init = 0.1_f64;
        let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

        let (bmesh_iso, dom_iso) = make_single_cell_cube_partition(n_grid, box_size, -0.25, 0.02);
        let (bmesh_aniso, dom_aniso) =
            make_single_cell_cube_partition(n_grid, box_size, -0.25, 0.02);
        let mut t_iso = DomainTracker::new(
            "iso".to_string(),
            0,
            bmesh_iso,
            &dom_iso,
            a_init,
            h0_inv_gyr,
            box_size,
        );
        let mut t_aniso = DomainTracker::new(
            "aniso".to_string(),
            0,
            bmesh_aniso,
            &dom_aniso,
            a_init,
            h0_inv_gyr,
            box_size,
        );

        let poisson = PoissonSolver3D::new(
            n_grid,
            box_size,
            GravityUnits::Cosmological {
                h0_inv_gyr,
                omega_m: 1.0,
            },
        );
        let dx = box_size / (n_grid as f64);
        let n_tot = n_grid * n_grid * n_grid;

        // Bound Gaussian halo centered at (20, 20, 20)
        let mut rho = vec![0.3_f64; n_tot];
        let mut rho_sum = 0.0_f64;
        for ix in 0..n_grid {
            for iy in 0..n_grid {
                for iz in 0..n_grid {
                    let cx = (ix as f64 + 0.5) * dx - 20.0;
                    let cy = (iy as f64 + 0.5) * dx - 20.0;
                    let cz = (iz as f64 + 0.5) * dx - 20.0;
                    let val = 0.3 + 40.0 * (-(cx * cx + cy * cy + cz * cz) / 36.0).exp();
                    let id = (ix * n_grid + iy) * n_grid + iz;
                    rho[id] = val;
                    rho_sum += val;
                }
            }
        }
        let mean_rho = rho_sum / (n_tot as f64);
        for v in &mut rho {
            *v /= mean_rho;
        }

        let a_box = 0.25_f64;
        let h_box = h0_inv_gyr / a_box.powf(1.5);
        let (phi_grid, gx, gy, gz) = poisson.solve_poisson_and_forces(&rho, a_box, false);

        let mut pos = Vec::with_capacity(n_tot);
        for &q in &t_iso.boundary_mesh.q_lagrangian {
            let ix = (q[0] / dx).round() as usize;
            let iy = (q[1] / dx).round() as usize;
            let iz = (q[2] / dx).round() as usize;
            if (2..=6).contains(&ix) && (2..=6).contains(&iy) && (2..=6).contains(&iz) {
                pos.push([20.0 - 0.5 * (q[0] - 20.0), q[1], q[2]]);
            } else {
                pos.push(q);
            }
        }
        let forces: Vec<[f64; 3]> = pos
            .iter()
            .map(|&p| poisson.interpolate_force_at(&gx, &gy, &gz, p))
            .collect();

        // Measure zero-velocity |W| first, then construct equal-K hot states with 2K/|W| >= 1.7:
        // one isotropic 3D dispersion and one 1D pancake dispersion along x only.
        let vel_zero = vec![[0.0; 3]; n_tot];
        let probe = t_iso.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &pos, &vel_zero, &forces, &phi_grid, &poisson, a_box, h_box, h0_inv_gyr, 1.0,
        );
        let target_v_sq = 1.7 * (-probe[0].potential_energy_spec).max(1e-6);
        let v_iso_comp = (target_v_sq / 3.0).sqrt() * a_box;
        let v_pan_comp = target_v_sq.sqrt() * a_box;

        let mut vel_iso = Vec::with_capacity(n_tot);
        let mut vel_aniso = Vec::with_capacity(n_tot);
        for &q in &t_iso.boundary_mesh.q_lagrangian {
            let ix = (q[0] / dx).round() as usize;
            let iy = (q[1] / dx).round() as usize;
            let iz = (q[2] / dx).round() as usize;
            let s0 = if ix % 2 == 0 { 1.0 } else { -1.0 };
            let s1 = if iy % 2 == 0 { 1.0 } else { -1.0 };
            let s2 = if iz % 2 == 0 { 1.0 } else { -1.0 };
            vel_iso.push([s0 * v_iso_comp, s1 * v_iso_comp, s2 * v_iso_comp]);
            vel_aniso.push([s0 * v_pan_comp, 0.0, 0.0]);
        }

        for (tracker, vel) in [(&mut t_iso, &vel_iso), (&mut t_aniso, &vel_aniso)] {
            for step in 1..=2usize {
                let a_s = a_box + 0.02 * (step as f64 - 1.0);
                let t_s = t_eds_from_a(a_s, t1_gyr);
                let h_s = h0_inv_gyr / a_s.powf(1.5);
                let states = tracker.boundary_mesh.evaluate_basins_tetpm_with_virial(
                    &pos, vel, &forces, &phi_grid, &poisson, a_s, h_s, h0_inv_gyr, 1.0,
                );
                advance_tracker_to_time(
                    tracker,
                    Some(&states),
                    "Phase2_TetPM_APSD",
                    step,
                    t_s,
                    1.0 / a_s - 1.0,
                    a_s,
                    a_s,
                    h_s,
                    DomainEvolutionMode::TetpmDirect,
                    500.0,
                    0,
                    0,
                    step,
                );
            }
        }

        let sub_iso = &t_iso.subdomains[0];
        let sub_aniso = &t_aniso.subdomains[0];
        assert!(t_iso.is_virialised[0] && t_aniso.is_virialised[0]);
        assert!(sub_iso.has_live_virial && sub_aniso.has_live_virial);
        assert!(
            sub_iso.pi_aniso < 0.25,
            "Expected low isotropic pi_aniso, got {}",
            sub_iso.pi_aniso
        );
        assert!(
            sub_aniso.pi_aniso > 0.85,
            "Expected high 1D pancake pi_aniso, got {}",
            sub_aniso.pi_aniso
        );
        for sub in [sub_iso, sub_aniso] {
            let f_iso = (1.0 - sub.pi_aniso * sub.pi_aniso / 3.0).clamp(2.0 / 3.0, 1.0);
            let eq19 = live_virial_scale_from_eq19(sub.a_turn, sub.virial_ratio_2k_w, f_iso);
            let eq19_with_solver_guard =
                eq19.clamp(0.35 * a_init, 1.25 * sub.a_turn.max(sub.a_vir_base * 1.5));
            assert!(
                (sub.a_vir_safe - eq19_with_solver_guard).abs() < 1e-12,
                "Live virial radius must follow paper Eq. (19) within the explicit numerical guard: got {}, expected {}",
                sub.a_vir_safe,
                eq19_with_solver_guard
            );
        }
        assert!(
            sub_aniso.a_vir_safe < 0.8 * sub_iso.a_vir_safe,
            "1D anisotropic Pi_ij (f_iso~2/3) must contract a_vir_safe below isotropic case: aniso={}, iso={}",
            sub_aniso.a_vir_safe,
            sub_iso.a_vir_safe
        );
        assert!(
            t_aniso.q_sub_gyr2[0] > t_iso.q_sub_gyr2[0],
            "Stronger contraction under anisotropic dispersion must raise post-collapse Q_k: aniso={}, iso={}",
            t_aniso.q_sub_gyr2[0],
            t_iso.q_sub_gyr2[0]
        );
    }

    #[test]
    fn test_smooth_virial_handover_without_radius_cannon_jump() {
        use crate::poisson::{GravityUnits, PoissonSolver3D};

        let n_grid = 8usize;
        let box_size = 40.0_f64;
        let a_init = 0.05_f64;
        let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

        let (bmesh, dom) = make_single_cell_cube_partition(n_grid, box_size, -0.30, 0.03);
        let mut tracker = DomainTracker::new(
            "smooth_handover".to_string(),
            0,
            bmesh,
            &dom,
            a_init,
            h0_inv_gyr,
            box_size,
        );
        // Set a deliberately stale 1D RZA virial scale much larger than the live compressed domain
        tracker.a_sub[0] = 0.1375;
        tracker.subdomains[0].will_collapse = true;
        tracker.subdomains[0].a_vir_base = 0.40;
        tracker.subdomains[0].a_vir_safe = 0.45;
        tracker.subdomains[0].t_gate = 10.0;

        let poisson = PoissonSolver3D::new(
            n_grid,
            box_size,
            GravityUnits::Cosmological {
                h0_inv_gyr,
                omega_m: 1.0,
            },
        );
        let dx = box_size / (n_grid as f64);
        let n_tot = n_grid * n_grid * n_grid;
        let mut rho = vec![0.4_f64; n_tot];
        let mut rho_sum = 0.0_f64;
        for ix in 0..n_grid {
            for iy in 0..n_grid {
                for iz in 0..n_grid {
                    let cx = (ix as f64 + 0.5) * dx - 20.0;
                    let cy = (iy as f64 + 0.5) * dx - 20.0;
                    let cz = (iz as f64 + 0.5) * dx - 20.0;
                    let val = 0.4 + 35.0 * (-(cx * cx + cy * cy + cz * cz) / 30.0).exp();
                    let id = (ix * n_grid + iy) * n_grid + iz;
                    rho[id] = val;
                    rho_sum += val;
                }
            }
        }
        let m_rho = rho_sum / (n_tot as f64);
        for v in &mut rho {
            *v /= m_rho;
        }

        let a_box = 0.25_f64;
        let h_box = h0_inv_gyr / a_box.powf(1.5);
        let (phi_grid, gx, gy, gz) = poisson.solve_poisson_and_forces(&rho, a_box, false);

        // Compress central domain strongly so V/V_lag < 0.25 -> live a_k (~0.1375) << 0.75 * stale a_vir_base (0.30)
        // Use small bound velocities so 2K/|W| <= 1.75 cleanly activates virialization
        let mut pos = Vec::with_capacity(n_tot);
        let mut vel = Vec::with_capacity(n_tot);
        for &q in &tracker.boundary_mesh.q_lagrangian {
            let ix = (q[0] / dx).round() as usize;
            let iy = (q[1] / dx).round() as usize;
            let iz = (q[2] / dx).round() as usize;
            if (2..=6).contains(&ix) && (2..=6).contains(&iy) && (2..=6).contains(&iz) {
                pos.push([
                    20.0 + 0.55 * (q[0] - 20.0),
                    20.0 + 0.55 * (q[1] - 20.0),
                    20.0 + 0.55 * (q[2] - 20.0),
                ]);
                let s = if ix % 2 == 0 { 1.0 } else { -1.0 };
                vel.push([s * 0.5, s * 0.25, 0.0]);
            } else {
                pos.push(q);
                vel.push([0.0, 0.0, 0.0]);
            }
        }
        let forces: Vec<[f64; 3]> = pos
            .iter()
            .map(|&p| poisson.interpolate_force_at(&gx, &gy, &gz, p))
            .collect();

        let states = tracker.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &pos, &vel, &forces, &phi_grid, &poisson, a_box, h_box, h0_inv_gyr, 1.0,
        );
        let mut prev_a = tracker.a_sub[0];
        for step in 1..=6usize {
            let a_s = a_box + 0.005 * (step as f64 - 1.0);
            let t_s = t_eds_from_a(a_s, t1_gyr);
            let h_s = h0_inv_gyr / a_s.powf(1.5);
            advance_tracker_to_time(
                &mut tracker,
                Some(&states),
                "Phase2_TetPM_APSD",
                step,
                t_s,
                1.0 / a_s - 1.0,
                a_s,
                a_s,
                h_s,
                DomainEvolutionMode::TetpmDirect,
                400.0,
                0,
                0,
                0,
            );
            let a_curr = tracker.a_sub[0];
            if step >= 2 {
                assert!(
                    a_curr <= prev_a * 1.15 && tracker.q_sub_gyr2[0].is_finite(),
                    "Virial handover must be smooth without upward cannon bounce at step {}: prev_a={}, curr_a={}, Q={}",
                    step,
                    prev_a,
                    a_curr,
                    tracker.q_sub_gyr2[0]
                );
            }
            prev_a = a_curr;
        }
        assert!(
            tracker.is_virialised[0],
            "Compressed bound halo should enter virial regime cleanly"
        );
    }

    #[test]
    fn test_backreaction_predictor_corrector_preview_and_commit_consistency() {
        let n_grid = 8usize;
        let box_size = 40.0_f64;
        let a_init = 0.05_f64;
        let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

        let (bmesh, dom) = make_single_cell_cube_partition(n_grid, box_size, -0.20, 0.01);
        let mut tracker = DomainTracker::new(
            "pc_consistency".to_string(),
            0,
            bmesh,
            &dom,
            a_init,
            h0_inv_gyr,
            box_size,
        );

        let a_s = 0.12_f64;
        let t_start = tracker.prev_t_gyr;
        let t_end = t_eds_from_a(a_s, t1_gyr);
        let h_sync = 1.08 * (h0_inv_gyr / a_s.powf(1.5));

        let use_virial = prepare_virial_and_triggers(
            &mut tracker,
            None,
            t_start,
            t_end,
            a_s,
            h_sync,
            DomainEvolutionMode::TetpmDirect,
        );

        let a_before = tracker.a_sub.clone();
        let q_prev_total = preview_backreaction_q_from_prepared(
            &tracker,
            None,
            &use_virial,
            t_start,
            t_end,
            a_s,
            h_sync,
            DomainEvolutionMode::TetpmDirect,
            BackreactionEstimator::Total,
        );
        let q_prev_biscale = preview_backreaction_q_from_prepared(
            &tracker,
            None,
            &use_virial,
            t_start,
            t_end,
            a_s,
            h_sync,
            DomainEvolutionMode::TetpmDirect,
            BackreactionEstimator::Biscale,
        );

        // Preview calls must be pure (no state or history mutation)
        assert_eq!(tracker.history.len(), 0);
        assert_eq!(tracker.a_sub, a_before);

        commit_tracker_step(
            &mut tracker,
            None,
            &use_virial,
            "Phase2_TetPM_APSD",
            1,
            t_start,
            t_end,
            1.0 / a_s - 1.0,
            a_s,
            a_s,
            h_sync,
            DomainEvolutionMode::TetpmDirect,
            250.0,
            0,
            0,
            0,
        );

        let rec = tracker.history.last().expect("Expected committed history");
        assert!(
            (rec.q_total_gyr2 - q_prev_total).abs() < 1e-14,
            "Preview and commit Q_tot must agree: preview={}, commit={}",
            q_prev_total,
            rec.q_total_gyr2
        );
        assert!(
            (rec.q_biscale_gyr2 - q_prev_biscale).abs() < 1e-14,
            "Preview and commit Q_biscale must agree: preview={}, commit={}",
            q_prev_biscale,
            rec.q_biscale_gyr2
        );
    }

    #[test]
    fn test_phase1_to_phase2_z_switch_continuity_tetpm_direct() {
        let n_grid = 8usize;
        let box_size = 64.0_f64;
        let a_start = 0.02_f64;
        let a_switch = 0.05_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0_inv_gyr = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

        // Build a smooth 3D Zel'dovich displacement + velocity sheet at a_start
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let dx = box_size / (n_grid as f64);
        let k = 2.0 * std::f64::consts::PI / box_size;
        let amp = 0.02_f64 * box_size / (2.0 * std::f64::consts::PI);
        let h_start_kmsmpc = h0_kmsmpc / a_start.powf(1.5);
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = sheet.idx(ix, iy, iz);
                    let px = amp * (k * qx).sin();
                    let py = 0.5 * amp * (k * qy).sin();
                    let pz = -0.3 * amp * (k * qz).sin();
                    sheet.psi_x[idx] = px;
                    sheet.psi_y[idx] = py;
                    sheet.psi_z[idx] = pz;
                    sheet.x[idx] = (qx + px).rem_euclid(box_size);
                    sheet.y[idx] = (qy + py).rem_euclid(box_size);
                    sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                    sheet.vx[idx] = a_start * h_start_kmsmpc * px;
                    sheet.vy[idx] = a_start * h_start_kmsmpc * py;
                    sheet.vz[idx] = a_start * h_start_kmsmpc * pz;
                }
            }
        }

        let unit_scale_init = a_start.sqrt() / h0_kmsmpc;
        let cells_init = crate::watershed::compute_cell_quantities(&sheet, unit_scale_init);
        let ws_p = crate::watershed::compute_watershed_partition_full(&sheet, &cells_init, 8);
        let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_p);
        let ws_inputs: Vec<DomainInput> = ws_p
            .basins
            .iter()
            .map(|b| DomainInput {
                w_lagrangian: b.w_lagrangian,
                i_av: b.i_av,
                ii_av: b.ii_av,
                iii_av: b.iii_av,
                sigma_v_kms: b.sigma_v,
                l_eff_mpc: b.l_eff_mpch / H_EFF_REF,
            })
            .collect();
        let mut ws_tracker = DomainTracker::new(
            "twd_cont".to_string(),
            0,
            ws_bmesh,
            &ws_inputs,
            a_start,
            h0_inv_gyr,
            box_size,
        );

        // Phase 1: evaluate at a_start and a_switch via boundary_mesh.evaluate_basins_tetpm
        let n_total = n_grid * n_grid * n_grid;
        let mut p1_pos = vec![[0.0_f64; 3]; n_total];
        let mut p1_vel = vec![[0.0_f64; 3]; n_total];
        for (i_sample, &a_curr) in [a_start, a_switch].iter().enumerate() {
            let f_grow = a_curr / a_start;
            let v_grow = f_grow.sqrt();
            let u_scale = a_curr / KMS_PER_MPCGYR;
            for ix in 0..n_grid {
                let qx = (ix as f64) * dx;
                for iy in 0..n_grid {
                    let qy = (iy as f64) * dx;
                    for iz in 0..n_grid {
                        let qz = (iz as f64) * dx;
                        let idx = sheet.idx(ix, iy, iz);
                        p1_pos[idx] = [
                            (qx + f_grow * sheet.psi_x[idx]).rem_euclid(box_size),
                            (qy + f_grow * sheet.psi_y[idx]).rem_euclid(box_size),
                            (qz + f_grow * sheet.psi_z[idx]).rem_euclid(box_size),
                        ];
                        p1_vel[idx] = [
                            sheet.vx[idx] * v_grow * u_scale,
                            sheet.vy[idx] * v_grow * u_scale,
                            sheet.vz[idx] * v_grow * u_scale,
                        ];
                    }
                }
            }
            let b_states = ws_tracker
                .boundary_mesh
                .evaluate_basins_tetpm(&p1_pos, &p1_vel, a_curr);
            let t_curr = t_eds_from_a(a_curr, t1_gyr);
            let h_curr = h0_inv_gyr / a_curr.powf(1.5);
            advance_tracker_to_time(
                &mut ws_tracker,
                Some(&b_states),
                "Phase1_AnalyticRZA",
                i_sample,
                t_curr,
                1.0 / a_curr - 1.0,
                a_curr,
                a_curr,
                h_curr,
                DomainEvolutionMode::TetpmDirect,
                0.0,
                0,
                0,
                0,
            );
        }

        // Handover to TetPM at a_switch and take 1 small step
        sheet.advance_analytic_eds(a_start, a_switch);
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for i in 0..n_total {
            pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
        }
        let u_scale_sw = a_switch / KMS_PER_MPCGYR;
        let vel: Vec<[f64; 3]> = (0..n_total)
            .map(|i| {
                [
                    sheet.vx[i] * u_scale_sw,
                    sheet.vy[i] * u_scale_sw,
                    sheet.vz[i] * u_scale_sw,
                ]
            })
            .collect();
        let t_switch = t_eds_from_a(a_switch, t1_gyr);
        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e12,
            pos,
            vel,
            tets,
            h0_inv_gyr,
            1.0,
            a_switch,
            t_switch,
            CosmologyMode::EdS,
            ApsdConfig::default(),
        );
        let diag = sim.step(Some(0.01));
        let h_box = h0_inv_gyr / diag.a_d.powf(1.5);
        let p2_states = ws_tracker
            .boundary_mesh
            .evaluate_basins_tetpm(&sim.pos, &sim.vel, diag.a_d);
        advance_tracker_to_time(
            &mut ws_tracker,
            Some(&p2_states),
            "Phase2_TetPM_APSD",
            1,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            diag.a_d,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );

        let r0 = &ws_tracker.history[0];
        let r1 = &ws_tracker.history[1]; // Phase 1 at a_switch
        let r2 = &ws_tracker.history[2]; // Phase 2 step 1

        // Exact a_eff == a_box continuity in TWD
        assert!((r1.a_eff - r1.a_box).abs() < 1e-12);
        assert!((r2.a_eff - r2.a_box).abs() < 1e-12);
        // C0/C1 continuity of f_void, om_m_eff, om_r_eff, q_eff across z_switch
        let dfv_p1 = (r1.f_void - r0.f_void) / (r1.a_box - r0.a_box);
        let fv_pred = r1.f_void + dfv_p1 * (r2.a_box - r1.a_box);
        assert!(
            (r2.f_void - fv_pred).abs() < 5e-4,
            "f_void C1 jump across z_switch: p1={}, p2={}, pred={}",
            r1.f_void,
            r2.f_void,
            fv_pred
        );
        assert!((r2.om_m_eff - r1.om_m_eff).abs() < 1e-4);
        assert!((r2.om_r_eff - r1.om_r_eff).abs() < 1e-4);
        assert!((r2.q_eff - r1.q_eff).abs() < 1e-4);
        // Exact Buchert Hamiltonian constraint Om_m + Om_R + Om_Q == 1 without double-counted (1 - I_i)
        for (label, rec) in [("p1_start", r0), ("p1_switch", r1), ("p2_step1", r2)] {
            let h_sum = rec.om_m_eff + rec.om_r_eff + rec.om_q_eff;
            assert!(
                (h_sum - 1.0).abs() < 1e-12,
                "{} Hamiltonian closure mismatch: {}",
                label,
                h_sum
            );
        }
    }

    #[test]
    fn test_apply_hierarchical_merge_preserves_buchert_ad_hd_and_qd() {
        let n = 8usize;
        let box_size = 16.0_f64;
        let n_tot = n * n * n;
        let mut cell_basin_id = vec![0usize; n_tot];
        // 4 domains along x (2 slices each)
        for ix in 0..n {
            let b = ix / 2;
            for iy in 0..n {
                for iz in 0..n {
                    cell_basin_id[(ix * n + iy) * n + iz] = b;
                }
            }
        }
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n,
            box_size,
            4,
            cell_basin_id,
            vec![0.25; 4],
            vec![false, false, true, true],
        );
        let inputs = vec![
            DomainInput { w_lagrangian: 0.25, i_av: -0.04, ii_av: 0.0005, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
            DomainInput { w_lagrangian: 0.25, i_av: -0.02, ii_av: 0.0002, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
            DomainInput { w_lagrangian: 0.25, i_av:  0.03, ii_av: 0.0003, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
            DomainInput { w_lagrangian: 0.25, i_av:  0.03, ii_av: 0.0003, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
        ];
        let mut tracker = DomainTracker::new(
            "merge_test".to_string(),
            0,
            bmesh,
            &inputs,
            0.02,
            0.05,
            box_size,
        );
        tracker.hierarchical_merge = true;
        tracker.live_virial_gate = true;
        for sub in &mut tracker.subdomains {
            sub.use_live_gate = true;
        }
        // Assign distinct late-time states with self-consistent Raychaudhuri addot_sub
        tracker.a_sub = vec![0.30, 0.45, 0.90, 0.95];
        tracker.adot_sub = vec![-0.02, 0.03, 0.09, 0.11];
        tracker.q_sub_gyr2 = vec![0.015, 0.008, -0.001, -0.002];
        tracker.r_curv_sub_gyr2 = vec![0.05, 0.03, -0.04, -0.05];
        for k in 0..4 {
            let ak = tracker.a_sub[k];
            let ac = tracker.subdomains[k].a_const;
            tracker.addot_sub[k] = (1.0 / 3.0) * (tracker.q_sub_gyr2[k] * ak - ac / (ak * ak));
        }
        tracker.is_virialised = vec![true, false, false, false];

        let eval_global = |tr: &DomainTracker| -> (f64, f64, f64, f64) {
            let mut v_tot = 0.0;
            let mut vh = 0.0;
            let mut v_ddot = 0.0;
            for k in 0..tr.subdomains.len() {
                let w = tr.subdomains[k].w_lag;
                let a = tr.a_sub[k];
                let adot = tr.adot_sub[k];
                let addot = tr.addot_sub[k];
                let v = w * a.powi(3);
                v_tot += v;
                vh += v * (adot / a);
                v_ddot += w * (6.0 * a * adot * adot + 3.0 * a * a * addot);
            }
            let a_d = v_tot.cbrt();
            let h_d = vh / v_tot;
            let adot_d = a_d * h_d;
            let addot_d = (v_ddot - 6.0 * a_d * adot_d * adot_d) / (3.0 * a_d * a_d);
            let mut q_tot = 0.0;
            for k in 0..tr.subdomains.len() {
                let lam = tr.subdomains[k].w_lag * tr.a_sub[k].powi(3) / v_tot;
                let hk = tr.adot_sub[k] / tr.a_sub[k];
                q_tot += lam * tr.q_sub_gyr2[k] + 6.0 * lam * (hk - h_d).powi(2);
            }
            (a_d, h_d, q_tot, addot_d)
        };

        let (a_before, h_before, q_before, addot_before) = eval_global(&tracker);
        tracker.apply_hierarchical_merge(&[0, 0, 1, 2], 3, 5.0, DomainEvolutionMode::Rza2);
        let (a_after, h_after, q_after, addot_after) = eval_global(&tracker);

        assert!((a_after - a_before).abs() < 1e-14, "a_D jump: {} vs {}", a_before, a_after);
        assert!((h_after - h_before).abs() < 1e-14, "H_D jump: {} vs {}", h_before, h_after);
        assert!((q_after - q_before).abs() < 1e-14, "Q_D Buchert-Carfora jump: {} vs {}", q_before, q_after);
        assert!(
            (addot_after - addot_before).abs() < 1e-13,
            "addot_D jump across merge: {} vs {}",
            addot_before,
            addot_after
        );
        assert_eq!(tracker.subdomains.len(), 3);
        assert_eq!(tracker.cumulative_merges, 1);

        // Verify C^0 continuity of Q_c and addot_c across the ODE RHS at t_merge^+
        let (a0_ode, _adot0_ode, addot0_ode) = evolve_subdomain_ode(
            &tracker.subdomains[0],
            SubdomainOdeKind::Rza2WithVirialGate,
            5.0,
            5.0,
            tracker.t1_gyr,
            tracker.a_init,
            [tracker.a_sub[0], tracker.adot_sub[0]],
        );
        let q0_ode = 3.0 * (addot0_ode / a0_ode)
            + tracker.subdomains[0].a_const / a0_ode.powi(3);
        assert!(
            (q0_ode - tracker.q_sub_gyr2[0]).abs() < 1e-12,
            "Q_c discontinuous at t_merge^+: ode={} vs merged={}",
            q0_ode,
            tracker.q_sub_gyr2[0]
        );
        assert!(
            (addot0_ode - tracker.addot_sub[0]).abs() < 1e-12,
            "addot_c discontinuous at t_merge^+: ode={} vs merged={}",
            addot0_ode,
            tracker.addot_sub[0]
        );
    }

    #[test]
    fn test_dummy_merge_identical_domains_invariant_across_ode_step() {
        let n = 8usize;
        let box_size = 16.0_f64;
        let mut cell_basin_id = vec![0usize; n * n * n];
        for ix in 0..n {
            let b = ix / 2;
            for iy in 0..n {
                for iz in 0..n {
                    cell_basin_id[(ix * n + iy) * n + iz] = b;
                }
            }
        }
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n,
            box_size,
            4,
            cell_basin_id,
            vec![0.25; 4],
            vec![false, false, true, true],
        );
        let inputs = vec![
            DomainInput { w_lagrangian: 0.25, i_av: -0.03, ii_av: 0.0003, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
            DomainInput { w_lagrangian: 0.25, i_av: -0.03, ii_av: 0.0003, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
            DomainInput { w_lagrangian: 0.25, i_av:  0.03, ii_av: 0.0003, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
            DomainInput { w_lagrangian: 0.25, i_av:  0.03, ii_av: 0.0003, iii_av: 0.0, sigma_v_kms: 10.0, l_eff_mpc: 4.0 },
        ];

        for &(mode, live_gate) in &[
            (DomainEvolutionMode::TetpmDirect, true),
            (DomainEvolutionMode::TetpmDirect, false),
            (DomainEvolutionMode::Rza2, true),
            (DomainEvolutionMode::Rza2, false),
        ] {
            let mut tr_ref = DomainTracker::new(
                "ref".into(),
                0,
                bmesh.clone(),
                &inputs,
                0.02,
                0.05,
                box_size,
            );
            tr_ref.hierarchical_merge = true;
            tr_ref.live_virial_gate = live_gate;
            tr_ref.virial_damp_coeff = if live_gate { 1.0 } else { 2.0 };
            let t_merge = (tr_ref.subdomains[0].t_coll_exact + 0.5).max(5.0);
            tr_ref.a_sub = vec![0.35, 0.35, 0.90, 0.90];
            tr_ref.adot_sub = vec![-0.01, -0.01, 0.09, 0.09];
            tr_ref.is_virialised = vec![true, true, false, false];
            for (k, s) in tr_ref.subdomains.iter_mut().enumerate() {
                let a_const_eff =
                    if mode == DomainEvolutionMode::TetpmDirect && tr_ref.is_virialised[k] {
                        tr_ref.a_const_lag
                    } else {
                        s.a_const
                    };
                s.use_live_gate = live_gate;
                s.damp_coeff = tr_ref.virial_damp_coeff;
                s.s_vir_live = 0.8;
                s.t_gate = (t_merge - 3.0).max(0.5);
                s.omega_vir = ((2.0 * a_const_eff) / (3.0 * s.a_vir_safe.powi(3))).sqrt();
                // Sync initial addot_sub & q_sub_gyr2 with the exact ODE state at t_merge
                let kind = if mode == DomainEvolutionMode::TetpmDirect && tr_ref.is_virialised[k] {
                    SubdomainOdeKind::DirectPostCollapseVirial {
                        a_const_lag: tr_ref.a_const_lag,
                    }
                } else {
                    SubdomainOdeKind::Rza2WithVirialGate
                };
                let (ak, _adotk, addotk) = evolve_subdomain_ode(
                    s,
                    kind,
                    t_merge,
                    t_merge,
                    tr_ref.t1_gyr,
                    tr_ref.a_init,
                    [tr_ref.a_sub[k], tr_ref.adot_sub[k]],
                );
                tr_ref.addot_sub[k] = addotk;
                tr_ref.q_sub_gyr2[k] = 3.0 * (addotk / ak) + a_const_eff / ak.powi(3);
            }

            let mut tr_mrg = tr_ref.clone();
            tr_mrg.apply_hierarchical_merge(&[0, 0, 1, 2], 3, t_merge, mode);

            assert!(
                tr_mrg.subdomains[0].q_merge_mem.abs() < 1e-13,
                "mode={:?} live={} expected zero q_merge_mem for identical merge, got {}",
                mode,
                live_gate,
                tr_mrg.subdomains[0].q_merge_mem
            );
            assert!((tr_mrg.subdomains[0].s_vir_live - 0.8).abs() < 1e-14);
            assert!(tr_mrg.subdomains[0].r_gyr_init > 0.0);

            // Evolve both unmerged and merged trackers over 5 ODE steps (t_merge -> t_merge + 0.5 Gyr)
            let evolve_tracker = |tr: &mut DomainTracker, t0: f64, t1: f64| -> (f64, f64, f64) {
                let mut evolved = Vec::with_capacity(tr.subdomains.len());
                for k in 0..tr.subdomains.len() {
                    let s = &tr.subdomains[k];
                    let is_vir = tr.is_virialised[k];
                    let kind = if mode == DomainEvolutionMode::TetpmDirect && is_vir {
                        SubdomainOdeKind::DirectPostCollapseVirial {
                            a_const_lag: tr.a_const_lag,
                        }
                    } else {
                        SubdomainOdeKind::Rza2WithVirialGate
                    };
                    let (ak, adotk, addotk) = evolve_subdomain_ode(
                        s,
                        kind,
                        t0,
                        t1,
                        tr.t1_gyr,
                        tr.a_init,
                        [tr.a_sub[k], tr.adot_sub[k]],
                    );
                    let a_const_eff = if mode == DomainEvolutionMode::TetpmDirect && is_vir {
                        tr.a_const_lag
                    } else {
                        s.a_const
                    };
                    let hk = adotk / ak;
                    let qk = 3.0 * (addotk / ak) + a_const_eff / ak.powi(3);
                    let rk = 4.0 * a_const_eff / ak.powi(3) - 6.0 * hk * hk - qk;
                    tr.a_sub[k] = ak;
                    tr.adot_sub[k] = adotk;
                    tr.addot_sub[k] = addotk;
                    tr.q_sub_gyr2[k] = qk;
                    evolved.push((ak, adotk, addotk, qk, rk, is_vir));
                }
                let agg = aggregate_bob26_domains(&tr.subdomains, tr.gm_const, &evolved);
                (agg.a_eff, agg.h_eff_inv_gyr, agg.q_total_box)
            };

            for step_i in 0..5 {
                let t0 = t_merge + 0.1 * (step_i as f64);
                let t1 = t0 + 0.1;
                let (a_r, h_r, q_r) = evolve_tracker(&mut tr_ref, t0, t1);
                let (a_m, h_m, q_m) = evolve_tracker(&mut tr_mrg, t0, t1);
                assert!(
                    (a_r - a_m).abs() < 1e-13,
                    "Dummy merge a_D drift (mode={:?}, live={}, step={}): {} vs {}",
                    mode, live_gate, step_i, a_r, a_m
                );
                assert!(
                    (h_r - h_m).abs() < 1e-13,
                    "Dummy merge H_D drift (mode={:?}, live={}, step={}): {} vs {}",
                    mode, live_gate, step_i, h_r, h_m
                );
                assert!(
                    (q_r - q_m).abs() < 1e-12,
                    "Dummy merge Q_D drift (mode={:?}, live={}, step={}): {} vs {}",
                    mode, live_gate, step_i, q_r, q_m
                );
            }
        }
    }

    #[test]
    fn test_ltb_two_domain_local_curvature_void_and_overdensity() {
        let n_grid = 16usize;
        let box_size = 64.0_f64;
        let h0 = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_init = 0.05_f64;
        let t_init = t_eds_from_a(a_init, t1_gyr);
        let k = 2.0 * std::f64::consts::PI / box_size;
        let half_l = 0.5 * box_size;

        // 3D isotropic LTB-like periodic perturbation:
        // center (L/2, L/2, L/2) is a spherical-core overdensity (I < 0),
        // corners form the compensating underdense void (I > 0).
        let psi_amp = 0.04_f64;
        let dx_sheet = box_size / (n_grid as f64);
        let n_tot = n_grid * n_grid * n_grid;

        let mut pos_init = Vec::with_capacity(n_tot);
        let mut vel_init = Vec::with_capacity(n_tot);
        let mut cell_basin_id = vec![0usize; n_tot];
        let mut over_count = 0usize;
        let mut i_sum_over = 0.0_f64;
        let mut i_sum_void = 0.0_f64;

        for ix in 0..n_grid {
            let qx = (ix as f64) * dx_sheet;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx_sheet;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx_sheet;
                    let idx = (ix * n_grid + iy) * n_grid + iz;
                    let sx = (k * (qx - half_l)).sin();
                    let sy = (k * (qy - half_l)).sin();
                    let sz = (k * (qz - half_l)).sin();

                    let psi = [
                        -(psi_amp / k) * sx,
                        -(psi_amp / k) * sy,
                        -(psi_amp / k) * sz,
                    ];
                    pos_init.push([
                        (qx + psi[0]).rem_euclid(box_size),
                        (qy + psi[1]).rem_euclid(box_size),
                        (qz + psi[2]).rem_euclid(box_size),
                    ]);
                    // Growing-mode EdS supercomoving velocity u = H_0 * a^{1/2} * psi
                    let v_fac = h0 * a_init.sqrt();
                    vel_init.push([v_fac * psi[0], v_fac * psi[1], v_fac * psi[2]]);

                    let i_loc = -psi_amp
                        * ((k * (qx - half_l)).cos()
                            + (k * (qy - half_l)).cos()
                            + (k * (qz - half_l)).cos());
                    if i_loc <= 0.0 {
                        cell_basin_id[idx] = 0;
                        over_count += 1;
                        i_sum_over += i_loc;
                    } else {
                        cell_basin_id[idx] = 1;
                        i_sum_void += i_loc;
                    }
                }
            }
        }

        let void_count = n_tot - over_count;
        assert!(over_count > 0 && void_count > 0);
        let w0 = (over_count as f64) / (n_tot as f64);
        let w1 = 1.0 - w0;
        let i0 = i_sum_over / (over_count as f64);
        let i1 = i_sum_void / (void_count as f64);

        let make_tracker = || {
            let bmesh = LagrangianBoundaryMesh::from_cell_partition(
                n_grid,
                box_size,
                2,
                cell_basin_id.clone(),
                vec![w0, w1],
                vec![false, true],
            );
            let dom_inputs = vec![
                DomainInput {
                    w_lagrangian: w0,
                    i_av: i0,
                    ii_av: (i0 * i0) / 3.0,
                    iii_av: (i0 * i0 * i0) / 27.0,
                    sigma_v_kms: 0.0,
                    l_eff_mpc: (w0 * box_size.powi(3)).cbrt(),
                },
                DomainInput {
                    w_lagrangian: w1,
                    i_av: i1,
                    ii_av: (i1 * i1) / 3.0,
                    iii_av: (i1 * i1 * i1) / 27.0,
                    sigma_v_kms: 0.0,
                    l_eff_mpc: (w1 * box_size.powi(3)).cbrt(),
                },
            ];
            DomainTracker::new(
                "ltb".to_string(),
                0,
                bmesh,
                &dom_inputs,
                a_init,
                h0,
                box_size,
            )
        };

        let run_pair = |enable_local_curv: bool| {
            let mut tr = make_tracker();
            let mut sim = TetPmSimulation::new_with_params(
                n_grid,
                box_size,
                1.0e14,
                pos_init.clone(),
                vel_init.clone(),
                Vec::new(),
                h0,
                1.0,
                a_init,
                t_init,
                CosmologyMode::Backreaction,
                crate::apsd::ApsdConfig::disabled(),
            );
            if enable_local_curv {
                sim.update_local_curvature_fields(
                    &tr.boundary_mesh.vertex_basin_id,
                    &tr.a_sub,
                    &tr.r_curv_sub_gyr2,
                );
                sim.recompute_forces();
            }

            for step in 1..=20 {
                let diag = sim.step(Some(0.25));
                let h_box = sim.hubble_inv_gyr();
                let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
                    &sim.pos,
                    &sim.vel,
                    &sim.forces,
                    &sim.last_phi_grid,
                    &sim.poisson,
                    diag.a_d,
                    h_box,
                    sim.h0_inv_gyr,
                    sim.omega_m,
                );
                let t_start_step = tr.prev_t_gyr;
                let use_vir = prepare_virial_and_triggers(
                    &mut tr,
                    Some(&b_states),
                    t_start_step,
                    diag.t_cosmic_gyr,
                    diag.a_d,
                    h_box,
                    DomainEvolutionMode::TetpmDirect,
                );
                let q_pred = preview_backreaction_q_from_prepared(
                    &tr,
                    Some(&b_states),
                    &use_vir,
                    t_start_step,
                    diag.t_cosmic_gyr,
                    diag.a_d,
                    h_box,
                    DomainEvolutionMode::TetpmDirect,
                    BackreactionEstimator::Total,
                );
                let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
                commit_tracker_step(
                    &mut tr,
                    Some(&b_states),
                    &use_vir,
                    "Phase2_TetPM_APSD",
                    step,
                    t_start_step,
                    diag.t_cosmic_gyr,
                    1.0 / diag.a_d - 1.0,
                    a_eds_from_t(diag.t_cosmic_gyr, t1_gyr),
                    diag.a_d,
                    h_r,
                    DomainEvolutionMode::TetpmDirect,
                    diag.max_velocity_kms,
                    0,
                    0,
                    0,
                );
                let q_final = tr.history.last().unwrap().q_total_gyr2;
                sim.refine_backreaction_step(q_final);
                if enable_local_curv {
                    sim.update_local_curvature_fields(
                        &tr.boundary_mesh.vertex_basin_id,
                        &tr.a_sub,
                        &tr.r_curv_sub_gyr2,
                    );
                }
            }
            (sim, tr)
        };

        let (_sim_flat, tr_flat) = run_pair(false);
        let (sim_curv, tr_curv) = run_pair(true);

        // 1. Exact T^3 zero-mean force preservation
        let mut f_sum = [0.0_f64; 3];
        for f in &sim_curv.forces {
            f_sum[0] += f[0];
            f_sum[1] += f[1];
            f_sum[2] += f[2];
        }
        let f_mean_norm = (f_sum[0] * f_sum[0] + f_sum[1] * f_sum[1] + f_sum[2] * f_sum[2]).sqrt()
            / (n_tot as f64);
        assert!(
            f_mean_norm < 1e-10,
            "Periodic T^3 zero-mean force violated: {:.3e}",
            f_mean_norm
        );

        // 2. Local spatial curvature signs: positive in overdensity, negative in void
        assert!(
            tr_curv.r_curv_sub_gyr2[0] > 0.0,
            "Expected positive curvature in overdensity, got {}",
            tr_curv.r_curv_sub_gyr2[0]
        );
        assert!(
            tr_curv.r_curv_sub_gyr2[1] < 0.0,
            "Expected negative curvature in void, got {}",
            tr_curv.r_curv_sub_gyr2[1]
        );

        // 3. Domain scale hierarchy: a_void > a_box > a_over
        assert!(tr_curv.a_sub[1] > sim_curv.a_d);
        assert!(sim_curv.a_d > tr_curv.a_sub[0]);

        // 4. Local curvature enhances void expansion & overdensity collapse vs flat T^3
        assert!(
            tr_curv.a_sub[1] > tr_flat.a_sub[1],
            "Void should expand faster with negative local curvature: {} vs {}",
            tr_curv.a_sub[1],
            tr_flat.a_sub[1]
        );
        assert!(
            tr_curv.a_sub[0] < tr_flat.a_sub[0],
            "Overdensity should collapse deeper with positive local curvature: {} vs {}",
            tr_curv.a_sub[0],
            tr_flat.a_sub[0]
        );

        // 5. Buchert Hamiltonian constraint closure
        let last = tr_curv.history.last().unwrap();
        assert!(
            (last.om_m_eff + last.om_r_eff + last.om_q_eff - 1.0).abs() < 1e-10,
            "Buchert Hamiltonian closure violated: sum = {}",
            last.om_m_eff + last.om_r_eff + last.om_q_eff
        );
    }

    #[test]
    fn test_local_curvature_preserves_eds_linear_growth_rate() {
        let n_grid = 16usize;
        let box_size = 64.0_f64;
        let h0 = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_init = 0.05_f64;
        let t_init = t_eds_from_a(a_init, t1_gyr);
        let k = 2.0 * std::f64::consts::PI / box_size;

        // Strictly linear 1D plane wave: delta(a_init) = 0.002 << 1
        let psi_amp = 0.002 / a_init;
        let dx_amp = (a_init * psi_amp) / k;
        let u_amp = (h0 * a_init.powf(1.5) * psi_amp) / k;
        let dx_sheet = box_size / (n_grid as f64);
        let n_tot = n_grid * n_grid * n_grid;

        let mut pos_init = Vec::with_capacity(n_tot);
        let mut vel_init = Vec::with_capacity(n_tot);
        let mut q_x = Vec::with_capacity(n_tot);
        let mut cell_basin_id = vec![0usize; n_tot];
        let mut over_count = 0usize;
        let mut i_sum_over = 0.0_f64;
        let mut i_sum_void = 0.0_f64;

        for ix in 0..n_grid {
            let xq = (ix as f64) * dx_sheet;
            let s = (k * xq).sin();
            let c = (k * xq).cos();
            let i_loc = (a_init * psi_amp) * c;
            let bid = if i_loc <= 0.0 { 0 } else { 1 };
            for iy in 0..n_grid {
                for iz in 0..n_grid {
                    let idx = (ix * n_grid + iy) * n_grid + iz;
                    q_x.push(xq);
                    pos_init.push([(xq + dx_amp * s).rem_euclid(box_size), (iy as f64) * dx_sheet, (iz as f64) * dx_sheet]);
                    vel_init.push([u_amp * s, 0.0, 0.0]);
                    cell_basin_id[idx] = bid;
                    if bid == 0 {
                        over_count += 1;
                        i_sum_over += i_loc;
                    } else {
                        i_sum_void += i_loc;
                    }
                }
            }
        }

        let w0 = (over_count as f64) / (n_tot as f64);
        let w1 = 1.0 - w0;
        let i0 = i_sum_over / (over_count as f64);
        let i1 = i_sum_void / ((n_tot - over_count) as f64);
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            cell_basin_id,
            vec![w0, w1],
            vec![false, true],
        );
        let dom_inputs = vec![
            DomainInput {
                w_lagrangian: w0,
                i_av: i0,
                ii_av: 0.0,
                iii_av: 0.0,
                sigma_v_kms: 0.0,
                l_eff_mpc: (w0 * box_size.powi(3)).cbrt(),
            },
            DomainInput {
                w_lagrangian: w1,
                i_av: i1,
                ii_av: 0.0,
                iii_av: 0.0,
                sigma_v_kms: 0.0,
                l_eff_mpc: (w1 * box_size.powi(3)).cbrt(),
            },
        ];
        let mut tr = DomainTracker::new("lin".to_string(), 0, bmesh, &dom_inputs, a_init, h0, box_size);

        let rms_disp = |positions: &[[f64; 3]]| -> f64 {
            let inv_box = 1.0 / box_size;
            let sum_sq: f64 = positions
                .iter()
                .zip(&q_x)
                .map(|(p, &xq)| {
                    let mut d = p[0] - xq;
                    d -= box_size * (d * inv_box).round();
                    d * d
                })
                .sum();
            (sum_sq / (positions.len() as f64)).sqrt()
        };
        let rms_init = rms_disp(&pos_init);

        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos_init,
            vel_init,
            Vec::new(),
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::Backreaction,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim.update_local_curvature_fields(
            &tr.boundary_mesh.vertex_basin_id,
            &tr.a_sub,
            &tr.r_curv_sub_gyr2,
        );
        sim.recompute_forces();

        let mut step = 0usize;
        while sim.a_d < 0.25 {
            step += 1;
            let diag = sim.step(None);
            let h_box = sim.hubble_inv_gyr();
            let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
                &sim.pos,
                &sim.vel,
                &sim.forces,
                &sim.last_phi_grid,
                &sim.poisson,
                diag.a_d,
                h_box,
                sim.h0_inv_gyr,
                sim.omega_m,
            );
            advance_tracker_to_time(
                &mut tr,
                Some(&b_states),
                "Phase2_TetPM_APSD",
                step,
                diag.t_cosmic_gyr,
                1.0 / diag.a_d - 1.0,
                a_eds_from_t(diag.t_cosmic_gyr, t1_gyr),
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
                diag.max_velocity_kms,
                0,
                0,
                0,
            );
            let q_final = tr.history.last().unwrap().q_total_gyr2;
            sim.refine_backreaction_step(q_final);
            sim.update_local_curvature_fields(
                &tr.boundary_mesh.vertex_basin_id,
                &tr.a_sub,
                &tr.r_curv_sub_gyr2,
            );
        }

        let growth_measured = rms_disp(&sim.pos) / rms_init;
        let growth_expected = sim.a_d / a_init;
        let rel_err = (growth_measured - growth_expected).abs() / growth_expected;
        assert!(
            rel_err < 0.03,
            "Linear growth double-counting detected with local curvature: measured {:.4} vs expected {:.4} (rel_err={:.4})",
            growth_measured,
            growth_expected,
            rel_err
        );
    }
}
