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
use crate::curvature::{CurvatureCouplingTier, HamiltonianSlicing};
#[cfg(test)]
use crate::deposit::generate_kuhn_mesh;
use crate::grafic::read_grafic_header;
use crate::integrator::{CosmologyMode, TetPmSimulation};
use crate::sheet::PhaseSpaceSheet;
use crate::vqza_native::{
    COSM_H_0_INV_GYR, DELTA_VIRIAL_EDS, DomainInput, KMS_PER_MPCGYR, a_eds_from_t,
    adot_eds_from_t, eval_rza2_q_d_caustic_filtered, find_first_caustic_xi,
    integrate_dust_domain, rkf45_step, t_eds_from_a,
};
use crate::watershed::{
    DEFAULT_TWD_MIN_SCALE_MPC, H_EFF_REF, WatershedPartition,
    compute_watershed_partition_rg_topology_raw_invariants, twd_min_cells_from_physical_scale,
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
    /// Jeans–Buchert virial gate. Single-stream reference baseline.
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

/// Virial-branch latch policy for Phase 2 `TetpmDirect` domains (Stage 9, Task 9.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirialLatchMode {
    /// Legacy one-way latch (`was_vir || collapse_trigger`): once a domain enters virial
    /// relaxation it remains in the virial ODE branch permanently.
    Irreversible,
    /// Reversible Riemannian-volume & 3D particle-cloud gyration/energy criteria with explicit
    /// hysteresis deadbands (default): prevents false-positive wall-brush latching of expanding
    /// proto-voids (`r_gyr / r_lag > rgyr_latch_ratio`) and releases transiently squeezed unbound
    /// proto-voids once `v_raw > v_unlatch_frac * v_lag`, `r_gyr / r_lag > rgyr_unlatch_ratio`,
    /// `folded_area_frac < fold_unlatch_max`, `H_k > 0`, and `2K/|W| > virial_q_unlatch` (or `W >= 0` / `phi >= 0`).
    ReversibleRiemannianDispersion,
}

impl Default for VirialLatchMode {
    fn default() -> Self {
        Self::ReversibleRiemannianDispersion
    }
}

/// Calibrated geometric & thermodynamic thresholds for `VirialLatchMode::ReversibleRiemannianDispersion`.
///
/// The defaults define explicit hysteresis deadbands between latching and unlatching:
/// - Signed Gauss–Stokes volume: latch `<= 0.01 v_lag`, unlatch `> 0.15 v_lag`
/// - 3D particle-cloud gyration ratio `r_gyr / r_lag`: latch `<= 0.95`, unlatch `> 1.05`
/// - Surface triangle folding `folded_area_frac`: severe latch `>= 0.45`, unlatch `< 0.40`
/// - Gravitational binding `2K / |W|`: bound latch `<= 1.75`, unbound unlatch `> 2.00` ($E = K + W > 0$)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReversibleLatchParams {
    pub v_unlatch_frac: f64,
    pub rgyr_latch_ratio: f64,
    pub rgyr_unlatch_ratio: f64,
    pub fold_latch_max: f64,
    pub fold_unlatch_max: f64,
    pub virial_q_unlatch: f64,
}

impl Default for ReversibleLatchParams {
    fn default() -> Self {
        Self {
            v_unlatch_frac: 0.15,
            rgyr_latch_ratio: 0.95,
            rgyr_unlatch_ratio: 1.05,
            fold_latch_max: 0.45,
            fold_unlatch_max: 0.40,
            virial_q_unlatch: 2.0,
        }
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
    /// Default: `DEFAULT_TWD_MIN_SCALE_MPC` (0.0 Mpc).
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
    /// Stage 9 Buchert & Carfora (2008) local 3-Ricci curvature coupling tier (default: `None`).
    pub curvature_tier: CurvatureCouplingTier,
    /// Stage 9 Hamiltonian constraint hypersurface slicing convention.
    pub hamiltonian_slicing: HamiltonianSlicing,
    /// Stage 9 Task 9.2 virial-branch latch mode (default: `ReversibleRiemannianDispersion`).
    pub virial_latch_mode: VirialLatchMode,
    /// Calibrated hysteresis thresholds for `VirialLatchMode::ReversibleRiemannianDispersion`.
    pub virial_latch_params: ReversibleLatchParams,
    /// Stage 9 Task 9.6 Stokes-preserving hierarchical domain merging (default: `true`).
    pub hierarchical_merge: bool,
    /// Maximum redshift at which hierarchical domain merging activates
    /// (`None` = `auto`, i.e., active from Phase-2 start `z_switch`; `Some(z)` = explicit ceiling).
    pub merge_z_max: Option<f64>,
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
            curvature_tier: CurvatureCouplingTier::None,
            hamiltonian_slicing: HamiltonianSlicing::SynchronousComoving,
            virial_latch_mode: VirialLatchMode::ReversibleRiemannianDispersion,
            virial_latch_params: ReversibleLatchParams::default(),
            hierarchical_merge: true,
            merge_z_max: None,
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
    pub caustic_folded: bool,
    /// Transient backreaction memory \Delta Q_merge [Gyr^-2] absorbed on hierarchical merge in `Rza2`
    /// mode so that `3 a''_c / a_c + A_c / a_c^3` is C^0-continuous across `t_merge -> t_merge + dt`.
    /// Always `0.0` in `TetpmDirect` virialized mergers, which enforce exact energy/volume-acceleration
    /// continuity directly via the merged equilibrium virial radius `a_vir_safe`.
    pub q_merge_mem: f64,
    /// Cosmic time `t_merge` [Gyr] at which `q_merge_mem` was set.
    pub t_merge: f64,
    /// Exponential relaxation timescale `tau_merge_mem` [Gyr] for `q_merge_mem`.
    pub tau_merge_mem: f64,
}

/// Tracks boundary volume and BOB26 scalar averaging history for a given domain partition.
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
    pub history: Vec<HybridStepRecord>,
    /// Stage 9 Task 9.2 virial-branch latch mode.
    pub virial_latch_mode: VirialLatchMode,
    /// Calibrated hysteresis parameters for `VirialLatchMode::ReversibleRiemannianDispersion`.
    pub virial_latch_params: ReversibleLatchParams,
    /// Cumulative number of domains un-latched from virial branch under `ReversibleRiemannianDispersion`.
    pub virial_unlatch_count: usize,
    /// Stage 9 Task 9.6 Stokes-preserving late-time hierarchical domain merging flag.
    pub hierarchical_merge: bool,
    /// Cumulative count of merged domain pairs.
    pub total_hierarchical_merges: usize,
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
        Self::new_with_spatial_weights(
            label,
            d_size,
            boundary_mesh,
            dom_inputs,
            None,
            a_init,
            h0_inv_gyr,
            box_size,
        )
    }

    /// Initializes a multi-scale BOB26 / Vlasov-Buchert domain tracker using exact initial
    /// deformed spatial volume fractions `w_spatial_initial` (when provided) alongside the
    /// conserved Lagrangian mass fractions `dom_inputs[k].w_lagrangian`.
    ///
    /// Setting `a_k(t_i) = a_init * (w_spatial_k / w_lag_k)^(1/3)` with uniform conserved
    /// Lagrangian mass parameter `a_const = 1.5 * H_i^2 * a_init^3` and
    /// `H_k(t_i) = H_i * (1 + <I>_k / 3)` guarantees exact mass conservation (`gm_const == gm_const_lag`),
    /// exact Stokes cancellation (`Omega_m(t_i) == 1`, `Omega_R(t_i) == 0`, `Omega_Q(t_i) == 0`
    /// to machine precision), and a continuous Phase 1 (`Rza2`) -> Phase 2 (`TetpmDirect`) handover.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_spatial_weights(
        label: String,
        d_size: usize,
        boundary_mesh: LagrangianBoundaryMesh,
        dom_inputs: &[DomainInput],
        w_spatial_initial: Option<&[f64]>,
        a_init: f64,
        h0_inv_gyr: f64,
        box_size: f64,
    ) -> Self {
        let nb = boundary_mesh.n_basins;
        assert_eq!(dom_inputs.len(), nb);
        if let Some(ws) = w_spatial_initial {
            assert_eq!(ws.len(), nb);
        }

        let box_vol = box_size.powi(3);
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;
        let t_init = t_eds_from_a(a_init, t1_gyr);
        let t_max_scan = (1.6 * t1_gyr).max(26.0);
        let n_scan = 220usize;
        let dt_scan = (t_max_scan - t_init) / ((n_scan - 1) as f64);
        let t_scan: Vec<f64> = (0..n_scan).map(|i| t_init + (i as f64) * dt_scan).collect();

        let a_dot_eds_i = adot_eds_from_t(t_init, t1_gyr);
        let h_i = a_dot_eds_i / a_init;
        let xi_max = (a_eds_from_t(t_max_scan, t1_gyr) - a_init) / a_init;

        let w_sum: f64 = dom_inputs.iter().map(|d| d.w_lagrangian).sum();
        let inv_w_sum = 1.0 / w_sum.max(1e-30);

        let w_spatial_raw: Vec<f64> = if let Some(ws) = w_spatial_initial {
            ws.iter().map(|&v| v.max(1e-30)).collect()
        } else {
            dom_inputs
                .iter()
                .map(|d| {
                    let w_l = d.w_lagrangian * inv_w_sum;
                    (w_l * (1.0 + d.i_av + d.ii_av + d.iii_av).max(0.05)).max(1e-30)
                })
                .collect()
        };
        let w_sp_sum: f64 = w_spatial_raw.iter().sum();
        let inv_w_sp_sum = 1.0 / w_sp_sum.max(1e-30);

        let gm_const_lag = h_i * h_i * a_init.powi(3);
        let a_const_lag = 1.5 * gm_const_lag;

        // Parallel initialization of subdomain Raychaudhuri & collapse parameters
        let init_states: Vec<(SubdomainRaychaudhuri, f64, f64, f64, f64, f64, f64)> = dom_inputs
            .par_iter()
            .enumerate()
            .map(|(k, dom)| {
                let w_lag = dom.w_lagrangian * inv_w_sum;
                let w_sp = w_spatial_raw[k] * inv_w_sp_sum;
                let vol_ratio_i = (w_sp / w_lag.max(1e-30)).max(1e-6);
                let s_init = vol_ratio_i.cbrt();
                let a_0 = a_init * s_init;

                let l_eff_mpc = (w_lag * box_vol).cbrt();
                let l_eff_mpch = l_eff_mpc * H_EFF_REF;

                let inv_i = dom.i_av;
                let inv_ii = dom.ii_av;
                let inv_iii = dom.iii_av;
                let two_thirds = 2.0 / 3.0;
                let gamma_1 = 2.0 * inv_ii - two_thirds * inv_i * inv_i;
                let gamma_2 = 6.0 * inv_iii - two_thirds * inv_i * inv_ii;
                let gamma_3 = 2.0 * inv_i * inv_iii - two_thirds * inv_ii * inv_ii;

                // Conserved equal-mass Lagrangian parameter (no double-counting of (1 - I_i)):
                // 4*pi*G*<rho>_k(t_i) = a_const_lag / a_0^3 = (3/2) H_i^2 (w_lag / w_sp).
                let a_const = a_const_lag;
                let xidot_i = h_i;
                let kin_q_i = xidot_i * xidot_i * gamma_1;
                let h_0 = h_i * (1.0 + inv_i / 3.0).max(1e-6);
                let adot_0 = a_0 * h_0;
                let addot_0 = (1.0 / 3.0) * (kin_q_i * a_0 - a_const / (a_0 * a_0));
                // Exact Hamiltonian constraint: <R>_k(t_i) = 16*pi*G*<rho>_k - 6 H_k^2 - Q_k
                let curv_r_i =
                    4.0 * a_const / (a_0 * a_0 * a_0) - 6.0 * h_0 * h_0 - kin_q_i;

                let xi_sc = find_first_caustic_xi(inv_i, inv_ii, inv_iii, xi_max * 1.05);
                let (raw_collapse, t_coll_exact, t_turn, a_turn_raw, _) =
                    integrate_dust_domain(dom, &t_scan, t1_gyr, a_init, false, false);
                let a_turn = a_turn_raw * s_init;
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
                    caustic_folded: false,
                    q_merge_mem: 0.0,
                    t_merge: t1_gyr,
                    tau_merge_mem: 0.25,
                };
                (sub, a_0, adot_0, addot_0, kin_q_i, curv_r_i, w_sp)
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

        for (sub, a0, adot0, addot0, q0, r0, w_sp) in init_states {
            let h0_sub = adot0 / a0;
            l_eff_weighted_mpch += sub.w_lag * sub.l_eff_mpch;
            if sub.inv_i > 0.0 {
                initial_f_void += w_sp;
            }

            a_sub.push(a0);
            adot_sub.push(adot0);
            addot_sub.push(addot0);
            h_sub_kmsmpc.push(h0_sub * KMS_PER_MPCGYR);
            q_sub_gyr2.push(q0);
            r_curv_sub_gyr2.push(r0);
            omega_r_sub.push(-r0 / (6.0 * h_i * h_i).max(1e-30));
            rho_ratio_sub.push((a_init / a0).powi(3));
            l_eff_sub_mpch.push(sub.l_eff_mpch);
            min_vol_halo.push(w_sp * box_vol);
            subdomains.push(sub);
        }

        let gm_const = gm_const_lag;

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
            history: Vec::new(),
            virial_latch_mode: VirialLatchMode::default(),
            virial_latch_params: ReversibleLatchParams::default(),
            virial_unlatch_count: 0,
            hierarchical_merge: false,
            total_hierarchical_merges: 0,
        }
    }

    /// Applies a Stokes-preserving hierarchical domain merge map `old_to_new[k] -> new_id` (Task 9.6),
    /// conserving total Lagrangian mass (`sum w_k`), total Eulerian/Riemannian volume (`sum w_k a_k^3`),
    /// global Buchert Hubble rate (`H_D = sum lambda_k H_k`), and global backreaction
    /// (`Q_D = sum lambda_k Q_k + 6 sum lambda_k (H_k - H_D)^2`) identically across the merge event.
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

        for members in &groups {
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
                if s.caustic_folded {
                    any_caustic_folded = true;
                }
                if s.will_collapse {
                    any_coll = true;
                    wt_turn_sum += wk * s.t_turn;
                    wa_turn_sum += wk * s.a_turn.powi(3);
                    wt_coll_sum += wk * s.t_coll_exact;
                    wa_vir_base_sum += wk * s.a_vir_base.powi(3);
                    wa_vir_safe_sum += wk * s.a_vir_safe.powi(3);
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
                t_curr + 1e3
            };
            // Volume-consistent cubic averages prevent Jensen-inequality bias between
            // a_c = (sum w_k a_k^3 / w_c)^(1/3) and the merged virial/turnaround radii.
            // Crucially, `a_turn` is strictly the conserved cubic average of constituent
            // turnaround radii (never inflated by `a_vir_safe`), so `max_k a_turn_k` is a
            // strict non-increasing invariant across arbitrarily many consecutive mergers.
            let a_turn_vol = if w_turn_weight > 0.0 {
                (wa_turn_sum / w_turn_weight).max(0.0).cbrt()
            } else {
                a_c * 1.05
            };
            let a_turn = a_turn_vol.max(0.6 * a_init);
            let mut a_vir_base = if w_turn_weight > 0.0 {
                (wa_vir_base_sum / w_turn_weight)
                    .max(0.0)
                    .cbrt()
                    .max(0.5 * a_init)
            } else {
                (0.5 * a_turn).max(0.5 * a_init)
            };
            let a_vir_vol = if w_turn_weight > 0.0 {
                (wa_vir_safe_sum / w_turn_weight).max(0.0).cbrt()
            } else {
                a_vir_base
            };
            // Bound-system virial ceiling: E_C < 0 requires a_vir_C <= a_turn_C.
            let a_vir_lo = 0.35 * a_init;
            let a_vir_hi = a_turn.max(a_vir_lo);
            let mut a_vir_safe = a_vir_vol.clamp(a_vir_lo, a_vir_hi);
            let a_const_eff = match evolution_mode {
                DomainEvolutionMode::TetpmDirect => a_const_lag,
                DomainEvolutionMode::Rza2 => a_const,
            };
            let mut omega_vir = ((2.0 * a_const_eff) / (3.0 * a_vir_safe.powi(3))).sqrt();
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

            // Energy- and volume-acceleration-conserving virial closure for TetpmDirect mergers:
            // Solve d^2 V_C / dt^2 (t_merge^+) = sum_{k in C} d^2 V_k / dt^2 (t_merge^-) directly
            // for the merged equilibrium virial radius `a_vir_C` (absorbing relative merger kinetic
            // energy 6 sum V_k (H_k - H_C)^2 into internal Jeans dispersion pressure ~ A a_vir^2 / a^4
            // with q_merge_mem == 0.0). Because dispersion decays as a^-4 faster than gravity -A/a^2,
            // the post-merge virial ODE is unconditionally Lyapunov-stable from first principles.
            let (tau_merge_mem, q_merge_mem) = match evolution_mode {
                DomainEvolutionMode::TetpmDirect if any_vir => {
                    let u_gate = ((t_curr - t_gate) / gate_w.max(0.05)).clamp(0.0, 1.0);
                    let s_gate = u_gate * u_gate * (3.0 - 2.0 * u_gate);
                    let eval_addot_vir = |av_eq: f64| -> f64 {
                        let av_safe = av_eq.max(1e-8);
                        let s_comp = ((0.8 * av_safe - a_c) / (0.4 * av_safe)).clamp(0.0, 1.0);
                        let s_vir = s_gate.max(s_comp);
                        let a_val = a_c.max(0.2 * av_safe).max(1e-6);
                        let p_disp =
                            s_vir * a_const_lag * (av_safe * av_safe) / a_val.powi(4);
                        let om = ((2.0 * a_const_lag) / (3.0 * av_safe.powi(3))).sqrt();
                        (1.0 / 3.0) * (-a_const_lag / (a_val * a_val) + p_disp)
                            - 2.0 * s_vir * om * adot_c
                    };
                    // For H_C < 0, the damping term +2 s_vir omega |adot_C| ~ x^(-3/2) creates a
                    // unique minimum at x_min = (3 sqrt(6) a_C^3 |H_C| / (2 sqrt(A)))^(2/7);
                    // bracket strictly on the physical increasing dispersion branch [x_lo, x_hi].
                    let x_min_branch = if h_c < 0.0 && a_const_lag > 0.0 {
                        let arg = 1.5 * 6.0_f64.sqrt() * a_c.powi(3) * (-h_c)
                            / a_const_lag.sqrt();
                        arg.powf(2.0 / 7.0)
                    } else {
                        0.0
                    };
                    let x_lo = a_vir_lo.max(x_min_branch).min(a_vir_hi);
                    let x_hi = a_vir_hi;
                    let r_lo = eval_addot_vir(x_lo) - addot_c;
                    let r_hi = eval_addot_vir(x_hi) - addot_c;
                    let a_vir_solved = if r_lo <= 0.0 && r_hi >= 0.0 {
                        let mut lo = x_lo;
                        let mut hi = x_hi;
                        for _ in 0..64 {
                            let mid = 0.5 * (lo + hi);
                            if eval_addot_vir(mid) - addot_c < 0.0 {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        0.5 * (lo + hi)
                    } else if r_hi < 0.0 {
                        // Extreme caustic shear outlier: saturate at physical Eq. (19) binding ceiling.
                        x_hi
                    } else {
                        x_lo
                    };
                    a_vir_safe = a_vir_solved.clamp(a_vir_lo, a_vir_hi);
                    a_vir_base = a_vir_safe;
                    omega_vir = ((2.0 * a_const_lag) / (3.0 * a_vir_safe.powi(3))).sqrt();
                    (0.25, 0.0)
                }
                DomainEvolutionMode::TetpmDirect => (0.25, 0.0),
                DomainEvolutionMode::Rza2 => {
                    let tau_m = (0.25 / omega_vir.max(0.5)).clamp(0.02, 0.25);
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
                    let (a_val_ode, q_bare) = if will_collapse && t_curr > t_turn {
                        let u = ((t_curr - t_turn) / gate_w.max(0.05)).clamp(0.0, 1.0);
                        let s_vir = u * u * (3.0 - 2.0 * u);
                        let a_val = a_c.max(0.5 * a_vir_safe);
                        let p_disp_bare =
                            s_vir * a_const * (a_vir_safe * a_vir_safe) / a_val.powi(4);
                        let damp_bare = 2.0 * s_vir * omega_vir * adot_c;
                        let addot_bare = (1.0 / 3.0)
                            * ((1.0 - s_vir) * q_rza_now * a_val - a_const / (a_val * a_val)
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
                    };
                    let q_mem = (q_c - q_bare) * (a_c / a_val_ode.max(1e-8));
                    (tau_m, q_mem)
                }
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
                caustic_folded: any_caustic_folded,
                q_merge_mem,
                t_merge: t_curr,
                tau_merge_mem,
            };

            l_eff_weighted_mpch += w_c * l_eff_mpch;
            let h_d_sq = (self.h_d_prev_inv_gyr * self.h_d_prev_inv_gyr).max(1e-30);
            new_subdomains.push(sub_c);
            new_a_sub.push(a_c);
            new_adot_sub.push(adot_c);
            new_addot_sub.push(addot_c);
            new_h_sub.push(h_c * KMS_PER_MPCGYR);
            new_q_sub.push(q_c);
            new_r_curv_sub.push(r_curv_c);
            new_omega_r_sub.push(-r_curv_c / (6.0 * h_d_sq));
            new_rho_ratio_sub.push((self.a_d_curr / a_c).powi(3));
            new_l_eff_sub.push(l_eff_mpch);
            new_min_vol_halo.push(min_vol_sum);
            new_is_vir.push(any_vir);
        }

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
        self.l_eff_weighted_mpch = l_eff_weighted_mpch;
    }

    /// Detects and contracts gravitationally bound adjacent sub-domains at `z < 2` via exact
    /// parallel-axis two-body binding (`2K_{A U B}/|W_{A U B}| <= 2.0`), strictly protecting
    /// expanding cosmological voids (Stage 9, Task 9.6).
    ///
    /// Optionally contracts an associated `WatershedPartition` in lockstep.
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
        ws_part: Option<&mut WatershedPartition>,
    ) -> usize {
        let nb = self.subdomains.len();
        if nb <= 2 {
            return 0;
        }
        let eligible: Vec<bool> = (0..nb)
            .map(|k| {
                let s = &self.subdomains[k];
                let is_protected_void = self.boundary_mesh.is_void[k]
                    && (evolution_mode == DomainEvolutionMode::Rza2
                        || !s.caustic_folded
                        || self.rho_ratio_sub[k] < 2.0);
                if is_protected_void {
                    return false;
                }
                if evolution_mode == DomainEvolutionMode::TetpmDirect {
                    // Only merge domains that have already collapsed/turned around or virialized,
                    // preventing still-expanding linear proto-halos from injecting giant shear
                    // jumps into collapsed virial cores.
                    self.is_virialised[k] || s.caustic_folded || self.adot_sub[k] <= 0.0
                } else {
                    self.is_virialised[k]
                        || s.caustic_folded
                        || self.adot_sub[k] <= 0.0
                        || (s.will_collapse && t_curr >= s.t_turn)
                }
            })
            .collect();

        // Zero-cost fast path before the first two collapsing/virialized domains exist:
        // allows `--merge-z-max auto` (= z_switch) with negligible overhead in early Phase 2.
        if eligible.iter().filter(|&&e| e).count() < 2 {
            return 0;
        }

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
            2.0,
            0.05,
        ) else {
            return 0;
        };

        let box_size = self.boundary_mesh.box_size;
        self.apply_hierarchical_merge(&old_to_new, new_n, t_curr, evolution_mode);
        if let Some(part) = ws_part {
            if part.basins.len() == old_to_new.len() {
                part.contract_basins(&old_to_new, new_n, box_size);
            }
        }
        self.total_hierarchical_merges += n_merges;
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

/// Exponentially decaying transient backreaction memory absorbed across a hierarchical merge
/// so that `Q_c` and `a''_c` remain C^0-continuous across `t_merge -> t_merge + dt`.
#[inline]
fn q_merge_memory_at(sub: &SubdomainRaychaudhuri, t: f64) -> f64 {
    if sub.q_merge_mem.abs() <= 1e-18 {
        0.0
    } else {
        let dt = (t - sub.t_merge).max(0.0);
        sub.q_merge_mem * (-dt / sub.tau_merge_mem.max(1e-3)).exp()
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
                if sub.will_collapse && t > sub.t_turn {
                    let u = ((t - sub.t_turn) / sub.gate_w.max(0.05)).clamp(0.0, 1.0);
                    let s_vir = u * u * (3.0 - 2.0 * u);
                    let a_val = y[0].max(0.5 * sub.a_vir_safe);
                    let q_macro = (1.0 - s_vir) * q_rza + q_mem;
                    let p_disp_term =
                        s_vir * sub.a_const * (sub.a_vir_safe * sub.a_vir_safe) / a_val.powi(4);
                    let damping = 2.0 * s_vir * sub.omega_vir * y[1];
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
                let u = ((t - sub.t_gate) / sub.gate_w.max(0.05)).clamp(0.0, 1.0);
                let s_gate = u * u * (3.0 - 2.0 * u);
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
                let damping = 2.0 * s_vir * sub.omega_vir * y[1];
                let addot =
                    (1.0 / 3.0) * (-a_const_lag / (a_val * a_val) + p_disp_term) - damping;
                [y[1], addot]
            }
        }
    };

    if t_end > t_start + 1e-12 {
        let mut t_c = t_start;
        let mut h_step = ((t_end - t_start) * 0.25).max(1e-5);
        let rtol = 1e-8;
        let atol = 1e-11;

        while t_c < t_end {
            if t_c + h_step > t_end {
                h_step = t_end - t_c;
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
pub(crate) fn prepare_virial_and_triggers(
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

    // Calibrated Stage 9 Task 9.2 reversible virial-latch thresholds (default explicit hysteresis
    // deadbands: v_raw [0.01, 0.15], r_gyr/r_lag [0.95, 1.05], folded_area_frac [0.40, 0.45],
    // and 2K/|W| [1.75, 2.00] to eliminate step-to-step chatter and guarantee 0% false-positive
    // halo unlatching from galaxy scale R_G = 0.08 Mpc up to group/cluster scale R_G >= 1.36 Mpc).
    let lp = tracker.virial_latch_params;
    let is_rev_mode = evolution_mode == DomainEvolutionMode::TetpmDirect
        && tracker.virial_latch_mode == VirialLatchMode::ReversibleRiemannianDispersion;

    if let Some(states) = b_states {
        let inv_a_box = 1.0 / a_box.max(1e-8);
        for (k, st) in states.iter().enumerate() {
            let v_lag = tracker.boundary_mesh.w_lagrangian[k] * box_vol;
            // Exact shape-independent initial Lagrangian RMS gyration radius R_gyr,0(k)
            // (fallback to exact uniform-sphere RMS radius sqrt(3/5) * R_lag for < 4-cell basins).
            let r_gyr_ref = tracker
                .boundary_mesh
                .r_gyr_lagrangian
                .get(k)
                .copied()
                .filter(|&r| r > 0.0)
                .unwrap_or_else(|| {
                    let r_lag = (3.0 * v_lag / (4.0 * std::f64::consts::PI))
                        .cbrt()
                        .max(1e-12);
                    (0.6_f64).sqrt() * r_lag
                });
            let has_rgyr = st.r_gyr_comoving > 0.0;
            let r_gyr_ratio = if has_rgyr {
                st.r_gyr_comoving / r_gyr_ref
            } else {
                (st.v_raw_signed.max(0.0) / v_lag.max(1e-30)).cbrt()
            };
            let was_vir = tracker.is_virialised[k];
            let sub = &mut tracker.subdomains[k];
            let sigma_v_live = (3.0 * st.pi_disp.max(0.0)).sqrt() * KMS_PER_MPCGYR * inv_a_box;

            sub.pi_trace_pec = (3.0 * st.pi_disp.max(0.0)) * inv_a_box * inv_a_box;
            sub.pi_aniso = st.pi_aniso;
            sub.caustic_folded = st.caustic_folded;
            if st.potential_energy_spec.abs() > 0.0 || st.kinetic_energy_spec > 0.0 {
                sub.virial_ratio_2k_w = st.virial_ratio_2k_w;
                sub.phi_well_depth = st.phi_well_depth;
                sub.has_live_virial = true;
            }

            // V_lag is unperturbed Lagrangian volume carrying uniform cell mass,
            // so rho_k / rho_bar = V_lag / V_k directly in both TetpmDirect and Rza2.
            let rho_ratio_live = v_lag / st.volume.max(1e-30);
            let h_k_live = h_box_inv_gyr + st.i_av / 3.0;

            let is_compressed = st.v_raw_signed < 0.5 * v_lag;
            let past_turnaround_contracting =
                is_compressed && h_k_live <= 0.0 && rho_ratio_live >= 5.55;
            let bound_and_collapsing = if sub.has_live_virial {
                (st.phi_well_depth < 0.0
                    && st.potential_energy_spec < 0.0
                    && st.virial_ratio_2k_w <= 1.75)
                    || rho_ratio_live >= 0.35 * DELTA_VIRIAL_EDS
            } else {
                rho_ratio_live >= 0.5 * DELTA_VIRIAL_EDS
            };
            let trig_vraw = st.v_raw_signed <= 1e-2 * v_lag;
            // In reversible mode, surface triangle folding from an adjacent wall/filament only
            // latches a basin if its 3D particle cloud is genuinely compressed (r_gyr <= 0.95 r_lag)
            // or severely folded (>= 0.45), preventing false-positive virial latching of expanding proto-voids.
            let trig_fold = if is_rev_mode && has_rgyr {
                is_compressed
                    && ((st.folded_area_frac >= 0.25 && r_gyr_ratio <= lp.rgyr_latch_ratio)
                        || st.folded_area_frac >= lp.fold_latch_max)
            } else {
                is_compressed && st.folded_area_frac >= 0.25
            };
            let collapse_trigger = if evolution_mode == DomainEvolutionMode::TetpmDirect {
                st.caustic_folded
                    || trig_vraw
                    || past_turnaround_contracting
                    || (is_compressed && bound_and_collapsing)
                    || trig_fold
            } else {
                false
            };

            // Stage 9 Task 9.2: reversible Riemannian-volume & 3D gyration/energy un-latching.
            // Releases transiently wall-squeezed proto-voids once they have a valid non-singular
            // Gauss-Stokes volume (v_raw > v_unlatch_frac * v_lag), an expanding 3D particle cloud
            // (r_gyr / r_lag > rgyr_unlatch_ratio, h_k > 0), relaxed face folding (< fold_unlatch_max),
            // and unbound energy (2K/|W| > virial_q_unlatch or W >= 0 or phi >= 0).
            let unlatch_now = is_rev_mode
                && was_vir
                && !collapse_trigger
                && !st.caustic_folded
                && st.v_raw_signed > lp.v_unlatch_frac * v_lag
                && (!has_rgyr || r_gyr_ratio > lp.rgyr_unlatch_ratio)
                && st.folded_area_frac < lp.fold_unlatch_max
                && h_k_live > 0.0
                && (!sub.has_live_virial
                    || st.virial_ratio_2k_w > lp.virial_q_unlatch
                    || st.potential_energy_spec >= 0.0
                    || st.phi_well_depth >= 0.0);

            if unlatch_now {
                use_virial_direct[k] = false;
                tracker.is_virialised[k] = false;
                tracker.virial_unlatch_count += 1;
            } else {
                use_virial_direct[k] = was_vir || collapse_trigger;
            }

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
                    let q_vir = st.virial_ratio_2k_w.clamp(0.25, 2.0);
                    let f_iso = (1.0 - (st.pi_aniso * st.pi_aniso) / 3.0).clamp(2.0 / 3.0, 1.0);
                    // Paper Eq. (19): a_vir = (1/2) a_turn (1/2 + q_vir/2) f_iso.
                    // `a_vir_base` is an isolated-collapse fallback, not the live turnaround scale.
                    let a_vir = live_virial_scale_from_eq19(sub.a_turn, q_vir, f_iso);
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

    if evolution_mode == DomainEvolutionMode::TetpmDirect {
        if let Some(states) = b_states {
            // Pass 1: integrate virialized domains in parallel, and record raw unvirialized TetPM states.
            let mut results: Vec<(f64, f64, f64, f64, f64, bool)> = (0..nb)
                .into_par_iter()
                .map(|k| {
                    let sub = &sub_ref[k];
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
                        (a_k, adot_k, addot_k, q_k_eff, r_curv_k, true)
                    } else {
                        let v_lag = w_lag_ref[k] * box_vol;
                        let a_k = (a_box * (st.volume / v_lag.max(1e-30)).cbrt()).max(0.5 * a_init);
                        let h_k = h_box_inv_gyr + st.i_av / 3.0;
                        let adot_k = a_k * h_k;
                        let q_k_eff = st.q_kin;
                        let addot_k = (1.0 / 3.0) * (q_k_eff * a_k - a_const_lag / (a_k * a_k));
                        let r_curv_k =
                            4.0 * a_const_lag / (a_k * a_k * a_k) - 6.0 * h_k * h_k - q_k_eff;
                        (a_k, adot_k, addot_k, q_k_eff, r_curv_k, false)
                    }
                })
                .collect();

            // Pass 2: exact inverted-sheet volume & expansion-rate closure on T^3.
            // Once collapsed halos turn inside-out (v_raw_signed < 0) and enter the virial branch,
            // their negative signed boundary volume leaks into neighboring unvirialized voids on T^3.
            // Renormalizing the unvirialized volume fraction and mean expansion rate to the exact
            // remaining box budget (V_box - V_vir, Vdot_box - Vdot_vir) eliminates double-counting
            // while keeping s_v == 1 and delta_h == 0 identically before any virialization occurs.
            let mut n_vir = 0usize;
            let mut n_unvir = 0usize;
            let mut v_vir = 0.0_f64;
            let mut vdot_vir = 0.0_f64;
            let mut v_unvir_raw = 0.0_f64;
            for k in 0..nb {
                let w = sub_ref[k].w_lag;
                if results[k].5 {
                    n_vir += 1;
                    let a_h = results[k].0;
                    v_vir += w * a_h * a_h * a_h;
                    vdot_vir += 3.0 * w * a_h * a_h * results[k].1;
                } else {
                    n_unvir += 1;
                    let a_u = results[k].0;
                    v_unvir_raw += w * a_u * a_u * a_u;
                }
            }

            if n_vir > 0 && n_unvir > 0 && v_unvir_raw > 1e-30 {
                // Preserve exact Riemannian volume excess nu_global = (sum_k V_k^Riem) / L^3
                // when Stage 9 Riemannian weighting is active (identically 1.0 in flat T^3).
                let sum_raw_signed: f64 = states.iter().map(|s| s.v_raw_signed).sum();
                let nu_global = if sum_raw_signed > 0.0 && box_vol > 1e-30 {
                    (sum_raw_signed / box_vol).clamp(0.5, 2.0)
                } else {
                    1.0
                };
                let a_box3_eff = a_box * a_box * a_box * nu_global;
                let v_unvir_target = (a_box3_eff - v_vir).max(1e-12 * a_box3_eff);
                let s_v = v_unvir_target / v_unvir_raw;
                let s_a = s_v.cbrt();

                let mut v_unvir_scaled = 0.0_f64;
                let mut vdot_unvir_raw = 0.0_f64;
                for k in 0..nb {
                    if !results[k].5 {
                        let w = sub_ref[k].w_lag;
                        let a_u = (results[k].0 * s_a).max(0.5 * a_init);
                        let h_u_raw = h_box_inv_gyr + states[k].i_av / 3.0;
                        let wa3 = w * a_u * a_u * a_u;
                        v_unvir_scaled += wa3;
                        vdot_unvir_raw += 3.0 * wa3 * h_u_raw;
                        results[k].0 = a_u;
                    }
                }

                let vdot_box = 3.0 * a_box3_eff * h_box_inv_gyr;
                let vdot_unvir_target = vdot_box - vdot_vir;
                let delta_h_unvir =
                    (vdot_unvir_target - vdot_unvir_raw) / (3.0 * v_unvir_scaled).max(1e-30);

                for k in 0..nb {
                    if !results[k].5 {
                        let a_u = results[k].0;
                        let h_u = h_box_inv_gyr + states[k].i_av / 3.0 + delta_h_unvir;
                        let adot_u = a_u * h_u;
                        let q_u = states[k].q_kin;
                        let addot_u = (1.0 / 3.0) * (q_u * a_u - a_const_lag / (a_u * a_u));
                        let r_u =
                            4.0 * a_const_lag / (a_u * a_u * a_u) - 6.0 * h_u * h_u - q_u;
                        results[k] = (a_u, adot_u, addot_u, q_u, r_u, false);
                    }
                }
            }

            return results;
        }
    }

    (0..nb)
        .into_par_iter()
        .map(|k| {
            let sub = &sub_ref[k];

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
pub(crate) fn preview_backreaction_q_from_prepared(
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
pub(crate) fn commit_tracker_step(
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
        tracker.rho_ratio_sub[k] = (a_box / a_k).powi(3);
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
            let dom_w_spatial: Vec<f64> = doms.iter().map(|x| x.vol_tot).collect();
            let tr = DomainTracker::new_with_spatial_weights(
                format!("dom{}", d),
                *d,
                bmesh,
                &dom_inputs,
                Some(&dom_w_spatial),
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

    let (ws_part, ws_tracker) = if enable_twd {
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
        let ws_w_spatial: Vec<f64> = ws_p.basins.iter().map(|b| b.w_spatial_initial).collect();
        let mut ws_tr = DomainTracker::new_with_spatial_weights(
            "watershed".to_string(),
            0,
            ws_bmesh,
            &ws_inputs,
            Some(&ws_w_spatial),
            a_start,
            h0_matter_inv_gyr,
            box_size,
        );
        ws_tr.virial_latch_mode = snap_cfg.virial_latch_mode;
        ws_tr.virial_latch_params = snap_cfg.virial_latch_params;
        ws_tr.hierarchical_merge = snap_cfg.hierarchical_merge;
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

    // Apply Stage 9 virial latch mode to all CLD trackers too
    for tr in &mut trackers {
        tr.virial_latch_mode = snap_cfg.virial_latch_mode;
        tr.virial_latch_params = snap_cfg.virial_latch_params;
    }

    // Track which target redshifts in `--z-snap` have already been saved
    let mut z_snap_done = vec![false; snap_cfg.z_snap_targets.len()];

    let (mut ws_part, mut ws_tracker) = (ws_part, ws_tracker);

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
        if snap_cfg.curvature_tier.has_lichnerowicz() {
            loaded
                .sim
                .set_curvature_coupling(snap_cfg.curvature_tier, snap_cfg.hamiltonian_slicing);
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

        // Phase 1 (pre-caustic z_start -> z_switch) always evolves subdomains analytically via RZA2
        // before handing over to Phase 2 TetPM (Direct Gauss-Stokes or Rza2).
        for i in 0..=n_analytic_samples {
            let frac = (i as f64) / (n_analytic_samples as f64);
            let a_curr = a_start + frac * (a_switch - a_start);
            let z_curr = (1.0 / a_curr) - 1.0;
            let (t_curr_gyr, h_curr_inv_gyr) = eval_bg_t_and_h(a_curr);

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
                    h_curr_inv_gyr,
                    DomainEvolutionMode::Rza2,
                    0.0,
                    0,
                    0,
                    0,
                );
            }
            if let Some(ref mut ws) = ws_tracker {
                advance_tracker_to_time(
                    ws,
                    None,
                    "Phase1_AnalyticRZA",
                    0,
                    t_curr_gyr,
                    z_curr,
                    a_curr,
                    a_curr,
                    h_curr_inv_gyr,
                    DomainEvolutionMode::Rza2,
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
        if snap_cfg.curvature_tier.has_lichnerowicz() {
            sim_init.set_curvature_coupling(snap_cfg.curvature_tier, snap_cfg.hamiltonian_slicing);
        }
        let resolved_merge_z_max = snap_cfg.merge_z_max.unwrap_or(z_switch);
        if snap_cfg.curvature_tier.has_lichnerowicz()
            || snap_cfg.virial_latch_mode != VirialLatchMode::Irreversible
            || snap_cfg.hierarchical_merge
        {
            let merge_z_label = match snap_cfg.merge_z_max {
                None => format!("auto (z_switch={:.2})", resolved_merge_z_max),
                Some(z) => format!("{:.2}", z),
            };
            println!(
                "  [STAGE 9] curvature={:?} ({:?}) | virial_latch={:?} | hierarchical_merge={} (z_max={})",
                snap_cfg.curvature_tier,
                snap_cfg.hamiltonian_slicing,
                snap_cfg.virial_latch_mode,
                snap_cfg.hierarchical_merge,
                merge_z_label
            );
        }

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
                    println!(
                        "  [BACKREACTION HANDOVER] Seeded from {} ({:?}): I_Q(z_switch) = {:+.3e}, Q_fb = {:+.3e} Gyr^-2",
                        src_tracker.label,
                        snap_cfg.backreaction_estimator,
                        q_a2_phase1,
                        q_last,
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
                ws_part.as_ref().map(|p| p.cell_basin_id.as_slice()),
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
                    let src_b_states = {
                        let coord_vel = sim.coordinate_velocities_supercomoving();
                        let curv_eval = sim.curvature_metric_eval();
                        ws.boundary_mesh.evaluate_basins_tetpm_with_virial_and_curvature(
                            &sim.pos,
                            &coord_vel,
                            &sim.forces,
                            &sim.last_phi_grid,
                            &sim.poisson,
                            diag.a_d,
                            h_box_inv_gyr,
                            sim.h0_inv_gyr,
                            sim.omega_m,
                            curv_eval,
                        )
                    };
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
                    let src_b_states = {
                        let coord_vel = sim.coordinate_velocities_supercomoving();
                        let curv_eval = sim.curvature_metric_eval();
                        src.boundary_mesh.evaluate_basins_tetpm_with_virial_and_curvature(
                            &sim.pos,
                            &coord_vel,
                            &sim.forces,
                            &sim.last_phi_grid,
                            &sim.poisson,
                            diag.a_d,
                            h_box_inv_gyr,
                            sim.h0_inv_gyr,
                            sim.omega_m,
                            curv_eval,
                        )
                    };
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
            {
                let coord_vel_sync = sim.coordinate_velocities_supercomoving();
                let curv_eval_sync = sim.curvature_metric_eval();
                for tracker in &mut trackers {
                    if tracker.history.last().is_some_and(|r| r.step == step) {
                        continue;
                    }
                    let b_states = tracker
                        .boundary_mesh
                        .evaluate_basins_tetpm_with_virial_and_curvature(
                            &sim.pos,
                            &coord_vel_sync,
                            &sim.forces,
                            &sim.last_phi_grid,
                            &sim.poisson,
                            diag.a_d,
                            h_sync,
                            sim.h0_inv_gyr,
                            sim.omega_m,
                            curv_eval_sync,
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
                        let ws_b_states = ws
                            .boundary_mesh
                            .evaluate_basins_tetpm_with_virial_and_curvature(
                                &sim.pos,
                                &coord_vel_sync,
                                &sim.forces,
                                &sim.last_phi_grid,
                                &sim.poisson,
                                diag.a_d,
                                h_sync,
                                sim.h0_inv_gyr,
                                sim.omega_m,
                                curv_eval_sync,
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
            h_sync = h_ref;
            (h_sync, iq_ref, om_m_ref, om_r_ref, om_q_ref, q_final)
        } else {
            // Non-Backreaction modes: update all CLD and TWD trackers cleanly
            let coord_vel_nb = sim.coordinate_velocities_supercomoving();
            let curv_eval_nb = sim.curvature_metric_eval();
            for tracker in &mut trackers {
                let b_states = tracker
                    .boundary_mesh
                    .evaluate_basins_tetpm_with_virial_and_curvature(
                        &sim.pos,
                        &coord_vel_nb,
                        &sim.forces,
                        &sim.last_phi_grid,
                        &sim.poisson,
                        diag.a_d,
                        h_box_inv_gyr,
                        sim.h0_inv_gyr,
                        sim.omega_m,
                        curv_eval_nb,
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
                let ws_b_states = ws
                    .boundary_mesh
                    .evaluate_basins_tetpm_with_virial_and_curvature(
                        &sim.pos,
                        &coord_vel_nb,
                        &sim.forces,
                        &sim.last_phi_grid,
                        &sim.poisson,
                        diag.a_d,
                        h_box_inv_gyr,
                        sim.h0_inv_gyr,
                        sim.omega_m,
                        curv_eval_nb,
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

        // Stage 9 Task 9.6: Stokes-preserving hierarchical domain merging for z <= merge_z_max
        // (default `auto` = z_switch; fast-path skips early steps before 2+ collapsed domains exist)
        let merge_z_max = snap_cfg.merge_z_max.unwrap_or(z_switch);
        if snap_cfg.hierarchical_merge && z_curr <= merge_z_max {
            if let Some(ref mut ws) = ws_tracker {
                let coord_vel_m = sim.coordinate_velocities_supercomoving();
                let n_merged = ws.try_hierarchical_merge(
                    &sim.pos,
                    &coord_vel_m,
                    &sim.forces,
                    &sim.last_phi_grid,
                    &sim.poisson,
                    diag.a_d,
                    h_box_eff_inv_gyr,
                    sim.h0_inv_gyr,
                    sim.omega_m,
                    diag.t_cosmic_gyr,
                    snap_cfg.evolution_mode,
                    ws_part.as_mut(),
                );
                if n_merged > 0 {
                    println!(
                        "  [HIERARCHICAL MERGE] Step {} (z={:.3}): merged {} bound pairs -> {} basins (L_TB={:.2} Mpc/h_eff)",
                        step, z_curr, n_merged, ws.subdomains.len(), ws.l_eff_weighted_mpch
                    );
                }
            }
        }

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
                ws_part.as_ref().map(|p| p.cell_basin_id.as_slice()),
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
                ws_part.as_ref().map(|p| p.cell_basin_id.as_slice()),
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
    }

    write_hybrid_csv_outputs(out_dir, tag, box_size, &trackers, ws_tracker.as_ref())?;
    let audit_path = out_dir.join(format!("{}_box_buchert_audit.csv", tag));
    export_box_buchert_audit_csv(&audit_path, &box_audit_rows)?;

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
    fn test_phase1_rza2_to_phase2_tetpm_direct_handover() {
        let n_grid = 8usize;
        let box_size = 64.0_f64;
        let a_start = 0.02_f64;
        let a_switch = 0.05_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0_inv_gyr = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0_inv_gyr;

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
            "twd_rza2_p1".to_string(),
            0,
            ws_bmesh,
            &ws_inputs,
            a_start,
            h0_inv_gyr,
            box_size,
        );

        // Phase 1: analytic RZA2 evolution (no TetPM boundary mesh evaluation)
        for (i_sample, &a_curr) in [a_start, a_switch].iter().enumerate() {
            let t_curr = t_eds_from_a(a_curr, t1_gyr);
            let h_curr = h0_inv_gyr / a_curr.powf(1.5);
            advance_tracker_to_time(
                &mut ws_tracker,
                None,
                "Phase1_AnalyticRZA",
                i_sample,
                t_curr,
                1.0 / a_curr - 1.0,
                a_curr,
                a_curr,
                h_curr,
                DomainEvolutionMode::Rza2,
                0.0,
                0,
                0,
                0,
            );
        }

        // Handover to Phase 2 TetPM with local curvature fields & Backreaction mode
        sheet.advance_analytic_eds(a_start, a_switch);
        let n_total = n_grid * n_grid * n_grid;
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
            CosmologyMode::Backreaction,
            ApsdConfig::default(),
        );
        sim.recompute_forces();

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
        let r1 = &ws_tracker.history[1];
        let r2 = &ws_tracker.history[2];

        for (label, rec) in [("p1_start", r0), ("p1_switch", r1), ("p2_step1", r2)] {
            assert!(rec.a_eff.is_finite() && rec.om_m_eff.is_finite() && rec.om_r_eff.is_finite());
            let h_sum = rec.om_m_eff + rec.om_r_eff + rec.om_q_eff;
            assert!(
                (h_sum - 1.0).abs() < 1e-12,
                "{} Hamiltonian closure mismatch: {}",
                label,
                h_sum
            );
        }
        // Verify smooth handover without large jumps in om_m_eff / om_r_eff
        assert!((r2.om_m_eff - r1.om_m_eff).abs() < 5e-3, "om_m jump: {} -> {}", r1.om_m_eff, r2.om_m_eff);
        assert!((r2.om_r_eff - r1.om_r_eff).abs() < 5e-3, "om_r jump: {} -> {}", r1.om_r_eff, r2.om_r_eff);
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
            DomainTracker::new_with_spatial_weights(
                "ltb".to_string(),
                0,
                bmesh,
                &dom_inputs,
                Some(&[w0, w1]),
                a_init,
                h0,
                box_size,
            )
        };

        let mut tr = make_tracker();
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
        sim.set_curvature_coupling(
            CurvatureCouplingTier::Tier1Riemannian,
            HamiltonianSlicing::SynchronousComoving,
        );
        sim.recompute_forces();

        for step in 1..=20 {
            let diag = sim.step(Some(0.25));
            let h_box = sim.hubble_inv_gyr();
            let curv_eval = sim.curvature_metric_eval();
            let b_states = tr
                .boundary_mesh
                .evaluate_basins_tetpm_with_virial_and_curvature(
                    &sim.pos,
                    &sim.vel,
                    &sim.forces,
                    &sim.last_phi_grid,
                    &sim.poisson,
                    diag.a_d,
                    h_box,
                    sim.h0_inv_gyr,
                    sim.omega_m,
                    curv_eval,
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
        }

        // 1. Exact T^3 zero-mean force preservation
        let mut f_sum = [0.0_f64; 3];
        for f in &sim.forces {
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
            tr.r_curv_sub_gyr2[0] > 0.0,
            "Expected positive curvature in overdensity, got {}",
            tr.r_curv_sub_gyr2[0]
        );
        assert!(
            tr.r_curv_sub_gyr2[1] < 0.0,
            "Expected negative curvature in void, got {}",
            tr.r_curv_sub_gyr2[1]
        );

        // 3. Domain scale hierarchy: a_void > a_box > a_over
        assert!(tr.a_sub[1] > sim.a_d);
        assert!(sim.a_d > tr.a_sub[0]);

        // 4. Buchert Hamiltonian constraint closure
        let last = tr.history.last().unwrap();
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
        sim.set_curvature_coupling(
            CurvatureCouplingTier::Tier1Riemannian,
            HamiltonianSlicing::SynchronousComoving,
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
        }

        let growth_measured = rms_disp(&sim.pos) / rms_init;
        let growth_expected = sim.a_d / a_init;
        let rel_err = (growth_measured - growth_expected).abs() / growth_expected;
        assert!(
            rel_err < 0.04,
            "Linear growth double-counting detected with local curvature: measured {:.4} vs expected {:.4} (rel_err={:.4})",
            growth_measured,
            growth_expected,
            rel_err
        );
    }

    #[test]
    fn test_homogeneous_eds_null_with_local_curvature_and_tetpm_direct() {
        let n_grid = 8usize;
        let box_size = 32.0_f64;
        let h0 = 70.0 * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_init = 0.05_f64;
        let t_init = t_eds_from_a(a_init, t1_gyr);
        let n_tot = n_grid * n_grid * n_grid;

        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }
        let vel = vec![[0.0_f64; 3]; n_tot];
        let mut cell_basin_id = vec![0usize; n_tot];
        for i in 0..n_tot {
            cell_basin_id[i] = if i < n_tot / 2 { 0 } else { 1 };
        }
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            cell_basin_id,
            vec![0.5, 0.5],
            vec![false, true],
        );
        let dom_inputs = vec![
            DomainInput {
                w_lagrangian: 0.5,
                i_av: 0.0,
                ii_av: 0.0,
                iii_av: 0.0,
                sigma_v_kms: 0.0,
                l_eff_mpc: (0.5 * box_size.powi(3)).cbrt(),
            };
            2
        ];
        let mut tr = DomainTracker::new(
            "null_eds".to_string(),
            0,
            bmesh,
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::Backreaction,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim.set_curvature_coupling(
            CurvatureCouplingTier::Tier1Riemannian,
            HamiltonianSlicing::SynchronousComoving,
        );
        sim.recompute_forces();

        for step in 1..=10 {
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
            let a_eds = a_eds_from_t(diag.t_cosmic_gyr, t1_gyr);
            advance_tracker_to_time(
                &mut tr,
                Some(&b_states),
                "Phase2_TetPM_APSD",
                step,
                diag.t_cosmic_gyr,
                1.0 / diag.a_d - 1.0,
                a_eds,
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
                diag.max_velocity_kms,
                0,
                0,
                diag.inverted_tets,
            );
            let rec = tr.history.last().unwrap();
            assert!((rec.a_eff - a_eds).abs() / a_eds < 1e-4, "a_eff drifted from EdS");
            assert!(rec.om_q_eff.abs() < 1e-12, "Nonzero Q_D in homogeneous EdS: {}", rec.om_q_eff);
            assert!(rec.om_r_eff.abs() < 1e-12, "Nonzero R_D in homogeneous EdS: {}", rec.om_r_eff);
            sim.refine_backreaction_step(rec.q_total_gyr2);
        }
    }

    #[test]
    fn test_tetpm_direct_z_switch_invariance_and_integrability() {
        let n_grid = 12usize;
        let box_size = 64.0_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_start = 0.02_f64;
        let a_end = 0.20_f64;

        let run_with_switch = |a_switch: f64| -> (f64, f64, f64) {
            let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
            let dx = box_size / (n_grid as f64);
            let k = 2.0 * std::f64::consts::PI / box_size;
            let amp = 0.015_f64 * box_size / (2.0 * std::f64::consts::PI);
            let h_start_kmsmpc = h0_kmsmpc / a_start.powf(1.5);
            for ix in 0..n_grid {
                let qx = (ix as f64) * dx;
                for iy in 0..n_grid {
                    let qy = (iy as f64) * dx;
                    for iz in 0..n_grid {
                        let qz = (iz as f64) * dx;
                        let idx = sheet.idx(ix, iy, iz);
                        let px = amp * (k * qx).sin();
                        let py = 0.6 * amp * (k * qy).sin();
                        let pz = -0.4 * amp * (k * qz).sin();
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

            let cells_init = crate::watershed::compute_cell_quantities(
                &sheet,
                a_start.sqrt() / h0_kmsmpc,
            );
            let ws_p = crate::watershed::compute_watershed_partition_full(&sheet, &cells_init, 4);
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
            let mut tr = DomainTracker::new(
                "zsw".to_string(),
                0,
                ws_bmesh,
                &ws_inputs,
                a_start,
                h0,
                box_size,
            );

            // Phase 1: analytic RZA2 up to a_switch
            for &a_c in &[a_start, 0.5 * (a_start + a_switch), a_switch] {
                let t_c = t_eds_from_a(a_c, t1_gyr);
                let h_c = h0 / a_c.powf(1.5);
                advance_tracker_to_time(
                    &mut tr,
                    None,
                    "Phase1_AnalyticRZA",
                    0,
                    t_c,
                    1.0 / a_c - 1.0,
                    a_c,
                    a_c,
                    h_c,
                    DomainEvolutionMode::Rza2,
                    0.0,
                    0,
                    0,
                    0,
                );
            }

            sheet.advance_analytic_eds(a_start, a_switch);
            let n_tot = n_grid * n_grid * n_grid;
            let (mut pos, tets) = generate_kuhn_mesh(n_grid);
            for i in 0..n_tot {
                pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
            }
            let u_scale = a_switch / KMS_PER_MPCGYR;
            let vel: Vec<[f64; 3]> = (0..n_tot)
                .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
                .collect();
            let mut sim = TetPmSimulation::new_with_params(
                n_grid,
                box_size,
                1.0e14,
                pos,
                vel,
                tets,
                h0,
                1.0,
                a_switch,
                t_eds_from_a(a_switch, t1_gyr),
                CosmologyMode::Backreaction,
                crate::apsd::ApsdConfig::disabled(),
            );
            sim.recompute_forces();
            let mut step = 0usize;
            while sim.a_d < a_end && step < 200 {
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
                    diag.inverted_tets,
                );
                sim.refine_backreaction_step(tr.history.last().unwrap().q_total_gyr2);
            }
            let last = tr.history.last().unwrap();
            (last.a_eff / last.a_eds, last.om_r_eff, last.om_q_eff)
        };

        let (a_ratio_early, r_early, q_early) = run_with_switch(0.05);
        let (a_ratio_late, r_late, q_late) = run_with_switch(0.10);
        assert!(
            (a_ratio_early - a_ratio_late).abs() < 1e-3,
            "z_switch invariance failed for a_eff/a_eds: {} vs {}",
            a_ratio_early,
            a_ratio_late
        );
        assert!(
            (r_early - r_late).abs() < 5e-3,
            "z_switch invariance failed for om_r_eff: {} vs {}",
            r_early,
            r_late
        );
        assert!(
            (q_early - q_late).abs() < 2e-3,
            "z_switch invariance failed for om_q_eff: {} vs {}",
            q_early,
            q_late
        );
    }

    #[test]
    fn test_domain_tracker_exact_zero_initial_curvature_and_mass_conservation() {
        use crate::watershed::{compute_cell_quantities, compute_watershed_partition_full};
        use std::f64::consts::TAU;

        let n_grid = 16usize;
        let box_size = 64.0_f64;
        let dx = box_size / (n_grid as f64);
        let a_init: f64 = 1.0 / 51.0;
        let h0_kmsmpc: f64 = 37.6934;
        let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
        let h_init_kmsmpc = h0_kmsmpc * a_init.powf(-1.5);
        let k = TAU / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = sheet.idx(ix, iy, iz);
                    let px = -(0.12 / k) * (k * qx).sin();
                    let py = -(0.09 / k) * (k * qy).sin();
                    let pz = -(0.07 / k) * (k * qz).sin();
                    sheet.psi_x[idx] = px;
                    sheet.psi_y[idx] = py;
                    sheet.psi_z[idx] = pz;
                    sheet.x[idx] = (qx + px).rem_euclid(box_size);
                    sheet.y[idx] = (qy + py).rem_euclid(box_size);
                    sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                    sheet.vx[idx] = a_init * h_init_kmsmpc * px;
                    sheet.vy[idx] = a_init * h_init_kmsmpc * py;
                    sheet.vz[idx] = a_init * h_init_kmsmpc * pz;
                }
            }
        }

        let cells = compute_cell_quantities(&sheet, a_init.sqrt() / h0_kmsmpc);
        let ws_p = compute_watershed_partition_full(&sheet, &cells, 4);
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
        let ws_w_spatial: Vec<f64> = ws_p.basins.iter().map(|b| b.w_spatial_initial).collect();

        let tr = DomainTracker::new_with_spatial_weights(
            "init_zero_check".to_string(),
            0,
            ws_bmesh,
            &ws_inputs,
            Some(&ws_w_spatial),
            a_init,
            h0,
            box_size,
        );

        // Exact mass conservation
        assert!((tr.gm_const - tr.gm_const_lag).abs() < 1e-15 * tr.gm_const_lag);

        // Exact initial global Hamiltonian & Stokes cancellation: Om_m == 1, Om_R == 0, Om_Q == 0
        let init_evolved: Vec<(f64, f64, f64, f64, f64, bool)> = (0..tr.subdomains.len())
            .map(|k| {
                (
                    tr.a_sub[k],
                    tr.adot_sub[k],
                    tr.addot_sub[k],
                    tr.q_sub_gyr2[k],
                    tr.r_curv_sub_gyr2[k],
                    false,
                )
            })
            .collect();
        let agg = aggregate_bob26_domains(&tr.subdomains, tr.gm_const, &init_evolved);
        assert!(
            (agg.a_eff - a_init).abs() < 1e-14 * a_init,
            "Initial a_eff mismatch: {} vs {}",
            agg.a_eff,
            a_init
        );
        assert!(
            (agg.om_m_eff - 1.0).abs() < 1e-12,
            "Initial Om_m must be 1.0, got {}",
            agg.om_m_eff
        );
        assert!(
            agg.om_r_eff.abs() < 1e-12,
            "Initial Om_R must cancel to 0 via Stokes, got {}",
            agg.om_r_eff
        );
        assert!(
            agg.om_q_eff.abs() < 1e-12,
            "Initial Om_Q must cancel to 0 via Stokes, got {}",
            agg.om_q_eff
        );
    }

    #[test]
    fn test_reversible_virial_latch_unlatches_expanding_proto_void_while_keeping_bound_halo() {
        let n_grid = 8usize;
        let box_size = 16.0_f64;
        let box_vol = box_size.powi(3);
        let h0 = 70.0 * COSM_H_0_INV_GYR;
        let a_init = 0.05_f64;

        let bmesh = LagrangianBoundaryMesh::from_cubic_partition(
            n_grid,
            box_size,
            2,
            &[-0.08, -0.05, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01],
        );
        let dom_inputs: Vec<DomainInput> = [-0.08, -0.05, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01]
            .iter()
            .map(|&iv| DomainInput {
                w_lagrangian: 0.125,
                i_av: iv,
                ii_av: 0.0,
                iii_av: 0.0,
                sigma_v_kms: 10.0,
                l_eff_mpc: 8.0,
            })
            .collect();

        let mut tr_irrev = DomainTracker::new(
            "irrev".to_string(),
            2,
            bmesh.clone(),
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        tr_irrev.virial_latch_mode = VirialLatchMode::Irreversible;
        let mut tr_rev = DomainTracker::new(
            "rev".to_string(),
            2,
            bmesh,
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        tr_rev.virial_latch_mode = VirialLatchMode::ReversibleRiemannianDispersion;

        // Pretend both basin 0 (bound halo) and basin 2 (transiently squeezed proto-void)
        // were previously latched into virial mode.
        tr_irrev.is_virialised[0] = true;
        tr_irrev.is_virialised[2] = true;
        tr_rev.is_virialised[0] = true;
        tr_rev.is_virialised[2] = true;

        let v_lag = 0.125 * box_vol;
        let mut b_states = vec![BasinBoundaryState::default(); 8];
        for (k, st) in b_states.iter_mut().enumerate() {
            if k == 0 {
                // Collapsed, gravitationally bound halo -> must STAY virialized
                st.volume = 0.05 * v_lag;
                st.v_raw_signed = -0.02 * v_lag;
                st.caustic_folded = true;
                st.folded_area_frac = 0.6;
                st.kinetic_energy_spec = 10.0;
                st.potential_energy_spec = -20.0;
                st.virial_ratio_2k_w = 1.0;
                st.phi_well_depth = -5.0;
            } else {
                // Re-expanding, unbound proto-void -> must UN-LATCH in reversible mode
                st.volume = 1.1 * v_lag;
                st.v_raw_signed = 1.1 * v_lag;
                st.caustic_folded = false;
                st.folded_area_frac = 0.02;
                st.i_av = 0.05;
                st.kinetic_energy_spec = 15.0;
                st.potential_energy_spec = 2.0;
                st.virial_ratio_2k_w = 99.0;
                st.phi_well_depth = 3.0;
            }
        }

        let u_irrev = prepare_virial_and_triggers(
            &mut tr_irrev,
            Some(&b_states),
            4.0,
            4.2,
            0.5,
            0.2,
            DomainEvolutionMode::TetpmDirect,
        );
        let u_rev = prepare_virial_and_triggers(
            &mut tr_rev,
            Some(&b_states),
            4.0,
            4.2,
            0.5,
            0.2,
            DomainEvolutionMode::TetpmDirect,
        );

        assert!(u_irrev[0] && u_irrev[2], "Irreversible mode must keep both latched");
        assert!(u_rev[0], "Reversible mode must keep collapsed bound halo virialized");
        assert!(
            !u_rev[2] && !tr_rev.is_virialised[2],
            "Reversible mode must un-latch expanding unbound proto-void"
        );
        assert_eq!(tr_rev.virial_unlatch_count, 1);

        // Verify galaxy-scale calibrated wall-brush prevention + 5% folding hysteresis deadband:
        // basin 3 = expanding wall-brushed proto-void (folded=0.32, r_gyr=1.25 r_lag) stays FREE;
        // basin 4 = already-latched basin in hysteresis deadband (folded=0.42 in [0.40, 0.45)) stays latched.
        let r_lag = (3.0 * v_lag / (4.0 * std::f64::consts::PI)).cbrt();
        tr_rev.is_virialised[3] = false;
        tr_rev.is_virialised[4] = true;
        b_states[3].v_raw_signed = 0.30 * v_lag;
        b_states[3].volume = 0.30 * v_lag;
        b_states[3].r_gyr_comoving = 1.25 * r_lag;
        b_states[3].folded_area_frac = 0.32;
        b_states[3].i_av = 0.05;
        b_states[3].virial_ratio_2k_w = 2.5;
        b_states[3].potential_energy_spec = -1.0;
        b_states[3].phi_well_depth = -1.0;

        b_states[4].v_raw_signed = 0.30 * v_lag;
        b_states[4].volume = 0.30 * v_lag;
        b_states[4].r_gyr_comoving = 1.25 * r_lag;
        b_states[4].folded_area_frac = 0.42; // inside [0.40, 0.45) hysteresis deadband
        b_states[4].i_av = 0.05;
        b_states[4].virial_ratio_2k_w = 2.5;
        b_states[4].potential_energy_spec = -1.0;
        b_states[4].phi_well_depth = -1.0;

        let u_rev2 = prepare_virial_and_triggers(
            &mut tr_rev,
            Some(&b_states),
            4.0,
            4.2,
            0.5,
            0.2,
            DomainEvolutionMode::TetpmDirect,
        );
        assert!(
            !u_rev2[3] && !tr_rev.is_virialised[3],
            "Wall-brushed expanding proto-void (r_gyr > 0.95 r_lag, fold=0.32) must not falsely latch"
        );
        assert!(
            u_rev2[4] && tr_rev.is_virialised[4],
            "Basin inside [0.40, 0.45) folding hysteresis deadband must stay latched to prevent chatter"
        );
    }

    #[test]
    fn test_apply_hierarchical_merge_preserves_buchert_ad_hd_and_qd() {
        let n_grid = 8usize;
        let box_size = 20.0_f64;
        let h0 = 70.0 * COSM_H_0_INV_GYR;
        let a_init = 0.05_f64;

        let bmesh = LagrangianBoundaryMesh::from_cubic_partition(
            n_grid,
            box_size,
            2,
            &[-0.08, -0.06, -0.04, -0.02, 0.05, 0.05, 0.05, 0.05],
        );
        let dom_inputs: Vec<DomainInput> = [-0.08, -0.06, -0.04, -0.02, 0.05, 0.05, 0.05, 0.05]
            .iter()
            .map(|&iv| DomainInput {
                w_lagrangian: 0.125,
                i_av: iv,
                ii_av: 0.001,
                iii_av: 0.0,
                sigma_v_kms: 15.0,
                l_eff_mpc: 10.0,
            })
            .collect();

        let mut tr = DomainTracker::new(
            "merge_cont".to_string(),
            2,
            bmesh,
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        // Set distinct nonlinear domain states prior to merging pairs (0,1) and (2,3)
        for k in 0..8 {
            tr.a_sub[k] = 0.3 + 0.08 * (k as f64);
            let h_k = 0.05 + 0.02 * (k as f64);
            tr.adot_sub[k] = tr.a_sub[k] * h_k;
            tr.addot_sub[k] = -0.01 * tr.a_sub[k] + 0.002 * (k as f64);
            tr.q_sub_gyr2[k] = 0.004 * (k as f64) - 0.005;
            tr.r_curv_sub_gyr2[k] = 0.02 - 0.006 * (k as f64);
        }

        let eval_global = |tracker: &DomainTracker| -> (f64, f64, f64) {
            let evolved: Vec<(f64, f64, f64, f64, f64, bool)> = (0..tracker.subdomains.len())
                .map(|k| {
                    (
                        tracker.a_sub[k],
                        tracker.adot_sub[k],
                        tracker.addot_sub[k],
                        tracker.q_sub_gyr2[k],
                        tracker.r_curv_sub_gyr2[k],
                        tracker.is_virialised[k],
                    )
                })
                .collect();
            let agg = aggregate_bob26_domains(&tracker.subdomains, tracker.gm_const, &evolved);
            (agg.a_eff, agg.h_eff_inv_gyr, agg.q_total_box)
        };

        let (a_before, h_before, q_before) = eval_global(&tr);
        let w_before: f64 = tr.subdomains.iter().map(|s| s.w_lag).sum();

        tr.apply_hierarchical_merge(&[0, 0, 1, 1, 2, 3, 4, 5], 6, 8.0, DomainEvolutionMode::TetpmDirect);

        let (a_after, h_after, q_after) = eval_global(&tr);
        let w_after: f64 = tr.subdomains.iter().map(|s| s.w_lag).sum();

        assert_eq!(tr.subdomains.len(), 6);
        assert!((w_after - w_before).abs() < 1e-14);
        assert!(
            (a_after - a_before).abs() / a_before < 1e-13,
            "a_D jumped across merge: {} vs {}",
            a_after,
            a_before
        );
        assert!(
            (h_after - h_before).abs() / h_before < 1e-13,
            "H_D jumped across merge: {} vs {}",
            h_after,
            h_before
        );
        assert!(
            (q_after - q_before).abs() < 1e-13,
            "Q_D jumped across merge: {} vs {}",
            q_after,
            q_before
        );
    }

    #[test]
    fn test_hierarchical_merge_end_to_end_detection_post_merge_continuity_and_void_protection() {
        // 1. Verify exact post-merge C^0 continuity of Q_c and a''_c across t_merge -> t_merge + dt
        //    via q_merge_mem in both TetpmDirect (virialized) and Rza2 modes.
        let n_grid = 8usize;
        let box_size = 20.0_f64;
        let n_tot = n_grid * n_grid * n_grid;
        let mut cell_basin_id = vec![0usize; n_tot];
        let mut counts = vec![0usize; 8];
        for ix in 0..n_grid {
            let bx = if ix < n_grid / 2 { 0 } else { 1 };
            for iy in 0..n_grid {
                let by = if iy < n_grid / 2 { 0 } else { 1 };
                for iz in 0..n_grid {
                    let bz = if iz < n_grid / 2 { 0 } else { 1 };
                    let b = bx * 4 + by * 2 + bz;
                    cell_basin_id[crate::poisson::idx3d(ix, iy, iz, n_grid)] = b;
                    counts[b] += 1;
                }
            }
        }
        let w_lag: Vec<f64> = counts.iter().map(|&c| (c as f64) / (n_tot as f64)).collect();
        let is_void = vec![false, false, false, false, true, true, true, true];
        let h0 = 70.0 * COSM_H_0_INV_GYR;
        let a_init = 0.05_f64;
        let t_merge = 8.0_f64;

        for mode in [DomainEvolutionMode::TetpmDirect, DomainEvolutionMode::Rza2] {
            let bmesh = LagrangianBoundaryMesh::from_cell_partition(
                n_grid,
                box_size,
                8,
                cell_basin_id.clone(),
                w_lag.clone(),
                is_void.clone(),
            );
            let dom_inputs: Vec<DomainInput> = (0..8)
                .map(|k| {
                    let i_val = if is_void[k] { 0.03 } else { -0.04 - 0.01 * (k as f64) };
                    DomainInput {
                        w_lagrangian: w_lag[k],
                        i_av: i_val,
                        ii_av: 0.25 * i_val * i_val,
                        iii_av: 0.0,
                        sigma_v_kms: 15.0,
                        l_eff_mpc: (w_lag[k] * box_size.powi(3)).cbrt(),
                    }
                })
                .collect();
            let mut tr = DomainTracker::new(
                "merge_cont_test".to_string(),
                2,
                bmesh,
                &dom_inputs,
                a_init,
                h0,
                box_size,
            );
            for k in 0..4 {
                tr.is_virialised[k] = true;
                tr.subdomains[k].will_collapse = true;
                tr.subdomains[k].t_turn = 3.0 + 0.2 * (k as f64);
                tr.subdomains[k].t_gate = 4.0 + 0.2 * (k as f64);
                tr.subdomains[k].a_vir_safe = 0.25 + 0.03 * (k as f64);
                tr.subdomains[k].a_vir_base = tr.subdomains[k].a_vir_safe;
                tr.subdomains[k].a_turn = 2.0 * tr.subdomains[k].a_vir_safe;
                let a_c_eff = if mode == DomainEvolutionMode::TetpmDirect {
                    tr.a_const_lag
                } else {
                    tr.subdomains[k].a_const
                };
                tr.subdomains[k].omega_vir =
                    ((2.0 * a_c_eff) / (3.0 * tr.subdomains[k].a_vir_safe.powi(3))).sqrt();
                tr.a_sub[k] = 0.26 + 0.04 * (k as f64);
                // Small relative Hubble velocities around virial equilibrium (physical bound merger)
                tr.adot_sub[k] = tr.a_sub[k] * (0.002 - 0.001 * (k as f64));
                if mode == DomainEvolutionMode::TetpmDirect {
                    // Self-consistent pre-merge acceleration from DirectPostCollapseVirial
                    let (_, _, addot_k) = evolve_subdomain_ode(
                        &tr.subdomains[k],
                        SubdomainOdeKind::DirectPostCollapseVirial {
                            a_const_lag: tr.a_const_lag,
                        },
                        t_merge,
                        t_merge,
                        tr.t1_gyr,
                        tr.a_init,
                        [tr.a_sub[k], tr.adot_sub[k]],
                    );
                    tr.addot_sub[k] = addot_k;
                } else {
                    tr.addot_sub[k] = -0.02 * tr.a_sub[k];
                }
                tr.q_sub_gyr2[k] =
                    3.0 * (tr.addot_sub[k] / tr.a_sub[k]) + a_c_eff / tr.a_sub[k].powi(3);
            }
            tr.apply_hierarchical_merge(&[0, 0, 1, 1, 2, 3, 4, 5], 6, t_merge, mode);
            if mode == DomainEvolutionMode::TetpmDirect {
                assert_eq!(
                    tr.subdomains[0].q_merge_mem, 0.0,
                    "TetpmDirect virialized merger must achieve C^0 continuity purely via a_vir_safe with q_merge_mem == 0"
                );
            }

            // Evaluate ODE RHS at t = t_merge^+ for merged cluster 0 -> must match addot_sub[0] & q_sub_gyr2[0]
            let kind = match mode {
                DomainEvolutionMode::TetpmDirect => SubdomainOdeKind::DirectPostCollapseVirial {
                    a_const_lag: tr.a_const_lag,
                },
                DomainEvolutionMode::Rza2 => SubdomainOdeKind::Rza2WithVirialGate,
            };
            let (a_plus, _, addot_plus) = evolve_subdomain_ode(
                &tr.subdomains[0],
                kind,
                t_merge,
                t_merge,
                tr.t1_gyr,
                tr.a_init,
                [tr.a_sub[0], tr.adot_sub[0]],
            );
            let a_c_eff = if mode == DomainEvolutionMode::TetpmDirect {
                tr.a_const_lag
            } else {
                tr.subdomains[0].a_const
            };
            let q_plus = 3.0 * (addot_plus / a_plus) + a_c_eff / a_plus.powi(3);
            assert!(
                (addot_plus - tr.addot_sub[0]).abs() < 1e-11 * (1.0 + tr.addot_sub[0].abs()),
                "mode={:?}: post-merge a''_c discontinuous across t_merge^+: {} vs {}",
                mode,
                addot_plus,
                tr.addot_sub[0]
            );
            assert!(
                (q_plus - tr.q_sub_gyr2[0]).abs() < 1e-11 * (1.0 + tr.q_sub_gyr2[0].abs()),
                "mode={:?}: post-merge Q_c discontinuous across t_merge^+: {} vs {}",
                mode,
                q_plus,
                tr.q_sub_gyr2[0]
            );
        }

        // 2. End-to-end `try_hierarchical_merge`: two tiny adjacent bound overdense basins inside a
        //    deep potential well must merge, while the surrounding void basin must be strictly protected!
        let ng = 8usize;
        let l = 16.0_f64;
        let nt = ng * ng * ng;
        let dx = l / (ng as f64);
        let mut c_bid = vec![2usize; nt]; // basin 2 = huge surrounding void
        let mut cnt = [0usize; 3];
        for ix in 0..ng {
            for iy in 0..ng {
                for iz in 0..ng {
                    let idx = crate::poisson::idx3d(ix, iy, iz, ng);
                    // Basin 0: 2x2x2 cube at ix in 2..4, iy in 3..5, iz in 3..5 (8 cells, w = 8/512 = 0.0156 < 0.05)
                    // Basin 1: adjacent 2x2x2 cube at ix in 4..6, iy in 3..5, iz in 3..5 (8 cells, w = 0.0156 < 0.05)
                    let b = if (2..4).contains(&ix) && (3..5).contains(&iy) && (3..5).contains(&iz) {
                        0
                    } else if (4..6).contains(&ix) && (3..5).contains(&iy) && (3..5).contains(&iz) {
                        1
                    } else {
                        2
                    };
                    c_bid[idx] = b;
                    cnt[b] += 1;
                }
            }
        }
        let w_e2e: Vec<f64> = cnt.iter().map(|&c| (c as f64) / (nt as f64)).collect();
        let is_void_e2e = vec![false, false, true];
        let bmesh_e2e = LagrangianBoundaryMesh::from_cell_partition(
            ng,
            l,
            3,
            c_bid,
            w_e2e.clone(),
            is_void_e2e.clone(),
        );
        let mut pos = Vec::with_capacity(nt);
        let mut vel = vec![[0.0_f64; 3]; nt];
        let mut forces = vec![[0.0_f64; 3]; nt];
        let mut phi_grid = vec![0.0_f64; nt];
        // Host halo potential well centered inside basin 0 (ix=2.5..3.0), engulfing infalling satellite basin 1
        let center = [2.5 * dx, 3.5 * dx, 3.5 * dx];
        let a_box = 0.6_f64;
        let h_box = h0 / a_box.powf(1.5);
        for ix in 0..ng {
            let x = (ix as f64) * dx;
            for iy in 0..ng {
                let y = (iy as f64) * dx;
                for iz in 0..ng {
                    let z = (iz as f64) * dx;
                    let idx = crate::poisson::idx3d(ix, iy, iz, ng);
                    // Physically contract overdense halo basins 0 & 1 around the host potential
                    // center (factor 0.35 -> Delta_eff ~ 23 > Delta_ta = 5.55, matching rho_ratio=50)
                    // Physically contract vertices of the overdense halo pair (basins 0 & 1,
                    // including their shared & outer boundary nodes) around the host center
                    // (factor 0.35 -> Delta_eff ~ 23 > Delta_ta = 5.55, matching rho_ratio=50).
                    let in_halo_hull = (2..=6).contains(&ix)
                        && (3..=5).contains(&iy)
                        && (3..=5).contains(&iz);
                    let (px, py, pz) = if in_halo_hull {
                        (
                            center[0] + 0.35 * (x - center[0]),
                            center[1] + 0.35 * (y - center[1]),
                            center[2] + 0.35 * (z - center[2]),
                        )
                    } else {
                        (x, y, z)
                    };
                    pos.push([px, py, pz]);
                    let gx = x - center[0];
                    let gy = y - center[1];
                    let gz = z - center[2];
                    let r2_grid = gx * gx + gy * gy + gz * gz + 0.25 * dx * dx;
                    let rx = px - center[0];
                    let ry = py - center[1];
                    let rz = pz - center[2];
                    // Strong attractive halo potential well on Eulerian grid centered on host basin 0
                    let k_well = 5.0 * h_box * h_box * a_box * a_box;
                    phi_grid[idx] = -k_well * 6.0 / r2_grid.sqrt();
                    forces[idx] = [-k_well * rx, -k_well * ry, -k_well * rz];
                    // Over-cancel Hubble expansion inside basins 0 & 1 so satellite 1 infalls into host 0 (2K/|W| << 1)
                    if bmesh_e2e.vertex_basin_id[idx] < 2 {
                        vel[idx] = [
                            -1.2 * h_box * a_box * a_box * rx,
                            -1.2 * h_box * a_box * a_box * ry,
                            -1.2 * h_box * a_box * a_box * rz,
                        ];
                    }
                }
            }
        }
        let poisson = crate::poisson::PoissonSolver3D::new(
            ng,
            l,
            crate::poisson::GravityUnits::Cosmological {
                h0_inv_gyr: h0,
                omega_m: 1.0,
            },
        );
        let dom_inputs_e2e: Vec<DomainInput> = (0..3)
            .map(|k| DomainInput {
                w_lagrangian: w_e2e[k],
                i_av: if k < 2 { -0.08 } else { 0.02 },
                ii_av: 0.001,
                iii_av: 0.0,
                sigma_v_kms: 10.0,
                l_eff_mpc: (w_e2e[k] * l.powi(3)).cbrt(),
            })
            .collect();
        let mut tr_e2e = DomainTracker::new(
            "e2e_merge".to_string(),
            2,
            bmesh_e2e,
            &dom_inputs_e2e,
            a_init,
            h0,
            l,
        );
        tr_e2e.is_virialised[0] = true;
        tr_e2e.is_virialised[1] = true;
        tr_e2e.rho_ratio_sub[0] = 50.0;
        tr_e2e.rho_ratio_sub[1] = 50.0;
        tr_e2e.rho_ratio_sub[2] = 0.4;
        let orig_void_cells = cnt[2];

        let n_merged = tr_e2e.try_hierarchical_merge(
            &pos,
            &vel,
            &forces,
            &phi_grid,
            &poisson,
            a_box,
            h_box,
            h0,
            1.0,
            t_merge,
            DomainEvolutionMode::TetpmDirect,
            None,
        );
        assert_eq!(n_merged, 1, "Expected bound overdense pair (0,1) to merge");
        assert_eq!(tr_e2e.subdomains.len(), 2);
        assert_eq!(tr_e2e.total_hierarchical_merges, 1);
        // Verify void basin was strictly protected (unchanged cell count & still marked is_void)
        let void_idx = tr_e2e
            .boundary_mesh
            .is_void
            .iter()
            .position(|&v| v)
            .expect("Void basin must survive merge");
        let new_void_cells = tr_e2e
            .boundary_mesh
            .vertex_basin_id
            .iter()
            .filter(|&&b| b as usize == void_idx)
            .count();
        assert_eq!(
            new_void_cells, orig_void_cells,
            "Expanding void must be strictly protected from merging"
        );
    }

    #[test]
    fn test_hierarchical_merge_extreme_shear_stays_lyapunov_stable() {
        // Stress test replicating the 512^3 galaxy-scale extreme-value tail: a collapsed virialized
        // halo merges with a caustic/high-shear outlier carrying Q_k = +200 Gyr^-2 and H_k = +1500 km/s/Mpc.
        // With fast violent-relaxation tau_merge_mem, gravitational binding cap, and (a_merge/a)^4
        // pressure dilution, the merged virialized halo MUST remain bound near a_vir_safe instead of
        // undergoing an exponential de Sitter blowup.
        let n_grid = 4usize;
        let box_size = 10.0_f64;
        let n_tot = n_grid * n_grid * n_grid;
        let mut cell_basin_id = vec![0usize; n_tot];
        for i in 0..n_tot {
            cell_basin_id[i] = if i < n_tot / 2 { 0 } else { 1 };
        }
        let w_lag = vec![0.5, 0.5];
        let is_void = vec![false, false];
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            cell_basin_id,
            w_lag.clone(),
            is_void,
        );
        let a_init = 1.0_f64 / 51.0;
        let h_init = 37.6934 * COSM_H_0_INV_GYR * a_init.powf(-1.5);
        let dom_inputs = vec![
            DomainInput {
                w_lagrangian: 0.5,
                i_av: -0.05,
                ii_av: 0.001,
                iii_av: 0.0,
                sigma_v_kms: 10.0,
                l_eff_mpc: 5.0,
            };
            2
        ];
        let mut tr = DomainTracker::new(
            "lyapunov_merge".to_string(),
            2,
            bmesh,
            &dom_inputs,
            a_init,
            h_init,
            box_size,
        );
        for k in 0..2 {
            tr.is_virialised[k] = true;
            tr.subdomains[k].will_collapse = true;
            tr.subdomains[k].t_turn = 1.0;
            tr.subdomains[k].t_gate = 1.2;
            tr.subdomains[k].a_vir_safe = 0.085;
            tr.subdomains[k].a_vir_base = 0.085;
            tr.subdomains[k].a_turn = 0.17;
            tr.a_sub[k] = 0.085;
        }
        tr.adot_sub[0] = tr.a_sub[0] * (-75.0 * COSM_H_0_INV_GYR);
        tr.adot_sub[1] = tr.a_sub[1] * (1500.0 * COSM_H_0_INV_GYR);
        tr.q_sub_gyr2[0] = 3.5;
        tr.q_sub_gyr2[1] = 200.0;
        tr.addot_sub[0] = 0.0;
        tr.addot_sub[1] =
            (1.0 / 3.0) * (200.0 * tr.a_sub[1] - tr.a_const_lag / tr.a_sub[1].powi(2));

        let t_merge = 2.5;
        tr.apply_hierarchical_merge(&[0, 0], 1, t_merge, DomainEvolutionMode::TetpmDirect);
        assert_eq!(
            tr.subdomains[0].q_merge_mem, 0.0,
            "Virialized merger must not inject artificial q_merge_mem into the ODE"
        );

        let mut y = [tr.a_sub[0], tr.adot_sub[0]];
        let mut t = t_merge;
        for _ in 0..100 {
            let (a_next, adot_next, _) = evolve_subdomain_ode(
                &tr.subdomains[0],
                SubdomainOdeKind::DirectPostCollapseVirial {
                    a_const_lag: tr.a_const_lag,
                },
                t,
                t + 0.01,
                tr.t1_gyr,
                tr.a_init,
                y,
            );
            y = [a_next, adot_next];
            t += 0.01;
        }
        let h_final_kms = (y[1] / y[0]) * KMS_PER_MPCGYR;
        assert!(
            y[0] < 0.30,
            "Merged virialized halo blew up to a = {} (expected bound near heated a_vir_safe={})",
            y[0],
            tr.subdomains[0].a_vir_safe
        );
        assert!(
            h_final_kms.abs() < 100.0,
            "Merged virialized halo Hubble rate failed to relax: {} km/s/Mpc",
            h_final_kms
        );

        // Verify exact equilibrium identity: merging two static virialized halos of DIFFERENT
        // densities (a_0 = a_vir_0 = 0.05, a_1 = a_vir_1 = 0.15, H_0 = H_1 = 0) MUST yield
        // a_vir_C == a_C = ((0.05^3 + 0.15^3)/2)^(1/3) and addot_C == 0 to machine precision!
        let bmesh_eq = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            (0..n_tot).map(|i| if i < n_tot / 2 { 0 } else { 1 }).collect(),
            w_lag,
            vec![false, false],
        );
        let mut tr_eq = DomainTracker::new(
            "eq_vir_merge".to_string(),
            2,
            bmesh_eq,
            &dom_inputs,
            a_init,
            h_init,
            box_size,
        );
        let a_pair = [0.05_f64, 0.15_f64];
        for k in 0..2 {
            tr_eq.is_virialised[k] = true;
            tr_eq.subdomains[k].will_collapse = true;
            tr_eq.subdomains[k].t_turn = 1.0;
            tr_eq.subdomains[k].t_gate = 1.2;
            tr_eq.subdomains[k].a_vir_safe = a_pair[k];
            tr_eq.subdomains[k].a_vir_base = a_pair[k];
            tr_eq.subdomains[k].a_turn = 2.0 * a_pair[k];
            tr_eq.subdomains[k].omega_vir =
                ((2.0 * tr_eq.a_const_lag) / (3.0 * a_pair[k].powi(3))).sqrt();
            tr_eq.a_sub[k] = a_pair[k];
            tr_eq.adot_sub[k] = 0.0;
            tr_eq.addot_sub[k] = 0.0;
            tr_eq.q_sub_gyr2[k] = tr_eq.a_const_lag / a_pair[k].powi(3);
        }
        tr_eq.apply_hierarchical_merge(&[0, 0], 1, t_merge, DomainEvolutionMode::TetpmDirect);
        let a_c_expected = (0.5 * (0.05_f64.powi(3) + 0.15_f64.powi(3))).cbrt();
        assert!(
            (tr_eq.subdomains[0].a_vir_safe - a_c_expected).abs() < 1e-13,
            "Equilibrium merger failed exact a_vir_C == a_C identity: {} vs {}",
            tr_eq.subdomains[0].a_vir_safe,
            a_c_expected
        );
        let (_, _, addot_eq) = evolve_subdomain_ode(
            &tr_eq.subdomains[0],
            SubdomainOdeKind::DirectPostCollapseVirial {
                a_const_lag: tr_eq.a_const_lag,
            },
            t_merge,
            t_merge,
            tr_eq.t1_gyr,
            tr_eq.a_init,
            [tr_eq.a_sub[0], tr_eq.adot_sub[0]],
        );
        assert!(
            addot_eq.abs() < 1e-11,
            "Equilibrium merger must stay strictly stationary (addot=0), got {}",
            addot_eq
        );

        // Multi-step ratchet check: 50 consecutive mergers of a growing cluster absorbing
        // extreme-shear neighbors must NEVER inflate a_turn or a_vir_safe above max(a_turn_init).
        let n_chain = 51usize;
        let bmesh_ch = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            n_chain,
            (0..n_tot).map(|i| i % n_chain).collect(),
            vec![1.0 / (n_chain as f64); n_chain],
            vec![false; n_chain],
        );
        let dom_ch = vec![
            DomainInput {
                w_lagrangian: 1.0 / (n_chain as f64),
                i_av: -0.05,
                ii_av: 0.001,
                iii_av: 0.0,
                sigma_v_kms: 10.0,
                l_eff_mpc: 2.0,
            };
            n_chain
        ];
        let mut tr_ch = DomainTracker::new(
            "chain_merge".to_string(),
            2,
            bmesh_ch,
            &dom_ch,
            a_init,
            h_init,
            box_size,
        );
        for k in 0..n_chain {
            tr_ch.is_virialised[k] = true;
            tr_ch.subdomains[k].will_collapse = true;
            tr_ch.subdomains[k].t_turn = 1.0;
            tr_ch.subdomains[k].t_gate = 1.2;
            tr_ch.subdomains[k].a_vir_safe = 0.085;
            tr_ch.subdomains[k].a_vir_base = 0.085;
            tr_ch.subdomains[k].a_turn = 0.17;
            tr_ch.subdomains[k].omega_vir =
                ((2.0 * tr_ch.a_const_lag) / (3.0 * 0.085_f64.powi(3))).sqrt();
            tr_ch.a_sub[k] = 0.085;
            tr_ch.adot_sub[k] = 0.085 * (if k == 0 { -75.0 } else { 1500.0 }) * COSM_H_0_INV_GYR;
            tr_ch.q_sub_gyr2[k] = if k == 0 { 3.5 } else { 200.0 };
            tr_ch.addot_sub[k] = if k == 0 {
                0.0
            } else {
                (1.0 / 3.0) * (200.0 * 0.085 - tr_ch.a_const_lag / 0.085_f64.powi(2))
            };
        }
        let mut t_ch = t_merge;
        for step in 0..50 {
            let cur_n = tr_ch.subdomains.len();
            let mut remap: Vec<usize> = (0..cur_n).collect();
            remap[1] = 0;
            for j in 2..cur_n {
                remap[j] = j - 1;
            }
            tr_ch.apply_hierarchical_merge(&remap, cur_n - 1, t_ch, DomainEvolutionMode::TetpmDirect);
            let (a_next, adot_next, addot_next) = evolve_subdomain_ode(
                &tr_ch.subdomains[0],
                SubdomainOdeKind::DirectPostCollapseVirial {
                    a_const_lag: tr_ch.a_const_lag,
                },
                t_ch,
                t_ch + 0.011,
                tr_ch.t1_gyr,
                tr_ch.a_init,
                [tr_ch.a_sub[0], tr_ch.adot_sub[0]],
            );
            tr_ch.a_sub[0] = a_next;
            tr_ch.adot_sub[0] = adot_next;
            tr_ch.addot_sub[0] = addot_next;
            tr_ch.q_sub_gyr2[0] = 3.0 * (addot_next / a_next) + tr_ch.a_const_lag / a_next.powi(3);
            t_ch += 0.011;
            assert!(
                tr_ch.subdomains[0].a_turn <= 0.17 + 1e-12,
                "Step {}: a_turn ratcheted above constituent invariant: {}",
                step,
                tr_ch.subdomains[0].a_turn
            );
            assert!(
                tr_ch.subdomains[0].a_vir_safe <= 0.17 + 1e-12 && tr_ch.a_sub[0] < 0.25,
                "Step {}: chain merge ratcheted a_vir={} a_sub={}",
                step,
                tr_ch.subdomains[0].a_vir_safe,
                tr_ch.a_sub[0]
            );
        }
    }
}
