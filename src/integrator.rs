//! Symplectic Kick-Drift-Kick (Leapfrog) time integrator for phase-space sheet TetPM
//! with closed-loop Buchert cosmology (no rigid FLRW background).
//!
//! Features:
//! - Symplectic, phase-space volume-preserving time stepping (no artificial orbital damping).
//! - Exact closed-loop Buchert scale factor and curvature integral I_Q(t) = \int Q_D d(a_D^2)
//!   satisfying the Buchert integrability condition (Buchert, Ostrowski & Bovon 2026 Eq. 38).
//! - Supercomoving time stepping d\tilde{\tau} = dt / a_D^2(t).
//! - Continuous TetPM mass deposition -> 3D FFT Poisson -> trilinear force interpolation.
//! - Real-time tracking of Buchert scalars: `a_D(t)`, `H_D(t)`, `Q_D(t)`, `<R>_D(t)`, `Omega_i(t)`.

use rayon::prelude::*;
use std::borrow::Cow;
use std::f64;

use crate::boundary::CurvatureMetricEval;
use crate::curvature::{
    compute_eulerian_kinematics_on_mesh, solve_lichnerowicz_hamiltonian,
    solve_stage9_curvature_state, CurvatureCouplingTier, CurvatureFieldState, HamiltonianSlicing,
    C2_MPC2_PER_GYR2,
};
use crate::deposit::{
    compute_tet_volume, kuhn_tet_vertices_by_cell, unwrap_periodic_tetrahedron, SimplexTet,
    TetDeposition,
};
use crate::kuhn::{eval_tetrahedron_fluxes, eval_tetrahedron_fluxes_riemannian};
use crate::poisson::{GravityUnits, LocalCurvatureField, PoissonSolver3D};

/// Diagnostics comparing exact signed Gauss-Stokes torus closure against
/// folded `vol.abs()` volume weighting across all tetrahedra on periodic T^3.
#[derive(Clone, Copy, Debug, Default)]
pub struct TorusStokesAudit {
    /// Algebraic oriented total volume sum \sum_T V_T (equals box_size^3 on T^3).
    pub vol_signed: f64,
    /// Exact signed Buchert backreaction Q_{T^3} (vanishes on T^3 up to rounding noise).
    pub q_signed_gyr2: f64,
    /// Multi-stream unsigned volume sum \sum_T |V_T| (exceeds box_size^3 after caustic inversion).
    pub vol_abs: f64,
    /// Multi-stream `vol.abs()` backreaction residual caused by sign-flipping negative Jacobians.
    pub q_abs_gyr2: f64,
    /// Number of tetrahedra with non-positive Jacobian determinant (`vol_signed <= 0`).
    pub inverted_tets: usize,
}

/// Diagnostics returned at each integration step.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepDiagnostics {
    pub step: usize,
    pub t_cosmic_gyr: f64,
    pub tau_supercomoving: f64,
    pub dtau: f64,
    pub dt_gyr: f64,
    pub a_d: f64,
    pub h_d_kmsmpc: f64,
    pub q_backreaction_gyr2: f64,
    pub q_a2_integral: f64,
    pub om_m: f64,
    pub om_r: f64,
    pub om_q: f64,
    pub max_velocity_kms: f64,
    pub max_accel: f64,
    pub total_volume: f64,
    pub vol_abs: f64,
    pub q_abs_gyr2: f64,
    pub apsd_refined_tets: usize,
    pub apsd_sub_tets: usize,
    pub apsd_max_depth: usize,
    pub inverted_tets: usize,
    /// Raw periodic T^3 Gauss-Stokes backreaction residual (always ~0 when topological closure holds).
    pub q_torus_signed_gyr2: f64,
}

/// Cosmological background integration mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CosmologyMode {
    /// Static / comoving box: a_D = 1.0, dt = dtau (for 1D plane wave and isolated tests)
    Static,
    /// Standard Einstein-de Sitter (or open FLRW if omega_m < 1) background
    EdS,
    /// Standard spatially flat Lambda-CDM background: H^2(a) = H_0^2 * (Omega_m0 a^-3 + 1 - Omega_m0)
    FlatLcdm,
    /// Periodic T^3 Buchert closure using global Gauss-Stokes Q_{T^3} (vanishes identically on T^3)
    ClosedLoopBuchert,
    /// Effective scalar-backreaction-coupled cosmology driven by a chosen domain partition (TWD or CLD)
    Backreaction,
}

/// Full TetPM phase-space sheet cosmological simulation engine.
pub struct TetPmSimulation {
    pub n_grid: usize,
    pub box_size: f64,
    pub total_mass: f64,
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub forces: Vec<[f64; 3]>,
    pub tets: Vec<SimplexTet>,
    pub poisson: PoissonSolver3D,
    pub deposit: TetDeposition,
    pub a_d: f64,
    pub a_d_prev: f64,
    pub v_d_init: f64,
    pub t_cosmic_gyr: f64,
    pub tau_supercomoving: f64,
    pub step_count: usize,
    pub h0_inv_gyr: f64,
    pub omega_m: f64,
    pub cosmology_mode: CosmologyMode,
    pub apsd: crate::apsd::ApsdConfig,
    pub last_apsd_stats: crate::apsd::ApsdStats,
    /// Cumulative history integral \int_{t_i}^t Q_D(t') d(a_D^2(t')) (BOB26 Eq. 38).
    pub q_a2_integral: f64,
    pub q_prev: f64,
    /// External subdomain backreaction Q_D [Gyr^-2] injected when `cosmology_mode == CosmologyMode::Backreaction`.
    pub q_feedback_gyr2: f64,
    /// Optional smoothed 3D Eulerian local scale ratio `a_loc(x) / a_d` from domain tracker.
    pub local_scale_ratio_grid: Option<Vec<f64>>,
    /// Optional smoothed 3D Eulerian local spatial curvature `<R>_loc(x)` [Gyr^-2] from domain tracker.
    pub local_r_curv_grid: Option<Vec<f64>>,
    pub last_rho_grid: Vec<f64>,
    pub last_phi_grid: Vec<f64>,
    /// Stage 9 Buchert & Carfora (2008) local 3-Ricci curvature coupling tier (default: `None`).
    pub curvature_tier: CurvatureCouplingTier,
    /// Stage 9 Hamiltonian constraint hypersurface slicing convention.
    pub hamiltonian_slicing: HamiltonianSlicing,
    /// Synchronized Stage 9 local curvature fields `(\psi, \psi^6, \nabla\psi, \mathcal{R}, \sigma^2_{\mathrm{Codazzi}})`.
    pub last_curvature_state: Option<CurvatureFieldState>,
}

impl TetPmSimulation {
    /// Initializes a new simulation with given positions, velocities, box size and cosmology.
    pub fn new(
        n_grid: usize,
        box_size: f64,
        total_mass: f64,
        pos: Vec<[f64; 3]>,
        vel: Vec<[f64; 3]>,
        tets: Vec<SimplexTet>,
        h0_inv_gyr: f64,
        omega_m: f64,
    ) -> Self {
        Self::new_with_params(
            n_grid,
            box_size,
            total_mass,
            pos,
            vel,
            tets,
            h0_inv_gyr,
            omega_m,
            1.0,
            0.0,
            CosmologyMode::ClosedLoopBuchert,
            crate::apsd::ApsdConfig::disabled(),
        )
    }

    /// Initializes a simulation with explicit handover scale factor, cosmic time, mode, and APSD config.
    pub fn new_with_params(
        n_grid: usize,
        box_size: f64,
        total_mass: f64,
        pos: Vec<[f64; 3]>,
        vel: Vec<[f64; 3]>,
        tets: Vec<SimplexTet>,
        h0_inv_gyr: f64,
        omega_m: f64,
        a_d: f64,
        t_cosmic_gyr: f64,
        cosmology_mode: CosmologyMode,
        apsd: crate::apsd::ApsdConfig,
    ) -> Self {
        let n_total = pos.len();
        assert_eq!(vel.len(), n_total);

        let poisson = PoissonSolver3D::new(
            n_grid,
            box_size,
            GravityUnits::Cosmological {
                h0_inv_gyr,
                omega_m,
            },
        );
        let deposit = TetDeposition::new(n_grid, box_size);
        let v_init = Self::eval_total_volume(&pos, &tets, box_size);

        let mut sim = TetPmSimulation {
            n_grid,
            box_size,
            total_mass,
            pos,
            vel,
            forces: vec![[0.0, 0.0, 0.0]; n_total],
            tets,
            poisson,
            deposit,
            a_d,
            a_d_prev: a_d,
            v_d_init: v_init,
            t_cosmic_gyr,
            tau_supercomoving: 0.0,
            step_count: 0,
            h0_inv_gyr,
            omega_m,
            cosmology_mode,
            apsd,
            last_apsd_stats: Default::default(),
            q_a2_integral: 0.0,
            q_prev: 0.0,
            q_feedback_gyr2: 0.0,
            local_scale_ratio_grid: None,
            local_r_curv_grid: None,
            last_rho_grid: Vec::new(),
            last_phi_grid: Vec::new(),
            curvature_tier: CurvatureCouplingTier::None,
            hamiltonian_slicing: HamiltonianSlicing::SynchronousComoving,
            last_curvature_state: None,
        };

        sim.recompute_forces();
        sim
    }

    #[inline]
    fn h_bg_sq(&self, a: f64) -> f64 {
        let a = a.max(1e-12);
        self.h0_inv_gyr
            * self.h0_inv_gyr
            * (self.omega_m / a.powi(3) + (1.0 - self.omega_m) / a.powi(2))
    }

    #[inline]
    fn h_lcdm_sq(&self, a: f64) -> f64 {
        let a = a.max(1e-12);
        self.h0_inv_gyr
            * self.h0_inv_gyr
            * (self.omega_m / a.powi(3) + (1.0 - self.omega_m))
    }

    /// Evaluates the instantaneous Hubble expansion rate H_D(a) in Gyr^-1.
    ///
    /// Uses `H_bg^2 = H_0^2 * (omega_m / a^3 + (1 - omega_m) / a^2)` (identical to pure
    /// Einstein-de Sitter `H_0 / a^{3/2}` when `omega_m == 1.0`), `H_lcdm^2` in `FlatLcdm`,
    /// or the integrated Buchert backreaction history `(1 / 3 a^2) \int Q_D d(a_D^2)` in
    /// `ClosedLoopBuchert` and `Backreaction` modes (BOB26 Eq. 38).
    #[inline]
    pub fn hubble_at(&self, a: f64) -> f64 {
        match self.cosmology_mode {
            CosmologyMode::Static => 1.0,
            CosmologyMode::EdS => self.h_bg_sq(a).max(1e-12).sqrt(),
            CosmologyMode::FlatLcdm => self.h_lcdm_sq(a).max(1e-12).sqrt(),
            CosmologyMode::ClosedLoopBuchert | CosmologyMode::Backreaction => {
                let a = a.max(1e-12);
                let curv_backreaction_term = self.q_a2_integral / (3.0 * a * a);
                (self.h_bg_sq(a) + curv_backreaction_term).max(1e-12).sqrt()
            }
        }
    }

    /// Evaluates synchronized global `(om_m, om_r, om_q)` from `(a_d, h_d_inv_gyr, q_backreaction)`.
    #[inline]
    pub fn box_omega_params(&self, h_d_inv_gyr: f64, q_backreaction: f64) -> (f64, f64, f64) {
        let h_sq = (h_d_inv_gyr * h_d_inv_gyr).max(1e-30);
        let om_m = if matches!(self.cosmology_mode, CosmologyMode::Static) {
            1.0
        } else {
            (self.h0_inv_gyr * self.h0_inv_gyr * self.omega_m) / (self.a_d.powi(3) * h_sq)
        };
        let om_q = -q_backreaction / (6.0 * h_sq);
        let om_r = if matches!(self.cosmology_mode, CosmologyMode::FlatLcdm) {
            0.0
        } else {
            1.0 - om_m - om_q
        };
        (om_m, om_r, om_q)
    }

    /// Refines the last trapezoidal `\int Q_D d(a_D^2)` segment once `q_new_gyr2` at `a_d`
    /// has been measured from the coupled domain partition, returning `(h_d_inv_gyr, q_a2_integral, om_m, om_r, om_q)`.
    pub fn refine_backreaction_step(&mut self, q_new_gyr2: f64) -> (f64, f64, f64, f64, f64) {
        if matches!(self.cosmology_mode, CosmologyMode::Backreaction) {
            let da2 = self.a_d * self.a_d - self.a_d_prev * self.a_d_prev;
            self.q_a2_integral += 0.5 * (q_new_gyr2 - self.q_feedback_gyr2) * da2;
            self.q_feedback_gyr2 = q_new_gyr2;
            self.q_prev = q_new_gyr2;
        }
        let h_d_inv_gyr = self.hubble_inv_gyr();
        let (om_m, om_r, om_q) = self.box_omega_params(h_d_inv_gyr, q_new_gyr2);
        (h_d_inv_gyr, self.q_a2_integral, om_m, om_r, om_q)
    }

    /// Evaluates the current global Hubble expansion rate H_D(a_D) in Gyr^-1.
    #[inline]
    pub fn hubble_inv_gyr(&self) -> f64 {
        self.hubble_at(self.a_d)
    }

    /// Evaluates the total volume of the domain by summing all tetrahedra.
    pub fn eval_total_volume(pos: &[[f64; 3]], tets: &[SimplexTet], box_size: f64) -> f64 {
        tets.par_chunks(2048)
            .map(|chunk| {
                let mut v_sum = 0.0_f64;
                for tet in chunk {
                    let p0 = pos[tet.v[0]];
                    let p1 = pos[tet.v[1]];
                    let p2 = pos[tet.v[2]];
                    let p3 = pos[tet.v[3]];
                    let (u0, u1, u2, u3) = unwrap_periodic_tetrahedron(p0, p1, p2, p3, box_size);
                    v_sum += compute_tet_volume(u0, u1, u2, u3).abs();
                }
                v_sum
            })
            .sum()
    }

    /// Audits global Kuhn simplicial Stokes invariants over periodic T^3 at the current
    /// synchronized state `(self.pos, self.vel, self.a_d)`.
    ///
    /// Computes both:
    /// - Exact signed algebraic fluxes (`eval_tetrahedron_fluxes`), which satisfy exact
    ///   discrete Gauss-Stokes cancellation (`vol_signed == box_size^3`, `q_signed_gyr2 == 0`)
    ///   even after multi-stream shell crossing; and
    /// - Multi-stream unsigned `vol.abs()` weighting (`vol_abs`, `q_abs_gyr2`), quantifying
    ///   how sign-flipping negative-Jacobian tetrahedra (`vol_signed <= 0`) inflates folded
    ///   volume and induces a nonzero `vol.abs()` residual once `inverted_tets > 0`.
    pub fn audit_torus_stokes(&self) -> TorusStokesAudit {
        let inv_box = 1.0 / self.box_size;
        let coord_vel = self.coordinate_velocities_supercomoving();
        let vel_slice: &[[f64; 3]] = &coord_vel;
        let eval_one = |v: [usize; 4],
                        vs: &mut f64,
                        is: &mut f64,
                        iis: &mut f64,
                        va: &mut f64,
                        ia: &mut f64,
                        iia: &mut f64,
                        local_inv: &mut usize| {
            let p_arr = [
                self.pos[v[0]],
                self.pos[v[1]],
                self.pos[v[2]],
                self.pos[v[3]],
            ];
            let v_arr = [
                vel_slice[v[0]],
                vel_slice[v[1]],
                vel_slice[v[2]],
                vel_slice[v[3]],
            ];
            let (vol_s, f_i, f_ii, _) =
                eval_tetrahedron_fluxes(&p_arr, &v_arr, self.box_size, inv_box);

            *vs += vol_s;
            *is += f_i;
            *iis += f_ii;

            if vol_s <= 0.0 {
                *local_inv += 1;
            }
            let sign = if vol_s > 0.0 {
                1.0
            } else if vol_s < 0.0 {
                -1.0
            } else {
                0.0
            };
            *va += vol_s.abs();
            *ia += sign * f_i;
            *iia += sign * f_ii;
        };

        let (vol_signed, i_signed, ii_signed, vol_abs, i_abs, ii_abs, inverted_tets) =
            if self.tets.is_empty() {
                let n = self.n_grid;
                let total_cells = n * n * n;
                (0..total_cells)
                    .into_par_iter()
                    .chunks(1024)
                    .map(|cells| {
                        let (mut vs, mut is, mut iis) = (0.0_f64, 0.0_f64, 0.0_f64);
                        let (mut va, mut ia, mut iia) = (0.0_f64, 0.0_f64, 0.0_f64);
                        let mut local_inv = 0usize;
                        for c_idx in cells {
                            for sub in 0..6 {
                                let v = kuhn_tet_vertices_by_cell(n, c_idx, sub);
                                eval_one(
                                    v,
                                    &mut vs,
                                    &mut is,
                                    &mut iis,
                                    &mut va,
                                    &mut ia,
                                    &mut iia,
                                    &mut local_inv,
                                );
                            }
                        }
                        (vs, is, iis, va, ia, iia, local_inv)
                    })
                    .reduce(
                        || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize),
                        |a, b| {
                            (
                                a.0 + b.0,
                                a.1 + b.1,
                                a.2 + b.2,
                                a.3 + b.3,
                                a.4 + b.4,
                                a.5 + b.5,
                                a.6 + b.6,
                            )
                        },
                    )
            } else {
                self.tets
                    .par_chunks(4096)
                    .map(|chunk| {
                        let (mut vs, mut is, mut iis) = (0.0_f64, 0.0_f64, 0.0_f64);
                        let (mut va, mut ia, mut iia) = (0.0_f64, 0.0_f64, 0.0_f64);
                        let mut local_inv = 0usize;
                        for tet in chunk {
                            eval_one(
                                tet.v,
                                &mut vs,
                                &mut is,
                                &mut iis,
                                &mut va,
                                &mut ia,
                                &mut iia,
                                &mut local_inv,
                            );
                        }
                        (vs, is, iis, va, ia, iia, local_inv)
                    })
                    .reduce(
                        || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize),
                        |a, b| {
                            (
                                a.0 + b.0,
                                a.1 + b.1,
                                a.2 + b.2,
                                a.3 + b.3,
                                a.4 + b.4,
                                a.5 + b.5,
                                a.6 + b.6,
                            )
                        },
                    )
            };

        let inv_a4 = 1.0 / (self.a_d.powi(4).max(1e-16));
        let q_signed_gyr2 = if vol_signed.abs() > 1e-10 {
            (2.0 * (ii_signed / vol_signed) - (2.0 / 3.0) * (i_signed / vol_signed).powi(2))
                * inv_a4
        } else {
            0.0
        };
        let q_abs_gyr2 = if vol_abs > 1e-10 {
            (2.0 * (ii_abs / vol_abs) - (2.0 / 3.0) * (i_abs / vol_abs).powi(2)) * inv_a4
        } else {
            0.0
        };

        TorusStokesAudit {
            vol_signed,
            q_signed_gyr2,
            vol_abs,
            q_abs_gyr2,
            inverted_tets,
        }
    }

    /// Projects per-domain local scale factors `a_sub` and nonlinear spatial curvature excess
    /// `R_nl = R_k - 30 H_D^2 (1 - a_k / a_D)` onto smooth 3D Eulerian fields on `PoissonSolver3D`.
    /// Subtracting the linear EdS growing-mode curvature prevents double-counting Newtonian
    /// gravity (`3/2 H_0^2 Omega_m a_D delta`), and clamping `|Omega_R^nl| <= 10` protects
    /// sub-grid single-cell basins against caustic numerical spikes.
    pub fn update_local_curvature_fields(
        &mut self,
        vertex_basin_id: &[usize],
        a_sub: &[f64],
        r_curv_sub_gyr2: &[f64],
    ) {
        let h_d = self.hubble_inv_gyr();
        let h_sq = (h_d * h_d).max(1e-12);
        let inv_ad = 1.0 / self.a_d.max(1e-8);
        let max_r_nl = 60.0 * h_sq; // |Omega_R^nl| <= 10

        let r_nl_sub: Vec<f64> = a_sub
            .iter()
            .zip(r_curv_sub_gyr2.iter())
            .map(|(&a_k, &r_k)| {
                // Linear EdS growing-mode relation: delta = 3*(1 - a_k/a_D) and
                // R_lin = 4*A/a_k^3 - 6*H_k^2 = 10 H_D^2 delta = 30 H_D^2 (1 - a_k/a_D).
                let r_lin = 30.0 * h_sq * (1.0 - a_k * inv_ad);
                let r_nl = if r_k.is_finite() && a_k.is_finite() {
                    r_k - r_lin
                } else {
                    0.0
                };
                r_nl.clamp(-max_r_nl, max_r_nl)
            })
            .collect();

        let r_smooth = 1.5 * self.poisson.dx;
        let (scale_grid, r_curv_grid) = self.poisson.deposit_smoothed_domain_fields(
            &self.pos,
            vertex_basin_id,
            a_sub,
            &r_nl_sub,
            self.a_d,
            r_smooth,
        );
        self.local_scale_ratio_grid = Some(scale_grid);
        self.local_r_curv_grid = Some(r_curv_grid);
    }

    /// Computes weak-field GR conformal metric volume diagnostics `psi^6 = (1 - Phi_phys / (2 c^2))^6`
    /// from `self.last_phi_grid` (`Phi_phys = phi_sc / a_D^2` in `(Mpc/Gyr)^2`).
    /// Returns `(mean_psi6_minus_1, max_abs_psi6_minus_1, rms_phi_over_c2)`.
    pub fn conformal_metric_volume_stats(&self) -> (f64, f64, f64) {
        if self.last_phi_grid.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        const C_MPC_PER_GYR: f64 = 299792.458 / crate::vqza_native::KMS_PER_MPCGYR;
        let inv_a2_c2 = 1.0 / (self.a_d * self.a_d * C_MPC_PER_GYR * C_MPC_PER_GYR).max(1e-30);
        let n = self.last_phi_grid.len() as f64;
        let mut sum_dev = 0.0_f64;
        let mut max_dev = 0.0_f64;
        let mut sum_phi2 = 0.0_f64;
        for &phi_sc in &self.last_phi_grid {
            let phi_c2 = phi_sc * inv_a2_c2;
            let psi = (1.0 - 0.5 * phi_c2).max(0.5);
            let dev = psi.powi(6) - 1.0;
            sum_dev += dev;
            max_dev = max_dev.max(dev.abs());
            sum_phi2 += phi_c2 * phi_c2;
        }
        (sum_dev / n, max_dev, (sum_phi2 / n).sqrt())
    }

    /// Configures Stage 9 Buchert & Carfora (2008) local 3-Ricci curvature coupling tier and
    /// immediately synchronizes the Lichnerowicz / Codazzi fields when enabled.
    pub fn set_curvature_coupling(
        &mut self,
        tier: CurvatureCouplingTier,
        slicing: HamiltonianSlicing,
    ) {
        self.curvature_tier = tier;
        self.hamiltonian_slicing = slicing;
        if tier.has_lichnerowicz() && !self.last_rho_grid.is_empty() {
            self.update_stage9_curvature_state();
        } else if !tier.has_lichnerowicz() {
            self.last_curvature_state = None;
        }
    }

    /// Returns supercomoving coordinate velocities `dx^i / d\tilde{\tau}` for Eulerian
    /// kinematics, Kuhn torus Stokes audits, boundary flux evaluation, and physical velocity export.
    ///
    /// - For Tiers 0–2 (`!has_cfc_geodesics()`), borrows `&self.vel` directly with zero allocation.
    /// - For Tier 3 (`Tier3CfcGeodesic`), converts canonical covariant momentum `u_i` to coordinate
    ///   velocity `(\alpha / \psi^4) u_i` using the cached conformal factor `\psi` and lapse `\alpha`.
    pub fn coordinate_velocities_supercomoving(&self) -> Cow<'_, [[f64; 3]]> {
        if !self.curvature_tier.has_cfc_geodesics() {
            return Cow::Borrowed(&self.vel);
        }
        let Some(ref curv) = self.last_curvature_state else {
            return Cow::Borrowed(&self.vel);
        };
        let phi_opt = if self.last_phi_grid.len() == curv.psi_grid.len() && self.a_d > 0.0 {
            Some(self.last_phi_grid.as_slice())
        } else {
            None
        };
        let inv_a2_c2 = if self.a_d > 0.0 {
            1.0 / (self.a_d * self.a_d * C2_MPC2_PER_GYR2).max(1e-30)
        } else {
            0.0
        };
        let out: Vec<[f64; 3]> = self
            .pos
            .par_iter()
            .zip(self.vel.par_iter())
            .map(|(&p, &u)| {
                let psi = self.poisson.interpolate_scalar_at(&curv.psi_grid, p).clamp(0.2, 5.0);
                let alpha = if let Some(phi_grid) = phi_opt {
                    let phi_sc = self.poisson.interpolate_scalar_at(phi_grid, p);
                    (1.0 + 2.0 * phi_sc * inv_a2_c2).max(0.25).sqrt()
                } else {
                    1.0
                };
                let fac = alpha / psi.powi(4);
                [fac * u[0], fac * u[1], fac * u[2]]
            })
            .collect();
        Cow::Owned(out)
    }

    /// Solves and caches the Stage 9 local curvature fields `(\psi, \psi^6, \nabla\psi, \mathcal{R}, \sigma^2_{\mathrm{Codazzi}})`
    /// at the current synchronized `(pos, coordinate_velocities, last_rho_grid, a_d)`.
    pub fn update_stage9_curvature_state(&mut self) {
        if !self.curvature_tier.has_lichnerowicz() || self.last_rho_grid.is_empty() {
            return;
        }
        let h_d = self.hubble_inv_gyr();
        let (om_m_bare, _, _) = self.box_omega_params(h_d, self.q_feedback_gyr2);
        let coord_vel = self.coordinate_velocities_supercomoving();
        let state = {
            let prev = self.last_curvature_state.as_ref();
            let prev_psi = prev.map(|c| c.psi_grid.as_slice());
            let prev_w = prev.and_then(|c| c.codazzi_w_grid.as_ref());
            solve_stage9_curvature_state(
                &self.poisson,
                &self.pos,
                &coord_vel,
                &self.last_rho_grid,
                self.a_d,
                h_d,
                om_m_bare,
                self.curvature_tier,
                self.hamiltonian_slicing,
                prev_psi,
                prev_w,
            )
        };
        self.last_curvature_state = Some(state);
    }

    /// Fast Lichnerowicz + spectral `\nabla\psi` refresh for Tier 3 immediately before the
    /// second CFC geodesic half-kick at `(x^{n+1}, a_{n+1})`, using the cached `psi_grid`
    /// as warm start so the 2nd kick sees up-to-date `(\psi^{n+1}, \nabla\psi^{n+1})` without
    /// running the full Codazzi loop twice per step.
    fn refresh_tier3_metric_for_kick(&mut self) {
        if !self.curvature_tier.has_cfc_geodesics() || self.last_rho_grid.is_empty() {
            return;
        }
        let h_d = self.hubble_inv_gyr();
        let coord_vel = self.coordinate_velocities_supercomoving();
        let kin = compute_eulerian_kinematics_on_mesh(
            &self.poisson,
            &self.pos,
            &coord_vel,
            &self.last_rho_grid,
            self.a_d,
            h_d,
        );
        let prev_psi = self
            .last_curvature_state
            .as_ref()
            .map(|c| c.psi_grid.as_slice());
        let lich = solve_lichnerowicz_hamiltonian(
            &self.poisson,
            &self.last_rho_grid,
            &kin.theta_gyr1,
            &kin.sigma2_flat_gyr2,
            self.a_d,
            self.hamiltonian_slicing,
            prev_psi,
            1e-10,
        );
        if let Some(ref mut curv) = self.last_curvature_state {
            curv.psi_grid = lich.psi;
            curv.psi6_grid = lich.psi6;
            curv.grad_psi = lich.grad_psi;
        }
    }

    /// Borrows the current synchronized Stage 9 metric & Codazzi fields for Riemannian
    /// Gauss–Stokes domain evaluation in `LagrangianBoundaryMesh`.
    pub fn curvature_metric_eval(&self) -> Option<CurvatureMetricEval<'_>> {
        self.last_curvature_state.as_ref().map(|c| CurvatureMetricEval {
            psi6_grid: &c.psi6_grid,
            ricci_gyr2_grid: Some(&c.ricci_gyr2_grid),
            codazzi_sigma2_grid: if c.tier.has_codazzi() {
                Some(&c.codazzi_sigma2_grid)
            } else {
                None
            },
            delta_sigma2_grid: if c.tier.has_codazzi() {
                Some(&c.delta_sigma2_grid)
            } else {
                None
            },
        })
    }

    /// Audits exact periodic `T^3` Riemannian 3-volume `\sum_T \bar{\psi}^6_T V_T^{\mathrm{Eucl}}`
    /// across all `6 N^3` Kuhn tetrahedra (Task 9.2). Returns `(vol_riem, vol_riem / L^3)`.
    pub fn audit_torus_riemannian_volume(&self) -> (f64, f64) {
        let box_vol = self.box_size.powi(3);
        let Some(ref curv) = self.last_curvature_state else {
            return (box_vol, 1.0);
        };
        let psi6_vert: Vec<f64> = self
            .pos
            .par_iter()
            .map(|&p| {
                self.poisson
                    .interpolate_scalar_at(&curv.psi6_grid, p)
                    .clamp(0.1, 10.0)
            })
            .collect();
        let inv_box = 1.0 / self.box_size;
        let zero_v = [[0.0_f64; 3]; 4];
        let n = self.n_grid;
        let n_cells = n * n * n;
        let vol_riem: f64 = if self.tets.is_empty() {
            (0..n_cells)
                .into_par_iter()
                .chunks(1024)
                .map(|cells| {
                    let mut sum = 0.0_f64;
                    for c_idx in cells {
                        for sub in 0..6 {
                            let tv = kuhn_tet_vertices_by_cell(n, c_idx, sub);
                            let p_arr = [
                                self.pos[tv[0]],
                                self.pos[tv[1]],
                                self.pos[tv[2]],
                                self.pos[tv[3]],
                            ];
                            let p6_arr = [
                                psi6_vert[tv[0]],
                                psi6_vert[tv[1]],
                                psi6_vert[tv[2]],
                                psi6_vert[tv[3]],
                            ];
                            let (vr, _, _, _) = eval_tetrahedron_fluxes_riemannian(
                                &p_arr,
                                &zero_v,
                                &p6_arr,
                                self.box_size,
                                inv_box,
                            );
                            sum += vr;
                        }
                    }
                    sum
                })
                .sum()
        } else {
            self.tets
                .par_chunks(4096)
                .map(|chunk| {
                    let mut sum = 0.0_f64;
                    for tet in chunk {
                        let tv = tet.v;
                        let p_arr = [
                            self.pos[tv[0]],
                            self.pos[tv[1]],
                            self.pos[tv[2]],
                            self.pos[tv[3]],
                        ];
                        let p6_arr = [
                            psi6_vert[tv[0]],
                            psi6_vert[tv[1]],
                            psi6_vert[tv[2]],
                            psi6_vert[tv[3]],
                        ];
                        let (vr, _, _, _) = eval_tetrahedron_fluxes_riemannian(
                            &p_arr,
                            &zero_v,
                            &p6_arr,
                            self.box_size,
                            inv_box,
                        );
                        sum += vr;
                    }
                    sum
                })
                .sum()
        };
        (vol_riem, vol_riem / box_vol.max(1e-30))
    }

    /// Recomputes the density grid via TetPM deposition and solves the Poisson equation without
    /// running Stage 9 curvature constraints (used inside `step()` so Stage 9 solves on
    /// synchronized `(x^{n+1}, u^{n+1}, a_{n+1})` after the second half-kick).
    fn recompute_forces_only(&mut self) {
        // Release previous step's rho and phi grids before allocating new deposition/FFT buffers (saves 16 B/cell).
        self.last_rho_grid = Vec::new();
        self.last_phi_grid = Vec::new();

        let (rho_grid, stats) = self.deposit.deposit_tetrahedra_apsd(
            &self.pos,
            Some(&self.vel),
            &self.tets,
            self.total_mass,
            &self.apsd,
        );
        self.last_apsd_stats = stats;

        let local_curv = match (&self.local_scale_ratio_grid, &self.local_r_curv_grid) {
            (Some(scale_ratio), Some(r_curv_gyr2)) => Some(LocalCurvatureField {
                scale_ratio,
                r_curv_gyr2,
            }),
            _ => None,
        };

        let (phi_grid, gx, gy, gz) = self.poisson.solve_poisson_and_forces_with_local_curvature(
            &rho_grid,
            self.a_d,
            true,
            local_curv,
        );

        self.last_rho_grid = rho_grid;
        self.last_phi_grid = phi_grid;

        let forces = &mut self.forces;
        let pos = &self.pos;
        let poisson = &self.poisson;

        forces
            .par_iter_mut()
            .zip(pos)
            .for_each(|(f, &p)| {
                *f = poisson.interpolate_force_at(&gx, &gy, &gz, p);
            });
    }

    /// Recomputes the density grid via TetPM deposition, solves the Poisson equation,
    /// and synchronizes Stage 9 curvature fields when active.
    pub fn recompute_forces(&mut self) {
        self.recompute_forces_only();
        if self.curvature_tier.has_lichnerowicz() {
            self.update_stage9_curvature_state();
        }
    }

    /// Determines the adaptive supercomoving time-step d\tilde{\tau}.
    pub fn compute_adaptive_dtau(&self, eta: f64, cfl: f64) -> f64 {
        let max_accel: f64 = self
            .forces
            .par_iter()
            .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
            .reduce(|| 0.0, f64::max);

        let max_vel: f64 = self
            .vel
            .par_iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .reduce(|| 0.0, f64::max);

        let dx = self.deposit.dx;
        let eps_soft = 0.5 * dx;

        let dtau_accel = if max_accel > 1e-12 {
            eta * (eps_soft / max_accel).sqrt()
        } else {
            5.0
        };

        let dtau_cfl = if max_vel > 1e-12 {
            cfl * dx / max_vel
        } else {
            5.0
        };

        let dtau_cosmo = if self.h0_inv_gyr > 1e-12 {
            let h_eff = self.hubble_inv_gyr().max(1e-6);
            0.03 / (self.a_d * self.a_d * h_eff)
        } else {
            2.0
        };

        dtau_accel.min(dtau_cfl).min(dtau_cosmo).clamp(1e-5, 5.0)
    }

    /// Conservative Conformal-Flatness / Poisson-gauge (CFC) geodesic half-kick for Hamiltonian
    /// `H_CFC(x, u) = phi_sc(x) + (alpha(x) / (2 psi(x)^4)) |u|^2` with weak-field lapse
    /// `alpha(x) = sqrt(max(0.25, 1 + 2 phi_sc(x) / (a_D^2 c^2)))` (Stage 9, Task 9.5):
    ///
    /// $$\frac{du_i}{d\tilde{\tau}} = g_i^{\mathrm{Newton}}(\mathbf{x}) + \frac{|\mathbf{u}|^2}{2\psi^4}\left(\frac{g_i^{\mathrm{Newton}}}{\alpha a_{\mathcal{D}}^2 c^2} + \frac{4\alpha}{\psi}\partial_i \psi\right)$$
    ///
    /// Reproduces the exact 1PN gravitational acceleration factor `1 + (3/2) v^2 / c^2` when
    /// `psi = 1 - Phi_N / (2 c^2)` and `alpha = sqrt(1 + 2 Phi_N / c^2)`. Passing `phi_grid = None`
    /// sets `alpha = 1` (pure spatial conformal metric).
    ///
    /// Uses 4-iteration implicit midpoint so the velocity-dependent metric-gradient kick is
    /// strictly time-reversible to machine precision and 2nd-order accurate.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_cfc_geodesic_half_kick(
        poisson: &PoissonSolver3D,
        pos: &[[f64; 3]],
        vel: &mut [[f64; 3]],
        forces: &[[f64; 3]],
        psi_grid: &[f64],
        grad_psi: &[Vec<f64>; 3],
        phi_grid: Option<&[f64]>,
        a_d: f64,
        half_dtau: f64,
    ) {
        let use_lapse = phi_grid.is_some() && a_d > 0.0;
        let inv_a2_c2 = if use_lapse {
            1.0 / (a_d * a_d * C2_MPC2_PER_GYR2).max(1e-30)
        } else {
            0.0
        };
        vel.par_iter_mut()
            .zip(pos.par_iter().zip(forces.par_iter()))
            .for_each(|(u, (&p, &g))| {
                let psi = poisson.interpolate_scalar_at(psi_grid, p).clamp(0.2, 5.0);
                let gp = poisson.interpolate_force_at(&grad_psi[0], &grad_psi[1], &grad_psi[2], p);
                let inv_p4 = 1.0 / psi.powi(4);
                let (alpha, lapse_coeff) = if let Some(pg) = phi_grid {
                    if use_lapse {
                        let phi_sc = poisson.interpolate_scalar_at(pg, p);
                        let arg = 1.0 + 2.0 * phi_sc * inv_a2_c2;
                        let a_val = arg.max(0.25).sqrt();
                        let lc = if arg > 0.25 {
                            0.5 * inv_p4 * inv_a2_c2 / a_val
                        } else {
                            0.0
                        };
                        (a_val, lc)
                    } else {
                        (1.0, 0.0)
                    }
                } else {
                    (1.0, 0.0)
                };
                let c_psi = 2.0 * alpha * inv_p4 / psi;
                let m_vec = [
                    lapse_coeff * g[0] + c_psi * gp[0],
                    lapse_coeff * g[1] + c_psi * gp[1],
                    lapse_coeff * g[2] + c_psi * gp[2],
                ];

                let u0 = *u;
                let mut du = [0.0_f64; 3];
                let u0_sq = u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2];
                du[0] = half_dtau * (g[0] + u0_sq * m_vec[0]);
                du[1] = half_dtau * (g[1] + u0_sq * m_vec[1]);
                du[2] = half_dtau * (g[2] + u0_sq * m_vec[2]);
                // Implicit midpoint fixed-point polish: u_1 - u_0 = h * a((u_0 + u_1)/2)
                for _ in 0..4 {
                    let um = [
                        u0[0] + 0.5 * du[0],
                        u0[1] + 0.5 * du[1],
                        u0[2] + 0.5 * du[2],
                    ];
                    let um_sq = um[0] * um[0] + um[1] * um[1] + um[2] * um[2];
                    du[0] = half_dtau * (g[0] + um_sq * m_vec[0]);
                    du[1] = half_dtau * (g[1] + um_sq * m_vec[1]);
                    du[2] = half_dtau * (g[2] + um_sq * m_vec[2]);
                }
                u[0] = u0[0] + du[0];
                u[1] = u0[1] + du[1];
                u[2] = u0[2] + du[2];
            });
    }

    /// Conservative Conformal-Flatness / Poisson-gauge (CFC) geodesic drift for
    /// `dx^i / d\tilde{\tau} = (\alpha(\mathbf{x}) / \psi^4(\mathbf{x})) u_i`
    /// using 4-iteration implicit midpoint so non-separable metric stepping is
    /// strictly time-reversible to machine precision and 2nd-order accurate (Stage 9, Task 9.5).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_cfc_geodesic_drift(
        poisson: &PoissonSolver3D,
        pos: &mut [[f64; 3]],
        vel: &[[f64; 3]],
        psi_grid: &[f64],
        phi_grid: Option<&[f64]>,
        a_d: f64,
        dtau: f64,
        box_size: f64,
    ) {
        let use_lapse = phi_grid.is_some() && a_d > 0.0;
        let inv_a2_c2 = if use_lapse {
            1.0 / (a_d * a_d * C2_MPC2_PER_GYR2).max(1e-30)
        } else {
            0.0
        };
        let metric_speed = |pt: [f64; 3]| -> f64 {
            let psi = poisson.interpolate_scalar_at(psi_grid, pt).clamp(0.2, 5.0);
            let alpha = if let Some(pg) = phi_grid {
                if use_lapse {
                    let phi_sc = poisson.interpolate_scalar_at(pg, pt);
                    (1.0 + 2.0 * phi_sc * inv_a2_c2).max(0.25).sqrt()
                } else {
                    1.0
                }
            } else {
                1.0
            };
            alpha / psi.powi(4)
        };

        pos.par_iter_mut()
            .zip(vel.par_iter())
            .for_each(|(p, &u)| {
                let p0 = *p;
                let s0 = metric_speed(p0);
                let mut dx = [dtau * s0 * u[0], dtau * s0 * u[1], dtau * s0 * u[2]];
                // Implicit midpoint fixed-point polish: x_1 - x_0 = h * v((x_0 + x_1)/2)
                for _ in 0..4 {
                    let p_mid = [
                        (p0[0] + 0.5 * dx[0]).rem_euclid(box_size),
                        (p0[1] + 0.5 * dx[1]).rem_euclid(box_size),
                        (p0[2] + 0.5 * dx[2]).rem_euclid(box_size),
                    ];
                    let sm = metric_speed(p_mid);
                    dx[0] = dtau * sm * u[0];
                    dx[1] = dtau * sm * u[1];
                    dx[2] = dtau * sm * u[2];
                }
                p[0] = (p0[0] + dx[0]).rem_euclid(box_size);
                p[1] = (p0[1] + dx[1]).rem_euclid(box_size);
                p[2] = (p0[2] + dx[2]).rem_euclid(box_size);
            });
    }

    /// Advances the simulation by one full symplectic Kick-Drift-Kick step with synchronized Buchert diagnostics.
    pub fn step(&mut self, custom_dtau: Option<f64>) -> StepDiagnostics {
        let dtau = custom_dtau.unwrap_or_else(|| self.compute_adaptive_dtau(0.35, 0.8));
        let half_dtau = 0.5 * dtau;
        let l = self.box_size;
        let use_cfc = self.curvature_tier.has_cfc_geodesics() && self.last_curvature_state.is_some();

        // 1. KICK (first half): u_i^{n+1/2} = u_i^n + 0.5 * dtau * g_i^n (+ CFC metric/lapse term in Tier 3)
        if use_cfc {
            let phi_opt = if !self.last_phi_grid.is_empty() {
                Some(self.last_phi_grid.as_slice())
            } else {
                None
            };
            if let Some(ref curv) = self.last_curvature_state {
                Self::apply_cfc_geodesic_half_kick(
                    &self.poisson,
                    &self.pos,
                    &mut self.vel,
                    &self.forces,
                    &curv.psi_grid,
                    &curv.grad_psi,
                    phi_opt,
                    self.a_d,
                    half_dtau,
                );
            }
        } else {
            self.vel
                .par_iter_mut()
                .zip(&self.forces)
                .for_each(|(u, g)| {
                    u[0] += half_dtau * g[0];
                    u[1] += half_dtau * g[1];
                    u[2] += half_dtau * g[2];
                });
        }

        // 2. DRIFT: x_i^{n+1} = (x_i^n + dtau * [alpha / psi^4] * u_i^{n+1/2}) mod L
        if use_cfc {
            let phi_opt = if !self.last_phi_grid.is_empty() {
                Some(self.last_phi_grid.as_slice())
            } else {
                None
            };
            if let Some(ref curv) = self.last_curvature_state {
                Self::apply_cfc_geodesic_drift(
                    &self.poisson,
                    &mut self.pos,
                    &self.vel,
                    &curv.psi_grid,
                    phi_opt,
                    self.a_d,
                    dtau,
                    l,
                );
            }
        } else {
            self.pos
                .par_iter_mut()
                .zip(&self.vel)
                .for_each(|(p, u)| {
                    p[0] = (p[0] + dtau * u[0]).rem_euclid(l);
                    p[1] = (p[1] + dtau * u[1]).rem_euclid(l);
                    p[2] = (p[2] + dtau * u[2]).rem_euclid(l);
                });
        }

        // 3. BACKGROUND SCALE FACTOR & COSMIC TIME UPDATE (a_n -> a_{n+1}, t_n -> t_{n+1})
        // Uses 2nd-order midpoint integration of d(ln a)/dtau = a^2 * H_D(a) and dt = a^2 * dtau.
        self.a_d_prev = self.a_d;
        let dt_gyr = match self.cosmology_mode {
            CosmologyMode::Static => {
                self.a_d = 1.0;
                self.t_cosmic_gyr += dtau;
                self.tau_supercomoving += dtau;
                dtau
            }
            CosmologyMode::EdS
            | CosmologyMode::FlatLcdm
            | CosmologyMode::ClosedLoopBuchert
            | CosmologyMode::Backreaction => {
                let h_start = self.hubble_at(self.a_d_prev);
                let d_ln_a_half = (0.5 * self.a_d_prev * self.a_d_prev * h_start * dtau).min(0.1);
                let a_mid = self.a_d_prev * d_ln_a_half.exp();
                let h_mid = match self.cosmology_mode {
                    CosmologyMode::EdS => self.h_bg_sq(a_mid).max(1e-12).sqrt(),
                    CosmologyMode::FlatLcdm => self.h_lcdm_sq(a_mid).max(1e-12).sqrt(),
                    CosmologyMode::ClosedLoopBuchert | CosmologyMode::Backreaction => {
                        let q_step_pred = if self.cosmology_mode == CosmologyMode::Backreaction {
                            self.q_feedback_gyr2
                        } else {
                            self.q_prev
                        };
                        let da2_mid = a_mid * a_mid - self.a_d_prev * self.a_d_prev;
                        let iq_mid = self.q_a2_integral + q_step_pred * da2_mid;
                        (self.h_bg_sq(a_mid) + iq_mid / (3.0 * a_mid * a_mid))
                            .max(1e-12)
                            .sqrt()
                    }
                    CosmologyMode::Static => 1.0,
                };
                let d_ln_a = (a_mid * a_mid * h_mid * dtau).min(0.2);
                self.a_d = self.a_d_prev * d_ln_a.exp();
                let dt = a_mid * a_mid * dtau;
                self.t_cosmic_gyr += dt;
                self.tau_supercomoving += dtau;
                dt
            }
        };

        // 4. TETPM DENSITY DEPOSITION & POISSON FORCES AT SYNCHRONIZED (x^{n+1}, a_{n+1})
        self.recompute_forces_only();

        // For Tier 3, refresh (psi^{n+1}, grad_psi^{n+1}) at x^{n+1} right before the 2nd CFC half-kick.
        if self.curvature_tier.has_cfc_geodesics() {
            if self.last_curvature_state.is_some() {
                self.refresh_tier3_metric_for_kick();
            } else {
                self.update_stage9_curvature_state();
            }
        }

        // 5. KICK (second half): u_i^{n+1} = u_i^{n+1/2} + 0.5 * dtau * g_i^{n+1} (+ CFC metric/lapse term)
        if self.curvature_tier.has_cfc_geodesics() && self.last_curvature_state.is_some() {
            let phi_opt = if !self.last_phi_grid.is_empty() {
                Some(self.last_phi_grid.as_slice())
            } else {
                None
            };
            if let Some(ref curv) = self.last_curvature_state {
                Self::apply_cfc_geodesic_half_kick(
                    &self.poisson,
                    &self.pos,
                    &mut self.vel,
                    &self.forces,
                    &curv.psi_grid,
                    &curv.grad_psi,
                    phi_opt,
                    self.a_d,
                    half_dtau,
                );
            }
        } else {
            self.vel
                .par_iter_mut()
                .zip(&self.forces)
                .for_each(|(u, g)| {
                    u[0] += half_dtau * g[0];
                    u[1] += half_dtau * g[1];
                    u[2] += half_dtau * g[2];
                });
        }

        // 5b. SYNCHRONIZED STAGE 9 CURVATURE SOLVE AT (x^{n+1}, u^{n+1}, a_{n+1})
        // Guarantees zero half-step velocity lag in theta, sigma^2, psi, R, and Codazzi shear.
        if self.curvature_tier.has_lichnerowicz() {
            self.update_stage9_curvature_state();
        }

        self.step_count += 1;

        // 6. SYNCHRONIZED KUHN TORUS STOKES & BUCHERT CLOSURE AT (x^{n+1}, u^{n+1}, a_{n+1})
        // Always audit exact signed torus Stokes cancellation Q_{T^3} == 0 (BOB26 Eq. 38);
        // in `Backreaction` mode, `q_feedback_gyr2` from the selected domain partition drives `q_a2_integral`.
        let stokes = self.audit_torus_stokes();
        let q_backreaction = match self.cosmology_mode {
            CosmologyMode::Backreaction => self.q_feedback_gyr2,
            _ => stokes.q_signed_gyr2,
        };
        if !matches!(self.cosmology_mode, CosmologyMode::Static) {
            let da2 = self.a_d * self.a_d - self.a_d_prev * self.a_d_prev;
            self.q_a2_integral += 0.5 * (self.q_prev + q_backreaction) * da2;
            self.q_prev = q_backreaction;
        }

        let h_d_inv_gyr = self.hubble_inv_gyr();
        let h_d_kmsmpc = h_d_inv_gyr * crate::vqza_native::KMS_PER_MPCGYR;

        let max_vel = self
            .vel
            .par_iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .reduce(|| 0.0, f64::max);

        let max_accel = self
            .forces
            .par_iter()
            .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
            .reduce(|| 0.0, f64::max);

        let (om_m, om_r, om_q) = self.box_omega_params(h_d_inv_gyr, q_backreaction);

        StepDiagnostics {
            step: self.step_count,
            t_cosmic_gyr: self.t_cosmic_gyr,
            tau_supercomoving: self.tau_supercomoving,
            dtau,
            dt_gyr,
            a_d: self.a_d,
            h_d_kmsmpc,
            q_backreaction_gyr2: q_backreaction,
            q_a2_integral: self.q_a2_integral,
            om_m,
            om_r,
            om_q,
            max_velocity_kms: (max_vel / self.a_d.max(1e-4)) * crate::vqza_native::KMS_PER_MPCGYR,
            max_accel,
            total_volume: stokes.vol_signed,
            vol_abs: stokes.vol_abs,
            q_abs_gyr2: stokes.q_abs_gyr2,
            apsd_refined_tets: self.last_apsd_stats.refined_tets,
            apsd_sub_tets: self.last_apsd_stats.sub_tets_generated,
            apsd_max_depth: self.last_apsd_stats.max_depth_reached,
            inverted_tets: stokes.inverted_tets,
            q_torus_signed_gyr2: stokes.q_signed_gyr2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deposit::generate_kuhn_mesh;
    use std::f64::consts::PI;

    #[test]
    fn test_symplectic_integrator_closed_loop_execution() {
        let n_grid = 8usize;
        let box_size = 10.0_f64;
        let total_mass = 1.0e11_f64;
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }
        let n_total = pos.len();
        let mut vel = vec![[0.0, 0.0, 0.0]; n_total];
        for i in 0..n_total {
            vel[i] = [0.01 * (pos[i][0] - 0.5 * box_size), 0.0, 0.0];
        }
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let mut sim = TetPmSimulation::new(
            n_grid,
            box_size,
            total_mass,
            pos,
            vel,
            tets,
            h0,
            0.31,
        );
        assert!((sim.a_d - 1.0).abs() < 1e-10);
        for _ in 0..5 {
            let diag = sim.step(Some(0.01));
            assert!(diag.a_d > 0.0);
            assert!(diag.total_volume > 0.0);
        }
        assert_eq!(sim.step_count, 5);
        assert!(sim.t_cosmic_gyr > 0.0);
    }

    #[test]
    fn test_torus_stokes_exact_before_and_signed_after_shell_crossing() {
        let n_grid = 8usize;
        let box_size = 10.0_f64;
        let box_vol = box_size.powi(3);
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let k = 2.0 * PI / box_size;

        let make_sim = |disp_amp: f64| {
            let (mut pos, tets) = generate_kuhn_mesh(n_grid);
            for p in &mut pos {
                p[0] *= box_size;
                p[1] *= box_size;
                p[2] *= box_size;
            }
            let n_total = pos.len();
            let mut vel = vec![[0.0; 3]; n_total];
            for i in 0..n_total {
                let x0 = pos[i][0];
                let y0 = pos[i][1];
                let z0 = pos[i][2];
                // 3D periodic velocity and displacement field
                vel[i] = [
                    0.5 * (k * (x0 + y0)).sin(),
                    -0.4 * (k * (y0 - z0)).cos(),
                    0.6 * (k * z0).sin() + 0.3 * (k * x0).cos(),
                ];
                pos[i][0] = (x0 + disp_amp * (k * x0).sin() + 0.1 * (k * y0).cos()).rem_euclid(box_size);
                pos[i][1] = (y0 + 0.2 * disp_amp * (k * y0).sin()).rem_euclid(box_size);
                pos[i][2] = (z0 + 0.15 * disp_amp * (k * z0).cos()).rem_euclid(box_size);
            }
            TetPmSimulation::new_with_params(
                n_grid,
                box_size,
                1.0e12,
                pos,
                vel,
                tets,
                h0,
                1.0,
                1.0,
                10.0,
                CosmologyMode::ClosedLoopBuchert,
                crate::apsd::ApsdConfig::disabled(),
            )
        };

        // 1. Pre-shell-crossing: single-stream regime where vol > 0 for every tetrahedron.
        let pre = make_sim(0.15);
        let audit_pre = pre.audit_torus_stokes();
        assert_eq!(audit_pre.inverted_tets, 0);
        assert!((audit_pre.vol_signed - box_vol).abs() < 1e-10);
        assert!((audit_pre.vol_abs - box_vol).abs() < 1e-10);
        assert!(audit_pre.q_signed_gyr2.abs() < 1e-12);
        assert!(audit_pre.q_abs_gyr2.abs() < 1e-12);

        // 2. Post-shell-crossing: multi-stream regime with inverted tetrahedra (k * disp_amp > 1).
        let post = make_sim(2.5);
        let audit_post = post.audit_torus_stokes();
        assert!(
            audit_post.inverted_tets > 0,
            "Test fixture must cross caustics and invert tetrahedra"
        );
        // Exact discrete topological degree on T^3 guarantees signed Stokes closure even post-caustic:
        assert!(
            (audit_post.vol_signed - box_vol).abs() < 1e-9,
            "Signed volume lost conservation: {} vs {}",
            audit_post.vol_signed,
            box_vol
        );
        assert!(
            audit_post.q_signed_gyr2.abs() < 1e-11,
            "Signed Q_{{T^3}} failed Stokes cancellation: {:.3e}",
            audit_post.q_signed_gyr2
        );
        // By contrast, vol.abs() sign-flips negative Jacobians, inflating folded volume and breaking Q == 0:
        assert!(
            audit_post.vol_abs > box_vol + 1.0,
            "Expected multi-stream folded vol_abs > box_vol, got {}",
            audit_post.vol_abs
        );
        assert!(
            audit_post.q_abs_gyr2.abs() > 1e-4,
            "Expected nonzero multi-stream vol.abs() backreaction residual, got {:.3e}",
            audit_post.q_abs_gyr2
        );
    }

    #[test]
    fn test_hamiltonian_and_poisson_source_scale_consistency() {
        let n_grid = 16usize;
        let box_size = 64.0_f64;
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let k = 2.0 * PI / box_size;

        // Part A: Open/curved omega_m = 0.31 consistency in ClosedLoopBuchert mode
        {
            let (mut pos, tets) = generate_kuhn_mesh(n_grid);
            for p in &mut pos {
                p[0] *= box_size;
                p[1] *= box_size;
                p[2] *= box_size;
            }
            let n_total = pos.len();
            let mut vel = vec![[0.0; 3]; n_total];
            for i in 0..n_total {
                vel[i] = [0.02 * (k * pos[i][0]).sin(), -0.015 * (k * pos[i][1]).cos(), 0.0];
            }
            let a_init = 0.5;
            let mut sim = TetPmSimulation::new_with_params(
                n_grid,
                box_size,
                1.0e13,
                pos,
                vel,
                tets,
                h0,
                0.31,
                a_init,
                5.0,
                CosmologyMode::ClosedLoopBuchert,
                crate::apsd::ApsdConfig::disabled(),
            );
            assert!((sim.omega_m - 0.31).abs() < 1e-15);

            for _ in 0..10 {
                let diag = sim.step(None);
                assert!((diag.a_d - sim.a_d).abs() < 1e-15);
                assert!((diag.t_cosmic_gyr - sim.t_cosmic_gyr).abs() < 1e-15);
                let h_sync = sim.hubble_inv_gyr();
                assert!(
                    (diag.h_d_kmsmpc - h_sync * crate::vqza_native::KMS_PER_MPCGYR).abs() < 1e-11
                );
                let expected_om_m = (h0 * h0 * 0.31) / (sim.a_d.powi(3) * h_sync * h_sync);
                assert!((diag.om_m - expected_om_m).abs() < 1e-12);
                assert!((diag.om_m + diag.om_q + diag.om_r - 1.0).abs() < 1e-14);
                assert!(diag.om_r > 0.0, "Open dust omega_m=0.31 requires positive curvature Om_R");
                assert!(sim.q_a2_integral.abs() < 1e-11);
            }
        }

        // Part B: Linear EdS growing-mode coupling between (a_d, t_cosmic_gyr) and Poisson source_scale.
        // For linear plane wave psi_x = (delta_0 / k) sin(k q_x) with u_x = H_0 a^{3/2} psi_x,
        // exact Poisson source (3/2) H_0^2 a delta yields D_+ \propto a(t) in EdS (omega_m = 1.0).
        {
            let (q_grid, tets) = generate_kuhn_mesh(n_grid);
            let n_total = q_grid.len();
            let a_start = 0.05_f64;
            let t_start = (2.0 / (3.0 * h0)) * a_start.powf(1.5);
            let psi_amp = 0.002 / a_start; // delta(a_start) = a_start * psi_amp * k << 1 (strictly linear)
            let dx_amp = (a_start * psi_amp) / k;
            let u_amp = (h0 * a_start.powf(1.5) * psi_amp) / k;

            let mut pos = Vec::with_capacity(n_total);
            let mut vel = Vec::with_capacity(n_total);
            let mut q_x = Vec::with_capacity(n_total);
            for qp in &q_grid {
                let xq = qp[0] * box_size;
                let yq = qp[1] * box_size;
                let zq = qp[2] * box_size;
                let s = (k * xq).sin();
                q_x.push(xq);
                pos.push([(xq + dx_amp * s).rem_euclid(box_size), yq, zq]);
                vel.push([u_amp * s, 0.0, 0.0]);
            }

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

            let rms_init = rms_disp(&pos);
            let mut sim = TetPmSimulation::new_with_params(
                n_grid,
                box_size,
                1.0e14,
                pos,
                vel,
                tets,
                h0,
                1.0,
                a_start,
                t_start,
                CosmologyMode::ClosedLoopBuchert,
                crate::apsd::ApsdConfig::disabled(),
            );

            while sim.a_d < 0.25 {
                let diag = sim.step(None);
                assert!(diag.q_backreaction_gyr2.abs() < 1e-11);
            }

            let a_eds_exact = (sim.t_cosmic_gyr * 1.5 * h0).powf(2.0 / 3.0);
            assert!(
                (sim.a_d - a_eds_exact).abs() / a_eds_exact < 5e-4,
                "Scale factor a_d ({:.6}) drifted from exact EdS t(a) ({:.6})",
                sim.a_d,
                a_eds_exact
            );

            let growth_measured = rms_disp(&sim.pos) / rms_init;
            let growth_expected = sim.a_d / a_start;
            let rel_err = (growth_measured - growth_expected).abs() / growth_expected;
            assert!(
                rel_err < 0.03,
                "Linear growth mismatch: measured {:.4} vs expected {:.4} (rel_err={:.4})",
                growth_measured,
                growth_expected,
                rel_err
            );
        }
    }

    #[test]
    fn test_backreaction_feedback_drives_expansion_above_eds_while_torus_cancels() {
        let n_grid = 8usize;
        let box_size = 32.0;
        let (pos, tets) = crate::deposit::generate_kuhn_mesh(n_grid);
        let vel = vec![[0.0, 0.0, 0.0]; pos.len()];
        let h0 = 0.0691;
        let a_start = 0.5_f64;
        let t_start = (2.0 / (3.0 * h0)) * a_start.powf(1.5);

        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e12,
            pos,
            vel,
            tets,
            h0,
            1.0,
            a_start,
            t_start,
            CosmologyMode::Backreaction,
            crate::apsd::ApsdConfig::disabled(),
        );

        let mut exact_integral = 0.0_f64;
        let mut q_prev = 0.0_f64;
        sim.q_feedback_gyr2 = q_prev;
        sim.q_prev = q_prev;

        for step in 1..=15 {
            let diag = sim.step(Some(0.4));
            assert!(
                diag.q_torus_signed_gyr2.abs() < 1e-12,
                "Torus Stokes must remain zero even under external backreaction: {:.3e}",
                diag.q_torus_signed_gyr2
            );
            let q_new = 0.002 * (step as f64);
            let da2 = sim.a_d * sim.a_d - sim.a_d_prev * sim.a_d_prev;
            exact_integral += 0.5 * (q_prev + q_new) * da2;
            q_prev = q_new;

            let (h_ref, iq_ref, om_m, om_r, om_q) = sim.refine_backreaction_step(q_new);
            assert!((iq_ref - exact_integral).abs() < 1e-14);
            assert!(h_ref > h0 / sim.a_d.powf(1.5));
            assert!((om_m + om_r + om_q - 1.0).abs() < 1e-12);
        }

        let a_eds_same_t = (sim.t_cosmic_gyr * 1.5 * h0).powf(2.0 / 3.0);
        assert!(
            sim.a_d > a_eds_same_t + 1e-4,
            "Positive Q_D feedback must drive faster expansion: a_box={:.6} vs a_eds(t)={:.6}",
            sim.a_d,
            a_eds_same_t
        );
    }

    #[test]
    fn test_cfc_geodesic_hamiltonian_conservation_and_flat_equivalence() {
        let n = 32usize;
        let box_size = 16.0_f64;
        let k = 2.0 * PI / box_size;
        let dx = box_size / (n as f64);
        let poisson = PoissonSolver3D::new(n, box_size, GravityUnits::DirectFactor(1.0));
        let n_tot = n * n * n;

        // Smooth static curved conformal factor psi(x) and static potential phi(x)
        // Scale phi so 2*phi/c^2 ~ 0.12 (strong relativistic lapse alpha = sqrt(1 + 2*phi/c^2))
        let a_d = 1.0_f64;
        let phi_amp = 0.06 * C2_MPC2_PER_GYR2;
        let mut psi_grid = vec![0.0_f64; n_tot];
        let mut phi_grid = vec![0.0_f64; n_tot];
        for ix in 0..n {
            let x = (ix as f64) * dx;
            for iy in 0..n {
                let y = (iy as f64) * dx;
                for iz in 0..n {
                    let z = (iz as f64) * dx;
                    let idx = crate::poisson::idx3d(ix, iy, iz, n);
                    psi_grid[idx] = 1.0 + 0.08 * (k * x).cos() * (k * y).cos();
                    phi_grid[idx] = phi_amp * (0.6 * (k * x).cos() + 0.4 * (k * y - k * z).sin());
                }
            }
        }
        let grad_psi = crate::curvature::spectral_gradient(&poisson, &psi_grid);
        let grad_phi = crate::curvature::spectral_gradient(&poisson, &phi_grid);
        let gx: Vec<f64> = grad_phi[0].iter().map(|&v| -v).collect();
        let gy: Vec<f64> = grad_phi[1].iter().map(|&v| -v).collect();
        let gz: Vec<f64> = grad_phi[2].iter().map(|&v| -v).collect();

        let eval_energy = |pos: &[[f64; 3]], vel: &[[f64; 3]]| -> f64 {
            pos.iter()
                .zip(vel.iter())
                .map(|(&p, &u)| {
                    let psi = poisson.interpolate_scalar_at(&psi_grid, p);
                    let phi = poisson.interpolate_scalar_at(&phi_grid, p);
                    let alpha = (1.0 + 2.0 * phi / C2_MPC2_PER_GYR2).max(0.25).sqrt();
                    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                    0.5 * alpha * u2 / psi.powi(4) + phi
                })
                .sum()
        };

        let run_orbit = |dtau: f64, n_steps: usize| -> (Vec<[f64; 3]>, Vec<[f64; 3]>, f64) {
            let mut pos = vec![[2.3, 4.1, 1.7], [9.5, 6.2, 11.4], [13.1, 1.9, 8.3]];
            // Velocities scaled to ~0.15 c so both lapse and conformal terms are O(1%)
            let v0 = 0.15 * crate::curvature::C_MPC_PER_GYR;
            let mut vel = vec![
                [0.6 * v0, -0.4 * v0, 0.3 * v0],
                [-0.5 * v0, 0.5 * v0, -0.2 * v0],
                [0.4 * v0, 0.3 * v0, -0.5 * v0],
            ];
            let e0 = eval_energy(&pos, &vel);
            let e_scale: f64 = pos
                .iter()
                .zip(vel.iter())
                .map(|(&p, &u)| {
                    let phi = poisson.interpolate_scalar_at(&phi_grid, p);
                    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                    0.5 * u2 + phi.abs()
                })
                .sum::<f64>()
                .max(1e-12);
            let mut max_rel_err = 0.0_f64;
            for _ in 0..n_steps {
                let forces: Vec<[f64; 3]> = pos
                    .iter()
                    .map(|&p| poisson.interpolate_force_at(&gx, &gy, &gz, p))
                    .collect();
                TetPmSimulation::apply_cfc_geodesic_half_kick(
                    &poisson,
                    &pos,
                    &mut vel,
                    &forces,
                    &psi_grid,
                    &grad_psi,
                    Some(&phi_grid),
                    a_d,
                    0.5 * dtau,
                );
                TetPmSimulation::apply_cfc_geodesic_drift(
                    &poisson,
                    &mut pos,
                    &vel,
                    &psi_grid,
                    Some(&phi_grid),
                    a_d,
                    dtau,
                    box_size,
                );
                let forces2: Vec<[f64; 3]> = pos
                    .iter()
                    .map(|&p| poisson.interpolate_force_at(&gx, &gy, &gz, p))
                    .collect();
                TetPmSimulation::apply_cfc_geodesic_half_kick(
                    &poisson,
                    &pos,
                    &mut vel,
                    &forces2,
                    &psi_grid,
                    &grad_psi,
                    Some(&phi_grid),
                    a_d,
                    0.5 * dtau,
                );
                let e = eval_energy(&pos, &vel);
                max_rel_err = max_rel_err.max((e - e0).abs() / e_scale);
            }
            (pos, vel, max_rel_err)
        };

        // 1. Hamiltonian conservation & O(dtau^2) trajectory convergence
        // Scale dtau inversely with c so particles travel O(1) box length over T_tot
        let t_tot = 4.0 / crate::curvature::C_MPC_PER_GYR;
        let (p_c, v_c, err_coarse) = run_orbit(t_tot / 16.0, 16);
        let (p_m, v_m, err_mid) = run_orbit(t_tot / 32.0, 32);
        let (p_ref, v_ref, err_fine) = run_orbit(t_tot / 256.0, 256);
        assert!(
            err_coarse < 1e-2 && err_mid < 5e-3 && err_fine < 5e-3,
            "CFC+lapse Hamiltonian drift too large: coarse={:.3e}, mid={:.3e}, fine={:.3e}",
            err_coarse,
            err_mid,
            err_fine
        );
        let traj_err = |pa: &[[f64; 3]], va: &[[f64; 3]], pb: &[[f64; 3]], vb: &[[f64; 3]]| -> f64 {
            let mut s = 0.0_f64;
            for i in 0..pa.len() {
                for d in 0..3 {
                    let mut dp = pa[i][d] - pb[i][d];
                    if dp > 0.5 * box_size {
                        dp -= box_size;
                    } else if dp < -0.5 * box_size {
                        dp += box_size;
                    }
                    let dv = (va[i][d] - vb[i][d]) / crate::curvature::C_MPC_PER_GYR;
                    s += dp * dp + dv * dv;
                }
            }
            s.sqrt()
        };
        let e16 = traj_err(&p_c, &v_c, &p_ref, &v_ref);
        let e32 = traj_err(&p_m, &v_m, &p_ref, &v_ref);
        let conv_ratio = e16 / e32.max(1e-30);
        assert!(
            conv_ratio > 3.5,
            "Expected O(dtau^2) convergence ratio ~4.0 for CFC KDK, got {:.3} (e16={:.3e}, e32={:.3e})",
            conv_ratio,
            e16,
            e32
        );

        // 2. Exact time-reversibility: +32 steps forward then -32 steps backward returns to initial state
        let dtau_rev = t_tot / 32.0;
        let p0 = vec![[2.3, 4.1, 1.7], [9.5, 6.2, 11.4], [13.1, 1.9, 8.3]];
        let v0_scale = 0.15 * crate::curvature::C_MPC_PER_GYR;
        let u0 = vec![
            [0.6 * v0_scale, -0.4 * v0_scale, 0.3 * v0_scale],
            [-0.5 * v0_scale, 0.5 * v0_scale, -0.2 * v0_scale],
            [0.4 * v0_scale, 0.3 * v0_scale, -0.5 * v0_scale],
        ];
        let mut p_rev = p0.clone();
        let mut u_rev = u0.clone();
        for &dt_signed in &[dtau_rev, -dtau_rev] {
            for _ in 0..32 {
                let f1: Vec<[f64; 3]> = p_rev
                    .iter()
                    .map(|&p| poisson.interpolate_force_at(&gx, &gy, &gz, p))
                    .collect();
                TetPmSimulation::apply_cfc_geodesic_half_kick(
                    &poisson,
                    &p_rev,
                    &mut u_rev,
                    &f1,
                    &psi_grid,
                    &grad_psi,
                    Some(&phi_grid),
                    a_d,
                    0.5 * dt_signed,
                );
                TetPmSimulation::apply_cfc_geodesic_drift(
                    &poisson,
                    &mut p_rev,
                    &u_rev,
                    &psi_grid,
                    Some(&phi_grid),
                    a_d,
                    dt_signed,
                    box_size,
                );
                let f2: Vec<[f64; 3]> = p_rev
                    .iter()
                    .map(|&p| poisson.interpolate_force_at(&gx, &gy, &gz, p))
                    .collect();
                TetPmSimulation::apply_cfc_geodesic_half_kick(
                    &poisson,
                    &p_rev,
                    &mut u_rev,
                    &f2,
                    &psi_grid,
                    &grad_psi,
                    Some(&phi_grid),
                    a_d,
                    0.5 * dt_signed,
                );
            }
        }
        let rev_err = traj_err(&p_rev, &u_rev, &p0, &u0);
        assert!(
            rev_err < 1e-11,
            "Implicit-midpoint CFC KDK must be strictly time-reversible (<1e-11), got {:.3e}",
            rev_err
        );

        // 3. Exact 1PN weak-field acceleration ratio: du/dtau = g * (1 + (3/2) v^2/c^2)
        //    when psi = 1 - Phi_N / (2 c^2) and alpha = sqrt(1 + 2 Phi_N / c^2)
        let eps_1pn = 1e-4_f64;
        let phi_1pn: Vec<f64> = (0..n_tot)
            .map(|idx| {
                let ix = idx / (n * n);
                let x = (ix as f64) * dx;
                eps_1pn * C2_MPC2_PER_GYR2 * (k * x).cos()
            })
            .collect();
        let psi_1pn: Vec<f64> = phi_1pn
            .iter()
            .map(|&ph| 1.0 - 0.5 * ph / C2_MPC2_PER_GYR2)
            .collect();
        let gpsi_1pn = crate::curvature::spectral_gradient(&poisson, &psi_1pn);
        let gphi_1pn = crate::curvature::spectral_gradient(&poisson, &phi_1pn);
        let p_1pn = vec![[0.25 * box_size, 0.5 * box_size, 0.5 * box_size]]; // sin(k x) == 1, cos(k x) == 0 -> psi==1, phi==0
        let f_1pn = vec![poisson.interpolate_force_at(
            &gphi_1pn[0].iter().map(|&v| -v).collect::<Vec<_>>(),
            &gphi_1pn[1].iter().map(|&v| -v).collect::<Vec<_>>(),
            &gphi_1pn[2].iter().map(|&v| -v).collect::<Vec<_>>(),
            p_1pn[0],
        )];
        let beta_v = 0.05_f64; // v/c = 0.05 => (3/2) v^2/c^2 = 3.75e-3
        let mut u_1pn = vec![[0.0, beta_v * crate::curvature::C_MPC_PER_GYR, 0.0]];
        let dt_tiny = 1e-7_f64;
        TetPmSimulation::apply_cfc_geodesic_half_kick(
            &poisson,
            &p_1pn,
            &mut u_1pn,
            &f_1pn,
            &psi_1pn,
            &gpsi_1pn,
            Some(&phi_1pn),
            1.0,
            dt_tiny,
        );
        let accel_ratio = (u_1pn[0][0] / dt_tiny) / f_1pn[0][0];
        let expected_1pn = 1.0 + 1.5 * beta_v * beta_v;
        assert!(
            (accel_ratio - expected_1pn).abs() < 1e-6,
            "1PN acceleration ratio mismatch: got {:.8}, expected 1 + 1.5 (v/c)^2 = {:.8}",
            accel_ratio,
            expected_1pn
        );

        // 4. Flat metric (psi == 1, grad_psi == 0, phi == None) reduces identically to standard KDK
        let ones = vec![1.0_f64; n_tot];
        let zeros = [vec![0.0_f64; n_tot], vec![0.0_f64; n_tot], vec![0.0_f64; n_tot]];
        let mut p_cfc = vec![[3.2, 5.1, 7.4]];
        let mut u_cfc = vec![[1.0, -0.5, 0.3]];
        let f_test = vec![[0.2, -0.3, 0.4]];
        TetPmSimulation::apply_cfc_geodesic_half_kick(
            &poisson, &p_cfc, &mut u_cfc, &f_test, &ones, &zeros, None, 1.0, 0.05,
        );
        TetPmSimulation::apply_cfc_geodesic_drift(
            &poisson, &mut p_cfc, &u_cfc, &ones, None, 1.0, 0.1, box_size,
        );
        assert!((u_cfc[0][0] - 1.01).abs() < 1e-14);
        assert!((p_cfc[0][0] - (3.2 + 0.1 * 1.01)).abs() < 1e-14);
    }

    #[test]
    fn test_stage9_tier1_tier2_tier3_step_and_riemannian_volume_audit() {
        let n_grid = 8usize;
        let box_size = 64.0_f64;
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let k = 2.0 * PI / box_size;

        for tier in [
            CurvatureCouplingTier::Tier1Riemannian,
            CurvatureCouplingTier::Tier2Codazzi,
            CurvatureCouplingTier::Tier3CfcGeodesic,
        ] {
            let (mut pos, tets) = generate_kuhn_mesh(n_grid);
            for p in &mut pos {
                p[0] *= box_size;
                p[1] *= box_size;
                p[2] *= box_size;
            }
            let n_tot = pos.len();
            let mut vel = vec![[0.0; 3]; n_tot];
            for i in 0..n_tot {
                let x0 = pos[i][0];
                let y0 = pos[i][1];
                let z0 = pos[i][2];
                pos[i][0] = (x0 - 0.15 * (k * x0).sin()).rem_euclid(box_size);
                pos[i][1] = (y0 - 0.12 * (k * y0).sin()).rem_euclid(box_size);
                pos[i][2] = (z0 - 0.10 * (k * z0).sin()).rem_euclid(box_size);
                vel[i] = [
                    -0.02 * (k * x0).sin(),
                    -0.015 * (k * y0).sin(),
                    -0.012 * (k * z0).sin(),
                ];
            }

            let mut sim = TetPmSimulation::new_with_params(
                n_grid,
                box_size,
                1.0e14,
                pos,
                vel,
                tets,
                h0,
                1.0,
                0.2,
                (2.0 / (3.0 * h0)) * 0.2_f64.powf(1.5),
                CosmologyMode::ClosedLoopBuchert,
                crate::apsd::ApsdConfig::disabled(),
            );
            sim.set_curvature_coupling(tier, HamiltonianSlicing::SynchronousComoving);

            for _ in 0..3 {
                let diag = sim.step(Some(0.05));
                assert!(diag.a_d > 0.0 && diag.total_volume > 0.0);
            }
            let curv = sim
                .last_curvature_state
                .as_ref()
                .expect("Stage 9 curvature state must be populated");
            assert!(
                curv.diagnostics.coupled_residual < 1e-8,
                "Tier {:?} coupled residual too large: {:.3e}",
                tier,
                curv.diagnostics.coupled_residual
            );
            let (vol_riem, ratio) = sim.audit_torus_riemannian_volume();
            assert!(vol_riem > 0.0 && (ratio - 1.0).abs() < 1e-2);
            assert!(sim.curvature_metric_eval().is_some());
        }
    }
}
