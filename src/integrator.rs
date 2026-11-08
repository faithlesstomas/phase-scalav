//! Symplectic Kick-Drift-Kick (Leapfrog) time integrator for phase-space sheet TetPM
//! with closed-loop Buchert cosmology (no rigid FLRW background).
//!
//! Features:
//! - Symplectic, phase-space volume-preserving time stepping (no artificial orbital damping).
//! - Exact closed-loop Buchert scale factor and curvature integral I_Q(t) = \int Q_D d(a_D^2)
//!   satisfying the Buchert integrability condition (Buchert, Ostrowski & Bovon 2026 Eq. 38).
//! - Supercomoving time stepping d\tilde{\tau} = dt / a_D^2(t).
//! - Continuous TetPM mass deposition -> 3D FFT Poisson -> trilinear force interpolation.
//! - Real-time tracking of Buchert scalars: a_D(t), H_D(t), Q_D(t), <R>_D(t), \Omega_i(t).

use rayon::prelude::*;
use std::f64;

use crate::deposit::{compute_tet_volume, unwrap_periodic_tetrahedron, SimplexTet, TetDeposition};
use crate::kuhn::eval_tetrahedron;
use crate::poisson::{GravityUnits, PoissonSolver3D};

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
    pub om_m: f64,
    pub om_r: f64,
    pub om_q: f64,
    pub max_velocity_kms: f64,
    pub max_accel: f64,
    pub total_volume: f64,
    pub apsd_refined_tets: usize,
    pub apsd_sub_tets: usize,
    pub apsd_max_depth: usize,
    pub inverted_tets: usize,
}

/// Cosmological background integration mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CosmologyMode {
    /// Static / comoving box: a_D = 1.0, dt = dtau (for 1D plane wave and isolated tests)
    Static,
    /// Standard Einstein-de Sitter background: a(t) = (t/t_0)^(2/3)
    EdS,
    /// Full closed-loop Buchert cosmology with dynamic backreaction Q_D and curvature R_D
    ClosedLoopBuchert,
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
    pub cosmology_mode: CosmologyMode,
    pub apsd: crate::apsd::ApsdConfig,
    pub last_apsd_stats: crate::apsd::ApsdStats,
    /// Cumulative history integral \int_{t_i}^t Q_D(t') d(a_D^2(t')) (BOB26 Eq. 38).
    pub q_a2_integral: f64,
    pub q_prev: f64,
    pub last_rho_grid: Vec<f64>,
    pub last_phi_grid: Vec<f64>,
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
            cosmology_mode,
            apsd,
            last_apsd_stats: Default::default(),
            q_a2_integral: 0.0,
            q_prev: 0.0,
            last_rho_grid: Vec::new(),
            last_phi_grid: Vec::new(),
        };

        sim.recompute_forces();
        sim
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

    /// Recomputes the density grid via TetPM deposition and solves the Poisson equation.
    pub fn recompute_forces(&mut self) {
        let (rho_grid, stats) = self.deposit.deposit_tetrahedra_apsd(
            &self.pos,
            Some(&self.vel),
            &self.tets,
            self.total_mass,
            &self.apsd,
        );
        self.last_apsd_stats = stats;

        let (phi_grid, gx, gy, gz) = self
            .poisson
            .solve_poisson_and_forces(&rho_grid, self.a_d, true);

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
            let h_eff = match self.cosmology_mode {
                CosmologyMode::Static => 1.0,
                CosmologyMode::EdS | CosmologyMode::ClosedLoopBuchert => {
                    (self.h0_inv_gyr / self.a_d.powf(1.5)).max(1e-6)
                }
            };
            0.03 / (self.a_d * self.a_d * h_eff)
        } else {
            2.0
        };

        dtau_accel.min(dtau_cfl).min(dtau_cosmo).clamp(1e-5, 5.0)
    }

    /// Advances the simulation by one full symplectic Kick-Drift-Kick step with closed-loop Buchert feedback.
    pub fn step(&mut self, custom_dtau: Option<f64>) -> StepDiagnostics {
        let dtau = custom_dtau.unwrap_or_else(|| self.compute_adaptive_dtau(0.35, 0.8));
        let half_dtau = 0.5 * dtau;
        let l = self.box_size;

        // 1. KICK (first half): u_i += 0.5 * dtau * g_i
        self.vel
            .par_iter_mut()
            .zip(&self.forces)
            .for_each(|(u, g)| {
                u[0] += half_dtau * g[0];
                u[1] += half_dtau * g[1];
                u[2] += half_dtau * g[2];
            });

        // 2. DRIFT: x_i += dtau * u_i (with periodic boundary wrapping on T^3)
        self.pos
            .par_iter_mut()
            .zip(&self.vel)
            .for_each(|(p, u)| {
                p[0] = (p[0] + dtau * u[0]).rem_euclid(l);
                p[1] = (p[1] + dtau * u[1]).rem_euclid(l);
                p[2] = (p[2] + dtau * u[2]).rem_euclid(l);
            });

        // 3. CLOSED-LOOP BUCHERT COSMOLOGY UPDATE
        let inv_box = 1.0 / self.box_size;
        let (vol_curr, mean_i, mean_ii, inv_count_total) = self
            .tets
            .par_chunks(4096)
            .map(|chunk| {
                let mut v_sum = 0.0_f64;
                let mut i_sum = 0.0_f64;
                let mut ii_sum = 0.0_f64;
                let mut local_inv = 0usize;
                for tet in chunk {
                    let mut p_arr = [[0.0; 3]; 4];
                    let mut v_arr = [[0.0; 3]; 4];
                    for (k, &v_idx) in tet.v.iter().enumerate() {
                        p_arr[k] = self.pos[v_idx];
                        v_arr[k] = self.vel[v_idx];
                    }
                    let (vol, inv_i, inv_ii, _) = eval_tetrahedron(&p_arr, &v_arr, self.box_size, inv_box);
                    if vol <= 0.0 {
                        local_inv += 1;
                    }
                    let v_abs = vol.abs();
                    v_sum += v_abs;
                    i_sum += v_abs * inv_i;
                    ii_sum += v_abs * inv_ii;
                }
                (v_sum, i_sum, ii_sum, local_inv)
            })
            .reduce(
                || (0.0, 0.0, 0.0, 0usize),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
            );

        let inv_a4 = 1.0 / (self.a_d.powi(4).max(1e-16));
        let q_backreaction = if vol_curr > 1e-10 {
            (2.0 * (mean_ii / vol_curr) - (2.0 / 3.0) * (mean_i / vol_curr).powi(2)) * inv_a4
        } else {
            0.0
        };

        // Expansion rate according to cosmology mode:
        // In EdS mode on T^3, boundary flux vanishes so background is exact Einstein-de Sitter.
        // In ClosedLoopBuchert mode, integrated curvature backreaction is fed back into H_D (BOB26 Eq. 38 & Eq. 11).
        let h_d_inv_gyr = match self.cosmology_mode {
            CosmologyMode::Static => 1.0,
            CosmologyMode::EdS => (self.h0_inv_gyr / self.a_d.powf(1.5)).max(1e-6),
            CosmologyMode::ClosedLoopBuchert => {
                let h_eds_sq = (self.h0_inv_gyr * self.h0_inv_gyr) / self.a_d.powi(3);
                let curv_backreaction_term = self.q_a2_integral / (3.0 * self.a_d * self.a_d).max(1e-16);
                (h_eds_sq + curv_backreaction_term).max(1e-12).sqrt()
            }
        };
        let h_d_kmsmpc = h_d_inv_gyr * crate::vqza_native::KMS_PER_MPCGYR;

        // Scale factor & cosmic time update according to cosmology mode
        let dt_gyr = match self.cosmology_mode {
            CosmologyMode::Static => {
                self.a_d = 1.0;
                self.a_d_prev = 1.0;
                self.t_cosmic_gyr += dtau;
                self.tau_supercomoving += dtau;
                dtau
            }
            CosmologyMode::EdS => {
                let h_eds = (self.h0_inv_gyr / self.a_d.powf(1.5)).max(1e-6);
                let d_ln_a = (self.a_d * self.a_d * h_eds * dtau).min(0.2);
                self.a_d_prev = self.a_d;
                self.a_d *= d_ln_a.exp();
                let da2 = self.a_d * self.a_d - self.a_d_prev * self.a_d_prev;
                self.q_a2_integral += 0.5 * (self.q_prev + q_backreaction) * da2;
                self.q_prev = q_backreaction;
                let dt = self.a_d * self.a_d * dtau;
                self.t_cosmic_gyr += dt;
                self.tau_supercomoving += dtau;
                dt
            }
            CosmologyMode::ClosedLoopBuchert => {
                let d_ln_a = (self.a_d * self.a_d * h_d_inv_gyr * dtau).min(0.2);
                self.a_d_prev = self.a_d;
                self.a_d *= d_ln_a.exp();
                let da2 = self.a_d * self.a_d - self.a_d_prev * self.a_d_prev;
                self.q_a2_integral += 0.5 * (self.q_prev + q_backreaction) * da2;
                self.q_prev = q_backreaction;
                let dt = self.a_d * self.a_d * dtau;
                self.t_cosmic_gyr += dt;
                self.tau_supercomoving += dtau;
                dt
            }
        };

        // 4. TETPM DENSITY DEPOSITION & POISSON FORCES AT NEW POSITIONS
        self.recompute_forces();

        // 5. KICK (second half): u_i += 0.5 * dtau * g_i
        self.vel
            .par_iter_mut()
            .zip(&self.forces)
            .for_each(|(u, g)| {
                u[0] += half_dtau * g[0];
                u[1] += half_dtau * g[1];
                u[2] += half_dtau * g[2];
            });

        self.step_count += 1;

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

        // Buchert Omega parameters from Eq. (11)-(13) in manuscript & BOB26 Eq. (38)-(39):
        let h_sq = h_d_inv_gyr * h_d_inv_gyr;
        let om_m = (self.h0_inv_gyr * self.h0_inv_gyr) / (self.a_d_prev.powi(3) * h_sq);
        let om_q = -q_backreaction / (6.0 * h_sq);
        // Emerging spatial Ricci curvature <R>_D(t) = -Q_D(t) - (2 / a_D^2) * \int Q_D d(a_D^2)
        // => Om_R^D = -<R>_D / (6 H_D^2) = 1 - Om_m^D - Om_Q^D
        let om_r = 1.0 - om_m - om_q;

        StepDiagnostics {
            step: self.step_count,
            t_cosmic_gyr: self.t_cosmic_gyr,
            tau_supercomoving: self.tau_supercomoving,
            dtau,
            dt_gyr,
            a_d: self.a_d,
            h_d_kmsmpc,
            q_backreaction_gyr2: q_backreaction,
            om_m,
            om_r,
            om_q,
            max_velocity_kms: (max_vel / self.a_d.max(1e-4)) * crate::vqza_native::KMS_PER_MPCGYR,
            max_accel,
            total_volume: vol_curr,
            apsd_refined_tets: self.last_apsd_stats.refined_tets,
            apsd_sub_tets: self.last_apsd_stats.sub_tets_generated,
            apsd_max_depth: self.last_apsd_stats.max_depth_reached,
            inverted_tets: inv_count_total,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deposit::generate_kuhn_mesh;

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
}
