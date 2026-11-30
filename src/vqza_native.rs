//! Native Rust parallel adaptive RKF45 solver for Multi-Scale VQZA and
//! Vlasov-Buchert (2001) dispersion-regularised Raychaudhuri evolution.
//!
//! Resolves the unequal-volume post-collapse weighting bug in `libinhomog`'s
//! `Omega_D_precalc.c` (lines 560-565) by weighting every basin A consistently
//! by its conserved Lagrangian mass/reference-volume fraction w_A (sum_A w_A = 1),
//! and provides smooth C^2 violent-relaxation / kinetic-pressure regularisation.

use rayon::prelude::*;

/// Conversion factor from km s^-1 Mpc^-1 to Gyr^-1 (matches `inhomog.h` COSM_H_0_INV_GYR).
pub const COSM_H_0_INV_GYR: f64 = 1.02271e-3;
/// Conversion factor from Gyr^-1 to km s^-1 Mpc^-1.
pub const KMS_PER_MPCGYR: f64 = 1.0 / COSM_H_0_INV_GYR;
/// Standard Einstein-de Sitter spherical virial overdensity 18 * pi^2.
pub const DELTA_VIRIAL_EDS: f64 = 18.0 * std::f64::consts::PI * std::f64::consts::PI;

/// Input descriptor for a single Lagrangian domain or morphological basin.
#[derive(Clone, Copy, Debug)]
pub struct DomainInput {
    /// Conserved Lagrangian mass/reference-volume fraction. For equal-mass watershed cells,
    /// this is `cell_count / N^3`; the solver normalizes the supplied domain weights.
    pub w_lagrangian: f64,
    /// Dimensionless 1st deformation invariant `<I>_A` at `t_i`.
    pub i_av: f64,
    /// Dimensionless 2nd deformation invariant `<II>_A` at `t_i`.
    pub ii_av: f64,
    /// Dimensionless 3rd deformation invariant `<III>_A` at `t_i`.
    pub iii_av: f64,
    /// Initial 3D internal velocity dispersion (km/s) for Buchert (2001) kinetic support.
    pub sigma_v_kms: f64,
    /// Characteristic comoving Lagrangian scale L_eff in Mpc (used for primordial stream pressure).
    pub l_eff_mpc: f64,
}

/// Evolution and virialisation closure prescription.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VqzaMode {
    /// Exact volume-weighted generalisation of Roukema (2018) piecewise stable clustering:
    /// post-collapse proper volume freezes at V_vir = w_A * a_EdS(t_coll)^3 / (18*pi^2).
    StableClustering { snap_to_grid: bool },
    /// Smooth C^2 Vlasov-Buchert (2001) multi-stream dispersion & Lynden-Bell violent
    /// relaxation regularisation: collapsing halos settle smoothly onto a_vir without
    /// singular collapse or derivative discontinuities.
    SmoothVirial,
    /// Control model with kinematical backreaction Q_D := 0 in the Raychaudhuri ODE
    /// (generalising Roukema 2018 Fig. 9 to unequal-volume morphological basins).
    NoBackreaction,
    /// Emulates `libinhomog` `Omega_D_precalc.c` lines 528 vs 561-565 unequal-volume bug:
    /// pre-collapse volumes are weighted by w_A, whereas post-collapse virial volumes
    /// accidentally receive equal weight 1 / N_basins.
    UnweightedPostCollapseBug,
}

/// Global averaged cosmological state at a single cosmic time step.
#[derive(Clone, Copy, Debug, Default)]
pub struct VqzaEpoch {
    pub t_gyr: f64,
    pub a_eds: f64,
    pub h_eds_kmsmpc: f64,
    pub a_eff: f64,
    pub h_eff_kmsmpc: f64,
    pub q_decel_eff: f64,
    pub om_m_eff: f64,
    pub om_r_eff: f64,
    pub om_q_eff: f64,
    pub om_q_uncoll_mean: f64,
    pub om_r_uncoll_mean: f64,
    /// Mass fraction in collapsed / turnaround-virialised structures.
    pub f_vir_mass: f64,
    /// Raw Eulerian volume fraction of expanding void domains (I_A > 0): V_void(t) / V_tot(t).
    pub f_void_eulerian: f64,
    /// Wiltshire Finite-Infinity void volume fraction f_v^fi(t) derived parameter-free from
    /// bare Om_m^D(t) = 4(1 - f_v^fi) / (2 + f_v^fi)^2 (f_v^fi(t_i) -> 0 at recombination).
    pub f_void_fi: f64,
    /// Apparent FLRW effective dark energy equation of state w_eff(t) inferred from (a_eff, H_eff, ddot_a_eff).
    pub w_eff_bare: f64,
    /// Multi-scale partitioning Hubble variance 6 * sum_A f_A (H_A - H_eff)^2 / (6 H_eff^2) >= 0.
    pub om_h_var_part: f64,
}

/// Full cosmological history returned by the native solver.
#[derive(Clone, Debug)]
pub struct NativeVqzaHistory {
    pub mode: VqzaMode,
    pub a_init: f64,
    pub h1_bg_kmsmpc: f64,
    pub t_init_gyr: f64,
    pub t_max_gyr: f64,
    pub epochs: Vec<VqzaEpoch>,
}

/// Exact algebraic inversion of Wiltshire's Finite-Infinity partition identity
/// Om_m^D = 4 (1 - f_v^fi) / (2 + f_v^fi)^2 for f_v^fi in [0, 1].
#[inline]
pub fn finite_infinity_void_fraction(om_m_bare: f64) -> f64 {
    let omm = om_m_bare.clamp(0.0, 1.0);
    (2.0 * (1.0 - omm) / (1.0 + omm + (1.0 + 3.0 * omm).sqrt())).clamp(0.0, 1.0)
}

#[inline]
pub fn t_eds_from_a(a: f64, t1_gyr: f64) -> f64 {
    t1_gyr * a.powf(1.5)
}

#[inline]
pub fn a_eds_from_t(t_gyr: f64, t1_gyr: f64) -> f64 {
    (t_gyr / t1_gyr).powf(2.0 / 3.0)
}

#[inline]
pub fn adot_eds_from_t(t_gyr: f64, t1_gyr: f64) -> f64 {
    (2.0 / (3.0 * t1_gyr)) * (t_gyr / t1_gyr).powf(-1.0 / 3.0)
}

#[inline]
pub fn addot_eds_from_t(t_gyr: f64, t1_gyr: f64) -> f64 {
    (-2.0 / (9.0 * t1_gyr * t1_gyr)) * (t_gyr / t1_gyr).powf(-4.0 / 3.0)
}

/// Finds the first positive shell-crossing root xi_sc in (0, xi_max] where
/// J_RZA(xi) = 1 + xi*I + xi^2*II + xi^3*III <= 0, if one exists.
pub(crate) fn find_first_caustic_xi(inv_i: f64, inv_ii: f64, inv_iii: f64, xi_max: f64) -> Option<f64> {
    if xi_max <= 0.0 {
        return None;
    }
    let j_poly = |xi: f64| -> f64 { 1.0 + xi * (inv_i + xi * (inv_ii + xi * inv_iii)) };
    let n_scan = 2000usize;
    let dxi = xi_max / (n_scan as f64);
    let mut xi_prev = 0.0;
    for k in 1..=n_scan {
        let xi_curr = (k as f64) * dxi;
        let j_curr = j_poly(xi_curr);
        if j_curr <= 0.0 {
            let mut lo = xi_prev;
            let mut hi = xi_curr;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if j_poly(mid) <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return Some(0.5 * (lo + hi));
        }
        xi_prev = xi_curr;
    }
    None
}

/// Evaluates raw RZA2 kinematical backreaction Q_D(t) in Gyr^-2 (Buchert et al. 2013 Eq. 50).
#[inline]
fn eval_rza2_q_d(
    t_gyr: f64,
    t1_gyr: f64,
    a_init: f64,
    inv_i: f64,
    inv_ii: f64,
    inv_iii: f64,
    gamma_1: f64,
    gamma_2: f64,
    gamma_3: f64,
) -> f64 {
    let q = a_eds_from_t(t_gyr, t1_gyr);
    let q_dot = adot_eds_from_t(t_gyr, t1_gyr);
    let xi = (q - a_init) / a_init;
    let xi_dot = q_dot / a_init;
    let denom = 1.0 + xi * inv_i + xi * xi * inv_ii + xi * xi * xi * inv_iii;
    if denom.abs() < 1e-15 {
        return 0.0;
    }
    xi_dot * xi_dot * (gamma_1 + xi * gamma_2 + xi * xi * gamma_3) / (denom * denom)
}

/// Evaluates phase-space caustic-filtered RZA2 Q_D^eff(t) in Gyr^-2:
/// smoothly shuts off single-stream shear at the first shell-crossing root xi_sc
/// with C^2 window W(u) = (1 - u^3)^3, eliminating spurious post-caustic RZA poles
/// in anisotropic expanding voids (where <I>_A > 0 but <III>_A < 0).
#[inline]
pub(crate) fn eval_rza2_q_d_caustic_filtered(
    t_gyr: f64,
    t1_gyr: f64,
    a_init: f64,
    inv_i: f64,
    inv_ii: f64,
    inv_iii: f64,
    gamma_1: f64,
    gamma_2: f64,
    gamma_3: f64,
    xi_sc: Option<f64>,
) -> f64 {
    let q = a_eds_from_t(t_gyr, t1_gyr);
    let q_dot = adot_eds_from_t(t_gyr, t1_gyr);
    let xi = (q - a_init) / a_init;
    let xi_dot = q_dot / a_init;

    if inv_i > 0.0 {
        // Expanding void domain: 3D volume expands monotonically with J_void >= (1 + xi * I / 3)^3.
        // Single-stream boundary shear shuts off smoothly when the bounding wall shell-crosses.
        let shear_rate = (0.5 * (-gamma_1).max(0.0)).sqrt();
        let xi_wall = if shear_rate > 1e-12 {
            1.0 / shear_rate
        } else {
            1e12
        };
        let x_cut = xi_sc.map_or(xi_wall, |xsc| xsc.min(xi_wall));
        if xi >= x_cut {
            return 0.0;
        }
        let u = (xi / x_cut).clamp(0.0, 1.0);
        let win = (1.0 - u * u).powi(3);
        let j_void = (1.0 + (1.0 / 3.0) * xi * inv_i).powi(3);
        return win * xi_dot * xi_dot * gamma_1 / (j_void * j_void);
    }

    if let Some(xsc) = xi_sc {
        if xi >= xsc {
            return 0.0;
        }
        let u = (xi / xsc).clamp(0.0, 1.0);
        let win = (1.0 - u * u).powi(3);
        let denom = (1.0 + xi * inv_i + xi * xi * inv_ii + xi * xi * xi * inv_iii).max(0.25);
        return win
            * xi_dot
            * xi_dot
            * (gamma_1 + xi * gamma_2 + xi * xi * gamma_3)
            / (denom * denom);
    }
    let denom = (1.0 + xi * inv_i + xi * xi * inv_ii + xi * xi * xi * inv_iii).max(0.25);
    xi_dot * xi_dot * (gamma_1 + xi * gamma_2 + xi * xi * gamma_3) / (denom * denom)
}

/// Per-domain trajectory sampled on the output time grid.
pub(crate) struct DomainTrajectory {
    pub(crate) a: Vec<f64>,
    pub(crate) adot: Vec<f64>,
    pub(crate) addot: Vec<f64>,
    pub(crate) q_d: Vec<f64>,
    pub(crate) collapsed_mask: Vec<bool>,
}

/// Adaptive RKF45 (Fehlberg 4(5)) step for y = [a, adot].
pub(crate) fn rkf45_step<F>(t: f64, y: [f64; 2], h: f64, rhs: &F) -> ([f64; 2], [f64; 2])
where
    F: Fn(f64, [f64; 2]) -> [f64; 2],
{
    let k1 = rhs(t, y);
    let y2 = [y[0] + h * (0.25 * k1[0]), y[1] + h * (0.25 * k1[1])];
    let k2 = rhs(t + 0.25 * h, y2);

    let y3 = [
        y[0] + h * ((3.0 / 32.0) * k1[0] + (9.0 / 32.0) * k2[0]),
        y[1] + h * ((3.0 / 32.0) * k1[1] + (9.0 / 32.0) * k2[1]),
    ];
    let k3 = rhs(t + (3.0 / 8.0) * h, y3);

    let y4 = [
        y[0] + h
            * ((1932.0 / 2197.0) * k1[0] - (7200.0 / 2197.0) * k2[0]
                + (7296.0 / 2197.0) * k3[0]),
        y[1] + h
            * ((1932.0 / 2197.0) * k1[1] - (7200.0 / 2197.0) * k2[1]
                + (7296.0 / 2197.0) * k3[1]),
    ];
    let k4 = rhs(t + (12.0 / 13.0) * h, y4);

    let y5 = [
        y[0] + h
            * ((439.0 / 216.0) * k1[0] - 8.0 * k2[0] + (3680.0 / 513.0) * k3[0]
                - (845.0 / 4104.0) * k4[0]),
        y[1] + h
            * ((439.0 / 216.0) * k1[1] - 8.0 * k2[1] + (3680.0 / 513.0) * k3[1]
                - (845.0 / 4104.0) * k4[1]),
    ];
    let k5 = rhs(t + h, y5);

    let y6 = [
        y[0] + h
            * ((-8.0 / 27.0) * k1[0] + 2.0 * k2[0] - (3544.0 / 2565.0) * k3[0]
                + (1859.0 / 4104.0) * k4[0]
                - (11.0 / 40.0) * k5[0]),
        y[1] + h
            * ((-8.0 / 27.0) * k1[1] + 2.0 * k2[1] - (3544.0 / 2565.0) * k3[1]
                + (1859.0 / 4104.0) * k4[1]
                - (11.0 / 40.0) * k5[1]),
    ];
    let k6 = rhs(t + 0.5 * h, y6);

    // 4th order & 5th order solutions
    let y_4th = [
        y[0] + h
            * ((25.0 / 216.0) * k1[0]
                + (1408.0 / 2565.0) * k3[0]
                + (2197.0 / 4104.0) * k4[0]
                - (1.0 / 5.0) * k5[0]),
        y[1] + h
            * ((25.0 / 216.0) * k1[1]
                + (1408.0 / 2565.0) * k3[1]
                + (2197.0 / 4104.0) * k4[1]
                - (1.0 / 5.0) * k5[1]),
    ];
    let y_5th = [
        y[0] + h
            * ((16.0 / 135.0) * k1[0]
                + (6656.0 / 12825.0) * k3[0]
                + (28561.0 / 56430.0) * k4[0]
                - (9.0 / 50.0) * k5[0]
                + (2.0 / 55.0) * k6[0]),
        y[1] + h
            * ((16.0 / 135.0) * k1[1]
                + (6656.0 / 12825.0) * k3[1]
                + (28561.0 / 56430.0) * k4[1]
                - (9.0 / 50.0) * k5[1]
                + (2.0 / 55.0) * k6[1]),
    ];
    let err = [(y_5th[0] - y_4th[0]).abs(), (y_5th[1] - y_4th[1]).abs()];
    (y_5th, err)
}

/// Integrates a single domain in dust Raychaudhuri mode.
/// - When `snap_to_grid == true`: exact emulation of `libinhomog` (`scale_factor_D_Ray.c` +
///   `find_collapse_time` with `MAX_DEL_A_D_ACCEPTABLE = 1000.0` and `DETECT_SUDDEN_COLLAPSE`).
/// - When `snap_to_grid == false`: physical caustic-filtered RZA2 evolution where wall shell-crossing
///   singularities are filtered cleanly and only genuinely collapsing basins virialise.
pub(crate) fn integrate_dust_domain(
    dom: &DomainInput,
    t_grid: &[f64],
    t1_gyr: f64,
    a_init: f64,
    disable_q: bool,
    snap_to_grid: bool,
) -> (bool, f64, f64, f64, DomainTrajectory) {
    let n_t = t_grid.len();
    let t_init = t_grid[0];
    let t_max = t_grid[n_t - 1];
    let a_dot_eds_i = adot_eds_from_t(t_init, t1_gyr);
    let a_ddot_eds_i = addot_eds_from_t(t_init, t1_gyr);
    let h_i = a_dot_eds_i / a_init;

    let inv_i = dom.i_av;
    let inv_ii = dom.ii_av;
    let inv_iii = dom.iii_av;

    let two_thirds = 2.0 / 3.0;
    let gamma_1 = 2.0 * inv_ii - two_thirds * inv_i * inv_i;
    let gamma_2 = 6.0 * inv_iii - two_thirds * inv_i * inv_ii;
    let gamma_3 = 2.0 * inv_i * inv_iii - two_thirds * inv_ii * inv_ii;

    let mass_factor = if snap_to_grid {
        1.0 - inv_i
    } else {
        (1.0 - inv_i).max(0.02)
    };
    let a_const = 1.5 * h_i * h_i * a_init * a_init * a_init * mass_factor;

    let xidot_i = a_dot_eds_i / a_init;
    let xiddot_i = a_ddot_eds_i / a_init;
    let kin_q_i = xidot_i * xidot_i * gamma_1;
    let curv_r_i = xidot_i
        * xidot_i
        * (-2.0 * inv_ii
            - 12.0 * inv_i * h_i / xidot_i
            - 4.0 * inv_i * xiddot_i / (xidot_i * xidot_i));

    // Exact Hamiltonian initial condition matching scale_factor_D_Ray.c lines 535-549
    let adot_sq_i = (a_const * two_thirds / (a_init * a_init * a_init)
        - (1.0 / 6.0) * curv_r_i
        - (1.0 / 6.0) * kin_q_i)
        .max(1e-100);
    let adot_init = a_init * adot_sq_i.sqrt();

    if snap_to_grid {
        // Exact libinhomog (`scale_factor_D_Ray.c` + `find_collapse_time`) emulation
        let rhs = |t: f64, y: [f64; 2]| -> [f64; 2] {
            let a_clamped = y[0].clamp(1e-20, 1e6);
            let q_val = if disable_q {
                0.0
            } else {
                eval_rza2_q_d(
                    t, t1_gyr, a_init, inv_i, inv_ii, inv_iii, gamma_1, gamma_2, gamma_3,
                )
            };
            let addot = (1.0 / 3.0) * (q_val * y[0] - a_const / (a_clamped * a_clamped));
            [y[1], addot]
        };

        let mut a_out = vec![0.0_f64; n_t];
        let mut adot_out = vec![0.0_f64; n_t];
        let mut addot_out = vec![0.0_f64; n_t];
        let mut q_out = vec![0.0_f64; n_t];
        let mut unphys = vec![false; n_t];

        let mut t_curr = t_init;
        let mut y_curr = [a_init, adot_init];
        let mut h_step = 1e-6 * t_init.max(1e-4);

        a_out[0] = y_curr[0];
        adot_out[0] = y_curr[1];
        q_out[0] = if disable_q { 0.0 } else { kin_q_i };
        addot_out[0] = rhs(t_init, y_curr)[1];

        let rtol = 1e-6;
        let atol = 1e-14;

        for i_t in 1..n_t {
            let t_target = t_grid[i_t];
            let dt_grid = t_target - t_grid[i_t - 1];
            unphys[i_t] = unphys[i_t - 1] || (adot_out[i_t - 1].abs() * dt_grid > 1000.0);

            if !unphys[i_t] {
                while t_curr < t_target && !unphys[i_t] {
                    if t_curr + h_step > t_target {
                        h_step = t_target - t_curr;
                    }
                    let (y_next, err) = rkf45_step(t_curr, y_curr, h_step, &rhs);
                    let scale0 = atol + rtol * y_curr[0].abs().max(y_next[0].abs());
                    let scale1 = atol + rtol * y_curr[1].abs().max(y_next[1].abs());
                    let err_norm = (err[0] / scale0).max(err[1] / scale1);

                    if err_norm <= 1.0 || h_step <= 1e-12 {
                        t_curr += h_step;
                        y_curr = y_next;
                        if !y_curr[0].is_finite()
                            || !y_curr[1].is_finite()
                            || y_curr[0].abs() > 1000.0
                            || (adot_out[i_t - 1].abs() * dt_grid > 1000.0)
                        {
                            unphys[i_t] = true;
                            break;
                        }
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

            if unphys[i_t] {
                a_out[i_t] = -9e9;
                adot_out[i_t] = -9e19;
            } else {
                a_out[i_t] = y_curr[0];
                adot_out[i_t] = y_curr[1];
                q_out[i_t] = if disable_q {
                    0.0
                } else {
                    eval_rza2_q_d(
                        t_target, t1_gyr, a_init, inv_i, inv_ii, inv_iii, gamma_1, gamma_2, gamma_3,
                    )
                };
                addot_out[i_t] = rhs(t_target, y_curr)[1];
            }
        }

        // Exact `find_collapse_time` from `scale_factor_D.c` lines 88-146
        let mut idx = 1usize;
        while idx < n_t && !unphys[idx] && adot_out[idx] >= 0.0 {
            idx += 1;
        }
        let idx_post_exp = idx;
        while idx < n_t
            && !unphys[idx]
            && a_out[idx].is_finite()
            && a_out[idx] > 1.01e-9
            && adot_out[idx].is_finite()
            && adot_out[idx] < 0.0
            && (idx == idx_post_exp || a_out[idx] < a_out[idx - 1])
        {
            idx += 1;
        }
        let i_last = idx - 1;
        let collapsed = i_last + 1 < n_t;
        let mut coll_mask = vec![false; n_t];
        if collapsed {
            let a_vir = a_eds_from_t(t_grid[i_last], t1_gyr) / DELTA_VIRIAL_EDS.cbrt();
            for k in (i_last + 1)..n_t {
                a_out[k] = a_vir;
                adot_out[k] = 0.0;
                addot_out[k] = 0.0;
                q_out[k] = 0.0;
                coll_mask[k] = true;
            }
        }
        let t_coll = if collapsed { t_grid[i_last] } else { t_max };
        return (
            collapsed,
            t_coll,
            t_coll,
            a_init,
            DomainTrajectory {
                a: a_out,
                adot: adot_out,
                addot: addot_out,
                q_d: q_out,
                collapsed_mask: coll_mask,
            },
        );
    }

    // Physical caustic-filtered RZA2 integration (snap_to_grid == false)
    let xi_max = (a_eds_from_t(t_max, t1_gyr) - a_init) / a_init;
    let xi_sc = if disable_q {
        None
    } else {
        find_first_caustic_xi(inv_i, inv_ii, inv_iii, xi_max * 1.05)
    };

    let rhs = |t: f64, y: [f64; 2]| -> [f64; 2] {
        let a_clamped = y[0].clamp(1e-20, 1e6);
        let q_val = if disable_q {
            0.0
        } else {
            eval_rza2_q_d_caustic_filtered(
                t, t1_gyr, a_init, inv_i, inv_ii, inv_iii, gamma_1, gamma_2, gamma_3, xi_sc,
            )
        };
        let addot = (1.0 / 3.0) * (q_val * y[0] - a_const / (a_clamped * a_clamped));
        [y[1], addot]
    };

    let mut a_out = vec![0.0_f64; n_t];
    let mut adot_out = vec![0.0_f64; n_t];
    let mut addot_out = vec![0.0_f64; n_t];
    let mut q_out = vec![0.0_f64; n_t];
    let mut coll_mask = vec![false; n_t];

    let mut t_curr = t_init;
    let mut y_curr = [a_init, adot_init];
    let mut h_step = 1e-4 * t_init.max(1e-4);

    a_out[0] = y_curr[0];
    adot_out[0] = y_curr[1];
    q_out[0] = if disable_q {
        0.0
    } else {
        eval_rza2_q_d_caustic_filtered(
            t_init, t1_gyr, a_init, inv_i, inv_ii, inv_iii, gamma_1, gamma_2, gamma_3, xi_sc,
        )
    };
    addot_out[0] = rhs(t_init, y_curr)[1];

    let mut collapsed = false;
    let mut t_coll_exact = t_max;
    let mut i_t_last_uncoll = n_t - 1;
    let mut t_turn = t_init;
    let mut a_turn = a_init;
    let mut has_turned = false;

    let rtol = 1e-9;
    let atol = 1e-12;
    let a_min_collapse = 1e-5 * a_init;

    for i_t in 1..n_t {
        let t_target = t_grid[i_t];
        if collapsed {
            coll_mask[i_t] = true;
            continue;
        }

        while t_curr < t_target {
            if t_curr + h_step > t_target {
                h_step = t_target - t_curr;
            }

            let (y_next, err) = rkf45_step(t_curr, y_curr, h_step, &rhs);
            let scale0 = atol + rtol * y_curr[0].abs().max(y_next[0].abs());
            let scale1 = atol + rtol * y_curr[1].abs().max(y_next[1].abs());
            let err_norm = (err[0] / scale0).max(err[1] / scale1);

            if err_norm <= 1.0 || h_step <= 1e-11 {
                if !has_turned && y_curr[1] >= 0.0 && y_next[1] < 0.0 {
                    let frac = y_curr[1] / (y_curr[1] - y_next[1]).max(1e-30);
                    t_turn = t_curr + frac * h_step;
                    a_turn = y_curr[0] + frac * (y_next[0] - y_curr[0]);
                    has_turned = true;
                }

                if y_next[0] <= a_min_collapse || (y_curr[1] < 0.0 && y_next[0] <= 0.0) {
                    let frac = if y_curr[0] > y_next[0] && y_next[0].is_finite() {
                        (y_curr[0] / (y_curr[0] - y_next[0])).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    t_coll_exact = t_curr + frac * h_step;
                    if !has_turned {
                        t_turn = 0.5 * (t_init + t_coll_exact);
                    }
                    collapsed = true;
                    i_t_last_uncoll = i_t - 1;
                    break;
                }

                t_curr += h_step;
                y_curr = y_next;
                if y_curr[0] > a_turn {
                    a_turn = y_curr[0];
                }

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

        if collapsed {
            coll_mask[i_t] = true;
        } else {
            a_out[i_t] = y_curr[0];
            adot_out[i_t] = y_curr[1];
            q_out[i_t] = if disable_q {
                0.0
            } else {
                eval_rza2_q_d_caustic_filtered(
                    t_target, t1_gyr, a_init, inv_i, inv_ii, inv_iii, gamma_1, gamma_2, gamma_3,
                    xi_sc,
                )
            };
            addot_out[i_t] = rhs(t_target, y_curr)[1];
        }
    }

    if collapsed {
        let a_vir = a_eds_from_t(t_coll_exact, t1_gyr) / DELTA_VIRIAL_EDS.cbrt();
        for i_t in (i_t_last_uncoll + 1)..n_t {
            a_out[i_t] = a_vir;
            adot_out[i_t] = 0.0;
            addot_out[i_t] = 0.0;
            q_out[i_t] = 0.0;
            coll_mask[i_t] = true;
        }
    }

    (
        collapsed,
        t_coll_exact,
        t_turn,
        a_turn,
        DomainTrajectory {
            a: a_out,
            adot: adot_out,
            addot: addot_out,
            q_d: q_out,
            collapsed_mask: coll_mask,
        },
    )
}

/// Integrates a domain with smooth C^2 Vlasov-Buchert (2001) multi-stream dispersion
/// and Lynden-Bell violent-relaxation phase mixing.
fn integrate_smooth_virial_domain(
    dom: &DomainInput,
    t_grid: &[f64],
    t1_gyr: f64,
    a_init: f64,
) -> DomainTrajectory {
    let (will_collapse, t_coll_exact, t_turn, a_turn, dust_traj) =
        integrate_dust_domain(dom, t_grid, t1_gyr, a_init, false, false);

    if !will_collapse {
        return dust_traj;
    }

    let n_t = t_grid.len();
    let t_init = t_grid[0];
    let t_max = t_grid[n_t - 1];
    let a_dot_eds_i = adot_eds_from_t(t_init, t1_gyr);
    let a_ddot_eds_i = addot_eds_from_t(t_init, t1_gyr);
    let h_i = a_dot_eds_i / a_init;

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
    let adot_init = a_init * adot_sq_i.sqrt();

    let xi_max = (a_eds_from_t(t_max, t1_gyr) - a_init) / a_init;
    let xi_sc = find_first_caustic_xi(inv_i, inv_ii, inv_iii, xi_max * 1.05);

    let disp_boost = if dom.l_eff_mpc > 1e-6 {
        let v_hubble_mpc = (a_dot_eds_i * KMS_PER_MPCGYR) * dom.l_eff_mpc;
        (1.0 + 0.05 * (dom.sigma_v_kms / v_hubble_mpc.max(1.0)).powi(2)).clamp(1.0, 1.15)
    } else {
        1.0
    };
    let a_vir = (a_eds_from_t(t_coll_exact, t1_gyr) / DELTA_VIRIAL_EDS.cbrt()) * disp_boost;
    let a_vir_safe = a_vir.min(0.85 * a_turn.max(a_vir * 1.2)).max(0.5 * a_init);

    let omega_vir = ((2.0 * a_const) / (3.0 * a_vir_safe.powi(3))).sqrt();
    let dt_collapse = (t_coll_exact - t_turn).max(0.05);
    let gate_w = (0.35 * dt_collapse).max(0.05);

    let rhs = |t: f64, y: [f64; 2]| -> [f64; 2] {
        let q_rza = eval_rza2_q_d_caustic_filtered(
            t, t1_gyr, a_init, inv_i, inv_ii, inv_iii, gamma_1, gamma_2, gamma_3, xi_sc,
        );
        if t <= t_turn {
            let a_val = y[0].max(1e-8);
            let addot = (1.0 / 3.0) * (q_rza * a_val - a_const / (a_val * a_val));
            [y[1], addot]
        } else {
            let u = ((t - t_turn) / gate_w).clamp(0.0, 1.0);
            let s_vir = u * u * (3.0 - 2.0 * u);
            let a_val = y[0].max(0.5 * a_vir_safe);
            let q_macro = (1.0 - s_vir) * q_rza;
            let p_disp_term = s_vir * a_const * (a_vir_safe * a_vir_safe) / a_val.powi(4);
            let damping = 2.0 * s_vir * omega_vir * y[1];
            let addot =
                (1.0 / 3.0) * (q_macro * a_val - a_const / (a_val * a_val) + p_disp_term) - damping;
            [y[1], addot]
        }
    };

    let mut a_out = vec![0.0_f64; n_t];
    let mut adot_out = vec![0.0_f64; n_t];
    let mut addot_out = vec![0.0_f64; n_t];
    let mut q_out = vec![0.0_f64; n_t];
    let mut coll_mask = vec![false; n_t];

    let mut t_curr = t_init;
    let mut y_curr = [a_init, adot_init];
    let mut h_step = 1e-4 * t_init.max(1e-4);

    a_out[0] = y_curr[0];
    adot_out[0] = y_curr[1];
    q_out[0] = kin_q_i;
    addot_out[0] = rhs(t_init, y_curr)[1];

    let rtol = 1e-9;
    let atol = 1e-12;

    for i_t in 1..n_t {
        let t_target = t_grid[i_t];
        while t_curr < t_target {
            if t_curr + h_step > t_target {
                h_step = t_target - t_curr;
            }
            let (y_next, err) = rkf45_step(t_curr, y_curr, h_step, &rhs);
            let scale0 = atol + rtol * y_curr[0].abs().max(y_next[0].abs());
            let scale1 = atol + rtol * y_curr[1].abs().max(y_next[1].abs());
            let err_norm = (err[0] / scale0).max(err[1] / scale1);

            if err_norm <= 1.0 || h_step <= 1e-11 {
                t_curr += h_step;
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

        let s_vir = if t_target <= t_turn {
            0.0
        } else {
            let u = ((t_target - t_turn) / gate_w).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        };
        a_out[i_t] = y_curr[0];
        adot_out[i_t] = y_curr[1];
        addot_out[i_t] = rhs(t_target, y_curr)[1];
        q_out[i_t] = (1.0 - s_vir)
            * eval_rza2_q_d_caustic_filtered(
                t_target, t1_gyr, a_init, inv_i, inv_ii, inv_iii, gamma_1, gamma_2, gamma_3, xi_sc,
            );
        coll_mask[i_t] = t_target >= t_coll_exact;
    }

    DomainTrajectory {
        a: a_out,
        adot: adot_out,
        addot: addot_out,
        q_d: q_out,
        collapsed_mask: coll_mask,
    }
}

/// Solves multi-domain VQZA / Vlasov-Buchert evolution in parallel with conserved
/// Lagrangian mass/reference-volume weights.
pub fn solve_vqza_native(
    domains: &[DomainInput],
    a_init: f64,
    h1_bg_kmsmpc: f64,
    n_t: usize,
    mode: VqzaMode,
) -> NativeVqzaHistory {
    solve_vqza_native_with_tmax(domains, a_init, h1_bg_kmsmpc, n_t, mode, None)
}

/// Solves multi-domain VQZA / Vlasov-Buchert evolution up to `t_max_override` (or default `t_1` if `None`).
pub fn solve_vqza_native_with_tmax(
    domains: &[DomainInput],
    a_init: f64,
    h1_bg_kmsmpc: f64,
    n_t: usize,
    mode: VqzaMode,
    t_max_override: Option<f64>,
) -> NativeVqzaHistory {
    assert!(!domains.is_empty(), "domains cannot be empty");
    assert!(n_t >= 2, "n_t must be >= 2");

    // Normalise Lagrangian weights defensively so sum_A w_A = 1.0 identically
    let w_sum: f64 = domains.iter().map(|d| d.w_lagrangian).sum();
    let inv_w_sum = 1.0 / w_sum;

    let t1_gyr = (2.0 / 3.0) / (h1_bg_kmsmpc * COSM_H_0_INV_GYR);
    let t_init = t_eds_from_a(a_init, t1_gyr);
    let t_max = t_max_override.unwrap_or(t1_gyr);
    let dt = (t_max - t_init) / ((n_t - 1) as f64);

    let t_grid: Vec<f64> = (0..n_t).map(|i| t_init + (i as f64) * dt).collect();

    let n_dom_inv = 1.0 / (domains.len() as f64);
    let trajs: Vec<DomainTrajectory> = domains
        .par_iter()
        .map(|dom| match mode {
            VqzaMode::StableClustering { snap_to_grid } => {
                integrate_dust_domain(dom, &t_grid, t1_gyr, a_init, false, snap_to_grid).4
            }
            VqzaMode::SmoothVirial => integrate_smooth_virial_domain(dom, &t_grid, t1_gyr, a_init),
            VqzaMode::NoBackreaction => {
                integrate_dust_domain(dom, &t_grid, t1_gyr, a_init, true, false).4
            }
            VqzaMode::UnweightedPostCollapseBug => {
                integrate_dust_domain(dom, &t_grid, t1_gyr, a_init, false, true).4
            }
        })
        .collect();

    // Conserved global gravitational mass factor: H_EdS(t_i)^2 * a_i^3 * sum_A w_A (1 - I_A)
    let h_eds_i = adot_eds_from_t(t_init, t1_gyr) / a_init;
    let total_mass_factor: f64 = domains
        .iter()
        .map(|d| (d.w_lagrangian * inv_w_sum) * (1.0 - d.i_av))
        .sum();
    let gm_const = h_eds_i * h_eds_i * a_init.powi(3) * total_mass_factor;

    let mut epochs = Vec::with_capacity(n_t);

    for i_t in 0..n_t {
        let t = t_grid[i_t];
        let a_eds = a_eds_from_t(t, t1_gyr);
        let h_eds_invgyr = adot_eds_from_t(t, t1_gyr) / a_eds;

        // V(t) = a_eff^3 = sum_A w_A * a_A^3
        // V'(t) = 3 a_eff^2 adot_eff = sum_A 3 w_A a_A^2 adot_A
        // V''(t) = 6 a_eff adot_eff^2 + 3 a_eff^2 addot_eff = sum_A w_A (6 a_A adot_A^2 + 3 a_A^2 addot_A)
        let mut v_tot = 0.0_f64;
        let mut v_dot = 0.0_f64;
        let mut v_ddot = 0.0_f64;
        let mut v_void = 0.0_f64;
        let mut m_vir = 0.0_f64;

        let mut v_uncoll = 0.0_f64;
        let mut q_uncoll_v = 0.0_f64;
        let mut r_uncoll_v = 0.0_f64;

        for (dom, tr) in domains.iter().zip(&trajs) {
            let w_true = dom.w_lagrangian * inv_w_sum;
            let w = if mode == VqzaMode::UnweightedPostCollapseBug && tr.collapsed_mask[i_t] {
                n_dom_inv
            } else {
                w_true
            };
            let a_d = tr.a[i_t];
            let adot_d = tr.adot[i_t];
            let addot_d = tr.addot[i_t];
            let a3 = a_d * a_d * a_d;

            let w_a3 = w * a3;
            v_tot += w_a3;
            v_dot += 3.0 * w * a_d * a_d * adot_d;
            v_ddot += w * (6.0 * a_d * adot_d * adot_d + 3.0 * a_d * a_d * addot_d);

            if dom.i_av > 0.0 {
                v_void += w_a3;
            }
            if tr.collapsed_mask[i_t] {
                m_vir += w_true * (1.0 - dom.i_av);
            } else if a_d > 1e-12 && adot_d.abs() > 1e-12 {
                let h_d = adot_d / a_d;
                let aconst_bis = h_eds_i * h_eds_i * a_init.powi(3) * (1.0 - dom.i_av);
                let omm_d = aconst_bis / (adot_d * adot_d * a_d);
                let omq_d = -tr.q_d[i_t] / (6.0 * h_d * h_d);
                let omr_d = 1.0 - omm_d - omq_d;
                let r_d = -6.0 * h_d * h_d * omr_d;

                v_uncoll += w_a3;
                q_uncoll_v += w_a3 * tr.q_d[i_t];
                r_uncoll_v += w_a3 * r_d;
            }
        }

        let a_eff = v_tot.cbrt();
        let h_eff_invgyr = v_dot / (3.0 * v_tot);
        let adot_eff = a_eff * h_eff_invgyr;
        let addot_eff = (v_ddot - 6.0 * a_eff * adot_eff * adot_eff) / (3.0 * a_eff * a_eff);

        let q_decel = if h_eff_invgyr.abs() > 1e-20 {
            -(addot_eff / a_eff) / (h_eff_invgyr * h_eff_invgyr)
        } else {
            0.5
        };

        let om_m_eff = gm_const / (adot_eff * adot_eff * a_eff).max(1e-30);
        // From global Raychaudhuri: addot_eff / a_eff = -(1/2) H_eff^2 Om_m^D + Q_eff / 3
        // => Om_Q^D = -Q_eff / (6 H_eff^2) = 0.5 * (q_decel - 0.5 * om_m_eff)
        let om_q_eff = 0.5 * (q_decel - 0.5 * om_m_eff);
        let om_r_eff = 1.0 - om_m_eff - om_q_eff;

        // Multi-scale Hubble variance 6 * sum_A f_A (H_A - H_eff)^2 / (6 H_eff^2)
        let mut h_var = 0.0_f64;
        for (dom, tr) in domains.iter().zip(&trajs) {
            let w_true = dom.w_lagrangian * inv_w_sum;
            let w = if mode == VqzaMode::UnweightedPostCollapseBug && tr.collapsed_mask[i_t] {
                n_dom_inv
            } else {
                w_true
            };
            let a_d = tr.a[i_t];
            let f_a = (w * a_d * a_d * a_d) / v_tot;
            let h_a = if a_d > 1e-15 { tr.adot[i_t] / a_d } else { 0.0 };
            h_var += f_a * (h_a - h_eff_invgyr).powi(2);
        }
        let om_h_var_part = h_var / (h_eff_invgyr * h_eff_invgyr).max(1e-30);

        let om_q_uncoll_mean = if v_uncoll > 1e-20 {
            -(q_uncoll_v / v_uncoll) / (6.0 * h_eff_invgyr * h_eff_invgyr)
        } else {
            0.0
        };
        let om_r_uncoll_mean = if v_uncoll > 1e-20 {
            -(r_uncoll_v / v_uncoll) / (6.0 * h_eff_invgyr * h_eff_invgyr)
        } else {
            0.0
        };

        // Apparent dark-energy equation of state in a flat-FLRW fit with same Om_m(z):
        // q_eff = 0.5 + 1.5 * (1 - Om_m_eff) * w_eff  =>  w_eff = (2 q_eff - 1) / (3 (1 - Om_m_eff))
        let denom_w = 3.0 * (1.0 - om_m_eff);
        let w_eff_bare = if denom_w.abs() > 1e-4 {
            (2.0 * q_decel - 1.0) / denom_w
        } else {
            -1.0 / 3.0
        };

        epochs.push(VqzaEpoch {
            t_gyr: t,
            a_eds,
            h_eds_kmsmpc: h_eds_invgyr * KMS_PER_MPCGYR,
            a_eff,
            h_eff_kmsmpc: h_eff_invgyr * KMS_PER_MPCGYR,
            q_decel_eff: q_decel,
            om_m_eff,
            om_r_eff,
            om_q_eff,
            om_q_uncoll_mean,
            om_r_uncoll_mean,
            f_vir_mass: (m_vir / total_mass_factor).clamp(0.0, 1.0),
            f_void_eulerian: (v_void / v_tot).clamp(0.0, 1.0),
            f_void_fi: finite_infinity_void_fraction(om_m_eff),
            w_eff_bare,
            om_h_var_part,
        });
    }

    // For piecewise StableClustering, finite-domain collapse events create tiny point discontinuities
    // in a_eff(t); recompute adot_eff and q_decel via Savitzky-Golay / central derivative if needed.
    if matches!(
        mode,
        VqzaMode::StableClustering { .. }
            | VqzaMode::NoBackreaction
            | VqzaMode::UnweightedPostCollapseBug
    ) && n_t >= 5
    {
        for i_t in 1..(n_t - 1) {
            let dt1 = epochs[i_t].t_gyr - epochs[i_t - 1].t_gyr;
            let dt2 = epochs[i_t + 1].t_gyr - epochs[i_t - 1].t_gyr;
            let adot_c = (epochs[i_t + 1].a_eff - epochs[i_t - 1].a_eff) / dt2;
            let addot_c = (epochs[i_t + 1].a_eff - 2.0 * epochs[i_t].a_eff + epochs[i_t - 1].a_eff)
                / (dt1 * dt1).max(1e-30);
            let h_invgyr = adot_c / epochs[i_t].a_eff;
            epochs[i_t].h_eff_kmsmpc = h_invgyr * KMS_PER_MPCGYR;
            epochs[i_t].q_decel_eff =
                -(addot_c / epochs[i_t].a_eff) / (h_invgyr * h_invgyr).max(1e-30);
            epochs[i_t].om_m_eff =
                gm_const / (adot_c * adot_c * epochs[i_t].a_eff).max(1e-30);
            epochs[i_t].om_q_eff = 0.5 * (epochs[i_t].q_decel_eff - 0.5 * epochs[i_t].om_m_eff);
            epochs[i_t].om_r_eff = 1.0 - epochs[i_t].om_m_eff - epochs[i_t].om_q_eff;
            epochs[i_t].f_void_fi = finite_infinity_void_fraction(epochs[i_t].om_m_eff);
        }
    }

    NativeVqzaHistory {
        mode,
        a_init,
        h1_bg_kmsmpc,
        t_init_gyr: t_init,
        t_max_gyr: t_max,
        epochs,
    }
}
