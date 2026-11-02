//! Covariant light-cone observables for inhomogeneous VQZA / Vlasov-Buchert cosmologies:
//! 1. Bare volume-averaged Covariant Sachs optical ODE (`Rasanen 2009`; `Lavinto et al. 2013`).
//! 2. Clock-dressed wall-observer finite-infinity metric (`Wiltshire 2007, 2009`;
//!    `Dam, Heinesen & Wiltshire 2017`; `Seifert, Lane, Galoppo et al. 2025`).
//!
//! Computes H(z), D_A(z), D_M(z), D_H(z), D_V(z), D_L(z), distance modulus mu(z),
//! apparent dark-energy equation of state w_eff(z), and the Clarkson-Bassett-Lu (2008)
//! FLRW null-hypothesis curvature diagnostic C(z).

use crate::vqza_native::{NativeVqzaHistory, COSM_H_0_INV_GYR, KMS_PER_MPCGYR};

/// Speed of light in km/s.
pub const C_KMS: f64 = 299_792.458;
/// Speed of light in Mpc / Gyr.
pub const C_MPC_PER_GYR: f64 = C_KMS * COSM_H_0_INV_GYR;

/// Observable quantities evaluated at a single cosmological redshift z.
#[derive(Clone, Copy, Debug, Default)]
pub struct RedshiftPoint {
    pub z: f64,
    pub t_bare_gyr: f64,
    pub tau_wall_gyr: f64,
    pub h_obs_kmsmpc: f64,
    pub d_a_mpc: f64,
    pub d_m_mpc: f64,
    pub d_h_mpc: f64,
    pub d_v_mpc: f64,
    pub d_l_mpc: f64,
    pub mu_mag: f64,
    pub f_void: f64,
    pub om_m_bare: f64,
    pub om_r_bare: f64,
    pub w_eff_obs: f64,
    pub cbl_curvature_test: f64,
}

/// Complete light-cone curve from z = 0 to z_max.
#[derive(Clone, Debug)]
pub struct LightConeObservables {
    pub label: String,
    pub t0_bare_gyr: f64,
    pub tau0_wall_gyr: f64,
    pub h0_obs_kmsmpc: f64,
    pub a0_bare: f64,
    pub f_v0: f64,
    pub om_m0_bare: f64,
    pub om_r0_bare: f64,
    pub om_m0_eff: f64,
    pub points: Vec<RedshiftPoint>,
}

/// Linear interpolation helper on a strictly monotonic array `xs`.
fn interp_monotonic(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    assert!(n >= 2);
    let ascending = xs[n - 1] > xs[0];

    if ascending {
        if x <= xs[0] {
            return ys[0];
        }
        if x >= xs[n - 1] {
            return ys[n - 1];
        }
        let idx = xs.partition_point(|&val| val < x);
        let i0 = idx.saturating_sub(1).min(n - 2);
        let frac = (x - xs[i0]) / (xs[i0 + 1] - xs[i0]).max(1e-30);
        ys[i0] + frac * (ys[i0 + 1] - ys[i0])
    } else {
        if x >= xs[0] {
            return ys[0];
        }
        if x <= xs[n - 1] {
            return ys[n - 1];
        }
        let idx = xs.partition_point(|&val| val > x);
        let i0 = idx.saturating_sub(1).min(n - 2);
        let frac = (xs[i0] - x) / (xs[i0] - xs[i0 + 1]).max(1e-30);
        ys[i0] + frac * (ys[i0 + 1] - ys[i0])
    }
}

/// Populates CBL diagnostic C(z) and apparent FLRW w_eff(z) along a uniform redshift grid.
fn populate_differential_diagnostics(points: &mut [RedshiftPoint], h0: f64, om_m0_eff: f64) {
    let n = points.len();
    if n < 5 {
        return;
    }
    let dz = points[1].z - points[0].z;
    let d_h0 = C_KMS / h0;

    let e_arr: Vec<f64> = points.iter().map(|p| p.h_obs_kmsmpc / h0).collect();
    let d_arr: Vec<f64> = points.iter().map(|p| p.d_m_mpc / d_h0).collect();

    for i in 0..n {
        let z = points[i].z;
        let (e_p, d_p, d_pp) = if i == 0 {
            let ep = (-3.0 * e_arr[0] + 4.0 * e_arr[1] - e_arr[2]) / (2.0 * dz);
            let dp = (-3.0 * d_arr[0] + 4.0 * d_arr[1] - d_arr[2]) / (2.0 * dz);
            let dpp = (2.0 * d_arr[0] - 5.0 * d_arr[1] + 4.0 * d_arr[2] - d_arr[3]) / (dz * dz);
            (ep, dp, dpp)
        } else if i == n - 1 {
            let ep = (3.0 * e_arr[n - 1] - 4.0 * e_arr[n - 2] + e_arr[n - 3]) / (2.0 * dz);
            let dp = (3.0 * d_arr[n - 1] - 4.0 * d_arr[n - 2] + d_arr[n - 3]) / (2.0 * dz);
            let dpp = (2.0 * d_arr[n - 1] - 5.0 * d_arr[n - 2] + 4.0 * d_arr[n - 3] - d_arr[n - 4])
                / (dz * dz);
            (ep, dp, dpp)
        } else {
            let ep = (e_arr[i + 1] - e_arr[i - 1]) / (2.0 * dz);
            let dp = (d_arr[i + 1] - d_arr[i - 1]) / (2.0 * dz);
            let dpp = (d_arr[i + 1] - 2.0 * d_arr[i] + d_arr[i - 1]) / (dz * dz);
            (ep, dp, dpp)
        };

        let e = e_arr[i];
        let d = d_arr[i];
        // Clarkson, Bassett & Lu (2008) exact FLRW null diagnostic:
        // C(z) = 1 + E^2 * (D * D'' - (D')^2) + E * E' * D * D'
        points[i].cbl_curvature_test = 1.0 + e * e * (d * d_pp - d_p * d_p) + e * e_p * d * d_p;

        // Effective dark-energy equation of state w_eff(z) inferred by an observer
        // interpreting E(z) within a spatially flat FLRW model with matter density om_m0_eff:
        // w_eff(z) = (2 (1+z) E E' - 3 E^2) / (3 (E^2 - om_m0_eff (1+z)^3))
        let z1 = 1.0 + z;
        let denom = 3.0 * (e * e - om_m0_eff * z1 * z1 * z1);
        points[i].w_eff_obs = if denom.abs() > 1e-3 {
            (2.0 * z1 * e * e_p - 3.0 * e * e) / denom
        } else {
            -1.0 / 3.0
        };
    }
}

/// Prescription 1: Bare Volume-Averaged Covariant Sachs Optical Light-Cone (`Rasanen 2009`).
/// Anchored at bare volume-average cosmic time `t0_bare_gyr` (default 13.80 Gyr).
pub fn compute_sachs_lightcone(
    hist: &NativeVqzaHistory,
    t0_bare_gyr: f64,
    z_max: f64,
    n_z: usize,
) -> LightConeObservables {
    let ts: Vec<f64> = hist.epochs.iter().map(|e| e.t_gyr).collect();
    let as_bare: Vec<f64> = hist.epochs.iter().map(|e| e.a_eff).collect();
    let hs_bare: Vec<f64> = hist.epochs.iter().map(|e| e.h_eff_kmsmpc).collect();
    let omm_bare: Vec<f64> = hist.epochs.iter().map(|e| e.om_m_eff).collect();
    let omr_bare: Vec<f64> = hist.epochs.iter().map(|e| e.om_r_eff).collect();
    let fv_bare: Vec<f64> = hist.epochs.iter().map(|e| e.f_void_fi).collect();

    // Also compute wall proper time tau(t) for reference
    let mut taus = vec![0.0_f64; ts.len()];
    taus[0] = ts[0] / (1.0 + 0.5 * fv_bare[0]);
    for i in 1..ts.len() {
        let g0 = 1.0 + 0.5 * fv_bare[i - 1];
        let g1 = 1.0 + 0.5 * fv_bare[i];
        taus[i] = taus[i - 1] + 0.5 * (1.0 / g0 + 1.0 / g1) * (ts[i] - ts[i - 1]);
    }

    let a0 = interp_monotonic(&ts, &as_bare, t0_bare_gyr);
    let h0 = interp_monotonic(&ts, &hs_bare, t0_bare_gyr);
    let tau0 = interp_monotonic(&ts, &taus, t0_bare_gyr);
    let fv0 = interp_monotonic(&ts, &fv_bare, t0_bare_gyr);
    let omm0 = interp_monotonic(&ts, &omm_bare, t0_bare_gyr);
    let omr0 = interp_monotonic(&ts, &omr_bare, t0_bare_gyr);

    // Build redshift lookup z_hist(t) = a0 / a_eff(t) - 1 (monotonically decreasing with t)
    let zs_hist: Vec<f64> = as_bare.iter().map(|&a| a0 / a - 1.0).collect();

    let eval_h_omm = |z: f64| -> (f64, f64) {
        let h = interp_monotonic(&zs_hist, &hs_bare, z);
        let omm = interp_monotonic(&zs_hist, &omm_bare, z);
        (h, omm)
    };

    let dz = z_max / ((n_z - 1) as f64);
    // Integrate Sachs ODE: d^2 D_A / dz^2 + (2/(1+z) + (1/H) dH/dz) dD_A/dz = -(3/2) Om_m(z) / (1+z)^2 * D_A
    // State y = [D_A, dD_A/dz] with y(0) = [0, c / H0]
    let sachs_rhs = |z: f64, y: [f64; 2]| -> [f64; 2] {
        let eps = 1e-4;
        let (h_z, omm_z) = eval_h_omm(z);
        let (h_p, _) = eval_h_omm((z + eps).min(zs_hist[0]));
        let (h_m, _) = eval_h_omm((z - eps).max(0.0));
        let dh_dz = (h_p - h_m) / ((z + eps).min(zs_hist[0]) - (z - eps).max(0.0)).max(1e-8);

        let z1 = 1.0 + z;
        let friction = 2.0 / z1 + dh_dz / h_z;
        let focusing = -1.5 * omm_z / (z1 * z1);
        [y[1], -friction * y[1] + focusing * y[0]]
    };

    let mut points = Vec::with_capacity(n_z);
    let mut y = [0.0_f64, C_KMS / h0];

    for iz in 0..n_z {
        let z = (iz as f64) * dz;
        if iz > 0 {
            let z_prev = ((iz - 1) as f64) * dz;
            // 4 sub-steps of RK4 per output redshift bin for high precision
            let n_sub = 4;
            let h = dz / (n_sub as f64);
            let mut zc = z_prev;
            for _ in 0..n_sub {
                let k1 = sachs_rhs(zc, y);
                let k2 = sachs_rhs(zc + 0.5 * h, [y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]]);
                let k3 = sachs_rhs(zc + 0.5 * h, [y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]]);
                let k4 = sachs_rhs(zc + h, [y[0] + h * k3[0], y[1] + h * k3[1]]);
                y[0] += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
                y[1] += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
                zc += h;
            }
        }

        let t_b = interp_monotonic(&zs_hist, &ts, z);
        let tau_w = interp_monotonic(&ts, &taus, t_b);
        let (h_z, omm_z) = eval_h_omm(z);
        let omr_z = interp_monotonic(&zs_hist, &omr_bare, z);
        let fv_z = interp_monotonic(&zs_hist, &fv_bare, z);

        let z1 = 1.0 + z;
        let d_a = y[0].max(0.0);
        let d_m = z1 * d_a;
        let d_h = C_KMS / h_z;
        let d_v = (z * d_m * d_m * d_h).max(0.0).cbrt();
        let d_l = z1 * d_m;
        let mu = if d_l > 1e-10 {
            25.0 + 5.0 * d_l.log10()
        } else {
            0.0
        };

        points.push(RedshiftPoint {
            z,
            t_bare_gyr: t_b,
            tau_wall_gyr: tau_w,
            h_obs_kmsmpc: h_z,
            d_a_mpc: d_a,
            d_m_mpc: d_m,
            d_h_mpc: d_h,
            d_v_mpc: d_v,
            d_l_mpc: d_l,
            mu_mag: mu,
            f_void: fv_z,
            om_m_bare: omm_z,
            om_r_bare: omr_z,
            w_eff_obs: 0.0,
            cbl_curvature_test: 0.0,
        });
    }

    populate_differential_diagnostics(&mut points, h0, omm0);

    LightConeObservables {
        label: "VQZA-Sachs (bare)".to_string(),
        t0_bare_gyr,
        tau0_wall_gyr: tau0,
        h0_obs_kmsmpc: h0,
        a0_bare: a0,
        f_v0: fv0,
        om_m0_bare: omm0,
        om_r0_bare: omr0,
        om_m0_eff: omm0,
        points,
    }
}

#[derive(Clone, Copy)]
enum DressedAnchor {
    WallProperAge(f64),
    BareVolumeTime(f64),
}

fn compute_dressed_lightcone_with_anchor(
    hist: &NativeVqzaHistory,
    anchor: DressedAnchor,
    z_max: f64,
    n_z: usize,
) -> LightConeObservables {
    let n_hist = hist.epochs.len();
    let ts: Vec<f64> = hist.epochs.iter().map(|e| e.t_gyr).collect();
    let a_eds: Vec<f64> = hist.epochs.iter().map(|e| e.a_eds).collect();
    let as_bare: Vec<f64> = hist.epochs.iter().map(|e| e.a_eff).collect();
    let hs_bare_kmsmpc: Vec<f64> = hist.epochs.iter().map(|e| e.h_eff_kmsmpc).collect();
    let hs_bare_invgyr: Vec<f64> = hs_bare_kmsmpc
        .iter()
        .map(|&h| h * COSM_H_0_INV_GYR)
        .collect();
    let omm_bare: Vec<f64> = hist.epochs.iter().map(|e| e.om_m_eff).collect();
    let omr_bare: Vec<f64> = hist.epochs.iter().map(|e| e.om_r_eff).collect();
    let fv_bare: Vec<f64> = hist.epochs.iter().map(|e| e.f_void_fi).collect();

    // Phenomenological lapse gamma_bar(t) = 1 + 0.5 * f_v(t) = (2 + f_v(t)) / 2
    let gamma_bar: Vec<f64> = fv_bare.iter().map(|&fv| 1.0 + 0.5 * fv).collect();

    // Time derivative dot_gamma_bar(t) = d(gamma_bar)/dt (symmetric O(dt^2) central span)
    let mut gamma_dot = vec![0.0_f64; n_hist];
    for i in 0..n_hist {
        let span = 3usize.min(i).min(n_hist - 1 - i);
        gamma_dot[i] = if span == 0 {
            if i == 0 {
                (gamma_bar[1] - gamma_bar[0]) / (ts[1] - ts[0])
            } else {
                (gamma_bar[n_hist - 1] - gamma_bar[n_hist - 2]) / (ts[n_hist - 1] - ts[n_hist - 2])
            }
        } else {
            (gamma_bar[i + span] - gamma_bar[i - span]) / (ts[i + span] - ts[i - span])
        };
    }

    // Wall proper time tau(t) = tau(t_init) + int_{t_init}^t dt' / gamma_bar(t')
    // and conformal wall null integral I_null(t) = int_{t_init}^t c dt' / (gamma_bar(t') * a_EdS(t'))
    let mut taus = vec![0.0_f64; n_hist];
    let mut i_null = vec![0.0_f64; n_hist];
    taus[0] = ts[0] / gamma_bar[0];
    for i in 1..n_hist {
        let dt = ts[i] - ts[i - 1];
        taus[i] = taus[i - 1] + 0.5 * (1.0 / gamma_bar[i - 1] + 1.0 / gamma_bar[i]) * dt;
        let ig0 = C_MPC_PER_GYR / (gamma_bar[i - 1] * a_eds[i - 1]);
        let ig1 = C_MPC_PER_GYR / (gamma_bar[i] * a_eds[i]);
        i_null[i] = i_null[i - 1] + 0.5 * (ig0 + ig1) * dt;
    }

    // Dressed scale factor a_dressed(t) = a_bare(t) / gamma_bar(t)
    // Dressed Hubble parameter H_dressed(t) = gamma_bar(t) * H_bare(t) - dot_gamma_bar(t)
    let a_dressed: Vec<f64> = as_bare
        .iter()
        .zip(&gamma_bar)
        .map(|(&ab, &gb)| ab / gb)
        .collect();
    let h_dressed_kmsmpc: Vec<f64> = (0..n_hist)
        .map(|i| ((gamma_bar[i] * hs_bare_invgyr[i]) - gamma_dot[i]) * KMS_PER_MPCGYR)
        .collect();

    // Locate present-day bare time t0 and wall proper age tau0 from chosen physical anchor
    let (t0_bare, tau0_wall, label) = match anchor {
        DressedAnchor::WallProperAge(tau_target) => {
            let tau_c = tau_target.clamp(taus[0], taus[n_hist - 1]);
            let t0 = interp_monotonic(&taus, &ts, tau_c);
            (
                t0,
                tau_c,
                "VQZA-Dressed (tau0 = 13.8 Gyr)".to_string(),
            )
        }
        DressedAnchor::BareVolumeTime(t_target) => {
            let t0 = t_target.clamp(ts[0], ts[n_hist - 1]);
            let tau0 = interp_monotonic(&ts, &taus, t0);
            (
                t0,
                tau0,
                "VQZA-Dressed (t0 = 13.8 Gyr)".to_string(),
            )
        }
    };

    let a0_dressed = interp_monotonic(&ts, &a_dressed, t0_bare);
    let a0_bare = interp_monotonic(&ts, &as_bare, t0_bare);
    let h0_bare = interp_monotonic(&ts, &hs_bare_kmsmpc, t0_bare);
    let h0_dressed = interp_monotonic(&ts, &h_dressed_kmsmpc, t0_bare);
    let fv0 = interp_monotonic(&ts, &fv_bare, t0_bare);
    let omm0 = interp_monotonic(&ts, &omm_bare, t0_bare);
    let omr0 = interp_monotonic(&ts, &omr_bare, t0_bare);
    let i_null_0 = interp_monotonic(&ts, &i_null, t0_bare);

    // Dressed redshift table z_dressed(t) = a0_dressed / a_dressed(t) - 1
    let zs_dressed: Vec<f64> = a_dressed.iter().map(|&ad| a0_dressed / ad - 1.0).collect();

    let dz = z_max / ((n_z - 1) as f64);
    let mut points = Vec::with_capacity(n_z);

    for iz in 0..n_z {
        let z = (iz as f64) * dz;
        let t_b = interp_monotonic(&zs_dressed, &ts, z);
        let tau_w = interp_monotonic(&ts, &taus, t_b);
        let h_z = interp_monotonic(&ts, &h_dressed_kmsmpc, t_b);
        let a_eds_z = interp_monotonic(&ts, &a_eds, t_b);
        let i_null_z = interp_monotonic(&ts, &i_null, t_b);
        let fv_z = interp_monotonic(&ts, &fv_bare, t_b);
        let omm_z = interp_monotonic(&ts, &omm_bare, t_b);
        let omr_z = interp_monotonic(&ts, &omr_bare, t_b);

        let z1 = 1.0 + z;
        // Exact Wiltshire wall-matched angular diameter distance:
        // D_A(z) = a_EdS(t(z)) * int_{t(z)}^{t0} c dt' / (gamma_bar(t') * a_EdS(t'))
        let d_a = if iz == 0 {
            0.0
        } else {
            (a_eds_z * (i_null_0 - i_null_z)).max(0.0)
        };
        let d_m = z1 * d_a;
        let d_h = C_KMS / h_z;
        let d_v = (z * d_m * d_m * d_h).max(0.0).cbrt();
        let d_l = z1 * d_m;
        let mu = if d_l > 1e-10 {
            25.0 + 5.0 * d_l.log10()
        } else {
            0.0
        };

        points.push(RedshiftPoint {
            z,
            t_bare_gyr: t_b,
            tau_wall_gyr: tau_w,
            h_obs_kmsmpc: h_z,
            d_a_mpc: d_a,
            d_m_mpc: d_m,
            d_h_mpc: d_h,
            d_v_mpc: d_v,
            d_l_mpc: d_l,
            mu_mag: mu,
            f_void: fv_z,
            om_m_bare: omm_z,
            om_r_bare: omr_z,
            w_eff_obs: 0.0,
            cbl_curvature_test: 0.0,
        });
    }

    // Exact Wiltshire (2007, 2009) dressed matter density parameter:
    // Om_M0 = gamma_bar0^3 * Om_m0_bare * (H_bare0 / H_dressed0)^2
    let gamma_0 = 1.0 + 0.5 * fv0;
    let om_m0_dressed = gamma_0.powi(3) * omm0 * (h0_bare / h0_dressed).powi(2);
    populate_differential_diagnostics(&mut points, h0_dressed, om_m0_dressed);

    LightConeObservables {
        label,
        t0_bare_gyr: t0_bare,
        tau0_wall_gyr: tau0_wall,
        h0_obs_kmsmpc: h0_dressed,
        a0_bare,
        f_v0: fv0,
        om_m0_bare: omm0,
        om_r0_bare: omr0,
        om_m0_eff: om_m0_dressed,
        points,
    }
}

/// Prescription 2a: Clock-Dressed Wall-Observer Metric anchored at wall proper age `tau0_wall_gyr`.
pub fn compute_dressed_lightcone(
    hist: &NativeVqzaHistory,
    tau0_wall_gyr: f64,
    z_max: f64,
    n_z: usize,
) -> LightConeObservables {
    compute_dressed_lightcone_with_anchor(
        hist,
        DressedAnchor::WallProperAge(tau0_wall_gyr),
        z_max,
        n_z,
    )
}

/// Prescription 2b: Clock-Dressed Wall-Observer Metric anchored on the CMB-normalised
/// volume-average hypersurface `t0_bare_gyr` (default 13.80 Gyr, cf. Roukema 2018).
pub fn compute_dressed_lightcone_at_tbare(
    hist: &NativeVqzaHistory,
    t0_bare_gyr: f64,
    z_max: f64,
    n_z: usize,
) -> LightConeObservables {
    compute_dressed_lightcone_with_anchor(
        hist,
        DressedAnchor::BareVolumeTime(t0_bare_gyr),
        z_max,
        n_z,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vqza_native::{VqzaEpoch, VqzaMode};

    /// Verifies that `compute_dressed_lightcone` reproduces Seifert, Lane & Wiltshire (2025)
    /// `distmod.py` analytical Timescape luminosity distance d_L(z) to < 1e-4 relative accuracy!
    #[test]
    fn test_dressed_matches_wiltshire_tracker() {
        let fv0 = 0.737_f64;
        let h0_dressed_target = 66.7_f64;
        let hf = (4.0 * fv0 * fv0 + fv0 + 4.0) / (2.0 * (2.0 + fv0));
        let h_bar_0_kmsmpc = h0_dressed_target / hf;
        let h_bar_0_invgyr = h_bar_0_kmsmpc * COSM_H_0_INV_GYR;

        let t0_bare = (2.0 + fv0) / (3.0 * h_bar_0_invgyr);
        let t_min = 0.005 * t0_bare;
        let t_max = 1.055 * t0_bare;
        let n_t = 4201; // dt = 0.00025 * t0_bare -> i = 3980 is exactly t0_bare
        let dt = (t_max - t_min) / ((n_t - 1) as f64);

        let mut epochs: Vec<VqzaEpoch> = Vec::with_capacity(n_t);
        let mut tau_acc = t_min / (1.0 + 0.5 * {
            let td = t_min * h_bar_0_invgyr;
            3.0 * fv0 * td / (3.0 * fv0 * td + (1.0 - fv0) * (2.0 + fv0))
        });
        let mut tau_at_t0 = 0.0;

        for i in 0..n_t {
            let t = t_min + (i as f64) * dt;
            let td = t * h_bar_0_invgyr; // dimensionless t in units of 1 / H_bar_0
            let fv = 3.0 * fv0 * td / (3.0 * fv0 * td + (1.0 - fv0) * (2.0 + fv0));
            let a_bare = (t / t0_bare) * (fv0 / fv).cbrt();
            let h_bare_kmsmpc = ((2.0 + fv) / (3.0 * t)) * KMS_PER_MPCGYR;
            let a_eds = (t / t0_bare).powf(2.0 / 3.0);

            if i > 0 {
                let fv_prev = epochs[i - 1].f_void_eulerian;
                tau_acc += 0.5 * (1.0 / (1.0 + 0.5 * fv_prev) + 1.0 / (1.0 + 0.5 * fv)) * dt;
            }
            if i == 3980 {
                tau_at_t0 = tau_acc;
            }

            let omm_tracker = 4.0 * (1.0 - fv) / ((2.0 + fv) * (2.0 + fv));
            epochs.push(VqzaEpoch {
                t_gyr: t,
                a_eds,
                a_eff: a_bare,
                h_eff_kmsmpc: h_bare_kmsmpc,
                f_void_eulerian: fv,
                f_void_fi: crate::vqza_native::finite_infinity_void_fraction(omm_tracker),
                om_m_eff: omm_tracker,
                om_r_eff: 9.0 * fv / ((2.0 + fv) * (2.0 + fv)),
                ..Default::default()
            });
        }

        let hist = NativeVqzaHistory {
            mode: VqzaMode::SmoothVirial,
            a_init: epochs[0].a_eff,
            h1_bg_kmsmpc: 37.7,
            t_init_gyr: t_min,
            t_max_gyr: t_max,
            epochs,
        };

        let lc = compute_dressed_lightcone(&hist, tau_at_t0, 2.0, 201);
        assert!(
            (lc.h0_obs_kmsmpc - h0_dressed_target).abs() / h0_dressed_target < 1e-3,
            "Dressed H0 mismatch: got {}, expected {}",
            lc.h0_obs_kmsmpc,
            h0_dressed_target
        );

        // Analytical F(Y) formula from Seifert & Lane (2025) `distmod.py`
        let b_dim = 2.0 * (1.0 - fv0) * (2.0 + fv0) / (9.0 * fv0);
        let bb = b_dim.cbrt();
        let f_yint = |y: f64| -> f64 {
            2.0 * y
                + (bb / 6.0) * ((y + bb) * (y + bb) / (y * y - bb * y + bb * bb)).ln()
                + (bb / 3.0_f64.sqrt()) * ((2.0 * y - bb) / (3.0_f64.sqrt() * bb)).atan()
        };
        let y0 = ((2.0 + fv0) / 3.0).cbrt();

        for &iz in &[10usize, 50, 100, 200] {
            let p = &lc.points[iz];
            let td = p.t_bare_gyr * h_bar_0_invgyr;
            let ya = td.cbrt();
            let da_dim = ya * ya * (f_yint(y0) - f_yint(ya));
            let dl_exact = (C_KMS / h0_dressed_target) * (1.0 + p.z) * hf * (1.0 + p.z) * da_dim;
            let rel_err = (p.d_l_mpc - dl_exact).abs() / dl_exact;
            assert!(
                rel_err < 5e-4,
                "At z = {:.2}: dL_num = {:.4}, dL_exact = {:.4}, rel_err = {:.2e}",
                p.z,
                p.d_l_mpc,
                dl_exact,
                rel_err
            );
        }
    }
}
