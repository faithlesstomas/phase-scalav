//! Principled Local 3-Ricci Curvature Coupling via Buchert & Carfora (2008) Constraints.
//!
//! Implements Stage 9 of the `phase-scalav` physics roadmap in three verifiable tiers:
//!
//! - **Tier 1 (Task 9.1)**: Nonlinear Lichnerowicz / GR Hamiltonian constraint solver on the
//!   conformally flat periodic 3-torus metric $g_{ij}(t, \mathbf{x}) = a_{\mathcal{D}}^2(t)\,\psi^4(t, \mathbf{x})\,\delta_{ij}$:
//!   $$\nabla^2 \psi = -\frac{\psi^5}{8}\frac{a_{\mathcal{D}}^2}{c^2}\left(16\pi G \rho_{\mathrm{eff}} - \frac{2}{3}\theta^2 + 2\sigma^2\right)$$
//!   solved via FFT-preconditioned Newton–GMRES reusing `PoissonSolver3D`, yielding both the
//!   conformal volume element $\sqrt{\det g_{ij}}/a_{\mathcal{D}}^3 = \psi^6(\mathbf{x})$ and the
//!   local 3-Ricci scalar $\mathcal{R}(\mathbf{x}) = -8 c^2 a_{\mathcal{D}}^{-2}\psi^{-5}\nabla^2\psi$
//!   (in $\mathrm{Gyr}^{-2}$ matching Buchert's Hamiltonian constraint).
//!
//! - **Tier 2 (Tasks 9.3–9.4)**: Analytic conformal 3-Ricci tensor $R_{ij}[\psi]$ and matrix-free
//!   spectrally preconditioned Conjugate Gradient (PCG) solver for the Buchert & Carfora (2008,
//!   Eqs. 47–48) elliptic Codazzi momentum-constraint operator governing longitudinal shear:
//!   $$\Delta^a{}_b w^b \equiv \left(\Delta\delta^a{}_b + \frac{1}{3}\nabla^a\nabla_b + R^a{}_b[\psi]\right) w^b = \frac{2}{3}\nabla_b\theta - \frac{8\pi G}{c^2} J_b,$$
//!   coupled with the Lichnerowicz Hamiltonian constraint in a self-consistent $(\psi, \mathbf{w})$
//!   fixed-point loop (residual $< 10^{-8}$), plus B&C08 curvature-bound and correlation-length
//!   diagnostics ($L_{\nabla\theta,\nabla\theta}$ vs. $L_{\delta H_{\mathcal{E}}}$).
//!
//! - **Tier 3 diagnostics (Task 9.5)**: Conformal gradient $\nabla\psi$ for conservative CFC
//!   geodesic Kick–Drift–Kick stepping in `src/integrator.rs` and discrete Buchert & Carfora
//!   (2002, 2003) volume-matching / Ricci-flow dressing diagnostics on domain boundaries.

use rayon::prelude::*;
use rustfft::num_complex::Complex64;
use std::f64::consts::PI;

use crate::poisson::{idx3d, GravityUnits, PoissonSolver3D};
use crate::vqza_native::KMS_PER_MPCGYR;

/// Speed of light in internal cosmological length/time units [Mpc / Gyr].
pub const C_MPC_PER_GYR: f64 = 299_792.458 / KMS_PER_MPCGYR;
/// Squared speed of light [(Mpc / Gyr)^2].
pub const C2_MPC2_PER_GYR2: f64 = C_MPC_PER_GYR * C_MPC_PER_GYR;

/// Selectable Buchert & Carfora (2008) local 3-Ricci curvature coupling tier (Stage 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvatureCouplingTier {
    /// Standard flat Euclidean T^3 TetPM (v0.10.2 baseline).
    None,
    /// Tier 1: Nonlinear Lichnerowicz Hamiltonian constraint + Riemannian psi^6 volume weighting.
    Tier1Riemannian,
    /// Tier 2: Tier 1 + analytic 3-Ricci tensor R_ij[psi] + coupled Codazzi shear solver.
    Tier2Codazzi,
    /// Tier 3: Tier 2 + conservative CFC geodesic Kick-Drift-Kick stepping & Ricci-flow diagnostics.
    Tier3CfcGeodesic,
}

impl Default for CurvatureCouplingTier {
    fn default() -> Self {
        Self::None
    }
}

impl CurvatureCouplingTier {
    #[inline]
    pub fn has_lichnerowicz(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub fn has_codazzi(self) -> bool {
        matches!(self, Self::Tier2Codazzi | Self::Tier3CfcGeodesic)
    }

    #[inline]
    pub fn has_cfc_geodesics(self) -> bool {
        matches!(self, Self::Tier3CfcGeodesic)
    }

    pub fn to_code(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Tier1Riemannian => 1,
            Self::Tier2Codazzi => 2,
            Self::Tier3CfcGeodesic => 3,
        }
    }

    pub fn from_code(code: u64) -> Self {
        match code {
            1 => Self::Tier1Riemannian,
            2 => Self::Tier2Codazzi,
            3 => Self::Tier3CfcGeodesic,
            _ => Self::None,
        }
    }
}

/// Hypersurface slicing convention for the GR Hamiltonian constraint source term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HamiltonianSlicing {
    /// Full Buchert & Carfora (2008) comoving/synchronous dust Hamiltonian source:
    /// `16*pi*G*rho - (2/3)*theta^2 + 2*sigma^2`.
    SynchronousComoving,
    /// Zero-shear conformal Newtonian / longitudinal gauge source (`16*pi*G*(rho - <rho>)`,
    /// matching Einstein Toolkit `FLRWSolver` weak-field conformal metric `psi = 1 - Phi/(2c^2)`).
    ConformalNewtonian,
}

impl Default for HamiltonianSlicing {
    fn default() -> Self {
        Self::SynchronousComoving
    }
}

/// Eulerian kinematic and momentum fields on the `N^3` mesh derived from the `TetPM` sheet.
#[derive(Clone, Debug)]
pub struct EulerianKinematicsMesh {
    /// Total expansion scalar `theta = 3*H_D + theta_pec` [Gyr^-1].
    pub theta_gyr1: Vec<f64>,
    /// Peculiar expansion scalar `theta_pec = (1/a_D^2) div(u)` [Gyr^-1].
    pub theta_pec_gyr1: Vec<f64>,
    /// Flat-space Eulerian shear invariant `sigma^2 = (1/2) sigma_ij sigma^ij` [Gyr^-2].
    pub sigma2_flat_gyr2: Vec<f64>,
    /// Flat-space Eulerian symmetric trace-free shear components `[sxx, sxy, sxz, syy, syz, szz]` [Gyr^-1].
    pub sigma_flat_components: [Vec<f64>; 6],
    /// Relativistic momentum-density source `-(8*pi*G / c^2) * J_b` [Mpc^-1 Gyr^-1] for b in {x, y, z}.
    pub momentum_source_8pig_j: [Vec<f64>; 3],
}

/// Result of solving the nonlinear Lichnerowicz / GR Hamiltonian constraint (Task 9.1).
#[derive(Clone, Debug)]
pub struct LichnerowiczSolution {
    /// Conformal factor `psi(x) = 1 + dpsi(x)` normalized to `<psi>_{T^3} = 1`.
    pub psi: Vec<f64>,
    /// Zero-mean conformal perturbation `dpsi(x) = psi(x) - 1` stored at full f64 precision
    /// (avoiding catastrophic cancellation with `1.0` in spectral Laplacian & gradient operators).
    pub dpsi: Vec<f64>,
    /// Riemannian 3-volume element `psi^6(x) = sqrt(det g_ij) / a_D^3`.
    pub psi6: Vec<f64>,
    /// Spectral Laplacian `nabla^2 psi` [Mpc^-2].
    pub lap_psi: Vec<f64>,
    /// Spectral gradient `(d_x psi, d_y psi, d_z psi)` [Mpc^-1].
    pub grad_psi: [Vec<f64>; 3],
    /// Geometric local 3-Ricci scalar `R_geom(x) = -8 a_D^-2 psi^-5 nabla^2 psi` [Mpc^-2].
    pub ricci_geom_mpc2: Vec<f64>,
    /// Cosmological local 3-Ricci scalar `R(x) = c^2 R_geom(x)` [Gyr^-2].
    pub ricci_gyr2: Vec<f64>,
    /// Absorbed `k = 0` periodic torus compatibility mean `<psi^5 S>_{T^3}` [Mpc^-2].
    pub absorbed_zero_mode: f64,
    /// Relative L2 PDE residual `||nabla^2 psi + psi^5 S - <psi^5 S>||_2 / (||S - <S>||_2 + 1e-30)`.
    pub relative_residual: f64,
    /// Number of outer Newton iterations performed.
    pub newton_iters: usize,
    /// Total number of forward/inverse FFT solve passes executed.
    pub fft_passes: usize,
}

/// Symmetric 3-Ricci tensor `R_ij[psi]` of the conformally flat 3-metric `g_ij = a_D^2 psi^4 delta_ij` (Task 9.3).
/// Components are stored in Voigt order `[R_xx, R_xy, R_xz, R_yy, R_yz, R_zz]` in units of `[Mpc^-2]`.
#[derive(Clone, Debug)]
pub struct ConformalRicciTensor {
    pub r_xx: Vec<f64>,
    pub r_xy: Vec<f64>,
    pub r_xz: Vec<f64>,
    pub r_yy: Vec<f64>,
    pub r_yz: Vec<f64>,
    pub r_zz: Vec<f64>,
    /// Maximum pointwise trace consistency error `max |g^{ij} R_ij - (-8 a^-2 psi^-5 nabla^2 psi)|` [Mpc^-2].
    pub max_trace_err_mpc2: f64,
}

/// Solution of the Buchert & Carfora (2008, Eqs. 47–48) elliptic Codazzi momentum-constraint equation (Task 9.4).
#[derive(Clone, Debug)]
pub struct CodazziShearSolution {
    /// Longitudinal shear vector potential `w^a = (w_x, w_y, w_z)` [Mpc Gyr^-1].
    pub w: [Vec<f64>; 3],
    /// Longitudinal shear tensor `(sigma^parallel)^a_b = (L_flat w)^a_b` in Voigt order `[xx, xy, xz, yy, yz, zz]` [Gyr^-1].
    pub sigma_long_components: [Vec<f64>; 6],
    /// Longitudinal Ricci-coupled shear invariant `sigma_long^2 = (1/2) sigma^parallel_ab sigma^parallel^ab` [Gyr^-2].
    pub sigma2_long_gyr2: Vec<f64>,
    /// Total Ricci-coupled shear invariant `sigma_total^2 = (1/2) (sigma^parallel_Codazzi + sigma^perp)^2` [Gyr^-2].
    pub sigma2_total_gyr2: Vec<f64>,
    /// Relative L2 residual of the Codazzi PDE `||Delta^a_b w^b - rhs_b||_2 / (||rhs||_2 + 1e-30)`.
    pub relative_residual: f64,
    /// Number of PCG iterations performed.
    pub pcg_iters: usize,
}

/// Buchert & Carfora (2008) curvature-bound, correlation-length, and volume-excess diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuchertCarforaDiagnostics {
    /// Global Riemannian volume excess `<psi^6>_{T^3} - 1`.
    pub mean_psi6_minus_1: f64,
    /// Maximum pointwise conformal volume distortion `max |psi^6 - 1|`.
    pub max_abs_psi6_minus_1: f64,
    /// Riemannian-weighted mean 3-Ricci scalar `<R>_{psi^6}` [Gyr^-2].
    pub mean_ricci_riem_gyr2: f64,
    /// RMS 3-Ricci scalar fluctuation `sqrt(<(R - <R>)^2>_{psi^6})` [Gyr^-2].
    pub rms_ricci_gyr2: f64,
    /// Expansion-gradient correlation length `L_{nabla theta, nabla theta} = sqrt(<theta_pec^2> / <|nabla theta|^2>)` [Mpc].
    pub l_grad_theta_mpc: f64,
    /// Local Hubble fluctuation correlation scale `L_{delta H_E} = sqrt(<delta H^2> / <|nabla delta H|^2>)` [Mpc].
    pub l_delta_h_mpc: f64,
    /// Shear correlation length `L_sigma` [Mpc].
    pub l_sigma_mpc: f64,
    /// Dimensionless Riemannian Hamiltonian closure residual on `T^3`:
    /// `|<R>_{psi^6} + (2/3)<theta^2>_{psi^6} - 2<sigma^2>_{psi^6} - 16*pi*G*<rho>_{psi^6}| / (6 H_D^2)`.
    pub hamiltonian_closure_residual: f64,
    /// Mean Codazzi Ricci-coupled shear invariant `<sigma_Codazzi^2>_{psi^6}` [Gyr^-2].
    pub mean_sigma2_codazzi_gyr2: f64,
    /// Mean shear shift `<sigma_Codazzi^2 - sigma_flat^2>_{psi^6}` [Gyr^-2].
    pub mean_delta_sigma2_gyr2: f64,
    /// Coupled Hamiltonian–Codazzi outer loop iterations and final residual.
    pub coupled_iters: usize,
    pub coupled_residual: f64,
}

/// Discrete Buchert & Carfora (2002, 2003) volume-matching / Ricci-flow dressing diagnostics (Task 9.5).
#[derive(Clone, Copy, Debug, Default)]
pub struct RicciFlowDressingDiagnostics {
    /// Global Riemannian-to-Euclidean volume dressing factor `nu_D = V_Riem(D) / V_Eucl(D)`.
    pub nu_global: f64,
    /// Mean volume dressing factor across underdense void domains (`delta < 0`).
    pub nu_voids: f64,
    /// Mean volume dressing factor across overdense domains (`delta >= 0`).
    pub nu_halos: f64,
    /// Bare matter density parameter `Omega_m^bare`.
    pub om_m_bare: f64,
    /// Ricci-flow volume-dressed matter density parameter `Omega_m^dressed = Omega_m^bare / nu_D`.
    pub om_m_dressed: f64,
    /// Curvature-dressing shift `Delta Omega_R^{BC} = Omega_m^bare * (1 - 1 / nu_D)`.
    pub delta_om_r_bc: f64,
    /// Geodesic-ball second-order Ricci volume excess `-(1/30) <R_geom> R_eff^2`.
    pub geodesic_ball_volume_excess: f64,
}

/// Complete live local curvature state cached on `TetPmSimulation` at the synchronized step.
#[derive(Clone, Debug)]
pub struct CurvatureFieldState {
    pub tier: CurvatureCouplingTier,
    pub slicing: HamiltonianSlicing,
    /// Conformal factor `psi(x)` (`N^3`).
    pub psi_grid: Vec<f64>,
    /// Conformal volume weight `psi^6(x)` (`N^3`).
    pub psi6_grid: Vec<f64>,
    /// Spectral gradient `(d_x psi, d_y psi, d_z psi)` (`3 x N^3`) for CFC geodesic stepping.
    pub grad_psi: [Vec<f64>; 3],
    /// Local 3-Ricci scalar `R(x)` [Gyr^-2] (`N^3`).
    pub ricci_gyr2_grid: Vec<f64>,
    /// Local Ricci-coupled shear invariant `sigma_Codazzi^2(x)` [Gyr^-2] (`N^3`, populated in Tier >= 2).
    pub codazzi_sigma2_grid: Vec<f64>,
    /// Pointwise Ricci-induced shear shift `sigma_Codazzi^2 - sigma_flat^2` [Gyr^-2] (`N^3`, populated in Tier >= 2).
    pub delta_sigma2_grid: Vec<f64>,
    /// Cached Codazzi longitudinal shift vector `w^a` (`3 x N^3`, populated in Tier >= 2) for cross-step warm starts.
    pub codazzi_w_grid: Option<[Vec<f64>; 3]>,
    /// Summary B&C08 diagnostics for the current step.
    pub diagnostics: BuchertCarforaDiagnostics,
    /// Discrete B&C02/03 Ricci-flow volume-matching diagnostics.
    pub dressing: RicciFlowDressingDiagnostics,
}

/// Projects out the exact 8-mode nullspace `(ix, iy, iz) in {0, N/2}^3` of the skew-adjoint
/// spectral Codazzi operator on periodic `T^3` in O(N^3) with zero FFTs.
///
/// For even `N`, the 8 Fourier modes in `{0, N/2}^3` span the exact space of functions constant
/// on each of the 8 parity sublattices `(ix & 1, iy & 1, iz & 1)`. Subtracting each sublattice
/// mean zeroes `k = 0` and all 7 Nyquist-corner modes to machine precision. For odd `N`, only
/// the `k = 0` global mean is subtracted.
fn project_out_codazzi_kernel(field: &mut [f64], n: usize) {
    let n_tot = n * n * n;
    debug_assert_eq!(field.len(), n_tot);
    if n % 2 == 1 {
        let mean = field.par_iter().sum::<f64>() / (n_tot as f64);
        field.par_iter_mut().for_each(|v| *v -= mean);
        return;
    }
    let plane = n * n;
    let sums: [f64; 8] = field
        .par_chunks_exact(plane)
        .enumerate()
        .map(|(ix, pl)| {
            let px = (ix & 1) << 2;
            let mut loc = [0.0_f64; 8];
            for iy in 0..n {
                let pxy = px | ((iy & 1) << 1);
                let row = iy * n;
                for iz in 0..n {
                    loc[pxy | (iz & 1)] += pl[row + iz];
                }
            }
            loc
        })
        .reduce(
            || [0.0_f64; 8],
            |mut a, b| {
                for m in 0..8 {
                    a[m] += b[m];
                }
                a
            },
        );
    let inv_sub = 8.0 / (n_tot as f64);
    let mut means = [0.0_f64; 8];
    for m in 0..8 {
        means[m] = sums[m] * inv_sub;
    }
    field
        .par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let px = (ix & 1) << 2;
            for iy in 0..n {
                let pxy = px | ((iy & 1) << 1);
                let row = iy * n;
                for iz in 0..n {
                    pl[row + iz] -= means[pxy | (iz & 1)];
                }
            }
        });
}

/// Computes `sum_i |grad f(x_i)|^2` using 4th-order periodic central finite differences (0 FFTs).
fn sum_grad_sq_fd4(field: &[f64], n: usize, dx: f64) -> f64 {
    if n < 5 {
        let inv_2dx = 0.5 / dx;
        let plane = n * n;
        return (0..n)
            .into_par_iter()
            .map(|ix| {
                let ixp = (ix + 1) % n;
                let ixm = (ix + n - 1) % n;
                let mut acc = 0.0_f64;
                for iy in 0..n {
                    let iyp = (iy + 1) % n;
                    let iym = (iy + n - 1) % n;
                    for iz in 0..n {
                        let izp = (iz + 1) % n;
                        let izm = (iz + n - 1) % n;
                        let gx = (field[ixp * plane + iy * n + iz] - field[ixm * plane + iy * n + iz]) * inv_2dx;
                        let gy = (field[ix * plane + iyp * n + iz] - field[ix * plane + iym * n + iz]) * inv_2dx;
                        let gz = (field[ix * plane + iy * n + izp] - field[ix * plane + iy * n + izm]) * inv_2dx;
                        acc += gx * gx + gy * gy + gz * gz;
                    }
                }
                acc
            })
            .sum();
    }
    let inv_12dx = 1.0 / (12.0 * dx);
    let plane = n * n;
    (0..n)
        .into_par_iter()
        .map(|ix| {
            let ixp1 = (ix + 1) % n;
            let ixp2 = (ix + 2) % n;
            let ixm1 = (ix + n - 1) % n;
            let ixm2 = (ix + n - 2) % n;
            let mut acc = 0.0_f64;
            for iy in 0..n {
                let iyp1 = (iy + 1) % n;
                let iyp2 = (iy + 2) % n;
                let iym1 = (iy + n - 1) % n;
                let iym2 = (iy + n - 2) % n;
                let base_x = ix * plane;
                let base_xy = base_x + iy * n;
                for iz in 0..n {
                    let izp1 = (iz + 1) % n;
                    let izp2 = (iz + 2) % n;
                    let izm1 = (iz + n - 1) % n;
                    let izm2 = (iz + n - 2) % n;
                    let off_yz = iy * n + iz;
                    let gx = (8.0 * (field[ixp1 * plane + off_yz] - field[ixm1 * plane + off_yz])
                        - (field[ixp2 * plane + off_yz] - field[ixm2 * plane + off_yz]))
                        * inv_12dx;
                    let gy = (8.0 * (field[base_x + iyp1 * n + iz] - field[base_x + iym1 * n + iz])
                        - (field[base_x + iyp2 * n + iz] - field[base_x + iym2 * n + iz]))
                        * inv_12dx;
                    let gz = (8.0 * (field[base_xy + izp1] - field[base_xy + izm1])
                        - (field[base_xy + izp2] - field[base_xy + izm2]))
                        * inv_12dx;
                    acc += gx * gx + gy * gy + gz * gz;
                }
            }
            acc
        })
        .sum()
}

/// Computes the 3D gradient using 4th-order periodic central finite differences (0 FFTs).
fn gradient_fd4(field: &[f64], n: usize, dx: f64) -> [Vec<f64>; 3] {
    let n_tot = n * n * n;
    let mut gx = vec![0.0_f64; n_tot];
    let mut gy = vec![0.0_f64; n_tot];
    let mut gz = vec![0.0_f64; n_tot];
    let plane = n * n;
    let inv_12dx = 1.0 / (12.0 * dx);
    let inv_2dx = 0.5 / dx;
    let use_fd4 = n >= 5;

    gx.par_chunks_exact_mut(plane)
        .zip(gy.par_chunks_exact_mut(plane))
        .zip(gz.par_chunks_exact_mut(plane))
        .enumerate()
        .for_each(|(ix, ((plx, ply), plz))| {
            let ixp1 = (ix + 1) % n;
            let ixm1 = (ix + n - 1) % n;
            let ixp2 = (ix + 2) % n;
            let ixm2 = (ix + n - 2) % n;
            let base_x = ix * plane;
            for iy in 0..n {
                let iyp1 = (iy + 1) % n;
                let iym1 = (iy + n - 1) % n;
                let iyp2 = (iy + 2) % n;
                let iym2 = (iy + n - 2) % n;
                let row = iy * n;
                let base_xy = base_x + row;
                for iz in 0..n {
                    let izp1 = (iz + 1) % n;
                    let izm1 = (iz + n - 1) % n;
                    let off_yz = row + iz;
                    if use_fd4 {
                        let izp2 = (iz + 2) % n;
                        let izm2 = (iz + n - 2) % n;
                        plx[off_yz] = (8.0 * (field[ixp1 * plane + off_yz] - field[ixm1 * plane + off_yz])
                            - (field[ixp2 * plane + off_yz] - field[ixm2 * plane + off_yz]))
                            * inv_12dx;
                        ply[off_yz] = (8.0 * (field[base_x + iyp1 * n + iz] - field[base_x + iym1 * n + iz])
                            - (field[base_x + iyp2 * n + iz] - field[base_x + iym2 * n + iz]))
                            * inv_12dx;
                        plz[off_yz] = (8.0 * (field[base_xy + izp1] - field[base_xy + izm1])
                            - (field[base_xy + izp2] - field[base_xy + izm2]))
                            * inv_12dx;
                    } else {
                        plx[off_yz] = (field[ixp1 * plane + off_yz] - field[ixm1 * plane + off_yz]) * inv_2dx;
                        ply[off_yz] = (field[base_x + iyp1 * n + iz] - field[base_x + iym1 * n + iz]) * inv_2dx;
                        plz[off_yz] = (field[base_xy + izp1] - field[base_xy + izm1]) * inv_2dx;
                    }
                }
            }
        });
    [gx, gy, gz]
}

#[inline]
fn wave_index(i: usize, n: usize) -> f64 {
    if i <= n / 2 {
        i as f64
    } else {
        i as f64 - n as f64
    }
}

/// Computes `16 * pi * G * rho(x) / a_d^3` in [Gyr^-2] matching `PoissonSolver3D::units`.
pub fn compute_16pi_g_rho_gyr2(
    rho: &[f64],
    a_d: f64,
    units: GravityUnits,
) -> (Vec<f64>, f64) {
    let n_tot = rho.len();
    let rho_mean = (rho.par_iter().sum::<f64>() / (n_tot.max(1) as f64)).max(1e-30);
    let a3 = a_d.max(1e-8).powi(3);
    let (prefac, normalize) = match units {
        GravityUnits::Cosmological {
            h0_inv_gyr,
            omega_m,
        } => (6.0 * h0_inv_gyr * h0_inv_gyr * omega_m / a3, true),
        GravityUnits::DirectFactor(four_pi_g) => (4.0 * four_pi_g / a3, false),
    };
    let inv_mean = 1.0 / rho_mean;
    let out: Vec<f64> = if normalize {
        rho.par_iter().map(|&r| prefac * (r * inv_mean)).collect()
    } else {
        rho.par_iter().map(|&r| prefac * r).collect()
    };
    (out, rho_mean)
}

/// Applies the spectral inverse Laplacian `(-k^2)^-1` (zeroing `k = 0`) to a real 3D field.
pub fn spectral_inverse_laplacian(
    poisson: &PoissonSolver3D,
    rhs: &[f64],
    use_discrete_greens: bool,
) -> Vec<f64> {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    assert_eq!(rhs.len(), n_tot);
    let mut buf: Vec<Complex64> = rhs.par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
    poisson.fft_3d_forward(&mut buf);

    let dk = 2.0 * PI / poisson.box_size;
    let dx = poisson.dx;
    let plane = n * n;
    buf.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = wave_index(ix, n) * dk;
            let sx = (0.5 * kx * dx).sin();
            for iy in 0..n {
                let ky = wave_index(iy, n) * dk;
                let sy = (0.5 * ky * dx).sin();
                let row = iy * n;
                for iz in 0..n {
                    if ix == 0 && iy == 0 && iz == 0 {
                        pl[row + iz] = Complex64::default();
                        continue;
                    }
                    let kz = wave_index(iz, n) * dk;
                    let k2 = if use_discrete_greens {
                        let sz = (0.5 * kz * dx).sin();
                        (4.0 / (dx * dx)) * (sx * sx + sy * sy + sz * sz)
                    } else {
                        kx * kx + ky * ky + kz * kz
                    };
                    pl[row + iz] = -pl[row + iz] / k2;
                }
            }
        });

    poisson.fft_3d_inverse(&mut buf);
    buf.into_par_iter().map(|c| c.re).collect()
}

/// Computes spectral Laplacian `nabla^2 f` of a real 3D periodic field.
pub fn spectral_laplacian(
    poisson: &PoissonSolver3D,
    field: &[f64],
    use_discrete_greens: bool,
) -> Vec<f64> {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    assert_eq!(field.len(), n_tot);
    let mut buf: Vec<Complex64> = field.par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
    poisson.fft_3d_forward(&mut buf);

    let dk = 2.0 * PI / poisson.box_size;
    let dx = poisson.dx;
    let plane = n * n;
    buf.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = wave_index(ix, n) * dk;
            let sx = (0.5 * kx * dx).sin();
            for iy in 0..n {
                let ky = wave_index(iy, n) * dk;
                let sy = (0.5 * ky * dx).sin();
                let row = iy * n;
                for iz in 0..n {
                    let kz = wave_index(iz, n) * dk;
                    let k2 = if use_discrete_greens {
                        let sz = (0.5 * kz * dx).sin();
                        (4.0 / (dx * dx)) * (sx * sx + sy * sy + sz * sz)
                    } else {
                        kx * kx + ky * ky + kz * kz
                    };
                    pl[row + iz] *= -k2;
                }
            }
        });

    poisson.fft_3d_inverse(&mut buf);
    buf.into_par_iter().map(|c| c.re).collect()
}

/// Computes spectral gradient `(d_x f, d_y f, d_z f)` of a real 3D periodic field using
/// 1 forward + 2 packed real-pair inverse 3D FFTs (instead of 4 FFTs).
/// Zeroes the Nyquist plane (`k_i = N/2`) so first derivatives of real grids remain purely real
/// and skew-adjoint (`(i k_a)^dagger = -i k_a`).
pub fn spectral_gradient(poisson: &PoissonSolver3D, field: &[f64]) -> [Vec<f64>; 3] {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    assert_eq!(field.len(), n_tot);
    let mut f_hat: Vec<Complex64> = field.par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
    poisson.fft_3d_forward(&mut f_hat);

    let dk = 2.0 * PI / poisson.box_size;
    let half_n = n / 2;
    let k_1d: Vec<f64> = (0..n)
        .map(|i| {
            if n % 2 == 0 && i == half_n {
                0.0
            } else {
                wave_index(i, n) * dk
            }
        })
        .collect();
    let plane = n * n;

    // Pack d_x f + i * d_y f = (i*kx - ky) * f_hat -> (gx, gy)
    let mut work = vec![Complex64::default(); n_tot];
    work.par_chunks_exact_mut(plane)
        .zip(f_hat.par_chunks_exact(plane))
        .enumerate()
        .for_each(|(ix, (dst, src))| {
            let kx = k_1d[ix];
            for iy in 0..n {
                let factor = Complex64::new(-k_1d[iy], kx);
                let row = iy * n;
                for iz in 0..n {
                    dst[row + iz] = factor * src[row + iz];
                }
            }
        });
    let (gx, gy) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);
    drop(work);

    // Compute d_z f in-place inside f_hat
    let i_unit = Complex64::new(0.0, 1.0);
    f_hat.par_chunks_exact_mut(plane).for_each(|pl| {
        for iy in 0..n {
            let row = iy * n;
            for iz in 0..n {
                pl[row + iz] *= i_unit * k_1d[iz];
            }
        }
    });
    poisson.fft_3d_inverse(&mut f_hat);
    let gz: Vec<f64> = f_hat.into_par_iter().map(|c| c.re).collect();
    [gx, gy, gz]
}

/// Computes spectral gradient `(d_x f, d_y f, d_z f)` and 6 symmetric Hessian components
/// `[d_xx, d_xy, d_xz, d_yy, d_yz, d_zz]` from a single forward FFT of `field`.
pub fn spectral_gradient_and_hessian(
    poisson: &PoissonSolver3D,
    field: &[f64],
) -> ([Vec<f64>; 3], [Vec<f64>; 6]) {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    assert_eq!(field.len(), n_tot);
    let mut f_hat: Vec<Complex64> = field.par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
    poisson.fft_3d_forward(&mut f_hat);

    let dk = 2.0 * PI / poisson.box_size;
    let half_n = n / 2;
    let plane = n * n;
    let i_unit = Complex64::new(0.0, 1.0);
    let mut work = vec![Complex64::default(); n_tot];

    let k_1d: Vec<f64> = (0..n)
        .map(|i| {
            if n % 2 == 0 && i == half_n {
                0.0
            } else {
                wave_index(i, n) * dk
            }
        })
        .collect();
    let k_1d_raw: Vec<f64> = (0..n).map(|i| wave_index(i, n) * dk).collect();

    let mut grad = [Vec::new(), Vec::new(), Vec::new()];
    for axis in 0..3 {
        work.par_chunks_exact_mut(plane)
            .zip(f_hat.par_chunks_exact(plane))
            .enumerate()
            .for_each(|(ix, (dst, src))| {
                for iy in 0..n {
                    let row = iy * n;
                    for iz in 0..n {
                        let k_c = match axis {
                            0 => k_1d[ix],
                            1 => k_1d[iy],
                            _ => k_1d[iz],
                        };
                        dst[row + iz] = (i_unit * k_c) * src[row + iz];
                    }
                }
            });
        poisson.fft_3d_inverse(&mut work);
        grad[axis] = work.par_iter().map(|c| c.re).collect();
    }

    // Voigt pairs: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2)
    let pairs = [(0usize, 0usize), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    let mut hess = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    for (p_idx, &(a, b)) in pairs.iter().enumerate() {
        let diag = a == b;
        work.par_chunks_exact_mut(plane)
            .zip(f_hat.par_chunks_exact(plane))
            .enumerate()
            .for_each(|(ix, (dst, src))| {
                for iy in 0..n {
                    let row = iy * n;
                    for iz in 0..n {
                        let ka = if diag {
                            match a {
                                0 => k_1d_raw[ix],
                                1 => k_1d_raw[iy],
                                _ => k_1d_raw[iz],
                            }
                        } else {
                            match a {
                                0 => k_1d[ix],
                                1 => k_1d[iy],
                                _ => k_1d[iz],
                            }
                        };
                        let kb = if diag {
                            ka
                        } else {
                            match b {
                                0 => k_1d[ix],
                                1 => k_1d[iy],
                                _ => k_1d[iz],
                            }
                        };
                        dst[row + iz] = -(ka * kb) * src[row + iz];
                    }
                }
            });
        poisson.fft_3d_inverse(&mut work);
        hess[p_idx] = work.par_iter().map(|c| c.re).collect();
    }

    (grad, hess)
}

/// Deposits Eulerian velocity, expansion `theta`, flat shear `sigma_ij`, and relativistic
/// momentum source `-(8*pi*G / c^2) J_b` onto the `N^3` grid from `TetPM` particles.
pub fn compute_eulerian_kinematics_on_mesh(
    poisson: &PoissonSolver3D,
    pos: &[[f64; 3]],
    vel: &[[f64; 3]],
    rho_grid: &[f64],
    a_d: f64,
    h_d_inv_gyr: f64,
) -> EulerianKinematicsMesh {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    assert_eq!(rho_grid.len(), n_tot);
    assert_eq!(pos.len(), vel.len());

    let l = poisson.box_size;
    let inv_dx = (n as f64) / l;
    let a_safe = a_d.max(1e-8);
    let inv_a2 = 1.0 / (a_safe * a_safe);

    // 1. CIC deposit canonical supercomoving velocity u = a^2 dx/dt onto Eulerian grid
    let mut w_sum = vec![0.0_f64; n_tot];
    let mut ux_sum = vec![0.0_f64; n_tot];
    let mut uy_sum = vec![0.0_f64; n_tot];
    let mut uz_sum = vec![0.0_f64; n_tot];

    for (p, u) in pos.iter().zip(vel.iter()) {
        let fx = p[0].rem_euclid(l) * inv_dx;
        let fy = p[1].rem_euclid(l) * inv_dx;
        let fz = p[2].rem_euclid(l) * inv_dx;
        let ix0 = (fx.floor() as usize) % n;
        let iy0 = (fy.floor() as usize) % n;
        let iz0 = (fz.floor() as usize) % n;
        let ix1 = (ix0 + 1) % n;
        let iy1 = (iy0 + 1) % n;
        let iz1 = (iz0 + 1) % n;
        let tx = fx - fx.floor();
        let ty = fy - fy.floor();
        let tz = fz - fz.floor();

        let corners = [
            (idx3d(ix0, iy0, iz0, n), (1.0 - tx) * (1.0 - ty) * (1.0 - tz)),
            (idx3d(ix0, iy0, iz1, n), (1.0 - tx) * (1.0 - ty) * tz),
            (idx3d(ix0, iy1, iz0, n), (1.0 - tx) * ty * (1.0 - tz)),
            (idx3d(ix0, iy1, iz1, n), (1.0 - tx) * ty * tz),
            (idx3d(ix1, iy0, iz0, n), tx * (1.0 - ty) * (1.0 - tz)),
            (idx3d(ix1, iy0, iz1, n), tx * (1.0 - ty) * tz),
            (idx3d(ix1, iy1, iz0, n), tx * ty * (1.0 - tz)),
            (idx3d(ix1, iy1, iz1, n), tx * ty * tz),
        ];
        for (idx, w) in corners {
            w_sum[idx] += w;
            ux_sum[idx] += w * u[0];
            uy_sum[idx] += w * u[1];
            uz_sum[idx] += w * u[2];
        }
    }

    // Smoothly blend any sparse/empty deep-void cells with a Gaussian-filtered fallback using a
    // C^1 cubic Hermite ramp over w in [w_lo, w_hi] so velocity derivatives never suffer step
    // discontinuities or Gibbs ringing at empty-void boundaries, while dense cells (w >= w_hi)
    // remain exact without smoothing bias.
    let w_lo = 1e-4_f64;
    let w_hi = 0.15_f64;
    let has_sparse = w_sum.par_iter().any(|&w| w < w_hi);
    let (w_sm, ux_sm, uy_sm, uz_sm) = if has_sparse {
        let r_fill = 1.5 * poisson.dx;
        let (ws, uxs) = poisson.smooth_field_gaussian_pair(&w_sum, &ux_sum, r_fill);
        let (uys, uzs) = poisson.smooth_field_gaussian_pair(&uy_sum, &uz_sum, r_fill);
        (ws, uxs, uys, uzs)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    let mut ux_grid = vec![0.0_f64; n_tot];
    let mut uy_grid = vec![0.0_f64; n_tot];
    let mut uz_grid = vec![0.0_f64; n_tot];
    let inv_w_span = 1.0 / (w_hi - w_lo);
    ux_grid
        .par_iter_mut()
        .zip(uy_grid.par_iter_mut())
        .zip(uz_grid.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((ux_o, uy_o), uz_o))| {
            let w = w_sum[i];
            if w >= w_hi {
                let inv_w = 1.0 / w;
                *ux_o = ux_sum[i] * inv_w;
                *uy_o = uy_sum[i] * inv_w;
                *uz_o = uz_sum[i] * inv_w;
            } else if has_sparse {
                let (fx, fy, fz) = if w_sm[i] > 1e-12 {
                    let inv_ws = 1.0 / w_sm[i];
                    (ux_sm[i] * inv_ws, uy_sm[i] * inv_ws, uz_sm[i] * inv_ws)
                } else {
                    (0.0, 0.0, 0.0)
                };
                if w <= w_lo {
                    *ux_o = fx;
                    *uy_o = fy;
                    *uz_o = fz;
                } else {
                    let t = ((w - w_lo) * inv_w_span).clamp(0.0, 1.0);
                    let s = t * t * (3.0 - 2.0 * t);
                    let inv_w = 1.0 / w;
                    *ux_o = s * (ux_sum[i] * inv_w) + (1.0 - s) * fx;
                    *uy_o = s * (uy_sum[i] * inv_w) + (1.0 - s) * fy;
                    *uz_o = s * (uz_sum[i] * inv_w) + (1.0 - s) * fz;
                }
            }
        });
    drop(w_sum);
    drop(ux_sum);
    drop(uy_sum);
    drop(uz_sum);
    drop(w_sm);
    drop(ux_sm);
    drop(uy_sm);
    drop(uz_sm);

    // 2. Physical peculiar expansion theta_pec = (1/a_D^2) div(u) and symmetric trace-free
    //    shear tensor sigma_ij via real-pair packed 3D FFTs (2 fwd + 3 inv = 5 FFTs instead of 9,
    //    streaming through ONE reused Complex64 buffer to cut peak RAM 6x).
    let (ux_hat, uy_hat) = poisson.fft_3d_forward_real_pair(&ux_grid, &uy_grid);
    let mut uz_hat: Vec<Complex64> = uz_grid.par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
    poisson.fft_3d_forward(&mut uz_hat);

    let dk = 2.0 * PI / poisson.box_size;
    let half_n = n / 2;
    let k_1d: Vec<f64> = (0..n)
        .map(|i| {
            if n % 2 == 0 && i == half_n {
                0.0
            } else {
                wave_index(i, n) * dk
            }
        })
        .collect();
    let plane = n * n;
    let i_unit = Complex64::new(0.0, 1.0);
    let i_inv_a2 = Complex64::new(0.0, inv_a2);

    let mut work = vec![Complex64::default(); n_tot];

    // Pair 1: tp + i * sxx
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    let vxx = i_inv_a2 * (kx * ux_hat[idx]);
                    let vyy = i_inv_a2 * (ky * uy_hat[idx]);
                    let vzz = i_inv_a2 * (kz * uz_hat[idx]);
                    let tp = vxx + vyy + vzz;
                    let sxx = vxx - tp * (1.0 / 3.0);
                    pl[off] = tp + i_unit * sxx;
                }
            }
        });
    let (theta_pec_gyr1, sxx) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Pair 2: syy + i * sxy
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    let ux_k = ux_hat[idx];
                    let uy_k = uy_hat[idx];
                    let uz_k = uz_hat[idx];
                    let vxx = i_inv_a2 * (kx * ux_k);
                    let vyy = i_inv_a2 * (ky * uy_k);
                    let vzz = i_inv_a2 * (kz * uz_k);
                    let syy = vyy - (vxx + vyy + vzz) * (1.0 / 3.0);
                    let sxy = i_inv_a2 * (0.5 * (ky * ux_k + kx * uy_k));
                    pl[off] = syy + i_unit * sxy;
                }
            }
        });
    let (syy, sxy) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Pair 3: sxz + i * syz
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    let ux_k = ux_hat[idx];
                    let uy_k = uy_hat[idx];
                    let uz_k = uz_hat[idx];
                    let sxz = i_inv_a2 * (0.5 * (kz * ux_k + kx * uz_k));
                    let syz = i_inv_a2 * (0.5 * (kz * uy_k + ky * uz_k));
                    pl[off] = sxz + i_unit * syz;
                }
            }
        });
    let (sxz, syz) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);
    drop(work);
    drop(ux_hat);
    drop(uy_hat);
    drop(uz_hat);

    let three_h = 3.0 * h_d_inv_gyr;
    let theta_gyr1: Vec<f64> = theta_pec_gyr1.par_iter().map(|&tp| three_h + tp).collect();
    let szz: Vec<f64> = sxx
        .par_iter()
        .zip(syy.par_iter())
        .map(|(&a, &b)| -(a + b))
        .collect();
    let sigma2_flat_gyr2: Vec<f64> = (0..n_tot)
        .into_par_iter()
        .map(|i| {
            let a_xx = sxx[i];
            let a_yy = syy[i];
            let a_zz = szz[i];
            let a_xy = sxy[i];
            let a_xz = sxz[i];
            let a_yz = syz[i];
            0.5 * (a_xx * a_xx
                + a_yy * a_yy
                + a_zz * a_zz
                + 2.0 * (a_xy * a_xy + a_xz * a_xz + a_yz * a_yz))
        })
        .collect();

    // 3. Relativistic momentum density source -(8*pi*G / c^2) J_b [Mpc^-1 Gyr^-1]:
    //    8*pi*G*rho = 0.5 * (16*pi*G*rho), and covariant peculiar velocity is a_D * v_pec = u.
    let (sixteen_pi_g_rho, _) = compute_16pi_g_rho_gyr2(rho_grid, a_safe, poisson.units);
    let mut jx = vec![0.0_f64; n_tot];
    let mut jy = vec![0.0_f64; n_tot];
    let mut jz = vec![0.0_f64; n_tot];
    let inv_2c2 = 0.5 / C2_MPC2_PER_GYR2;
    jx.par_iter_mut()
        .zip(jy.par_iter_mut())
        .zip(jz.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((x, y), z))| {
            let coeff = -sixteen_pi_g_rho[i] * inv_2c2;
            *x = coeff * ux_grid[i];
            *y = coeff * uy_grid[i];
            *z = coeff * uz_grid[i];
        });

    EulerianKinematicsMesh {
        theta_gyr1,
        theta_pec_gyr1,
        sigma2_flat_gyr2,
        sigma_flat_components: [sxx, sxy, sxz, syy, syz, szz],
        momentum_source_8pig_j: [jx, jy, jz],
    }
}

/// Solves the nonlinear Lichnerowicz / GR Hamiltonian constraint on periodic `T^3` (Task 9.1):
///
/// $$\nabla^2 \psi + \psi^5 S(\mathbf{x}) - \langle \psi^5 S \rangle_{\mathbb{T}^3} = 0, \qquad \langle \psi \rangle_{\mathbb{T}^3} = 1$$
///
/// where `source_s_mpc2[i] = (a_D^2 / (8 c^2)) * (16*pi*G*rho_eff - (2/3)*theta^2 + 2*sigma^2)` in `Mpc^-2`.
///
/// Uses FFT-preconditioned Newton–GMRES (reusing `PoissonSolver3D`), converging in 2–4 FFT passes
/// in weak-field / quasi-nonlinear regimes and remaining robust even for strong nonlinear conformal
/// factors (`|psi - 1| ~ 0.1`).
pub fn solve_lichnerowicz_from_source(
    poisson: &PoissonSolver3D,
    source_s_mpc2: &[f64],
    a_d: f64,
    initial_psi: Option<&[f64]>,
    tol: f64,
    max_newton_iters: usize,
) -> LichnerowiczSolution {
    solve_lichnerowicz_from_source_inner(
        poisson,
        source_s_mpc2,
        a_d,
        initial_psi,
        None,
        tol,
        max_newton_iters,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_lichnerowicz_from_source_inner(
    poisson: &PoissonSolver3D,
    source_s_mpc2: &[f64],
    a_d: f64,
    initial_psi: Option<&[f64]>,
    initial_dpsi: Option<&[f64]>,
    tol: f64,
    max_newton_iters: usize,
    compute_spectral_grad: bool,
) -> LichnerowiczSolution {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    assert_eq!(source_s_mpc2.len(), n_tot);

    let inv_n_tot = 1.0 / (n_tot as f64);
    let s_mean: f64 = source_s_mpc2.par_iter().sum::<f64>() * inv_n_tot;
    let s_norm: f64 = source_s_mpc2
        .par_iter()
        .map(|&s| {
            let d = s - s_mean;
            d * d
        })
        .sum::<f64>()
        .sqrt();

    let (mut dpsi, mut is_zero_dpsi): (Vec<f64>, bool) = if let Some(init_dp) = initial_dpsi {
        if init_dp.len() == n_tot {
            (init_dp.to_vec(), false)
        } else {
            (vec![0.0_f64; n_tot], true)
        }
    } else if let Some(init) = initial_psi {
        if init.len() == n_tot {
            (init.par_iter().map(|&p| p - 1.0).collect(), false)
        } else {
            (vec![0.0_f64; n_tot], true)
        }
    } else {
        (vec![0.0_f64; n_tot], true)
    };

    // Enforce exact gauge normalization <dpsi> = 0 (<psi> = 1)
    if !is_zero_dpsi {
        let init_mean: f64 = dpsi.par_iter().sum::<f64>() * inv_n_tot;
        if init_mean.abs() > 1e-18 {
            dpsi.par_iter_mut()
                .for_each(|v| *v = (*v - init_mean).clamp(-0.8, 4.0));
        }
    }

    let mut fft_passes = 0usize;
    let mut newton_iters = 0usize;
    let mut lap_psi = vec![0.0_f64; n_tot];
    let a2 = a_d.max(1e-8).powi(2);
    let inv_a2 = 1.0 / a2;

    if s_norm < 1e-30 {
        let grad_psi = [
            vec![0.0_f64; n_tot],
            vec![0.0_f64; n_tot],
            vec![0.0_f64; n_tot],
        ];
        // Homogeneous background curvature R_0 = 8 a_D^{-2} S_0 (e.g. open FLRW with Omega_m < 1)
        let r0_geom = 8.0 * inv_a2 * s_mean;
        let r0_gyr2 = C2_MPC2_PER_GYR2 * r0_geom;
        return LichnerowiczSolution {
            psi: vec![1.0_f64; n_tot],
            dpsi: vec![0.0_f64; n_tot],
            psi6: vec![1.0_f64; n_tot],
            lap_psi,
            grad_psi,
            ricci_geom_mpc2: vec![r0_geom; n_tot],
            ricci_gyr2: vec![r0_gyr2; n_tot],
            absorbed_zero_mode: s_mean,
            relative_residual: 0.0,
            newton_iters: 0,
            fft_passes: 0,
        };
    }

    let max_gmres = 8usize;
    let mut res = vec![0.0_f64; n_tot];
    let mut converged = false;
    let mut last_psi5_s_mean = s_mean;
    let mut last_rel_res = 0.0_f64;
    let inv_kmin2 = (poisson.box_size / (2.0 * PI)).powi(2);

    for iter in 0..max_newton_iters.max(1) {
        // Compute nabla^2(dpsi) == nabla^2(psi) without catastrophic cancellation against 1.0!
        if is_zero_dpsi {
            lap_psi.par_iter_mut().for_each(|v| *v = 0.0);
        } else {
            lap_psi = spectral_laplacian(poisson, &dpsi, false);
            fft_passes += 1;
        }

        let psi5_s_mean: f64 = dpsi
            .par_iter()
            .zip(source_s_mpc2.par_iter())
            .map(|(&dp, &s)| (1.0 + dp).powi(5) * s)
            .sum::<f64>()
            * inv_n_tot;

        let res_norm_sq: f64 = res
            .par_iter_mut()
            .enumerate()
            .map(|(i, r_out)| {
                let p = 1.0 + dpsi[i];
                let r = lap_psi[i] + p.powi(5) * source_s_mpc2[i] - psi5_s_mean;
                *r_out = r;
                r * r
            })
            .sum();
        let rel_res = res_norm_sq.sqrt() / (s_norm + 1e-30);
        last_psi5_s_mean = psi5_s_mean;
        last_rel_res = rel_res;
        if rel_res <= tol {
            converged = true;
            break;
        }
        newton_iters = iter + 1;

        // Left-preconditioned linearized Newton system:
        //   (I + nabla^{-2} [5 psi^4 S * . - <5 psi^4 S * .>]) delta_psi = -nabla^{-2} res
        let neg_res: Vec<f64> = res.par_iter().map(|&r| -r).collect();
        let rhs_p = spectral_inverse_laplacian(poisson, &neg_res, false);
        fft_passes += 1;

        let beta = rhs_p.par_iter().map(|&v| v * v).sum::<f64>().sqrt();
        if beta < 1e-30 {
            converged = true;
            break;
        }

        // Fast-path check: in cosmological weak-field (max |5 psi^4 S| / k_min^2 < 1e-3),
        // the preconditioned Jacobian I + nabla^{-2}(5 psi^4 S) is within 1e-3 of identity,
        // so the direct preconditioned step `delta_psi = rhs_p` gives rapid convergence without
        // paying extra FFTs for Jacobian evaluations.
        let max_jac_dimless: f64 = dpsi
            .par_iter()
            .zip(source_s_mpc2.par_iter())
            .map(|(&dp, &s)| (5.0 * (1.0 + dp).powi(4) * s).abs())
            .reduce(|| 0.0, f64::max)
            * inv_kmin2;

        let delta_psi = if max_jac_dimless < 1e-3 {
            rhs_p
        } else {
            let jac_coeff: Vec<f64> = dpsi
                .par_iter()
                .zip(source_s_mpc2.par_iter())
                .map(|(&dp, &s)| 5.0 * (1.0 + dp).powi(4) * s)
                .collect();

            let apply_precond_jac = |v: &[f64], passes: &mut usize| -> Vec<f64> {
                let mut prod: Vec<f64> = jac_coeff
                    .par_iter()
                    .zip(v.par_iter())
                    .map(|(&c, &vi)| c * vi)
                    .collect();
                let p_mean = prod.par_iter().sum::<f64>() * inv_n_tot;
                prod.par_iter_mut().for_each(|x| *x -= p_mean);
                let inv_lap_prod = spectral_inverse_laplacian(poisson, &prod, false);
                *passes += 1;
                v.par_iter()
                    .zip(inv_lap_prod.par_iter())
                    .map(|(&vi, &li)| vi + li)
                    .collect()
            };

            let j_rhs = apply_precond_jac(&rhs_p, &mut fft_passes);
            let lin_err_sq: f64 = j_rhs
                .par_iter()
                .zip(rhs_p.par_iter())
                .map(|(&jv, &rv)| {
                    let d = jv - rv;
                    d * d
                })
                .sum();

            if lin_err_sq.sqrt() <= 1e-3 * beta {
                rhs_p
            } else {
                // Arnoldi / GMRES(m) on preconditioned Newton Jacobian
                let mut basis: Vec<Vec<f64>> = Vec::with_capacity(max_gmres + 1);
                basis.push(rhs_p.par_iter().map(|&v| v / beta).collect());
                let mut h_mat = vec![vec![0.0_f64; max_gmres]; max_gmres + 1];
                let mut cs = vec![0.0_f64; max_gmres];
                let mut sn = vec![0.0_f64; max_gmres];
                let mut g = vec![0.0_f64; max_gmres + 1];
                g[0] = beta;

                let mut k_used = 0usize;
                for j in 0..max_gmres {
                    let mut w = if j == 0 {
                        j_rhs.par_iter().map(|&v| v / beta).collect()
                    } else {
                        apply_precond_jac(&basis[j], &mut fft_passes)
                    };
                    for i in 0..=j {
                        let hij: f64 = w
                            .par_iter()
                            .zip(basis[i].par_iter())
                            .map(|(&wi, &bi)| wi * bi)
                            .sum();
                        h_mat[i][j] = hij;
                        w.par_iter_mut()
                            .zip(basis[i].par_iter())
                            .for_each(|(wi, &bi)| *wi -= hij * bi);
                    }
                    let h_next = w.par_iter().map(|&x| x * x).sum::<f64>().sqrt();
                    h_mat[j + 1][j] = h_next;
                    if h_next > 1e-30 {
                        basis.push(w.into_par_iter().map(|x| x / h_next).collect());
                    } else {
                        basis.push(vec![0.0_f64; n_tot]);
                    }

                    // Apply previous Givens rotations
                    for i in 0..j {
                        let tmp = cs[i] * h_mat[i][j] + sn[i] * h_mat[i + 1][j];
                        h_mat[i + 1][j] = -sn[i] * h_mat[i][j] + cs[i] * h_mat[i + 1][j];
                        h_mat[i][j] = tmp;
                    }
                    let denom = (h_mat[j][j] * h_mat[j][j] + h_mat[j + 1][j] * h_mat[j + 1][j]).sqrt();
                    if denom > 1e-30 {
                        cs[j] = h_mat[j][j] / denom;
                        sn[j] = h_mat[j + 1][j] / denom;
                    } else {
                        cs[j] = 1.0;
                        sn[j] = 0.0;
                    }
                    h_mat[j][j] = cs[j] * h_mat[j][j] + sn[j] * h_mat[j + 1][j];
                    h_mat[j + 1][j] = 0.0;
                    let g_next = -sn[j] * g[j];
                    g[j] *= cs[j];
                    g[j + 1] = g_next;

                    k_used = j + 1;
                    if g[j + 1].abs() <= (tol * 0.1).max(1e-12) * beta {
                        break;
                    }
                }

                // Back-substitution for GMRES weights y
                let mut y = vec![0.0_f64; k_used];
                for i in (0..k_used).rev() {
                    let mut sum = g[i];
                    for j in (i + 1)..k_used {
                        sum -= h_mat[i][j] * y[j];
                    }
                    y[i] = if h_mat[i][i].abs() > 1e-30 {
                        sum / h_mat[i][i]
                    } else {
                        0.0
                    };
                }

                let mut dp = vec![0.0_f64; n_tot];
                for j in 0..k_used {
                    let yj = y[j];
                    dp.par_iter_mut()
                        .zip(basis[j].par_iter())
                        .for_each(|(d, &b)| *d += yj * b);
                }
                dp
            }
        };

        // Backtracking positivity guard so psi = 1 + dpsi stays strictly positive
        let mut alpha = 1.0_f64;
        for _ in 0..6 {
            let min_cand = dpsi
                .par_iter()
                .zip(delta_psi.par_iter())
                .map(|(&dp0, &ddp)| 1.0 + dp0 + alpha * ddp)
                .reduce(|| f64::INFINITY, f64::min);
            if min_cand > 0.25 {
                break;
            }
            alpha *= 0.5;
        }

        dpsi.par_iter_mut()
            .zip(delta_psi.par_iter())
            .for_each(|(dp0, &ddp)| *dp0 = (*dp0 + alpha * ddp).clamp(-0.8, 4.0));
        is_zero_dpsi = false;

        // Re-enforce exact <dpsi> = 0 (<psi> = 1) gauge normalization
        let mean_now = dpsi.par_iter().sum::<f64>() * inv_n_tot;
        if mean_now.abs() > 1e-18 {
            dpsi.par_iter_mut()
                .for_each(|dp0| *dp0 = (*dp0 - mean_now).clamp(-0.8, 4.0));
        }
    }

    let psi: Vec<f64> = dpsi.par_iter().map(|&dp| 1.0 + dp).collect();

    // Recompute final Laplacian only if the loop exited without hitting convergence on its last pass
    let (absorbed_zero_mode, rel_res) = if converged {
        (last_psi5_s_mean, last_rel_res)
    } else {
        lap_psi = spectral_laplacian(poisson, &dpsi, false);
        fft_passes += 1;
        let psi5_s_mean: f64 = psi
            .par_iter()
            .zip(source_s_mpc2.par_iter())
            .map(|(&p, &s)| p.powi(5) * s)
            .sum::<f64>()
            * inv_n_tot;
        let final_res_sq: f64 = lap_psi
            .par_iter()
            .enumerate()
            .map(|(i, &lp)| {
                let r = lp + psi[i].powi(5) * source_s_mpc2[i] - psi5_s_mean;
                r * r
            })
            .sum();
        (psi5_s_mean, final_res_sq.sqrt() / (s_norm + 1e-30))
    };

    let grad_psi = if compute_spectral_grad {
        spectral_gradient(poisson, &dpsi)
    } else {
        [Vec::new(), Vec::new(), Vec::new()]
    };

    let psi6: Vec<f64> = psi.par_iter().map(|&p| p.powi(6)).collect();
    // Physical local 3-Ricci scalar including homogeneous torus zero-mode R_0 = 8 a_D^-2 psi^-5 <psi^5 S>:
    //   R_geom = 8 a_D^{-2} psi^{-5} (<psi^5 S> - nabla^2 psi)
    // Reduces to -8 a_D^{-2} psi^{-5} nabla^2 psi whenever <psi^5 S> == 0 (flat EdS / zero-mean source),
    // while preserving the exact negative spatial curvature sign in open/void-dominated universes.
    let ricci_geom_mpc2: Vec<f64> = psi
        .par_iter()
        .zip(lap_psi.par_iter())
        .map(|(&p, &lp)| 8.0 * inv_a2 * (absorbed_zero_mode - lp) / p.powi(5).max(1e-12))
        .collect();
    let ricci_gyr2: Vec<f64> = ricci_geom_mpc2
        .par_iter()
        .map(|&rg| C2_MPC2_PER_GYR2 * rg)
        .collect();

    LichnerowiczSolution {
        psi,
        dpsi,
        psi6,
        lap_psi,
        grad_psi,
        ricci_geom_mpc2,
        ricci_gyr2,
        absorbed_zero_mode,
        relative_residual: rel_res,
        newton_iters,
        fft_passes,
    }
}

/// Builds the GR Hamiltonian source `S(x) = (a_D^2 / (8 c^2)) * (16*pi*G*rho_eff - (2/3)*theta^2 + 2*sigma^2)`
/// [Mpc^-2] and solves the nonlinear Lichnerowicz constraint (Task 9.1).
#[allow(clippy::too_many_arguments)]
pub fn solve_lichnerowicz_hamiltonian(
    poisson: &PoissonSolver3D,
    rho_grid: &[f64],
    theta_gyr1: &[f64],
    sigma2_gyr2: &[f64],
    a_d: f64,
    slicing: HamiltonianSlicing,
    initial_psi: Option<&[f64]>,
    tol: f64,
) -> LichnerowiczSolution {
    solve_lichnerowicz_hamiltonian_inner(
        poisson,
        rho_grid,
        theta_gyr1,
        sigma2_gyr2,
        a_d,
        slicing,
        initial_psi,
        None,
        tol,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_lichnerowicz_hamiltonian_inner(
    poisson: &PoissonSolver3D,
    rho_grid: &[f64],
    theta_gyr1: &[f64],
    sigma2_gyr2: &[f64],
    a_d: f64,
    slicing: HamiltonianSlicing,
    initial_psi: Option<&[f64]>,
    initial_dpsi: Option<&[f64]>,
    tol: f64,
    compute_spectral_grad: bool,
) -> LichnerowiczSolution {
    let n_tot = rho_grid.len();
    assert_eq!(n_tot, poisson.n_grid * poisson.n_grid * poisson.n_grid);
    let (sixteen_pi_g_rho, _) = compute_16pi_g_rho_gyr2(rho_grid, a_d, poisson.units);
    let scale = (a_d * a_d) / (8.0 * C2_MPC2_PER_GYR2);

    let source_s_mpc2: Vec<f64> = match slicing {
        HamiltonianSlicing::SynchronousComoving => {
            assert_eq!(theta_gyr1.len(), n_tot);
            assert_eq!(sigma2_gyr2.len(), n_tot);
            (0..n_tot)
                .into_par_iter()
                .map(|i| {
                    let th = theta_gyr1[i];
                    let rhs_gyr2 = sixteen_pi_g_rho[i] - (2.0 / 3.0) * th * th + 2.0 * sigma2_gyr2[i];
                    scale * rhs_gyr2
                })
                .collect()
        }
        HamiltonianSlicing::ConformalNewtonian => {
            // Subtract mean 16*pi*G*<rho> so the longitudinal-gauge source is strictly zero-mean
            // and never introduces a spurious +5*<S>*delta_psi Helmholtz screening term on Gpc boxes.
            let mean_r16 = sixteen_pi_g_rho.par_iter().sum::<f64>() / (n_tot as f64);
            sixteen_pi_g_rho
                .par_iter()
                .map(|&r16| scale * (r16 - mean_r16))
                .collect()
        }
    };

    solve_lichnerowicz_from_source_inner(
        poisson,
        &source_s_mpc2,
        a_d,
        initial_psi,
        initial_dpsi,
        tol,
        8,
        compute_spectral_grad,
    )
}

/// Evaluates the exact analytic conformal 3-Ricci tensor `R_ij[psi]` (Task 9.3):
///
/// $$R_{ij}[\psi] = -2\frac{\partial_i\partial_j\psi}{\psi} + 6\frac{\partial_i\psi\,\partial_j\psi}{\psi^2} - \delta_{ij}\left(2\frac{\nabla^2\psi}{\psi} + 2\frac{|\nabla\psi|^2}{\psi^2}\right)$$
///
/// and verifies the exact trace identity `g^{ij} R_ij == -8 a_D^-2 psi^-5 nabla^2 psi`.
pub fn compute_conformal_ricci_tensor(
    poisson: &PoissonSolver3D,
    psi: &[f64],
    a_d: f64,
) -> ConformalRicciTensor {
    let n_tot = psi.len();
    assert_eq!(n_tot, poisson.n_grid * poisson.n_grid * poisson.n_grid);
    let (grad, hess) = spectral_gradient_and_hessian(poisson, psi);

    let mut r_xx = vec![0.0_f64; n_tot];
    let mut r_xy = vec![0.0_f64; n_tot];
    let mut r_xz = vec![0.0_f64; n_tot];
    let mut r_yy = vec![0.0_f64; n_tot];
    let mut r_yz = vec![0.0_f64; n_tot];
    let mut r_zz = vec![0.0_f64; n_tot];

    let inv_a2 = 1.0 / a_d.max(1e-8).powi(2);
    let mut max_trace_err = 0.0_f64;

    for i in 0..n_tot {
        let p = psi[i].max(1e-8);
        let inv_p = 1.0 / p;
        let inv_p2 = inv_p * inv_p;

        let px = grad[0][i];
        let py = grad[1][i];
        let pz = grad[2][i];
        let grad_sq = px * px + py * py + pz * pz;

        let hxx = hess[0][i];
        let hxy = hess[1][i];
        let hxz = hess[2][i];
        let hyy = hess[3][i];
        let hyz = hess[4][i];
        let hzz = hess[5][i];
        let lap = hxx + hyy + hzz;

        let iso = 2.0 * lap * inv_p + 2.0 * grad_sq * inv_p2;

        let cxx = -2.0 * hxx * inv_p + 6.0 * px * px * inv_p2 - iso;
        let cyy = -2.0 * hyy * inv_p + 6.0 * py * py * inv_p2 - iso;
        let czz = -2.0 * hzz * inv_p + 6.0 * pz * pz * inv_p2 - iso;
        let cxy = -2.0 * hxy * inv_p + 6.0 * px * py * inv_p2;
        let cxz = -2.0 * hxz * inv_p + 6.0 * px * pz * inv_p2;
        let cyz = -2.0 * hyz * inv_p + 6.0 * py * pz * inv_p2;

        r_xx[i] = cxx;
        r_xy[i] = cxy;
        r_xz[i] = cxz;
        r_yy[i] = cyy;
        r_yz[i] = cyz;
        r_zz[i] = czz;

        let tr_ricci = inv_a2 * (cxx + cyy + czz) / p.powi(4);
        let r_scalar = -8.0 * inv_a2 * lap / p.powi(5);
        max_trace_err = max_trace_err.max((tr_ricci - r_scalar).abs());
    }

    ConformalRicciTensor {
        r_xx,
        r_xy,
        r_xz,
        r_yy,
        r_yz,
        r_zz,
        max_trace_err_mpc2: max_trace_err,
    }
}

/// Evaluates the flat trace-free conformal Killing shear tensor
/// `(L_flat w)^a_b = d_a w^b + d_b w^a - (2/3) delta^a_b d_c w^c` in Voigt order
/// `[xx, xy, xz, yy, yz, zz]`.
///
/// By York's (1973) exact conformal invariance identity for `g_ij = a_D^2 psi^4 delta_ij`,
/// the mixed physical longitudinal shear tensor `(sigma^parallel)^a_b` equals `(L_flat w)^a_b`
/// identically!
pub fn eval_conformal_killing_shear(
    poisson: &PoissonSolver3D,
    w: &[Vec<f64>; 3],
) -> [Vec<f64>; 6] {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    // 2 forward FFTs (instead of 3) via real-pair packing
    let (wx_hat, wy_hat) = poisson.fft_3d_forward_real_pair(&w[0], &w[1]);
    let mut wz_hat: Vec<Complex64> = w[2].par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
    poisson.fft_3d_forward(&mut wz_hat);

    let dk = 2.0 * PI / poisson.box_size;
    let half_n = n / 2;
    let k_1d: Vec<f64> = (0..n)
        .map(|i| {
            if n % 2 == 0 && i == half_n {
                0.0
            } else {
                wave_index(i, n) * dk
            }
        })
        .collect();
    let plane = n * n;
    let i_unit = Complex64::new(0.0, 1.0);

    // Stream 3 inverse FFTs (instead of 5) through ONE reused Complex64 buffer
    let mut work = vec![Complex64::default(); n_tot];

    // Pair 1: sxx + i * syy
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    let dx_wx = i_unit * (kx * wx_hat[idx]);
                    let dy_wy = i_unit * (ky * wy_hat[idx]);
                    let dz_wz = i_unit * (kz * wz_hat[idx]);
                    let two_thirds_div = (dx_wx + dy_wy + dz_wz) * (2.0 / 3.0);
                    let sxx = dx_wx * 2.0 - two_thirds_div;
                    let syy = dy_wy * 2.0 - two_thirds_div;
                    pl[off] = sxx + i_unit * syy;
                }
            }
        });
    let (sxx, syy) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Pair 2: sxy + i * sxz
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    let wx = wx_hat[idx];
                    let sxy = i_unit * (ky * wx + kx * wy_hat[idx]);
                    let sxz = i_unit * (kz * wx + kx * wz_hat[idx]);
                    pl[off] = sxy + i_unit * sxz;
                }
            }
        });
    let (sxy, sxz) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Single 3: syz
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    pl[off] = i_unit * (kz * wy_hat[idx] + ky * wz_hat[idx]);
                }
            }
        });
    poisson.fft_3d_inverse(&mut work);
    let syz: Vec<f64> = work.into_par_iter().map(|c| c.re).collect();

    // Exact trace-free identity: szz == -(sxx + syy)
    let szz: Vec<f64> = sxx
        .par_iter()
        .zip(syy.par_iter())
        .map(|(&a, &b)| -(a + b))
        .collect();

    [sxx, sxy, sxz, syy, syz, szz]
}

/// Applies `-d_a [psi^6 s^a_b]` to a trace-free symmetric tensor `s` in Voigt order
/// `[xx, xy, xz, yy, yz, zz]` using 5 real-pair packed 3D FFTs (3 forward + 2 inverse,
/// instead of 8 FFTs, exploiting `s_zz = -(s_xx + s_yy)`).
fn apply_divergence_psi6_shear(
    poisson: &PoissonSolver3D,
    psi6: &[f64],
    s: &[Vec<f64>; 6],
) -> [Vec<f64>; 3] {
    let n = poisson.n_grid;
    let n_tot = n * n * n;

    // Voigt indices: 0=xx, 1=xy, 2=xz, 3=yy, 4=yz, 5=zz (with pzz == -(pxx + pyy))
    let pxx_r: Vec<f64> = psi6.par_iter().zip(s[0].par_iter()).map(|(&p6, &v)| p6 * v).collect();
    let pxy_r: Vec<f64> = psi6.par_iter().zip(s[1].par_iter()).map(|(&p6, &v)| p6 * v).collect();
    let (pxx, pxy) = poisson.fft_3d_forward_real_pair(&pxx_r, &pxy_r);
    drop(pxx_r);
    drop(pxy_r);

    let pxz_r: Vec<f64> = psi6.par_iter().zip(s[2].par_iter()).map(|(&p6, &v)| p6 * v).collect();
    let pyy_r: Vec<f64> = psi6.par_iter().zip(s[3].par_iter()).map(|(&p6, &v)| p6 * v).collect();
    let (pxz, pyy) = poisson.fft_3d_forward_real_pair(&pxz_r, &pyy_r);
    drop(pxz_r);
    drop(pyy_r);

    let mut pyz: Vec<Complex64> = psi6
        .par_iter()
        .zip(s[4].par_iter())
        .map(|(&p6, &v)| Complex64::new(p6 * v, 0.0))
        .collect();
    poisson.fft_3d_forward(&mut pyz);

    let dk = 2.0 * PI / poisson.box_size;
    let half_n = n / 2;
    let k_1d: Vec<f64> = (0..n)
        .map(|i| {
            if n % 2 == 0 && i == half_n {
                0.0
            } else {
                wave_index(i, n) * dk
            }
        })
        .collect();
    let plane = n * n;
    let neg_i = Complex64::new(0.0, -1.0);
    let i_unit = Complex64::new(0.0, 1.0);

    // Pair 1: ox + i * oy
    let mut work = vec![Complex64::default(); n_tot];
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    let c_xy = pxy[idx];
                    let ox_k = neg_i * (pxx[idx] * kx + c_xy * ky + pxz[idx] * kz);
                    let oy_k = neg_i * (c_xy * kx + pyy[idx] * ky + pyz[idx] * kz);
                    pl[off] = ox_k + i_unit * oy_k;
                }
            }
        });
    let (ox, oy) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Single 2: oz
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let idx = base_x + off;
                    let c_zz = -(pxx[idx] + pyy[idx]);
                    pl[off] = neg_i * (pxz[idx] * kx + pyz[idx] * ky + c_zz * kz);
                }
            }
        });
    poisson.fft_3d_inverse(&mut work);
    let oz: Vec<f64> = work.into_par_iter().map(|c| c.re).collect();

    [ox, oy, oz]
}

/// Applies the symmetric positive definite density-weighted Codazzi operator
/// `B(w)_b = -d_a [psi^6 (L_flat w)^a_b]` and also returns `L_flat(w)` (10 real-pair FFTs total).
fn apply_weighted_codazzi_spd_with_shear(
    poisson: &PoissonSolver3D,
    psi6: &[f64],
    w: &[Vec<f64>; 3],
) -> ([Vec<f64>; 3], [Vec<f64>; 6]) {
    let s = eval_conformal_killing_shear(poisson, w);
    let out = apply_divergence_psi6_shear(poisson, psi6, &s);
    (out, s)
}

#[cfg(test)]
fn apply_weighted_codazzi_spd(
    poisson: &PoissonSolver3D,
    psi6: &[f64],
    w: &[Vec<f64>; 3],
) -> [Vec<f64>; 3] {
    apply_weighted_codazzi_spd_with_shear(poisson, psi6, w).0
}

/// Computes `(grad_theta, w_flat, s_long_flat)` for the flat-space comoving Codazzi problem
/// `B_flat(w_flat) = -(2/3) grad(theta)` from ONE forward 3D FFT of `theta` + 6 streamed
/// real-pair inverse FFTs (7 FFTs total instead of 12, and 11x lower peak Complex64 RAM).
fn compute_flat_comoving_codazzi_from_theta(
    poisson: &PoissonSolver3D,
    theta_gyr1: &[f64],
) -> ([Vec<f64>; 3], [Vec<f64>; 3], [Vec<f64>; 6]) {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    let mut th_hat: Vec<Complex64> = theta_gyr1
        .par_iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    poisson.fft_3d_forward(&mut th_hat);

    let dk = 2.0 * PI / poisson.box_size;
    let half_n = n / 2;
    let k_1d: Vec<f64> = (0..n)
        .map(|i| {
            if n % 2 == 0 && i == half_n {
                0.0
            } else {
                wave_index(i, n) * dk
            }
        })
        .collect();
    let plane = n * n;
    let mut work = vec![Complex64::default(); n_tot];

    // Pair 1: gx + i * gy = (-ky + i * kx) * th
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let fac = Complex64::new(-k_1d[iy], kx);
                let row = iy * n;
                for iz in 0..n {
                    let off = row + iz;
                    pl[off] = fac * th_hat[base_x + off];
                }
            }
        });
    let (gx, gy) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Pair 2: gz + i * wx = (0.5 * kx/k2 + i * kz) * th
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let kxy2 = kx * kx + ky * ky;
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let k2 = kxy2 + kz * kz;
                    if k2 > 1e-30 {
                        pl[off] = Complex64::new(0.5 * kx / k2, kz) * th_hat[base_x + off];
                    } else {
                        pl[off] = Complex64::default();
                    }
                }
            }
        });
    let (gz, wx) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Pair 3: wy + i * wz = (0.5 * kz/k2 - i * 0.5 * ky/k2) * th
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let kxy2 = kx * kx + ky * ky;
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let k2 = kxy2 + kz * kz;
                    if k2 > 1e-30 {
                        let half_inv = 0.5 / k2;
                        pl[off] = Complex64::new(kz * half_inv, -ky * half_inv) * th_hat[base_x + off];
                    } else {
                        pl[off] = Complex64::default();
                    }
                }
            }
        });
    let (wy, wz) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Pair 4: sxx + i * syy
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let kx2 = kx * kx;
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let ky2 = ky * ky;
                let kxy2 = kx2 + ky2;
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let k2 = kxy2 + kz * kz;
                    if k2 > 1e-30 {
                        let inv_k2 = 1.0 / k2;
                        pl[off] = Complex64::new(kx2 * inv_k2 - 1.0 / 3.0, ky2 * inv_k2 - 1.0 / 3.0)
                            * th_hat[base_x + off];
                    } else {
                        pl[off] = Complex64::default();
                    }
                }
            }
        });
    let (sxx, syy) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);

    // Pair 5: sxy + i * sxz
    work.par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let kx2 = kx * kx;
            let base_x = ix * plane;
            for iy in 0..n {
                let ky = k_1d[iy];
                let kxy2 = kx2 + ky * ky;
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let k2 = kxy2 + kz * kz;
                    if k2 > 1e-30 {
                        let kx_inv = kx / k2;
                        pl[off] = Complex64::new(kx_inv * ky, kx_inv * kz) * th_hat[base_x + off];
                    } else {
                        pl[off] = Complex64::default();
                    }
                }
            }
        });
    let (sxy, sxz) = poisson.fft_3d_inverse_real_pair_in_place(&mut work);
    drop(work);

    // Single 6: syz IN-PLACE inside th_hat
    th_hat
        .par_chunks_exact_mut(plane)
        .enumerate()
        .for_each(|(ix, pl)| {
            let kx = k_1d[ix];
            let kx2 = kx * kx;
            for iy in 0..n {
                let ky = k_1d[iy];
                let kxy2 = kx2 + ky * ky;
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let off = row + iz;
                    let k2 = kxy2 + kz * kz;
                    if k2 > 1e-30 {
                        pl[off] *= (ky * kz) / k2;
                    } else {
                        pl[off] = Complex64::default();
                    }
                }
            }
        });
    poisson.fft_3d_inverse(&mut th_hat);
    let syz: Vec<f64> = th_hat.into_par_iter().map(|c| c.re).collect();

    let szz: Vec<f64> = sxx
        .par_iter()
        .zip(syy.par_iter())
        .map(|(&a, &b)| -(a + b))
        .collect();
    ([gx, gy, gz], [wx, wy, wz], [sxx, sxy, sxz, syy, syz, szz])
}

/// Evaluates the explicit expanded Buchert & Carfora (2008, Eq. 47) Codazzi operator
/// `Delta^a_b w^b = (tilde_Delta delta^c_b + (1/3) nabla_b nabla^c + tilde_R^c_b[psi]) w_c`
/// directly from `ConformalRicciTensor` and Christoffel symbols of `tilde_g = psi^4 delta_ij`.
///
/// Provided for analytical verification against the exact conformal-divergence identity
/// `psi^-6 d_a [psi^6 (L_flat w)^a_b]`.
pub fn apply_codazzi_operator_explicit_ricci(
    poisson: &PoissonSolver3D,
    psi: &[f64],
    ricci: &ConformalRicciTensor,
    w: &[Vec<f64>; 3],
) -> [Vec<f64>; 3] {
    let n_tot = psi.len();
    let g_psi = spectral_gradient(poisson, psi);
    let mut d_chi = [vec![0.0_f64; n_tot], vec![0.0_f64; n_tot], vec![0.0_f64; n_tot]];
    for i in 0..n_tot {
        let inv_p = 1.0 / psi[i].max(1e-8);
        d_chi[0][i] = g_psi[0][i] * inv_p;
        d_chi[1][i] = g_psi[1][i] * inv_p;
        d_chi[2][i] = g_psi[2][i] * inv_p;
    }

    // Covariant divergence: div_g W = d_c W^c + 6 d_c(chi) W^c
    let gw = [
        spectral_gradient(poisson, &w[0]),
        spectral_gradient(poisson, &w[1]),
        spectral_gradient(poisson, &w[2]),
    ];
    let mut div_g = vec![0.0_f64; n_tot];
    for i in 0..n_tot {
        div_g[i] = (gw[0][0][i] + gw[1][1][i] + gw[2][2][i])
            + 6.0 * (d_chi[0][i] * w[0][i] + d_chi[1][i] * w[1][i] + d_chi[2][i] * w[2][i]);
    }
    let g_div = spectral_gradient(poisson, &div_g);

    // First covariant derivative tensor T_{a, b} = nabla_a W_b for W_b = psi^4 w^b
    let mut t = vec![vec![0.0_f64; n_tot]; 9];
    for i in 0..n_tot {
        let p4 = psi[i].powi(4);
        let dchi_dot_w = d_chi[0][i] * w[0][i] + d_chi[1][i] * w[1][i] + d_chi[2][i] * w[2][i];
        for a in 0..3 {
            for b in 0..3 {
                let dab = if a == b { 1.0 } else { 0.0 };
                let val = p4
                    * (gw[b][a][i]
                        + 2.0 * d_chi[a][i] * w[b][i]
                        - 2.0 * d_chi[b][i] * w[a][i]
                        + 2.0 * dab * dchi_dot_w);
                t[a * 3 + b][i] = val;
            }
        }
    }

    // Spectral coordinate derivatives d_c T_{a, b} for contracted c == a:
    // tilde_Delta W_b = psi^-4 sum_a nabla_a T_{a, b}
    //                 = psi^-4 sum_a [d_a T_{a, b} - Gamma^d_{a a} T_{d, b} - Gamma^d_{a b} T_{a, d}]
    let mut out = [vec![0.0_f64; n_tot], vec![0.0_f64; n_tot], vec![0.0_f64; n_tot]];
    let mut d_t_diag = vec![vec![0.0_f64; n_tot]; 9];
    for a in 0..3 {
        for b in 0..3 {
            let gt = spectral_gradient(poisson, &t[a * 3 + b]);
            d_t_diag[a * 3 + b] = gt[a].clone();
        }
    }

    let r_mat = |i: usize, b: usize, c: usize| -> f64 {
        match (b, c) {
            (0, 0) => ricci.r_xx[i],
            (0, 1) | (1, 0) => ricci.r_xy[i],
            (0, 2) | (2, 0) => ricci.r_xz[i],
            (1, 1) => ricci.r_yy[i],
            (1, 2) | (2, 1) => ricci.r_yz[i],
            (2, 2) => ricci.r_zz[i],
            _ => 0.0,
        }
    };

    for i in 0..n_tot {
        let p4 = psi[i].powi(4).max(1e-12);
        let inv_p4 = 1.0 / p4;
        let dc = [d_chi[0][i], d_chi[1][i], d_chi[2][i]];

        let gamma = |d: usize, a: usize, b: usize| -> f64 {
            let da = if d == a { 1.0 } else { 0.0 };
            let db = if d == b { 1.0 } else { 0.0 };
            let ab = if a == b { 1.0 } else { 0.0 };
            2.0 * (da * dc[b] + db * dc[a] - ab * dc[d])
        };

        for b in 0..3 {
            let mut lap_wb = 0.0_f64;
            for a in 0..3 {
                let mut term = d_t_diag[a * 3 + b][i];
                for d in 0..3 {
                    term -= gamma(d, a, a) * t[d * 3 + b][i];
                    term -= gamma(d, a, b) * t[a * 3 + d][i];
                }
                lap_wb += term;
            }
            lap_wb *= inv_p4;

            // (1/3) nabla_b (div_g W)
            let grad_div_b = (1.0 / 3.0) * g_div[b][i];

            // tilde_R^c_b W_c = (psi^-4 R_{cb}) (psi^4 w^c) = R_{cb} w^c
            let ricci_wb = r_mat(i, b, 0) * w[0][i]
                + r_mat(i, b, 1) * w[1][i]
                + r_mat(i, b, 2) * w[2][i];

            out[b][i] = lap_wb + grad_div_b + ricci_wb;
        }
    }

    out
}

/// Applies the exact symmetric positive definite Fourier preconditioner
/// `M^{-1} = (-\Delta \delta_{ab} - (1/3) \partial_a \partial_b)^{-1}` on periodic `T^3`
/// (zeroing `k = 0`) using 4 real-pair packed 3D FFTs (instead of 6).
fn apply_flat_codazzi_preconditioner(
    poisson: &PoissonSolver3D,
    r: &[Vec<f64>; 3],
) -> [Vec<f64>; 3] {
    let n = poisson.n_grid;
    let (mut rx, ry) = poisson.fft_3d_forward_real_pair(&r[0], &r[1]);
    let mut rz: Vec<Complex64> = r[2].par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
    poisson.fft_3d_forward(&mut rz);

    let dk = 2.0 * PI / poisson.box_size;
    let half_n = n / 2;
    let k_1d: Vec<f64> = (0..n)
        .map(|i| {
            if n % 2 == 0 && i == half_n {
                0.0
            } else {
                wave_index(i, n) * dk
            }
        })
        .collect();

    let plane = n * n;
    let i_unit = Complex64::new(0.0, 1.0);
    // Overwrite rx = mx + i * my, rz = mz in-place (frees ry immediately before inverse FFTs)
    rx.par_chunks_exact_mut(plane)
        .zip(ry.par_chunks_exact(plane))
        .zip(rz.par_chunks_exact_mut(plane))
        .enumerate()
        .for_each(|(ix, ((plx, ply), plz))| {
            let kx = k_1d[ix];
            for iy in 0..n {
                let ky = k_1d[iy];
                let row = iy * n;
                for iz in 0..n {
                    let kz = k_1d[iz];
                    let k2 = kx * kx + ky * ky + kz * kz;
                    let idx = row + iz;
                    if k2 <= 1e-30 {
                        plx[idx] = Complex64::default();
                        plz[idx] = Complex64::default();
                        continue;
                    }
                    let inv_k2 = 1.0 / k2;
                    let rx_v = plx[idx];
                    let ry_v = ply[idx];
                    let rz_v = plz[idx];
                    let k_dot_r = rx_v * kx + ry_v * ky + rz_v * kz;
                    let factor = 0.25 * inv_k2 * k_dot_r;
                    let mx = (rx_v - factor * kx) * inv_k2;
                    let my = (ry_v - factor * ky) * inv_k2;
                    let mz = (rz_v - factor * kz) * inv_k2;
                    plx[idx] = mx + i_unit * my;
                    plz[idx] = mz;
                }
            }
        });
    drop(ry);

    let (ox, oy) = poisson.fft_3d_inverse_real_pair_in_place(&mut rx);
    drop(rx);
    poisson.fft_3d_inverse(&mut rz);
    let oz: Vec<f64> = rz.into_par_iter().map(|c| c.re).collect();

    [ox, oy, oz]
}

#[inline]
fn vec3_dot(a: &[Vec<f64>; 3], b: &[Vec<f64>; 3]) -> f64 {
    (0..3)
        .map(|d| {
            a[d].par_iter()
                .zip(b[d].par_iter())
                .map(|(&x, &y)| x * y)
                .sum::<f64>()
        })
        .sum()
}

/// Solves the Buchert & Carfora (2008, Eqs. 47–48) elliptic Codazzi momentum-constraint equation
/// via matrix-free Spectrally Preconditioned Conjugate Gradient (Task 9.4):
///
/// $$\left(\Delta\delta^a{}_b + \frac{1}{3}\nabla^a\nabla_b + R^a{}_b[\psi]\right) w^b = \frac{2}{3}\nabla_b\theta - \frac{8\pi G}{c^2} J_b$$
///
/// Optionally preserves the divergence-free transverse shear component `sigma_perp` measured on the
/// Eulerian mesh (`sigma_flat - sigma_long_flat`) when reconstructing total `sigma2_total_gyr2`.
#[allow(clippy::too_many_arguments)]
pub fn solve_codazzi_momentum_constraint(
    poisson: &PoissonSolver3D,
    psi6: &[f64],
    theta_gyr1: &[f64],
    momentum_source_8pig_j: Option<&[Vec<f64>; 3]>,
    sigma_flat_components: Option<&[Vec<f64>; 6]>,
    initial_w: Option<&[Vec<f64>; 3]>,
    tol: f64,
    max_iters: usize,
) -> CodazziShearSolution {
    solve_codazzi_momentum_constraint_inner(
        poisson,
        psi6,
        theta_gyr1,
        None,
        momentum_source_8pig_j,
        sigma_flat_components,
        None,
        initial_w,
        None,
        tol,
        max_iters,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_codazzi_momentum_constraint_inner(
    poisson: &PoissonSolver3D,
    psi6: &[f64],
    theta_gyr1: &[f64],
    precomputed_grad_theta: Option<&[Vec<f64>; 3]>,
    momentum_source_8pig_j: Option<&[Vec<f64>; 3]>,
    sigma_flat_components: Option<&[Vec<f64>; 6]>,
    precomputed_sigma_perp: Option<&[Vec<f64>; 6]>,
    initial_w: Option<&[Vec<f64>; 3]>,
    initial_sigma_long: Option<&[Vec<f64>; 6]>,
    tol: f64,
    max_iters: usize,
) -> CodazziShearSolution {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    assert_eq!(psi6.len(), n_tot);
    assert_eq!(theta_gyr1.len(), n_tot);

    // 1. Build physical RHS: rhs_b = (2/3) d_b theta - (8*pi*G / c^2) J_b
    let owned_grad_theta;
    let grad_theta: &[Vec<f64>; 3] = if let Some(gt) = precomputed_grad_theta {
        gt
    } else {
        owned_grad_theta = spectral_gradient(poisson, theta_gyr1);
        &owned_grad_theta
    };
    let mut b_vec = [vec![0.0_f64; n_tot], vec![0.0_f64; n_tot], vec![0.0_f64; n_tot]];

    for d in 0..3 {
        if let Some(j_src) = momentum_source_8pig_j {
            b_vec[d]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, out)| {
                    // SPD system is -d_a[psi^6 (L_flat w)^a_b] = -psi^6 * rhs_b
                    let rhs_d = (2.0 / 3.0) * grad_theta[d][i] + j_src[d][i];
                    *out = -psi6[i] * rhs_d;
                });
        } else {
            b_vec[d]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, out)| {
                    *out = -psi6[i] * ((2.0 / 3.0) * grad_theta[d][i]);
                });
        }
        // Project onto the exact orthogonal range of the skew-adjoint spectral Codazzi operator
        // (zeroing k = 0 and the 7 Nyquist-corner modes {0, N/2}^3 in O(N^3) with 0 FFTs).
        // Without this projection, pointwise multiplication psi^6 * grad(theta) leaks power into
        // the 7 Nyquist-corner nullspace modes where B(w) == 0, stalling PCG.
        project_out_codazzi_kernel(&mut b_vec[d], n);
    }

    let b_norm = vec3_dot(&b_vec, &b_vec).sqrt();
    if b_norm < 1e-30 {
        let zero_s = [
            vec![0.0_f64; n_tot],
            vec![0.0_f64; n_tot],
            vec![0.0_f64; n_tot],
            vec![0.0_f64; n_tot],
            vec![0.0_f64; n_tot],
            vec![0.0_f64; n_tot],
        ];
        return CodazziShearSolution {
            w: [vec![0.0; n_tot], vec![0.0; n_tot], vec![0.0; n_tot]],
            sigma_long_components: zero_s,
            sigma2_long_gyr2: vec![0.0; n_tot],
            sigma2_total_gyr2: vec![0.0; n_tot],
            relative_residual: 0.0,
            pcg_iters: 0,
        };
    }

    // 2. Initialize w and its conformal Killing shear sigma_long = L_flat(w)
    //    (tracked by linearity across PCG updates so the final 8-FFT shear evaluation is free!).
    let has_init_w = initial_w.is_some_and(|w0| w0[0].len() == n_tot);
    let mut w = if has_init_w {
        let w0 = initial_w.unwrap();
        [w0[0].clone(), w0[1].clone(), w0[2].clone()]
    } else {
        [vec![0.0; n_tot], vec![0.0; n_tot], vec![0.0; n_tot]]
    };

    let (mut r, mut sigma_long) = if has_init_w {
        let (bw, s0) = if let Some(s_init) = initial_sigma_long {
            let s_clone: [Vec<f64>; 6] = std::array::from_fn(|c| s_init[c].clone());
            // Already know L_flat(w0) -> B(w0) costs only 8 FFTs instead of 16!
            let bw0 = apply_divergence_psi6_shear(poisson, psi6, &s_clone);
            (bw0, s_clone)
        } else {
            apply_weighted_codazzi_spd_with_shear(poisson, psi6, &w)
        };
        let mut r0 = [vec![0.0; n_tot], vec![0.0; n_tot], vec![0.0; n_tot]];
        for d in 0..3 {
            r0[d]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, rv)| *rv = b_vec[d][i] - bw[d][i]);
        }
        (r0, s0)
    } else {
        (
            [b_vec[0].clone(), b_vec[1].clone(), b_vec[2].clone()],
            [
                vec![0.0; n_tot],
                vec![0.0; n_tot],
                vec![0.0; n_tot],
                vec![0.0; n_tot],
                vec![0.0; n_tot],
                vec![0.0; n_tot],
            ],
        )
    };

    // Symmetric congruent spectral preconditioner: M^{-1}(r) = psi^{-3} M_flat^{-1} (psi^{-3} r)
    // Strictly SPD in the Euclidean inner product and clusters eigenvalues tightly around 1.0
    // even for large spatial variations in psi^6(x).
    let inv_psi3: Vec<f64> = psi6
        .par_iter()
        .map(|&p6| 1.0 / p6.max(1e-12).sqrt())
        .collect();
    let apply_precond = |rin: &[Vec<f64>; 3]| -> [Vec<f64>; 3] {
        let mut scaled = [vec![0.0; n_tot], vec![0.0; n_tot], vec![0.0; n_tot]];
        for d in 0..3 {
            scaled[d]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, s)| *s = inv_psi3[i] * rin[d][i]);
        }
        let mut mid = apply_flat_codazzi_preconditioner(poisson, &scaled);
        for d in 0..3 {
            mid[d]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, m)| *m *= inv_psi3[i]);
        }
        mid
    };

    let mut rel_res = vec3_dot(&r, &r).sqrt() / b_norm;
    let mut pcg_iters = 0usize;

    if rel_res > tol {
        let mut z = apply_precond(&r);
        let mut p = [z[0].clone(), z[1].clone(), z[2].clone()];
        let mut rz_old = vec3_dot(&r, &z);

        for iter in 0..max_iters.max(1) {
            if rel_res <= tol {
                break;
            }
            let (ap, s_p) = apply_weighted_codazzi_spd_with_shear(poisson, psi6, &p);
            let pap = vec3_dot(&p, &ap);
            if pap <= 1e-35 {
                break;
            }
            let alpha = rz_old / pap;
            for d in 0..3 {
                w[d].par_iter_mut()
                    .zip(p[d].par_iter())
                    .for_each(|(wi, &pi)| *wi += alpha * pi);
                r[d].par_iter_mut()
                    .zip(ap[d].par_iter())
                    .for_each(|(ri, &api)| *ri -= alpha * api);
            }
            for c in 0..6 {
                sigma_long[c]
                    .par_iter_mut()
                    .zip(s_p[c].par_iter())
                    .for_each(|(si, &spi)| *si += alpha * spi);
            }
            pcg_iters = iter + 1;
            rel_res = vec3_dot(&r, &r).sqrt() / b_norm;
            if rel_res <= tol {
                break;
            }

            z = apply_precond(&r);
            let rz_new = vec3_dot(&r, &z);
            let beta = rz_new / rz_old.max(1e-35);
            for d in 0..3 {
                p[d].par_iter_mut()
                    .zip(z[d].par_iter())
                    .for_each(|(pi, &zi)| *pi = zi + beta * *pi);
            }
            rz_old = rz_new;
        }
    }

    // Project w out of conformal Killing translation & Nyquist-corner nullspace
    // (does not alter L_flat(w) = sigma_long since ker(L_flat) == {0, N/2}^3).
    for d in 0..3 {
        project_out_codazzi_kernel(&mut w[d], n);
    }

    let sigma2_long_gyr2: Vec<f64> = (0..n_tot)
        .into_par_iter()
        .map(|i| {
            let xx = sigma_long[0][i];
            let xy = sigma_long[1][i];
            let xz = sigma_long[2][i];
            let yy = sigma_long[3][i];
            let yz = sigma_long[4][i];
            let zz = sigma_long[5][i];
            0.5 * (xx * xx + yy * yy + zz * zz + 2.0 * (xy * xy + xz * xz + yz * yz))
        })
        .collect();

    // If transverse shear is precomputed (or full Eulerian shear tensor is provided), combine
    // divergence-free sigma_perp with Ricci-coupled longitudinal sigma_long.
    let sigma2_total_gyr2 = if let Some(s_perp) = precomputed_sigma_perp {
        (0..n_tot)
            .into_par_iter()
            .map(|i| {
                let xx = sigma_long[0][i] + s_perp[0][i];
                let xy = sigma_long[1][i] + s_perp[1][i];
                let xz = sigma_long[2][i] + s_perp[2][i];
                let yy = sigma_long[3][i] + s_perp[3][i];
                let yz = sigma_long[4][i] + s_perp[4][i];
                let zz = sigma_long[5][i] + s_perp[5][i];
                0.5 * (xx * xx + yy * yy + zz * zz + 2.0 * (xy * xy + xz * xz + yz * yz))
            })
            .collect()
    } else if let Some(s_flat) = sigma_flat_components {
        let mut flat_rhs = [vec![0.0; n_tot], vec![0.0; n_tot], vec![0.0; n_tot]];
        for d in 0..3 {
            if let Some(j_src) = momentum_source_8pig_j {
                flat_rhs[d]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, out)| *out = -((2.0 / 3.0) * grad_theta[d][i] + j_src[d][i]));
            } else {
                flat_rhs[d]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, out)| *out = -(2.0 / 3.0) * grad_theta[d][i]);
            }
        }
        let w_flat = apply_flat_codazzi_preconditioner(poisson, &flat_rhs);
        let s_long_flat = eval_conformal_killing_shear(poisson, &w_flat);
        (0..n_tot)
            .into_par_iter()
            .map(|i| {
                let xx = sigma_long[0][i] + (s_flat[0][i] - s_long_flat[0][i]);
                let xy = sigma_long[1][i] + (s_flat[1][i] - s_long_flat[1][i]);
                let xz = sigma_long[2][i] + (s_flat[2][i] - s_long_flat[2][i]);
                let yy = sigma_long[3][i] + (s_flat[3][i] - s_long_flat[3][i]);
                let yz = sigma_long[4][i] + (s_flat[4][i] - s_long_flat[4][i]);
                let zz = sigma_long[5][i] + (s_flat[5][i] - s_long_flat[5][i]);
                0.5 * (xx * xx + yy * yy + zz * zz + 2.0 * (xy * xy + xz * xz + yz * yz))
            })
            .collect()
    } else {
        sigma2_long_gyr2.clone()
    };

    CodazziShearSolution {
        w,
        sigma_long_components: sigma_long,
        sigma2_long_gyr2,
        sigma2_total_gyr2,
        relative_residual: rel_res,
        pcg_iters,
    }
}

/// Evaluates discrete Buchert & Carfora (2002, 2003) volume-matching / Ricci-flow dressing
/// diagnostics on the current 3D mesh state (Task 9.5).
pub fn compute_ricci_flow_dressing_diagnostics(
    psi6: &[f64],
    rho_grid: &[f64],
    ricci_geom_mpc2: &[f64],
    box_size: f64,
    om_m_bare: f64,
) -> RicciFlowDressingDiagnostics {
    let n_tot = psi6.len();
    if n_tot == 0 || rho_grid.len() != n_tot {
        return RicciFlowDressingDiagnostics::default();
    }
    let rho_mean = (rho_grid.par_iter().sum::<f64>() / (n_tot as f64)).max(1e-30);
    let has_ricci = ricci_geom_mpc2.len() == n_tot;
    let (sum_p6, sum_p6_void, cnt_void, sum_p6_halo, cnt_halo, sum_r_geom_p6) = (0..n_tot)
        .into_par_iter()
        .fold(
            || (0.0_f64, 0.0_f64, 0usize, 0.0_f64, 0usize, 0.0_f64),
            |(mut sp, mut spv, mut cv, mut sph, mut ch, mut sr), i| {
                let p6 = psi6[i];
                sp += p6;
                if has_ricci {
                    sr += p6 * ricci_geom_mpc2[i];
                }
                if rho_grid[i] < rho_mean {
                    spv += p6;
                    cv += 1;
                } else {
                    sph += p6;
                    ch += 1;
                }
                (sp, spv, cv, sph, ch, sr)
            },
        )
        .reduce(
            || (0.0, 0.0, 0, 0.0, 0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4, a.5 + b.5),
        );

    let nu_global = sum_p6 / (n_tot as f64);
    let nu_voids = if cnt_void > 0 {
        sum_p6_void / (cnt_void as f64)
    } else {
        nu_global
    };
    let nu_halos = if cnt_halo > 0 {
        sum_p6_halo / (cnt_halo as f64)
    } else {
        nu_global
    };
    let om_m_dressed = om_m_bare / nu_global.max(1e-12);
    let delta_om_r_bc = om_m_bare - om_m_dressed;

    // Effective sphere radius of the periodic box: (4*pi/3) R_eff^3 = L^3
    let r_eff = ((3.0 / (4.0 * PI)) * box_size.powi(3)).cbrt();
    let mean_r_geom = sum_r_geom_p6 / sum_p6.max(1e-30);
    let geodesic_ball_volume_excess = -(1.0 / 30.0) * mean_r_geom * r_eff * r_eff;

    RicciFlowDressingDiagnostics {
        nu_global,
        nu_voids,
        nu_halos,
        om_m_bare,
        om_m_dressed,
        delta_om_r_bc,
        geodesic_ball_volume_excess,
    }
}

/// Solves the complete Stage 9 local curvature problem at the current `TetPM` state according to
/// the active `CurvatureCouplingTier` (Tier 1: Lichnerowicz only; Tier 2/3: coupled `(\psi, w)`
/// Hamiltonian–Codazzi constraint loop with residual `< 1e-8`).
#[allow(clippy::too_many_arguments)]
pub fn solve_stage9_curvature_state(
    poisson: &PoissonSolver3D,
    pos: &[[f64; 3]],
    vel: &[[f64; 3]],
    rho_grid: &[f64],
    a_d: f64,
    h_d_inv_gyr: f64,
    om_m_bare: f64,
    tier: CurvatureCouplingTier,
    slicing: HamiltonianSlicing,
    prev_psi: Option<&[f64]>,
    prev_w: Option<&[Vec<f64>; 3]>,
) -> CurvatureFieldState {
    let n = poisson.n_grid;
    let n_tot = n * n * n;
    let kin = compute_eulerian_kinematics_on_mesh(poisson, pos, vel, rho_grid, a_d, h_d_inv_gyr);
    let (sixteen_pi_g_rho, _) = compute_16pi_g_rho_gyr2(rho_grid, a_d, poisson.units);
    let sixteen_pi_g_rho_mean = sixteen_pi_g_rho.par_iter().sum::<f64>() / (n_tot as f64);

    let tol_inner = 1e-10;
    let tol_coupled = 1e-8;

    let mut lich = solve_lichnerowicz_hamiltonian_inner(
        poisson,
        rho_grid,
        &kin.theta_gyr1,
        &kin.sigma2_flat_gyr2,
        a_d,
        slicing,
        prev_psi,
        None,
        tol_inner,
        false,
    );

    let mut codazzi_sigma2_grid = kin.sigma2_flat_gyr2.clone();
    let mut delta_sigma2_grid = vec![0.0_f64; n_tot];
    let mut coupled_iters = 1usize;
    let mut coupled_residual = lich.relative_residual;
    let mut cached_w: Option<[Vec<f64>; 3]> = None;

    if tier.has_codazzi() {
        // Precompute grad(theta), current-step flat Codazzi solution w_flat, its longitudinal
        // shear s_long_flat = L_flat(w_flat), and the divergence-free transverse residual
        // sigma_perp = sigma_flat - s_long_flat ONCE outside the coupled outer loop.
        // Starting PCG from (w_flat, s_long_flat) is accurate to O(psi^6 - 1) ~ 1e-5 at the
        // CURRENT time step, so PCG converges to 1e-10 in 1 iteration!
        let use_j = matches!(slicing, HamiltonianSlicing::ConformalNewtonian);
        let (grad_theta, w_flat, s_long_flat) = if !use_j {
            compute_flat_comoving_codazzi_from_theta(poisson, &kin.theta_gyr1)
        } else {
            let gt = spectral_gradient(poisson, &kin.theta_gyr1);
            let mut flat_rhs = [vec![0.0; n_tot], vec![0.0; n_tot], vec![0.0; n_tot]];
            for d in 0..3 {
                flat_rhs[d]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, out)| {
                        *out = -((2.0 / 3.0) * gt[d][i] + kin.momentum_source_8pig_j[d][i]);
                    });
                project_out_codazzi_kernel(&mut flat_rhs[d], n);
            }
            let wf = apply_flat_codazzi_preconditioner(poisson, &flat_rhs);
            let slf = eval_conformal_killing_shear(poisson, &wf);
            (gt, wf, slf)
        };

        let sigma_perp: [Vec<f64>; 6] = std::array::from_fn(|c| {
            kin.sigma_flat_components[c]
                .par_iter()
                .zip(s_long_flat[c].par_iter())
                .map(|(&sf, &sl)| sf - sl)
                .collect()
        });

        let _ = prev_w;
        let mut cur_w: Option<[Vec<f64>; 3]> = Some(w_flat);
        let mut cur_s_long: Option<[Vec<f64>; 6]> = Some(s_long_flat);
        let mut j_psi4_buf: [Vec<f64>; 3] = if use_j {
            [vec![0.0; n_tot], vec![0.0; n_tot], vec![0.0; n_tot]]
        } else {
            [Vec::new(), Vec::new(), Vec::new()]
        };

        for outer in 0..8 {
            // In SynchronousComoving (B&C08 fluid-orthogonal dust hypersurfaces), J_b == 0.
            // In ConformalNewtonian slicing, covariant momentum density carries the conformal
            // metric factor g_{ab}/a^2 = psi^4: J_b = rho * psi^4 * u_b.
            let j_opt = if use_j {
                for d in 0..3 {
                    j_psi4_buf[d]
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(i, out)| {
                            *out = lich.psi[i].powi(4) * kin.momentum_source_8pig_j[d][i];
                        });
                }
                Some(&j_psi4_buf)
            } else {
                None
            };

            let cod = solve_codazzi_momentum_constraint_inner(
                poisson,
                &lich.psi6,
                &kin.theta_gyr1,
                Some(&grad_theta),
                j_opt,
                None,
                Some(&sigma_perp),
                cur_w.as_ref(),
                cur_s_long.as_ref(),
                tol_inner,
                32,
            );
            let next_lich = solve_lichnerowicz_hamiltonian_inner(
                poisson,
                rho_grid,
                &kin.theta_gyr1,
                &cod.sigma2_total_gyr2,
                a_d,
                slicing,
                None,
                Some(&lich.dpsi),
                tol_inner,
                false,
            );

            let psi_diff = next_lich
                .dpsi
                .par_iter()
                .zip(lich.dpsi.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .reduce(|| 0.0, f64::max);

            coupled_iters = outer + 1;
            coupled_residual = next_lich
                .relative_residual
                .max(cod.relative_residual)
                .max(psi_diff);

            lich = next_lich;
            codazzi_sigma2_grid = cod.sigma2_total_gyr2;
            cur_w = Some(cod.w);
            cur_s_long = Some(cod.sigma_long_components);

            if coupled_residual < tol_coupled {
                break;
            }
        }
        cached_w = cur_w;

        delta_sigma2_grid = codazzi_sigma2_grid
            .par_iter()
            .zip(kin.sigma2_flat_gyr2.par_iter())
            .map(|(&sc, &sf)| sc - sf)
            .collect();
    }

    // Compute exact spectral grad(dpsi) == grad(psi) once at the end when Tier 3 CFC geodesics need it;
    // use zero-FFT 4th-order central finite differences on dpsi for Tier 1/2 diagnostics (no +1.0 cancellation).
    let grad_psi = if tier.has_cfc_geodesics() {
        spectral_gradient(poisson, &lich.dpsi)
    } else {
        gradient_fd4(&lich.dpsi, n, poisson.dx)
    };

    // Compute Buchert & Carfora (2008) diagnostics & correlation lengths
    let sum_p6: f64 = lich.psi6.par_iter().sum();
    let inv_sum_p6 = 1.0 / sum_p6.max(1e-30);
    let mean_psi6_minus_1 = sum_p6 / (n_tot as f64) - 1.0;
    let max_abs_psi6_minus_1 = lich
        .psi6
        .par_iter()
        .map(|&p6| (p6 - 1.0).abs())
        .reduce(|| 0.0, f64::max);

    let mean_ricci_riem_gyr2 = lich
        .psi6
        .par_iter()
        .zip(lich.ricci_gyr2.par_iter())
        .map(|(&p6, &r)| p6 * r)
        .sum::<f64>()
        * inv_sum_p6;

    let rms_ricci_gyr2 = (lich
        .psi6
        .par_iter()
        .zip(lich.ricci_gyr2.par_iter())
        .map(|(&p6, &r)| {
            let d = r - mean_ricci_riem_gyr2;
            p6 * d * d
        })
        .sum::<f64>()
        * inv_sum_p6)
        .sqrt();

    let mean_sigma2_codazzi_gyr2 = lich
        .psi6
        .par_iter()
        .zip(codazzi_sigma2_grid.par_iter())
        .map(|(&p6, &s2)| p6 * s2)
        .sum::<f64>()
        * inv_sum_p6;

    let mean_delta_sigma2_gyr2 = lich
        .psi6
        .par_iter()
        .zip(delta_sigma2_grid.par_iter())
        .map(|(&p6, &ds2)| p6 * ds2)
        .sum::<f64>()
        * inv_sum_p6;

    // Correlation lengths L_{nabla theta, nabla theta}, L_{delta H_E}, and L_sigma (B&C08)
    // via 4th-order periodic finite differences (0 FFTs).
    let theta_pec_sq: f64 = kin.theta_pec_gyr1.par_iter().map(|&t| t * t).sum();
    let grad_theta_sq = sum_grad_sq_fd4(&kin.theta_pec_gyr1, n, poisson.dx);
    let l_grad_theta_mpc = if grad_theta_sq > 1e-30 {
        (theta_pec_sq / grad_theta_sq).sqrt()
    } else {
        poisson.box_size
    };

    // Local Hubble fluctuation delta H_E = theta_pec / 3 (Eulerian) -> L_{delta H_E}
    // For curved metric, include conformal Hubble contrast weighted by psi^2:
    let delta_h_field: Vec<f64> = kin
        .theta_pec_gyr1
        .par_iter()
        .zip(lich.psi.par_iter())
        .map(|(&tp, &p)| (tp / 3.0) / (p * p).max(1e-6))
        .collect();
    let dh_mean = delta_h_field.par_iter().sum::<f64>() / (n_tot as f64);
    let dh_var: f64 = delta_h_field.par_iter().map(|&v| (v - dh_mean).powi(2)).sum();
    let grad_dh_sq = sum_grad_sq_fd4(&delta_h_field, n, poisson.dx);
    let l_delta_h_mpc = if grad_dh_sq > 1e-30 {
        (dh_var / grad_dh_sq).sqrt()
    } else {
        poisson.box_size
    };

    let sigma_amp: Vec<f64> = codazzi_sigma2_grid.par_iter().map(|&s2| s2.max(0.0).sqrt()).collect();
    let s_mean = sigma_amp.par_iter().sum::<f64>() / (n_tot as f64);
    let s_var: f64 = sigma_amp.par_iter().map(|&v| (v - s_mean).powi(2)).sum();
    let grad_s_sq = sum_grad_sq_fd4(&sigma_amp, n, poisson.dx);
    let l_sigma_mpc = if grad_s_sq > 1e-30 {
        (s_var / grad_s_sq).sqrt()
    } else {
        poisson.box_size
    };

    // Riemannian L^2 (RMS) pointwise Hamiltonian closure residual on T^3 using physical
    // lich.ricci_gyr2 (which already includes the homogeneous curvature zero-mode R_0).
    // Taking the L^2 norm avoids sign cancellation between overdense and underdense regions.
    let ham_res_rms = ((0..n_tot)
        .into_par_iter()
        .map(|i| {
            let p6 = lich.psi6[i];
            let r_phys = lich.ricci_gyr2[i];
            let lhs = match slicing {
                HamiltonianSlicing::SynchronousComoving => {
                    r_phys + (2.0 / 3.0) * kin.theta_gyr1[i].powi(2) - 2.0 * codazzi_sigma2_grid[i]
                        - sixteen_pi_g_rho[i]
                }
                HamiltonianSlicing::ConformalNewtonian => {
                    r_phys - (sixteen_pi_g_rho[i] - sixteen_pi_g_rho_mean)
                }
            };
            p6 * lhs * lhs
        })
        .sum::<f64>()
        * inv_sum_p6)
        .sqrt();
    let hamiltonian_closure_residual = ham_res_rms / (6.0 * h_d_inv_gyr * h_d_inv_gyr).max(1e-30);

    let dressing = compute_ricci_flow_dressing_diagnostics(
        &lich.psi6,
        rho_grid,
        &lich.ricci_geom_mpc2,
        poisson.box_size,
        om_m_bare,
    );

    let diagnostics = BuchertCarforaDiagnostics {
        mean_psi6_minus_1,
        max_abs_psi6_minus_1,
        mean_ricci_riem_gyr2,
        rms_ricci_gyr2,
        l_grad_theta_mpc,
        l_delta_h_mpc,
        l_sigma_mpc,
        hamiltonian_closure_residual,
        mean_sigma2_codazzi_gyr2,
        mean_delta_sigma2_gyr2,
        coupled_iters,
        coupled_residual,
    };

    CurvatureFieldState {
        tier,
        slicing,
        psi_grid: lich.psi,
        psi6_grid: lich.psi6,
        grad_psi,
        ricci_gyr2_grid: lich.ricci_gyr2,
        codazzi_sigma2_grid,
        delta_sigma2_grid,
        codazzi_w_grid: cached_w,
        diagnostics,
        dressing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lichnerowicz_nonlinear_manufactured_solution_to_machine_precision() {
        let n = 16usize;
        let box_size = 64.0_f64;
        let k = 2.0 * PI / box_size;
        let a_d = 0.5_f64;
        let eps = 0.12_f64; // Strongly nonlinear: psi^5 varies by >75% across the torus!

        let poisson = PoissonSolver3D::new(n, box_size, GravityUnits::default());
        let n_tot = n * n * n;
        let dx = box_size / (n as f64);

        let mut psi_exact = vec![0.0_f64; n_tot];
        let mut lap_exact = vec![0.0_f64; n_tot];
        let mut source_s = vec![0.0_f64; n_tot];

        for ix in 0..n {
            let x = (ix as f64) * dx;
            for iy in 0..n {
                let y = (iy as f64) * dx;
                for iz in 0..n {
                    let z = (iz as f64) * dx;
                    let idx = idx3d(ix, iy, iz, n);
                    let f = (k * x).cos() * (k * y).cos() * (k * z).cos();
                    let p = 1.0 + eps * f;
                    let lp = -3.0 * k * k * eps * f;
                    psi_exact[idx] = p;
                    lap_exact[idx] = lp;
                    // Exact PDE: nabla^2 psi + psi^5 S = 0  =>  S = -lap_exact / p^5
                    source_s[idx] = -lp / p.powi(5);
                }
            }
        }

        let sol = solve_lichnerowicz_from_source(&poisson, &source_s, a_d, None, 1e-12, 12);
        assert!(
            sol.relative_residual < 1e-11,
            "Lichnerowicz residual too large: {:.3e}",
            sol.relative_residual
        );
        assert!(
            sol.absorbed_zero_mode.abs() < 1e-12,
            "Manufactured zero-integral source had non-zero absorbed mode: {:.3e}",
            sol.absorbed_zero_mode
        );

        let max_psi_err = sol
            .psi
            .iter()
            .zip(psi_exact.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_psi_err < 1e-10,
            "Nonlinear Lichnerowicz psi error too large: {:.3e}",
            max_psi_err
        );

        // Verify local 3-Ricci scalar R = -8 a^-2 psi^-5 nabla^2 psi = +8 a^-2 S
        let max_ricci_err = sol
            .ricci_geom_mpc2
            .iter()
            .zip(source_s.iter())
            .map(|(&r, &s)| (r - 8.0 * s / (a_d * a_d)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_ricci_err < 1e-10,
            "Ricci scalar mismatch: {:.3e}",
            max_ricci_err
        );
    }

    #[test]
    fn test_conformal_ricci_tensor_exact_trace_and_analytic_components() {
        let n = 16usize;
        let box_size = 50.0_f64;
        let k = 2.0 * PI / box_size;
        let a_d = 0.4_f64;
        let poisson = PoissonSolver3D::new(n, box_size, GravityUnits::default());
        let n_tot = n * n * n;
        let dx = box_size / (n as f64);

        // Non-separable 3D conformal factor with non-zero mixed Hessian terms
        let mut psi = vec![0.0_f64; n_tot];
        for ix in 0..n {
            let x = (ix as f64) * dx;
            for iy in 0..n {
                let y = (iy as f64) * dx;
                for iz in 0..n {
                    let z = (iz as f64) * dx;
                    psi[idx3d(ix, iy, iz, n)] = 1.0
                        + 0.05 * (k * x + k * y).cos()
                        + 0.04 * (k * y - k * z).sin()
                        + 0.03 * (2.0 * k * z + k * x).cos();
                }
            }
        }

        let ricci = compute_conformal_ricci_tensor(&poisson, &psi, a_d);
        assert!(
            ricci.max_trace_err_mpc2 < 1e-12,
            "g^{{ij}} R_ij != R_scalar: max_err = {:.3e}",
            ricci.max_trace_err_mpc2
        );

        // Verify exact analytic off-diagonal R_xy at an arbitrary interior point
        let ix = 3usize;
        let iy = 5usize;
        let iz = 7usize;
        let x = (ix as f64) * dx;
        let y = (iy as f64) * dx;
        let z = (iz as f64) * dx;
        let p = 1.0
            + 0.05 * (k * x + k * y).cos()
            + 0.04 * (k * y - k * z).sin()
            + 0.03 * (2.0 * k * z + k * x).cos();
        let px = -0.05 * k * (k * x + k * y).sin() - 0.03 * k * (2.0 * k * z + k * x).sin();
        let py = -0.05 * k * (k * x + k * y).sin() + 0.04 * k * (k * y - k * z).cos();
        let pxy = -0.05 * k * k * (k * x + k * y).cos();
        let rxy_exact = -2.0 * pxy / p + 6.0 * px * py / (p * p);
        let rxy_num = ricci.r_xy[idx3d(ix, iy, iz, n)];
        assert!(
            (rxy_num - rxy_exact).abs() < 1e-11,
            "R_xy mismatch: num={:.6e} vs exact={:.6e}",
            rxy_num,
            rxy_exact
        );
    }

    #[test]
    fn test_codazzi_explicit_ricci_operator_matches_conformal_divergence_and_pcg_converges() {
        let n = 16usize;
        let box_size = 40.0_f64;
        let k = 2.0 * PI / box_size;
        let a_d = 1.0_f64;
        let poisson = PoissonSolver3D::new(n, box_size, GravityUnits::default());
        let n_tot = n * n * n;
        let dx = box_size / (n as f64);

        // Smooth curved metric psi(x) and smooth vector field w(x) (low modes to avoid aliasing)
        let mut psi = vec![0.0_f64; n_tot];
        let mut w_true = [vec![0.0_f64; n_tot], vec![0.0_f64; n_tot], vec![0.0_f64; n_tot]];
        let mut theta = vec![0.0_f64; n_tot];
        for ix in 0..n {
            let x = (ix as f64) * dx;
            for iy in 0..n {
                let y = (iy as f64) * dx;
                for iz in 0..n {
                    let z = (iz as f64) * dx;
                    let idx = idx3d(ix, iy, iz, n);
                    psi[idx] = 1.0 + 0.04 * (k * x).cos() - 0.03 * (k * y).sin() + 0.02 * (k * z).cos();
                    w_true[0][idx] = 0.5 * (k * x).sin() + 0.2 * (k * y).cos();
                    w_true[1][idx] = -0.4 * (k * y).cos() + 0.3 * (k * z).sin();
                    w_true[2][idx] = 0.3 * (k * z).sin() - 0.25 * (k * x).cos();
                    theta[idx] = 0.2
                        + 0.05 * (k * x).cos() * (k * y).cos()
                        + 0.03 * (k * z).sin();
                }
            }
        }
        let psi6: Vec<f64> = psi.iter().map(|&p| p.powi(6)).collect();
        let ricci = compute_conformal_ricci_tensor(&poisson, &psi, a_d);

        // 1. Verify exact B&C08 Eq. 47 identity:
        //    (tilde_Delta + 1/3 nabla nabla + tilde_R[psi]) w == psi^-6 d_a [psi^6 L_flat(w)]
        let op_explicit = apply_codazzi_operator_explicit_ricci(&poisson, &psi, &ricci, &w_true);
        let op_spd = apply_weighted_codazzi_spd(&poisson, &psi6, &w_true);

        let mut max_op_err = 0.0_f64;
        let mut max_op_norm = 0.0_f64;
        for d in 0..3 {
            for i in 0..n_tot {
                let op_div = -op_spd[d][i] / psi6[i];
                max_op_err = max_op_err.max((op_explicit[d][i] - op_div).abs());
                max_op_norm = max_op_norm.max(op_div.abs());
            }
        }
        assert!(
            max_op_err / max_op_norm.max(1e-12) < 1e-6,
            "Explicit Ricci Codazzi operator disagreed with conformal-divergence form: rel_err={:.3e}",
            max_op_err / max_op_norm.max(1e-12)
        );

        // 2. Verify spectrally preconditioned PCG converges to < 1e-10 in <= 12 iterations
        let sol = solve_codazzi_momentum_constraint(
            &poisson,
            &psi6,
            &theta,
            None,
            None,
            None,
            1e-10,
            25,
        );
        assert!(
            sol.relative_residual < 1e-10,
            "Codazzi PCG failed to reach 1e-10: {:.3e}",
            sol.relative_residual
        );
        assert!(
            sol.pcg_iters <= 12,
            "Expected fast spectral PCG convergence (<=12 iters), took {}",
            sol.pcg_iters
        );
        assert!(sol.sigma2_long_gyr2.iter().all(|&v| v.is_finite() && v >= 0.0));

        // 3. Verify exact flat-limit 1D plane wave identity: 2 * sigma^2 == (2/3) * theta_pec^2
        let ones = vec![1.0_f64; n_tot];
        let mut theta_1d = vec![0.0_f64; n_tot];
        for ix in 0..n {
            let x = (ix as f64) * dx;
            let val = 0.08 * (k * x).cos();
            for iy in 0..n {
                for iz in 0..n {
                    theta_1d[idx3d(ix, iy, iz, n)] = val;
                }
            }
        }
        let sol_1d = solve_codazzi_momentum_constraint(
            &poisson,
            &ones,
            &theta_1d,
            None,
            None,
            None,
            1e-12,
            10,
        );
        assert!(sol_1d.pcg_iters <= 2, "Flat-space preconditioner must be exact in 1-2 iters");
        for i in 0..n_tot {
            let q_1d = (2.0 / 3.0) * theta_1d[i].powi(2) - 2.0 * sol_1d.sigma2_long_gyr2[i];
            assert!(
                q_1d.abs() < 1e-12,
                "1D flat Codazzi backreaction must vanish identically, got {:.3e}",
                q_1d
            );
        }
    }

    #[test]
    fn test_coupled_hamiltonian_codazzi_loop_and_bc08_diagnostics() {
        let n = 16usize;
        let box_size = 100.0_f64;
        let k = 2.0 * PI / box_size;
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let a_d = 0.25_f64;
        let h_d = h0 / a_d.powf(1.5);
        let dx = box_size / (n as f64);

        let poisson = PoissonSolver3D::new(
            n,
            box_size,
            GravityUnits::Cosmological {
                h0_inv_gyr: h0,
                omega_m: 1.0,
            },
        );
        let n_tot = n * n * n;
        let mut pos = Vec::with_capacity(n_tot);
        let mut vel = Vec::with_capacity(n_tot);
        let mut rho = vec![0.0_f64; n_tot];

        let amp = 0.15_f64;
        let u_prefac = h_d * a_d * a_d * amp / k;
        for ix in 0..n {
            let x = (ix as f64) * dx;
            for iy in 0..n {
                let y = (iy as f64) * dx;
                for iz in 0..n {
                    let z = (iz as f64) * dx;
                    let idx = idx3d(ix, iy, iz, n);
                    pos.push([x, y, z]);
                    // Growing-mode 3D sinusoidal velocity + density
                    vel.push([
                        -u_prefac * (k * x).sin(),
                        -0.8 * u_prefac * (k * y).sin(),
                        -0.6 * u_prefac * (k * z).sin(),
                    ]);
                    rho[idx] = 1.0 + amp * ((k * x).cos() + 0.8 * (k * y).cos() + 0.6 * (k * z).cos());
                }
            }
        }

        let state = solve_stage9_curvature_state(
            &poisson,
            &pos,
            &vel,
            &rho,
            a_d,
            h_d,
            1.0,
            CurvatureCouplingTier::Tier2Codazzi,
            HamiltonianSlicing::SynchronousComoving,
            None,
            None,
        );

        assert!(
            state.diagnostics.coupled_residual < 1e-8,
            "Coupled (psi, w) residual too large: {:.3e}",
            state.diagnostics.coupled_residual
        );
        assert!(
            state.diagnostics.hamiltonian_closure_residual < 1e-8,
            "B&C08 Riemannian Hamiltonian closure violated: {:.3e}",
            state.diagnostics.hamiltonian_closure_residual
        );
        assert!(
            state.diagnostics.max_abs_psi6_minus_1 > 0.0
                && state.diagnostics.max_abs_psi6_minus_1 < 1e-2
        );
        // Verify correlation lengths are physical and match 1/k ~ 15.9 Mpc for single mode
        let inv_k = 1.0 / k;
        assert!(
            (state.diagnostics.l_grad_theta_mpc - inv_k).abs() / inv_k < 0.05,
            "L_grad_theta ({:.2}) should match 1/k ({:.2})",
            state.diagnostics.l_grad_theta_mpc,
            inv_k
        );
        assert!(
            (state.diagnostics.l_delta_h_mpc - inv_k).abs() / inv_k < 0.05,
            "L_delta_H ({:.2}) should match 1/k ({:.2})",
            state.diagnostics.l_delta_h_mpc,
            inv_k
        );
        // Verify B&C02/03 Ricci-flow dressing diagnostics
        assert!(state.dressing.nu_global > 0.99 && state.dressing.nu_global < 1.01);
        assert!(state.dressing.nu_halos > state.dressing.nu_voids);
    }

    #[test]
    fn test_conformal_newtonian_gpc_no_helmholtz_bias_and_open_ricci_sign() {
        // 1. Gpc-scale box (L = 3000 Mpc, z = 0) where unsubtracted mean density would create
        //    a ~5% Helmholtz screening bias +5*<S>*delta_psi in ConformalNewtonian slicing.
        let n = 16usize;
        let box_size = 3000.0_f64;
        let k = 2.0 * PI / box_size;
        let h0 = 70.0 * crate::vqza_native::COSM_H_0_INV_GYR;
        let a_d = 1.0_f64;
        let dx = box_size / (n as f64);
        let poisson = PoissonSolver3D::new(
            n,
            box_size,
            GravityUnits::Cosmological {
                h0_inv_gyr: h0,
                omega_m: 1.0,
            },
        );
        let n_tot = n * n * n;
        let mut rho = vec![0.0_f64; n_tot];
        let amp = 0.02_f64;
        for ix in 0..n {
            let x = (ix as f64) * dx;
            for iy in 0..n {
                for iz in 0..n {
                    rho[idx3d(ix, iy, iz, n)] = 1.0 + amp * (k * x).cos();
                }
            }
        }
        let zeros = vec![0.0_f64; n_tot];
        let sol = solve_lichnerowicz_hamiltonian(
            &poisson,
            &rho,
            &zeros,
            &zeros,
            a_d,
            HamiltonianSlicing::ConformalNewtonian,
            None,
            1e-12,
        );
        // Exact Newtonian weak-field potential: nabla^2 Phi = 4*pi*G*delta_rho = (3/2) H0^2 delta
        // => Phi = -(3/2) H0^2 amp cos(kx) / k^2, so psi - 1 = -Phi / (2 c^2) = +(3/4) H0^2 amp cos(kx) / (k^2 c^2)
        let psi_amp_expected = 0.75 * h0 * h0 * amp / (k * k * C2_MPC2_PER_GYR2);
        let psi_amp_num = sol.psi[idx3d(0, 0, 0, n)] - 1.0;
        let rel_err = (psi_amp_num - psi_amp_expected).abs() / psi_amp_expected.abs();
        assert!(
            rel_err < 1e-3,
            "ConformalNewtonian Gpc box showed Helmholtz screening bias: num={:.6e}, expected={:.6e}, rel_err={:.3e}",
            psi_amp_num,
            psi_amp_expected,
            rel_err
        );

        // 2. Open / void-dominated universe (Omega_m = 0.3, H = H0 => R_0 = 6 H0^2 (Omega_m - 1) < 0):
        //    verify physical negative <R>_{psi^6} and positive geodesic-ball volume excess!
        let poisson_open = PoissonSolver3D::new(
            n,
            100.0,
            GravityUnits::Cosmological {
                h0_inv_gyr: h0,
                omega_m: 0.3,
            },
        );
        let dx_o = 100.0 / (n as f64);
        let k_o = 2.0 * PI / 100.0;
        let mut pos_o = Vec::with_capacity(n_tot);
        let mut vel_o = Vec::with_capacity(n_tot);
        let mut rho_o = vec![0.0_f64; n_tot];
        for ix in 0..n {
            let x = (ix as f64) * dx_o;
            for iy in 0..n {
                let y = (iy as f64) * dx_o;
                for iz in 0..n {
                    let z = (iz as f64) * dx_o;
                    pos_o.push([x, y, z]);
                    vel_o.push([0.0, 0.0, 0.0]);
                    rho_o[idx3d(ix, iy, iz, n)] = 1.0 + 0.05 * (k_o * x).cos();
                }
            }
        }
        let open_state = solve_stage9_curvature_state(
            &poisson_open,
            &pos_o,
            &vel_o,
            &rho_o,
            1.0,
            h0,
            0.3,
            CurvatureCouplingTier::Tier1Riemannian,
            HamiltonianSlicing::SynchronousComoving,
            None,
            None,
        );
        let r_expected_open = 6.0 * h0 * h0 * (0.3 - 1.0);
        assert!(
            open_state.diagnostics.mean_ricci_riem_gyr2 < 0.0,
            "Open universe must have negative mean 3-Ricci scalar, got {:.3e}",
            open_state.diagnostics.mean_ricci_riem_gyr2
        );
        assert!(
            ((open_state.diagnostics.mean_ricci_riem_gyr2 - r_expected_open) / r_expected_open).abs() < 1e-3,
            "Open universe <R> mismatch: num={:.6e} vs expected={:.6e}",
            open_state.diagnostics.mean_ricci_riem_gyr2,
            r_expected_open
        );
        assert!(
            open_state.dressing.geodesic_ball_volume_excess > 0.0,
            "Negatively curved universe must have positive geodesic-ball volume excess, got {:.3e}",
            open_state.dressing.geodesic_ball_volume_excess
        );

        // 3. Nyquist-rich noisy grid: verify Codazzi PCG converges to < 1e-10 in <= 12 iters
        //    (no stall on the 7 Nyquist-corner nullspace modes).
        let mut psi6_noisy = vec![1.0_f64; n_tot];
        let mut theta_noisy = vec![0.0_f64; n_tot];
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let idx = idx3d(ix, iy, iz, n);
                    let alt = if (ix + iy + iz) % 2 == 0 { 1.0 } else { -1.0 };
                    let alt_x = if ix % 2 == 0 { 1.0 } else { -1.0 };
                    psi6_noisy[idx] = 1.0 + 0.08 * alt + 0.05 * ((ix as f64) * 2.0 * PI / (n as f64)).cos();
                    theta_noisy[idx] = 0.1 * ((ix as f64) * 2.0 * PI / (n as f64)).sin()
                        + 0.04 * alt_x * ((iy as f64) * 2.0 * PI / (n as f64)).cos();
                }
            }
        }
        let cod_noisy = solve_codazzi_momentum_constraint(
            &poisson_open,
            &psi6_noisy,
            &theta_noisy,
            None,
            None,
            None,
            1e-10,
            24,
        );
        assert!(
            cod_noisy.relative_residual < 1e-10,
            "Nyquist-rich Codazzi PCG stalled at {:.3e} after {} iters",
            cod_noisy.relative_residual,
            cod_noisy.pcg_iters
        );
        assert!(
            cod_noisy.pcg_iters <= 12,
            "Nyquist-rich Codazzi PCG took too many iters: {}",
            cod_noisy.pcg_iters
        );
    }
}
