//! 3D Fast Fourier Transform Poisson solver on the periodic 3-torus T^3
//! for closed-loop Buchert cosmology and TetPM (Tetrahedron-Particle-Mesh).
//!
//! Solves:
//!     \nabla^2 \phi(\mathbf{x}) = 4 \pi G a_D^2 (\rho(\mathbf{x}) - \langle \rho \rangle_D)
//! and evaluates gravitational acceleration:
//!     \mathbf{g}(\mathbf{x}) = -\nabla \phi(\mathbf{x})
//!
//! Features:
//! - Multi-threaded 3D FFT using `rustfft` and `rayon`.
//! - Discrete Green's function option to eliminate grid-differencing dispersion.
//! - Spectral acceleration evaluation for machine-precision force fields.
//! - Trilinear (CIC) force interpolation to arbitrary vertex coordinates.

use rayon::prelude::*;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;
use std::f64::consts::PI;
use std::sync::Arc;

/// 3D array index helper for shape (n, n, n) in row-major layout: (x * n + y) * n + z.
#[inline(always)]
pub fn idx3d(x: usize, y: usize, z: usize, n: usize) -> usize {
    (x * n + y) * n + z
}

/// Gravitational constant factor in cosmological units.
/// In units where G is explicit, or in normalized cosmological units where
/// 4 * pi * G * \bar{rho}_0 = 1.5 * H_0^2 * Omega_m.
#[derive(Clone, Copy, Debug)]
pub enum GravityUnits {
    /// Dimensionless cosmological units: 4 * pi * G = 1.5 * H0^2 * Om_m (in Gyr^-2).
    Cosmological { h0_inv_gyr: f64, omega_m: f64 },
    /// Physical SI / Astro units: four_pi_g in (km/s)^2 / (Mpc * M_sun) or custom scale.
    DirectFactor(f64),
}

impl Default for GravityUnits {
    fn default() -> Self {
        // Standard Planck 2018 fiducial: H0 = 67.74 km/s/Mpc => 0.06927 Gyr^-1, Om_m = 0.31
        let h0 = 67.74 * crate::vqza_native::COSM_H_0_INV_GYR;
        GravityUnits::Cosmological {
            h0_inv_gyr: h0,
            omega_m: 0.31,
        }
    }
}

/// Local domain-averaged metric scale and spatial curvature fields on the 3D Eulerian grid.
#[derive(Clone, Copy, Debug)]
pub struct LocalCurvatureField<'a> {
    /// Smoothed local scale ratio `a_loc(x) / a_d` on the 3D Eulerian grid (mean ~ 1.0).
    pub scale_ratio: &'a [f64],
    /// Smoothed local spatial curvature `<R>_loc(x)` [Gyr^-2] on the 3D Eulerian grid.
    pub r_curv_gyr2: &'a [f64],
}

/// High-performance 3D periodic Poisson solver for cosmological grids.
pub struct PoissonSolver3D {
    pub n_grid: usize,
    pub box_size: f64,
    pub dx: f64,
    pub units: GravityUnits,
    fft_fwd: Arc<dyn rustfft::Fft<f64>>,
    fft_inv: Arc<dyn rustfft::Fft<f64>>,
}

impl PoissonSolver3D {
    /// Creates a new 3D Poisson solver for grid resolution `n_grid^3` in periodic box `box_size`.
    pub fn new(n_grid: usize, box_size: f64, units: GravityUnits) -> Self {
        assert!(n_grid >= 4, "n_grid must be at least 4");
        assert!(box_size > 0.0, "box_size must be positive");
        let mut planner = FftPlanner::new();
        let fft_fwd = planner.plan_fft_forward(n_grid);
        let fft_inv = planner.plan_fft_inverse(n_grid);

        PoissonSolver3D {
            n_grid,
            box_size,
            dx: box_size / (n_grid as f64),
            units,
            fft_fwd,
            fft_inv,
        }
    }

    /// Evaluates 3D in-place forward FFT of complex array of size `n_grid^3`.
    pub fn fft_3d_forward(&self, data: &mut [Complex64]) {
        self.fft_3d_execute(data, false);
    }

    /// Evaluates 3D in-place inverse FFT of complex array of size `n_grid^3` (normalized by 1/N^3).
    pub fn fft_3d_inverse(&self, data: &mut [Complex64]) {
        self.fft_3d_execute(data, true);
        let norm = 1.0 / (self.n_grid * self.n_grid * self.n_grid) as f64;
        data.par_iter_mut().for_each(|v| *v *= norm);
    }

    /// Computes forward 3D FFTs of two real-valued `n_grid^3` fields simultaneously in ONE complex
    /// 3D FFT via conjugate symmetry (`H(k) = F(k) + i G(k)`), cutting FFT cost by 2x with exact
    /// machine-precision equivalence.
    pub fn fft_3d_forward_real_pair(
        &self,
        f: &[f64],
        g: &[f64],
    ) -> (Vec<Complex64>, Vec<Complex64>) {
        let n = self.n_grid;
        let n_tot = n * n * n;
        assert_eq!(f.len(), n_tot);
        assert_eq!(g.len(), n_tot);

        let mut h: Vec<Complex64> = f
            .par_iter()
            .zip(g.par_iter())
            .map(|(&fr, &gr)| Complex64::new(fr, gr))
            .collect();
        self.fft_3d_forward(&mut h);

        let plane = n * n;
        let mut f_hat = vec![Complex64::default(); n_tot];
        let mut g_hat = vec![Complex64::default(); n_tot];

        f_hat
            .par_chunks_exact_mut(plane)
            .zip(g_hat.par_chunks_exact_mut(plane))
            .enumerate()
            .for_each(|(ix, (fp, gp))| {
                let mx = if ix == 0 { 0 } else { n - ix };
                let base_p = ix * plane;
                let base_m = mx * plane;
                for iy in 0..n {
                    let my = if iy == 0 { 0 } else { n - iy };
                    let row_p = iy * n;
                    let row_m = my * n;
                    for iz in 0..n {
                        let mz = if iz == 0 { 0 } else { n - iz };
                        let hp = h[base_p + row_p + iz];
                        let hm_conj = h[base_m + row_m + mz].conj();
                        // F(k) = 0.5 * (H(k) + H*(-k))
                        // G(k) = -0.5i * (H(k) - H*(-k))
                        let sum = hp + hm_conj;
                        let diff = hp - hm_conj;
                        fp[row_p + iz] = Complex64::new(0.5 * sum.re, 0.5 * sum.im);
                        gp[row_p + iz] = Complex64::new(0.5 * diff.im, -0.5 * diff.re);
                    }
                }
            });

        (f_hat, g_hat)
    }

    /// Computes inverse 3D FFTs of two Hermitian spectra packed as `buf = F(k) + i * G(k)` in ONE
    /// complex 3D inverse FFT, returning `(Re(IFFT(buf)), Im(IFFT(buf))) = (f(x), g(x))`.
    pub fn fft_3d_inverse_real_pair_in_place(&self, buf: &mut [Complex64]) -> (Vec<f64>, Vec<f64>) {
        let n_tot = self.n_grid * self.n_grid * self.n_grid;
        assert_eq!(buf.len(), n_tot);
        self.fft_3d_inverse(buf);
        let mut f = vec![0.0_f64; n_tot];
        let mut g = vec![0.0_f64; n_tot];
        f.par_iter_mut()
            .zip(g.par_iter_mut())
            .zip(buf.par_iter())
            .for_each(|((fr, gr), c)| {
                *fr = c.re;
                *gr = c.im;
            });
        (f, g)
    }

    /// Applies a periodic 3D Gaussian low-pass filter `W_G(k) = exp(-0.5 * k^2 * R_G^2)`
    /// to two real fields simultaneously using ONE forward + ONE inverse 3D FFT (2x faster).
    pub fn smooth_field_gaussian_pair(
        &self,
        f: &[f64],
        g: &[f64],
        r_smooth_mpc: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        if r_smooth_mpc <= 0.0 {
            return (f.to_vec(), g.to_vec());
        }
        let n = self.n_grid;
        let n_tot = n * n * n;
        assert_eq!(f.len(), n_tot);
        assert_eq!(g.len(), n_tot);

        // Since W_G(k) is real and even (W_G(-k) == W_G(k)), multiplying H(k) = F(k) + i G(k)
        // directly by W_G(k) commutes with real/imaginary separation!
        let mut buf: Vec<Complex64> = f
            .par_iter()
            .zip(g.par_iter())
            .map(|(&fr, &gr)| Complex64::new(fr, gr))
            .collect();
        self.fft_3d_forward(&mut buf);

        let dk = 2.0 * PI / self.box_size;
        let half_r2 = 0.5 * r_smooth_mpc * r_smooth_mpc;
        let half_n = (n / 2) as isize;
        let n_i = n as isize;
        let k2_1d: Vec<f64> = (0..n)
            .map(|i| {
                let ii = i as isize;
                let ki = if ii <= half_n { ii } else { ii - n_i } as f64;
                let k = ki * dk;
                k * k
            })
            .collect();
        let plane = n * n;
        buf.par_chunks_exact_mut(plane)
            .enumerate()
            .for_each(|(ix, pl)| {
                let kx2 = k2_1d[ix];
                for iy in 0..n {
                    let kxy2 = kx2 + k2_1d[iy];
                    let row = iy * n;
                    for iz in 0..n {
                        let w = (-half_r2 * (kxy2 + k2_1d[iz])).exp();
                        pl[row + iz] *= w;
                    }
                }
            });

        self.fft_3d_inverse_real_pair_in_place(&mut buf)
    }

    /// Applies a periodic 3D Gaussian low-pass filter W_G(k) = exp(-0.5 * k^2 * R_G^2)
    /// in Fourier space to a scalar field of length `n_grid^3`.
    pub fn smooth_field_gaussian(&self, field: &[f64], r_smooth_mpc: f64) -> Vec<f64> {
        if r_smooth_mpc <= 0.0 {
            return field.to_vec();
        }
        let n = self.n_grid;
        let n_tot = n * n * n;
        assert_eq!(field.len(), n_tot);
        let mut buf: Vec<Complex64> = field.par_iter().map(|&v| Complex64::new(v, 0.0)).collect();
        self.fft_3d_forward(&mut buf);

        let dk = 2.0 * PI / self.box_size;
        let half_r2 = 0.5 * r_smooth_mpc * r_smooth_mpc;
        let half_n = (n / 2) as isize;
        let n_i = n as isize;
        let k2_1d: Vec<f64> = (0..n)
            .map(|i| {
                let ii = i as isize;
                let ki = if ii <= half_n { ii } else { ii - n_i } as f64;
                let k = ki * dk;
                k * k
            })
            .collect();
        let plane = n * n;
        buf.par_chunks_exact_mut(plane)
            .enumerate()
            .for_each(|(ix, pl)| {
                let kx2 = k2_1d[ix];
                for iy in 0..n {
                    let kxy2 = kx2 + k2_1d[iy];
                    let row = iy * n;
                    for iz in 0..n {
                        pl[row + iz] *= (-half_r2 * (kxy2 + k2_1d[iz])).exp();
                    }
                }
            });

        self.fft_3d_inverse(&mut buf);
        buf.into_par_iter().map(|c| c.re).collect()
    }

    /// Internal 3-pass cache-tiled, scratch-reusing parallel 3D FFT executor.
    ///
    /// Uses `process_with_scratch` to avoid per-line heap allocations and tiles contiguous `z`
    /// strips (`TILE = 8` = 128 B = 2 cache lines) in Pass 2 (Y) and Pass 3 (X) to eliminate
    /// power-of-2 stride cache-set thrashing on large grids (`256^3`, `512^3`).
    fn fft_3d_execute(&self, data: &mut [Complex64], inverse: bool) {
        const TILE: usize = 8;
        let n = self.n_grid;
        let n_sq = n * n;
        let fft = if inverse {
            Arc::clone(&self.fft_inv)
        } else {
            Arc::clone(&self.fft_fwd)
        };
        let scratch_len = fft.get_inplace_scratch_len();

        // Pass 1: 1D FFT along Z (contiguous slices of length n), one scratch buffer per plane
        data.par_chunks_exact_mut(n_sq).for_each(|x_plane| {
            let mut scratch = vec![Complex64::default(); scratch_len];
            for y in 0..n {
                let off = y * n;
                fft.process_with_scratch(&mut x_plane[off..off + n], &mut scratch);
            }
        });

        // Pass 2: 1D FFT along Y, tiled in blocks of TILE contiguous z elements for full cache-line use
        data.par_chunks_exact_mut(n_sq).for_each(|x_plane| {
            let mut tile_buf = vec![Complex64::default(); TILE * n];
            let mut scratch = vec![Complex64::default(); scratch_len];
            let mut z0 = 0usize;
            while z0 < n {
                let tlen = (n - z0).min(TILE);
                for y in 0..n {
                    let src_row = &x_plane[y * n + z0..y * n + z0 + tlen];
                    for dz in 0..tlen {
                        tile_buf[dz * n + y] = src_row[dz];
                    }
                }
                for dz in 0..tlen {
                    let off = dz * n;
                    fft.process_with_scratch(&mut tile_buf[off..off + n], &mut scratch);
                }
                for y in 0..n {
                    let dst_row = &mut x_plane[y * n + z0..y * n + z0 + tlen];
                    for dz in 0..tlen {
                        dst_row[dz] = tile_buf[dz * n + y];
                    }
                }
                z0 += TILE;
            }
        });

        // Pass 3: 1D FFT along X, parallelized over (y, z_tile) with TILE contiguous z loads/stores
        let n_z_tiles = (n + TILE - 1) / TILE;
        let base_addr = data.as_mut_ptr() as usize;
        (0..(n * n_z_tiles)).into_par_iter().for_each(|task_idx| {
            let y = task_idx / n_z_tiles;
            let z0 = (task_idx % n_z_tiles) * TILE;
            let tlen = (n - z0).min(TILE);
            let mut tile_buf = vec![Complex64::default(); tlen * n];
            let mut scratch = vec![Complex64::default(); scratch_len];
            let y_z0 = y * n + z0;
            let ptr = base_addr as *mut Complex64;
            unsafe {
                for x in 0..n {
                    let row_ptr = ptr.add(x * n_sq + y_z0);
                    for dz in 0..tlen {
                        tile_buf[dz * n + x] = *row_ptr.add(dz);
                    }
                }
                for dz in 0..tlen {
                    let off = dz * n;
                    fft.process_with_scratch(&mut tile_buf[off..off + n], &mut scratch);
                }
                for x in 0..n {
                    let row_ptr = ptr.add(x * n_sq + y_z0);
                    for dz in 0..tlen {
                        *row_ptr.add(dz) = tile_buf[dz * n + x];
                    }
                }
            }
        });
    }

    /// Solves the Buchert-closed-loop Poisson equation:
    /// Returns (potential \phi, force_x, force_y, force_z) on the 3D grid.
    ///
    /// Parameters:
    /// - `rho`: Real density field on the grid of size n_grid^3.
    /// - `a_d`: Current domain effective scale factor a_D(t).
    /// - `use_discrete_greens`: If true, uses standard 7-point Laplacian kernel
    ///   4/dx^2 * sum sin^2(k_i * dx / 2), which eliminates grid differencing errors.
    pub fn solve_poisson_and_forces(
        &self,
        rho: &[f64],
        a_d: f64,
        use_discrete_greens: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        self.solve_poisson_and_forces_with_local_curvature(rho, a_d, use_discrete_greens, None)
    }

    /// Solves the Buchert-closed-loop Poisson equation with optional local domain scale & curvature:
    ///   \nabla^2 \phi = 4\pi G \bar{\rho}_0 a_D [ s(x)\delta(x) - <s\delta> ]
    ///                 + (1/6) a_D^4 [ R_loc(x) - <R_loc> ]
    /// where `s(x) = a_loc(x) / a_D` and `R_loc(x)` are smooth Eulerian domain fields.
    /// Zeroing the k = 0 mode in Fourier space enforces exact periodic T^3 zero-mean force.
    pub fn solve_poisson_and_forces_with_local_curvature(
        &self,
        rho: &[f64],
        a_d: f64,
        use_discrete_greens: bool,
        local_curv: Option<LocalCurvatureField<'_>>,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.n_grid;
        let total_cells = n * n * n;
        assert_eq!(rho.len(), total_cells);
        if let Some(lc) = local_curv {
            assert_eq!(lc.scale_ratio.len(), total_cells);
            assert_eq!(lc.r_curv_gyr2.len(), total_cells);
        }

        // 1. Mean density subtraction to satisfy periodic torus T^3 constraint: <delta_rho> = 0
        let sum_rho: f64 = rho.par_iter().sum();
        let rho_mean = sum_rho / (total_cells as f64);
        let inv_mean = if rho_mean > 1e-30 { 1.0 / rho_mean } else { 1.0 };

        let (factor_4pi_g, normalize_by_mean) = match self.units {
            GravityUnits::Cosmological {
                h0_inv_gyr,
                omega_m,
            } => (1.5 * h0_inv_gyr * h0_inv_gyr * omega_m, true),
            GravityUnits::DirectFactor(f) => (f, false),
        };

        // Source prefactor in supercomoving time d\tau = dt / a_D^2: (3/2) H_0^2 \Omega_m0 * a_D
        let source_scale = factor_4pi_g * a_d;
        let curv_scale = (1.0 / 6.0) * a_d.powi(4);

        // Convert combined density + local curvature source to complex grid.
        // Note: k = 0 mode is zeroed in Fourier space below, subtracting the T^3 mean identically.
        let mut fourier_grid: Vec<Complex64> = if let Some(lc) = local_curv {
            rho.par_iter()
                .zip(lc.scale_ratio.par_iter().zip(lc.r_curv_gyr2.par_iter()))
                .map(|(&r, (&s_loc, &r_loc))| {
                    let d = if normalize_by_mean {
                        (r - rho_mean) * inv_mean
                    } else {
                        r - rho_mean
                    };
                    let s_clamped = s_loc.clamp(0.2, 5.0);
                    let src = source_scale * (s_clamped * d) + curv_scale * r_loc;
                    Complex64::new(src, 0.0)
                })
                .collect()
        } else {
            rho.par_iter()
                .map(|&r| {
                    let d = if normalize_by_mean {
                        (r - rho_mean) * inv_mean
                    } else {
                        r - rho_mean
                    };
                    Complex64::new(source_scale * d, 0.0)
                })
                .collect()
        };

        // 2. Forward 3D FFT: source(x) -> source(k)
        self.fft_3d_forward(&mut fourier_grid);

        let two_pi_over_l = 2.0 * PI / self.box_size;
        let dx = self.dx;
        let plane_size = n * n;

        // 3. Convert source(k) -> phi(k) IN-PLACE inside fourier_grid (saves 48 B/cell vs 5 Complex64 grids)
        fourier_grid
            .par_chunks_exact_mut(plane_size)
            .enumerate()
            .for_each(|(x, plane)| {
                let kx_idx = if x <= n / 2 { x as f64 } else { x as f64 - n as f64 };
                let kx = kx_idx * two_pi_over_l;
                let sx = (0.5 * kx * dx).sin();

                for y in 0..n {
                    let ky_idx = if y <= n / 2 { y as f64 } else { y as f64 - n as f64 };
                    let ky = ky_idx * two_pi_over_l;
                    let sy = (0.5 * ky * dx).sin();

                    for z in 0..n {
                        let yz_idx = y * n + z;
                        if x == 0 && y == 0 && z == 0 {
                            plane[yz_idx] = Complex64::default();
                            continue;
                        }
                        let kz_idx = if z <= n / 2 { z as f64 } else { z as f64 - n as f64 };
                        let kz = kz_idx * two_pi_over_l;
                        let k_sq = if use_discrete_greens {
                            let sz = (0.5 * kz * dx).sin();
                            (4.0 / (dx * dx)) * (sx * sx + sy * sy + sz * sz)
                        } else {
                            kx * kx + ky * ky + kz * kz
                        };
                        plane[yz_idx] = -plane[yz_idx] / k_sq;
                    }
                }
            });

        // 4. Compute (gx, gy) and (gz, phi) via 2 packed real-pair inverse 3D FFTs (instead of 4)
        let eff_k_table: Vec<f64> = (0..n)
            .map(|i| {
                if n % 2 == 0 && i == n / 2 {
                    0.0
                } else {
                    let k_idx = if i <= n / 2 { i as f64 } else { i as f64 - n as f64 };
                    (k_idx * two_pi_over_l * dx).sin() / dx
                }
            })
            .collect();

        // 4a. Pack gx(k) + i * gy(k) = (eff_ky - i * eff_kx) * phi(k) -> (gx(x), gy(x))
        let mut work_buf = vec![Complex64::default(); total_cells];
        work_buf
            .par_chunks_exact_mut(plane_size)
            .zip(fourier_grid.par_chunks_exact(plane_size))
            .enumerate()
            .for_each(|(x, (dst_plane, phi_plane))| {
                let eff_kx = eff_k_table[x];
                for y in 0..n {
                    let factor = Complex64::new(eff_k_table[y], -eff_kx);
                    let row_off = y * n;
                    for z in 0..n {
                        dst_plane[row_off + z] = factor * phi_plane[row_off + z];
                    }
                }
            });
        let (gx_real, gy_real) = self.fft_3d_inverse_real_pair_in_place(&mut work_buf);
        drop(work_buf);

        // 4b. Pack gz(k) + i * phi(k) = i * (1 - eff_kz) * phi(k) IN-PLACE -> (gz(x), phi(x))
        fourier_grid
            .par_chunks_exact_mut(plane_size)
            .for_each(|phi_plane| {
                for y in 0..n {
                    let row_off = y * n;
                    for z in 0..n {
                        let factor = Complex64::new(0.0, 1.0 - eff_k_table[z]);
                        phi_plane[row_off + z] *= factor;
                    }
                }
            });
        let (gz_real, phi_real) = self.fft_3d_inverse_real_pair_in_place(&mut fourier_grid);

        (phi_real, gx_real, gy_real, gz_real)
    }

    /// Projects per-domain scale factor ratio `a_k / a_d` and spatial curvature `<R>_k`
    /// from Lagrangian vertices onto the 3D Eulerian grid via CIC trilinear deposition
    /// followed by normalized Gaussian convolution (`smooth(num) / smooth(weight)`).
    /// This avoids sharp inter-domain jumps and empty-void division-by-zero artifacts.
    pub fn deposit_smoothed_domain_fields(
        &self,
        pos: &[[f64; 3]],
        vertex_basin_id: &[usize],
        a_sub: &[f64],
        r_curv_sub_gyr2: &[f64],
        a_d: f64,
        r_smooth_mpc: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let n_cells = self.n_grid * self.n_grid * self.n_grid;
        assert_eq!(pos.len(), vertex_basin_id.len());
        let inv_ad = 1.0 / a_d.max(1e-8);

        let mut w_grid = vec![0.0_f64; n_cells];
        let mut s_num = vec![0.0_f64; n_cells];
        let mut r_num = vec![0.0_f64; n_cells];

        for (p, &bid) in pos.iter().zip(vertex_basin_id.iter()) {
            let s_val = (a_sub[bid] * inv_ad).clamp(0.2, 5.0);
            let r_val = r_curv_sub_gyr2[bid];
            let (indices, weights) = self.trilinear_stencil(*p);
            for c in 0..8 {
                let idx = indices[c];
                let w = weights[c];
                w_grid[idx] += w;
                s_num[idx] += w * s_val;
                r_num[idx] += w * r_val;
            }
        }

        let r_eff = r_smooth_mpc.max(1.5 * self.dx);
        let w_smooth = self.smooth_field_gaussian(&w_grid, r_eff);
        let s_smooth = self.smooth_field_gaussian(&s_num, r_eff);
        let r_smooth = self.smooth_field_gaussian(&r_num, r_eff);

        let mut scale_grid = vec![1.0_f64; n_cells];
        let mut r_curv_grid = vec![0.0_f64; n_cells];
        for i in 0..n_cells {
            let w = w_smooth[i];
            if w > 1e-12 {
                scale_grid[i] = (s_smooth[i] / w).clamp(0.2, 5.0);
                r_curv_grid[i] = r_smooth[i] / w;
            }
        }
        (scale_grid, r_curv_grid)
    }

    /// Computes periodic 8-corner trilinear (CIC) grid indices and weights for `pos \in [0, box_size)^3`.
    #[inline]
    fn trilinear_stencil(&self, pos: [f64; 3]) -> ([usize; 8], [f64; 8]) {
        let n = self.n_grid;
        let l = self.box_size;
        let inv_dx = (n as f64) / l;

        let rx = pos[0].rem_euclid(l);
        let ry = pos[1].rem_euclid(l);
        let rz = pos[2].rem_euclid(l);

        let fx = rx * inv_dx;
        let fy = ry * inv_dx;
        let fz = rz * inv_dx;

        let ix0 = (fx.floor() as usize) % n;
        let iy0 = (fy.floor() as usize) % n;
        let iz0 = (fz.floor() as usize) % n;

        let ix1 = (ix0 + 1) % n;
        let iy1 = (iy0 + 1) % n;
        let iz1 = (iz0 + 1) % n;

        let tx = fx - fx.floor();
        let ty = fy - fy.floor();
        let tz = fz - fz.floor();

        let indices = [
            idx3d(ix0, iy0, iz0, n),
            idx3d(ix0, iy0, iz1, n),
            idx3d(ix0, iy1, iz0, n),
            idx3d(ix0, iy1, iz1, n),
            idx3d(ix1, iy0, iz0, n),
            idx3d(ix1, iy0, iz1, n),
            idx3d(ix1, iy1, iz0, n),
            idx3d(ix1, iy1, iz1, n),
        ];

        let weights = [
            (1.0 - tx) * (1.0 - ty) * (1.0 - tz),
            (1.0 - tx) * (1.0 - ty) * tz,
            (1.0 - tx) * ty * (1.0 - tz),
            (1.0 - tx) * ty * tz,
            tx * (1.0 - ty) * (1.0 - tz),
            tx * (1.0 - ty) * tz,
            tx * ty * (1.0 - tz),
            tx * ty * tz,
        ];

        (indices, weights)
    }

    #[inline]
    fn sample_stencil(field: &[f64], indices: &[usize; 8], weights: &[f64; 8]) -> f64 {
        indices
            .iter()
            .zip(weights.iter())
            .map(|(&idx, &w)| w * field[idx])
            .sum()
    }

    /// Trilinearly interpolates a periodic 3D scalar field (such as gravitational potential `phi_grid`)
    /// to an arbitrary coordinate `pos = [x, y, z] \in [0, box_size)^3`.
    #[inline]
    pub fn interpolate_scalar_at(&self, field: &[f64], pos: [f64; 3]) -> f64 {
        let (indices, weights) = self.trilinear_stencil(pos);
        Self::sample_stencil(field, &indices, &weights)
    }

    /// Trilinearly interpolates grid vector force field `(gx, gy, gz)` to an arbitrary
    /// periodic coordinate `pos = [x, y, z] \in [0, box_size)^3`.
    #[inline]
    pub fn interpolate_force_at(
        &self,
        gx: &[f64],
        gy: &[f64],
        gz: &[f64],
        pos: [f64; 3],
    ) -> [f64; 3] {
        let (indices, weights) = self.trilinear_stencil(pos);
        [
            Self::sample_stencil(gx, &indices, &weights),
            Self::sample_stencil(gy, &indices, &weights),
            Self::sample_stencil(gz, &indices, &weights),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sinusoidal_wave_poisson_analytical() {
        let n = 32usize;
        let box_size = 1.0_f64;
        let four_pi_g = 1.0_f64;
        let solver = PoissonSolver3D::new(n, box_size, GravityUnits::DirectFactor(four_pi_g));

        let k_mode = 2.0; // 2 wavelengths in box
        let k_phys = k_mode * 2.0 * PI / box_size;
        let amp = 0.5_f64;

        // rho(x) = rho_mean + amp * cos(k * x)
        let mut rho = vec![0.0_f64; n * n * n];
        for ix in 0..n {
            let x = (ix as f64 + 0.5) * (box_size / n as f64);
            let val = 1.0 + amp * (k_phys * x).cos();
            for iy in 0..n {
                for iz in 0..n {
                    rho[idx3d(ix, iy, iz, n)] = val;
                }
            }
        }

        let a_d = 1.0_f64;
        let (phi, gx, _, _) = solver.solve_poisson_and_forces(&rho, a_d, false);

        // Analytical solution:
        // nabla^2 phi = d^2 phi / dx^2 = amp * cos(k * x)
        // => phi(x) = - (amp / k^2) * cos(k * x)
        // g_x = - d phi / dx = - (amp / k) * sin(k * x)
        for ix in 0..n {
            let x = (ix as f64 + 0.5) * (box_size / n as f64);
            let expected_phi = -(amp / (k_phys * k_phys)) * (k_phys * x).cos();
            let expected_gx = -(amp / k_phys) * (k_phys * x).sin();

            let idx = idx3d(ix, 0, 0, n);
            let diff_phi = (phi[idx] - expected_phi).abs();
            let diff_gx = (gx[idx] - expected_gx).abs();

            assert!(
                diff_phi < 1e-4,
                "Potential mismatch at x={}: got {}, expected {}",
                x,
                phi[idx],
                expected_phi
            );
            assert!(
                diff_gx < 1e-3,
                "Force mismatch at x={}: got {}, expected {}",
                x,
                gx[idx],
                expected_gx
            );
        }

        // Verify scalar interpolation agrees identically with force potential slope at off-grid point
        let dx = box_size / (n as f64);
        let p_test = [3.4 * dx, 1.2 * dx, 5.7 * dx];
        let phi_interp = solver.interpolate_scalar_at(&phi, p_test);
        let expected_interp =
            -(amp / (k_phys * k_phys)) * (k_phys * (p_test[0] + 0.5 * dx)).cos();
        assert!(
            (phi_interp - expected_interp).abs() < 5e-4,
            "Interpolated potential {} != analytical {}",
            phi_interp,
            expected_interp
        );
    }
}

