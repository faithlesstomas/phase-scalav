//! Lagrangian phase-space sheet in Structure of Arrays (SoA) layout.
//!
//! Array index is a material label on the regular reference grid; `x/y/z` and `vx/vy/vz` store
//! its mapped position and velocity. The labels stay attached to the same Kuhn connectivity as
//! the sheet stretches and folds. `from_grafic_dir` applies the initial displacement, so the
//! mapped input positions need not equal the unperturbed reference coordinates.

use crate::grafic::read_grafic_cube;
use crate::kuhn::{eval_tetrahedron_fluxes, KUHN_TETS};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

#[derive(Clone, Copy, Default, Debug)]
pub struct DomainScalars {
    pub domain_id: usize,
    pub vol_tot: f64,
    pub i_av: f64,
    pub i_sq_av: f64,
    pub ii_av: f64,
    pub iii_av: f64,
    pub q_backreaction: f64,
    pub f_inverted: f64,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct BoxTotals {
    pub total_volume: f64,
    pub mean_i: f64,
    pub mean_ii: f64,
    pub mean_iii: f64,
    pub mean_q: f64,
    pub total_inverted_fraction: f64,
}

/// Discrete six-dimensional sheet `q -> (x(q), v(q))` on a periodic cubic domain.
pub struct PhaseSpaceSheet {
    pub n_grid: usize,
    pub box_size: f64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
    pub psi_x: Vec<f64>,
    pub psi_y: Vec<f64>,
    pub psi_z: Vec<f64>,
}

impl PhaseSpaceSheet {
    #[inline(always)]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.n_grid + j) * self.n_grid + k
    }

    /// Creates an unperturbed regular Cartesian grid with zero velocity.
    pub fn new_unperturbed(n_grid: usize, box_size: f64) -> Self {
        let n_total = n_grid * n_grid * n_grid;
        let mut x = vec![0.0; n_total];
        let mut y = vec![0.0; n_total];
        let mut z = vec![0.0; n_total];
        let dx = box_size / n_grid as f64;

        for i in 0..n_grid {
            for j in 0..n_grid {
                for k in 0..n_grid {
                    let idx = (i * n_grid + j) * n_grid + k;
                    x[idx] = i as f64 * dx;
                    y[idx] = j as f64 * dx;
                    z[idx] = k as f64 * dx;
                }
            }
        }

        PhaseSpaceSheet {
            n_grid,
            box_size,
            x,
            y,
            z,
            vx: vec![0.0; n_total],
            vy: vec![0.0; n_total],
            vz: vec![0.0; n_total],
            psi_x: vec![0.0; n_total],
            psi_y: vec![0.0; n_total],
            psi_z: vec![0.0; n_total],
        }
    }

    /// Advances the phase-space sheet analytically according to linear Lagrangian perturbation theory (Zel'dovich / RZA)
    /// in an Einstein-de Sitter (EdS) universe from scale factor `a_from` to `a_to`.
    pub fn advance_analytic_eds(&mut self, a_from: f64, a_to: f64) {
        let f_grow = a_to / a_from;
        let v_scale = (a_to / a_from).sqrt();
        let dx = self.box_size / self.n_grid as f64;
        let l = self.box_size;

        for ix in 0..self.n_grid {
            let qx = ix as f64 * dx;
            for iy in 0..self.n_grid {
                let qy = iy as f64 * dx;
                for iz in 0..self.n_grid {
                    let qz = iz as f64 * dx;
                    let idx = self.idx(ix, iy, iz);
                    self.x[idx] = (qx + f_grow * self.psi_x[idx]).rem_euclid(l);
                    self.y[idx] = (qy + f_grow * self.psi_y[idx]).rem_euclid(l);
                    self.z[idx] = (qz + f_grow * self.psi_z[idx]).rem_euclid(l);
                    self.vx[idx] *= v_scale;
                    self.vy[idx] *= v_scale;
                    self.vz[idx] *= v_scale;
                }
            }
        }
    }

    /// Sets an analytical sinusoidal velocity field:
    /// v_x = A * sin(kx * x), v_y = 0, v_z = 0 (or arbitrary k)
    /// Used for exact verification of Stokes theorem.
    pub fn apply_sinusoidal_wave(&mut self, kx: f64, ky: f64, kz: f64, amp: f64) {
        let n_total = self.n_grid * self.n_grid * self.n_grid;
        for idx in 0..n_total {
            let phase = kx * self.x[idx] + ky * self.y[idx] + kz * self.z[idx];
            let s = amp * phase.sin();
            self.vx[idx] = s;
            self.vy[idx] = 0.0;
            self.vz[idx] = 0.0;
        }
    }

    /// Loads mpgrafic directory containing `ic_velcx`, `ic_velcy`, `ic_velcz`
    /// and displacement files `ic_poscx`, `ic_poscy`, `ic_poscz` (if present).
    pub fn from_grafic_dir(dir: &Path) -> Result<Self, String> {
        let path_vx = dir.join("ic_velcx");
        let path_vy = dir.join("ic_velcy");
        let path_vz = dir.join("ic_velcz");

        let (hdr_x, vx) = read_grafic_cube(&path_vx)?;
        let (_, vy) = read_grafic_cube(&path_vy)?;
        let (_, vz) = read_grafic_cube(&path_vz)?;

        assert_eq!(hdr_x.nx, hdr_x.ny);
        assert_eq!(hdr_x.nx, hdr_x.nz);
        let n_grid = hdr_x.nx;
        let box_size = (n_grid as f64) * hdr_x.dx;
        let dx = hdr_x.dx;

        let path_px = dir.join("ic_poscx");
        let path_py = dir.join("ic_poscy");
        let path_pz = dir.join("ic_poscz");

        let mut sheet = Self::new_unperturbed(n_grid, box_size);
        sheet.vx = vx;
        sheet.vy = vy;
        sheet.vz = vz;

        let n_total = n_grid * n_grid * n_grid;
        if path_px.exists() && path_py.exists() && path_pz.exists() {
            let (_, px) = read_grafic_cube(&path_px)?;
            let (_, py) = read_grafic_cube(&path_py)?;
            let (_, pz) = read_grafic_cube(&path_pz)?;

            let h_inv = 100.0 / hdr_x.h0.max(1.0);
            for idx in 0..n_total {
                // In MUSIC/GRAFIC2, ic_posc is in comoving Mpc/h; convert to physical Mpc via 1/h = 100/H0
                sheet.psi_x[idx] = px[idx] * h_inv;
                sheet.psi_y[idx] = py[idx] * h_inv;
                sheet.psi_z[idx] = pz[idx] * h_inv;
            }
        } else {
            // Reconstruct displacement field from velocities via linear Zel'dovich theory:
            // v_pec = a_start * H(a_start) * Psi
            let a_start = hdr_x.astart.max(1e-4);
            let h_start_kmsmpc = hdr_x.h0 / a_start.powf(1.5);
            let v_to_disp = 1.0 / (a_start * h_start_kmsmpc);

            for idx in 0..n_total {
                sheet.psi_x[idx] = sheet.vx[idx] * v_to_disp;
                sheet.psi_y[idx] = sheet.vy[idx] * v_to_disp;
                sheet.psi_z[idx] = sheet.vz[idx] * v_to_disp;
            }
        }

        // Apply initial Lagrangian displacement to sheet coordinates
        for ix in 0..n_grid {
            let qx = ix as f64 * dx;
            for iy in 0..n_grid {
                let qy = iy as f64 * dx;
                for iz in 0..n_grid {
                    let qz = iz as f64 * dx;
                    let idx = sheet.idx(ix, iy, iz);
                    sheet.x[idx] = (qx + sheet.psi_x[idx]).rem_euclid(box_size);
                    sheet.y[idx] = (qy + sheet.psi_y[idx]).rem_euclid(box_size);
                    sheet.z[idx] = (qz + sheet.psi_z[idx]).rem_euclid(box_size);
                }
            }
        }

        Ok(sheet)
    }

    /// Loads raw float32 binary velocity array (shape: n_grid^3 * 3).
    pub fn from_flat_vel_file(path: &Path, n_grid: usize, box_size: f64) -> Result<Self, String> {
        let mut file = BufReader::new(
            File::open(path).map_err(|e| format!("Failed to open {:?}: {}", path, e))?,
        );
        let n_total = n_grid * n_grid * n_grid;
        let mut buf = vec![0u8; n_total * 3 * 4];
        file.read_exact(&mut buf)
            .map_err(|e| format!("Failed to read flat vel: {}", e))?;

        let mut sheet = Self::new_unperturbed(n_grid, box_size);
        for idx in 0..n_total {
            let offset = idx * 12;
            let vx = f32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap()) as f64;
            let vy = f32::from_le_bytes(buf[offset + 4..offset + 8].try_into().unwrap()) as f64;
            let vz = f32::from_le_bytes(buf[offset + 8..offset + 12].try_into().unwrap()) as f64;
            sheet.vx[idx] = vx;
            sheet.vy[idx] = vy;
            sheet.vz[idx] = vz;
        }

        Ok(sheet)
    }

    /// Computes volume-weighted scalars for n_domains^3 cubic domains
    /// using Kuhn tetrahedron simplicial decomposition in parallel with rayon.
    pub fn compute_domain_averages(
        &self,
        n_domains: usize,
        unit_scale: f64,
    ) -> (Vec<DomainScalars>, BoxTotals) {
        assert_eq!(
            self.n_grid % n_domains,
            0,
            "n_grid ({}) must be divisible by n_domains ({})",
            self.n_grid,
            n_domains
        );

        let cells_per_dom = self.n_grid / n_domains;
        let tets_per_dom = (cells_per_dom * cells_per_dom * cells_per_dom * 6) as f64;
        let inv_box = 1.0 / self.box_size;
        let total_domains = n_domains * n_domains * n_domains;

        let s1 = unit_scale;
        let s2 = s1 * s1;
        let s3 = s2 * s1;

        let domains: Vec<DomainScalars> = (0..total_domains)
            .into_par_iter()
            .map(|dom_idx| {
                let d_i = dom_idx / (n_domains * n_domains);
                let d_j = (dom_idx / n_domains) % n_domains;
                let d_k = dom_idx % n_domains;

                let mut vol_sum = 0.0_f64;
                let mut i_sum = 0.0_f64;
                let mut i_sq_sum = 0.0_f64;
                let mut ii_sum = 0.0_f64;
                let mut iii_sum = 0.0_f64;
                let mut inverted_count = 0usize;

                for ci in (d_i * cells_per_dom)..((d_i + 1) * cells_per_dom) {
                    let ci_next = (ci + 1) % self.n_grid;
                    for cj in (d_j * cells_per_dom)..((d_j + 1) * cells_per_dom) {
                        let cj_next = (cj + 1) % self.n_grid;
                        for ck in (d_k * cells_per_dom)..((d_k + 1) * cells_per_dom) {
                            let ck_next = (ck + 1) % self.n_grid;

                            let corners = [
                                [
                                    [self.idx(ci, cj, ck), self.idx(ci, cj, ck_next)],
                                    [self.idx(ci, cj_next, ck), self.idx(ci, cj_next, ck_next)],
                                ],
                                [
                                    [self.idx(ci_next, cj, ck), self.idx(ci_next, cj, ck_next)],
                                    [
                                        self.idx(ci_next, cj_next, ck),
                                        self.idx(ci_next, cj_next, ck_next),
                                    ],
                                ],
                            ];

                            for tet in &KUHN_TETS {
                                let v = [
                                    corners[tet[0].0][tet[0].1][tet[0].2],
                                    corners[tet[1].0][tet[1].1][tet[1].2],
                                    corners[tet[2].0][tet[2].1][tet[2].2],
                                    corners[tet[3].0][tet[3].1][tet[3].2],
                                ];

                                let pos = [
                                    [self.x[v[0]], self.y[v[0]], self.z[v[0]]],
                                    [self.x[v[1]], self.y[v[1]], self.z[v[1]]],
                                    [self.x[v[2]], self.y[v[2]], self.z[v[2]]],
                                    [self.x[v[3]], self.y[v[3]], self.z[v[3]]],
                                ];

                                let vel = [
                                    [self.vx[v[0]], self.vy[v[0]], self.vz[v[0]]],
                                    [self.vx[v[1]], self.vy[v[1]], self.vz[v[1]]],
                                    [self.vx[v[2]], self.vy[v[2]], self.vz[v[2]]],
                                    [self.vx[v[3]], self.vy[v[3]], self.vz[v[3]]],
                                ];

                                let (vol_signed, flux_i, flux_ii, flux_iii) =
                                    eval_tetrahedron_fluxes(&pos, &vel, self.box_size, inv_box);

                                if vol_signed <= 0.0 {
                                    inverted_count += 1;
                                }

                                vol_sum += vol_signed;
                                i_sum += flux_i;
                                if vol_signed.abs() > 1e-18 {
                                    i_sq_sum += (flux_i * flux_i) / vol_signed;
                                }
                                ii_sum += flux_ii;
                                iii_sum += flux_iii;
                            }
                        }
                    }
                }

                let inv_vol = if vol_sum.abs() > 1e-30 {
                    1.0 / vol_sum
                } else {
                    0.0
                };
                let i_av = (i_sum * inv_vol) * s1;
                let i_sq_av = (i_sq_sum * inv_vol) * s2;
                let ii_av = (ii_sum * inv_vol) * s2;
                let iii_av = (iii_sum * inv_vol) * s3;
                let q_backreaction = 2.0 * ii_av - (2.0 / 3.0) * i_av * i_av;

                DomainScalars {
                    domain_id: dom_idx,
                    vol_tot: vol_sum,
                    i_av,
                    i_sq_av,
                    ii_av,
                    iii_av,
                    q_backreaction,
                    f_inverted: (inverted_count as f64) / tets_per_dom,
                }
            })
            .collect();

        // Box global averages
        let mut total_vol = 0.0_f64;
        let mut total_i = 0.0_f64;
        let mut total_ii = 0.0_f64;
        let mut total_iii = 0.0_f64;
        let mut total_inv_count = 0.0_f64;

        for d in &domains {
            total_vol += d.vol_tot;
            total_i += d.vol_tot * d.i_av;
            total_ii += d.vol_tot * d.ii_av;
            total_iii += d.vol_tot * d.iii_av;
            total_inv_count += d.f_inverted;
        }

        let inv_box_vol = if total_vol > 1e-30 {
            1.0 / total_vol
        } else {
            0.0
        };

        let mean_i = total_i * inv_box_vol;
        let mean_ii = total_ii * inv_box_vol;
        let mean_iii = total_iii * inv_box_vol;
        let mean_q = 2.0 * mean_ii - (2.0 / 3.0) * mean_i * mean_i;
        let total_inverted_fraction = total_inv_count / total_domains as f64;

        let box_totals = BoxTotals {
            total_volume: total_vol,
            mean_i,
            mean_ii,
            mean_iii,
            mean_q,
            total_inverted_fraction,
        };

        (domains, box_totals)
    }

    /// Scans all `6 * N^3` Kuhn tetrahedra under analytic Phase-1 Zel'dovich displacement
    /// `x(q, a) = q + (a / a_start) * Psi_0(q)` and solves the exact cubic Jacobian equation
    /// `det(I + g * dPsi/dq) = 0` (`g = a / a_start`) on `g in (0, 1 / a_start]` to predict the
    /// earliest shell-crossing caustic and a pre-caustic handover redshift `z_switch`.
    pub fn predict_analytic_shell_crossing(&self, a_start: f64) -> AnalyticCausticEstimate {
        const HANDOVER_PRE_CAUSTIC_BETA: f64 = 0.70;
        const MAX_HANDOVER_A: f64 = 0.50; // z_switch >= 1.0 so Phase 2 TetPM always evolves late structure

        let a_start = a_start.clamp(1e-6, 0.99);
        let g_max = 1.0 / a_start;
        let n = self.n_grid;
        let dx = self.box_size / (n as f64);
        let inv_dx = 1.0 / dx.max(1e-30);
        let total_cells = n * n * n;
        let total_tets = total_cells * 6;

        let (min_j_start, inverted_at_start, crossed_by_z0, earliest_g) = (0..total_cells)
            .into_par_iter()
            .map(|idx| {
                let ci = idx / (n * n);
                let cj = (idx / n) % n;
                let ck = idx % n;
                let ci_next = (ci + 1) % n;
                let cj_next = (cj + 1) % n;
                let ck_next = (ck + 1) % n;

                let corners = [
                    [
                        [self.idx(ci, cj, ck), self.idx(ci, cj, ck_next)],
                        [self.idx(ci, cj_next, ck), self.idx(ci, cj_next, ck_next)],
                    ],
                    [
                        [self.idx(ci_next, cj, ck), self.idx(ci_next, cj, ck_next)],
                        [
                            self.idx(ci_next, cj_next, ck),
                            self.idx(ci_next, cj_next, ck_next),
                        ],
                    ],
                ];

                let mut local_min_j = f64::INFINITY;
                let mut local_inv = 0usize;
                let mut local_cross = 0usize;
                let mut local_g = f64::INFINITY;

                for tet in &KUHN_TETS {
                    let v = [
                        corners[tet[0].0][tet[0].1][tet[0].2],
                        corners[tet[1].0][tet[1].1][tet[1].2],
                        corners[tet[2].0][tet[2].1][tet[2].2],
                        corners[tet[3].0][tet[3].1][tet[3].2],
                    ];

                    let mut q_hat = [[0.0_f64; 3]; 3];
                    let mut psi_hat = [[0.0_f64; 3]; 3];
                    let q0 = [tet[0].0 as f64, tet[0].1 as f64, tet[0].2 as f64];
                    let p0 = [self.psi_x[v[0]], self.psi_y[v[0]], self.psi_z[v[0]]];

                    for m in 0..3 {
                        let t = tet[m + 1];
                        q_hat[m] = [
                            t.0 as f64 - q0[0],
                            t.1 as f64 - q0[1],
                            t.2 as f64 - q0[2],
                        ];
                        psi_hat[m] = [
                            (self.psi_x[v[m + 1]] - p0[0]) * inv_dx,
                            (self.psi_y[v[m + 1]] - p0[1]) * inv_dx,
                            (self.psi_z[v[m + 1]] - p0[2]) * inv_dx,
                        ];
                    }

                    let cq1 = cross3(q_hat[1], q_hat[2]);
                    let cq2 = cross3(q_hat[2], q_hat[0]);
                    let cq3 = cross3(q_hat[0], q_hat[1]);

                    let cp1 = cross3(psi_hat[1], psi_hat[2]);
                    let cp2 = cross3(psi_hat[2], psi_hat[0]);
                    let cp3 = cross3(psi_hat[0], psi_hat[1]);

                    let c0 = dot3(q_hat[0], cq1);
                    let inv_c0 = 1.0 / c0;
                    let c1 = (dot3(psi_hat[0], cq1) + dot3(psi_hat[1], cq2) + dot3(psi_hat[2], cq3))
                        * inv_c0;
                    let c2 = (dot3(q_hat[0], cp1) + dot3(q_hat[1], cp2) + dot3(q_hat[2], cp3))
                        * inv_c0;
                    let c3 = dot3(psi_hat[0], cp1) * inv_c0;

                    let j_start = 1.0 + c1 + c2 + c3;
                    local_min_j = local_min_j.min(j_start);
                    if j_start <= 0.0 {
                        local_inv += 1;
                    }

                    if let Some(g_cross) = smallest_positive_cubic_root(c1, c2, c3, g_max) {
                        local_cross += 1;
                        local_g = local_g.min(g_cross);
                    }
                }

                (local_min_j, local_inv, local_cross, local_g)
            })
            .reduce(
                || (f64::INFINITY, 0usize, 0usize, f64::INFINITY),
                |a, b| (a.0.min(b.0), a.1 + b.1, a.2 + b.2, a.3.min(b.3)),
            );

        let first_caustic_a = if earliest_g.is_finite() {
            Some(a_start * earliest_g)
        } else {
            None
        };
        let first_caustic_z = first_caustic_a.map(|a| (1.0 / a.max(1e-8)) - 1.0);

        let a_floor = (a_start * 1.02).min(0.99);
        let a_ceil = MAX_HANDOVER_A.max(a_floor);
        let raw_a_switch = match first_caustic_a {
            Some(a_c) => HANDOVER_PRE_CAUSTIC_BETA * a_c,
            None => a_ceil,
        };
        let recommended_a_switch = raw_a_switch.clamp(a_floor, a_ceil);
        let recommended_z_switch = (1.0 / recommended_a_switch) - 1.0;

        AnalyticCausticEstimate {
            first_caustic_a,
            first_caustic_z,
            inverted_at_start,
            min_jacobian_at_start: min_j_start,
            shell_crossed_frac_z0: (crossed_by_z0 as f64) / (total_tets as f64),
            recommended_a_switch,
            recommended_z_switch,
        }
    }
}

/// Summary of Phase-1 analytic Zel'dovich shell-crossing prediction across all Kuhn tetrahedra.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticCausticEstimate {
    /// Earliest scale factor `a` in `(0, 1.0]` where any Kuhn tetrahedron hits `det(J) = 0`.
    pub first_caustic_a: Option<f64>,
    /// Earliest shell-crossing redshift `1 / a - 1`.
    pub first_caustic_z: Option<f64>,
    /// Number of Kuhn tetrahedra already inverted (`det(J) <= 0`) at `a_start`.
    pub inverted_at_start: usize,
    /// Minimum normalized Jacobian `det(I + dPsi/dq)` across all tetrahedra at `a_start`.
    pub min_jacobian_at_start: f64,
    /// Fraction of Kuhn tetrahedra that cross zero before `a = 1.0` under analytic Zel'dovich flow.
    pub shell_crossed_frac_z0: f64,
    /// Recommended pre-caustic handover scale factor strictly in `(a_start, 1.0)`.
    pub recommended_a_switch: f64,
    /// Recommended handover redshift `1 / recommended_a_switch - 1`.
    pub recommended_z_switch: f64,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Returns the smallest `g` in `(0, g_max]` where `p(g) = 1 + c1*g + c2*g^2 + c3*g^3 == 0`.
fn smallest_positive_cubic_root(c1: f64, c2: f64, c3: f64, g_max: f64) -> Option<f64> {
    let eval_p = |g: f64| -> f64 { 1.0 + g * (c1 + g * (c2 + g * c3)) };

    let mut breaks = [0.0_f64; 5];
    let mut len = 0usize;
    breaks[len] = 0.0;
    len += 1;

    if 1.0 < g_max {
        breaks[len] = 1.0;
        len += 1;
    }

    let a_q = 3.0 * c3;
    let b_q = 2.0 * c2;
    if a_q.abs() > 1e-18 {
        let disc = b_q * b_q - 4.0 * a_q * c1;
        if disc >= 0.0 {
            let s = disc.sqrt();
            let r1 = (-b_q - s) / (2.0 * a_q);
            let r2 = (-b_q + s) / (2.0 * a_q);
            if r1 > 0.0 && r1 < g_max {
                breaks[len] = r1;
                len += 1;
            }
            if r2 > 0.0 && r2 < g_max && (r2 - r1).abs() > 1e-12 {
                breaks[len] = r2;
                len += 1;
            }
        }
    } else if b_q.abs() > 1e-18 {
        let r = -c1 / b_q;
        if r > 0.0 && r < g_max {
            breaks[len] = r;
            len += 1;
        }
    }

    breaks[len] = g_max;
    len += 1;
    breaks[..len].sort_by(f64::total_cmp);

    for i in 0..(len - 1) {
        let mut lo = breaks[i];
        let mut hi = breaks[i + 1];
        if hi <= lo {
            continue;
        }
        let flo = eval_p(lo);
        let fhi = eval_p(hi);
        if flo > 0.0 && fhi <= 0.0 {
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if eval_p(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Some(0.5 * (lo + hi));
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn test_predict_analytic_shell_crossing_1d_zeldovich_pancake() {
        // Exact 1D plane wave: Psi_x(q) = A * sin(k * q_x).
        // First caustic occurs when max(-dPsi_x/dq_x) * g = 1  =>  g_c = 1 / (A * k).
        let n = 16usize;
        let l_box = 64.0_f64;
        let dx = l_box / (n as f64);
        let k = TAU / l_box;
        let a_start = 1.0 / 51.0; // z_start = 50
        let target_a_caustic = 0.125_f64; // z_caustic = 7.0
        let amp = a_start / (k * target_a_caustic);

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n, l_box);
        for ix in 0..n {
            let qx = (ix as f64) * dx;
            let psi = amp * (k * qx).sin();
            for iy in 0..n {
                for iz in 0..n {
                    let idx = sheet.idx(ix, iy, iz);
                    sheet.psi_x[idx] = psi;
                    sheet.x[idx] = (qx + psi).rem_euclid(l_box);
                }
            }
        }

        let est = sheet.predict_analytic_shell_crossing(a_start);
        assert_eq!(est.inverted_at_start, 0);
        assert!(est.min_jacobian_at_start > 0.8);
        let ac = est.first_caustic_a.expect("Expected caustic before z=0");
        // Forward difference across one cell from the node q_x = L/2 (k*q = pi) gives
        // chord slope sin(k*dx)/(k*dx) = sin(pi/8)/(pi/8) ~ 0.9745.
        let expected_discrete_ac = target_a_caustic * (k * dx) / (k * dx).sin();
        assert!(
            (ac - expected_discrete_ac).abs() < 1e-6,
            "Expected discrete caustic a={:.6}, got {:.6}",
            expected_discrete_ac,
            ac
        );
        assert!(est.recommended_a_switch > a_start && est.recommended_a_switch < ac);
        assert!(
            est.shell_crossed_frac_z0 > 0.4 && est.shell_crossed_frac_z0 <= 0.5,
            "Unexpected crossed frac: {}",
            est.shell_crossed_frac_z0
        );
    }

    #[test]
    fn test_predict_analytic_shell_crossing_unperturbed_and_already_crossed() {
        let n = 8usize;
        let l_box = 32.0_f64;
        let a_start = 0.02_f64;

        // 1. Unperturbed sheet: no caustic before z=0, clamps to safe late handover floor (a <= 0.5).
        let unpert = PhaseSpaceSheet::new_unperturbed(n, l_box);
        let est0 = unpert.predict_analytic_shell_crossing(a_start);
        assert!(est0.first_caustic_a.is_none());
        assert_eq!(est0.inverted_at_start, 0);
        assert!((est0.min_jacobian_at_start - 1.0).abs() < 1e-12);
        assert!((est0.recommended_a_switch - 0.5).abs() < 1e-12);

        // 2. Strongly inverted sheet already past caustic at a_start.
        let mut crossed = PhaseSpaceSheet::new_unperturbed(n, l_box);
        let dx = l_box / (n as f64);
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    let idx = crossed.idx(ix, iy, iz);
                    if ix == 2 {
                        crossed.psi_x[idx] = 2.0 * dx;
                    }
                }
            }
        }
        let est1 = crossed.predict_analytic_shell_crossing(a_start);
        assert!(est1.inverted_at_start > 0);
        assert!(est1.min_jacobian_at_start < 0.0);
        assert!(est1.first_caustic_a.unwrap() <= a_start);
        assert!(est1.recommended_a_switch > a_start);
        assert!(est1.recommended_a_switch <= a_start * 1.05);
    }
}
