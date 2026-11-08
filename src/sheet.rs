//! Phase space sheet in Structure of Arrays (SoA) layout with domain averaging.

use crate::grafic::read_grafic_cube;
use crate::kuhn::{eval_tetrahedron, KUHN_TETS};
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

                                let (vol_signed, inv_i, inv_ii, inv_iii) =
                                    eval_tetrahedron(&pos, &vel, self.box_size, inv_box);

                                if vol_signed <= 0.0 {
                                    inverted_count += 1;
                                }

                                let w = vol_signed.abs();
                                vol_sum += w;
                                i_sum += w * inv_i;
                                i_sq_sum += w * inv_i * inv_i;
                                ii_sum += w * inv_ii;
                                iii_sum += w * inv_iii;
                            }
                        }
                    }
                }

                let inv_vol = if vol_sum > 1e-30 { 1.0 / vol_sum } else { 0.0 };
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
}
