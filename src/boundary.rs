//! Exact Lagrangian boundary surface integration on the Kuhn simplicial complex.
//! Implements Gauss-Stokes boundary 2-form integrals from Buchert, Ostrowski & Bovon (2026, Eqs. B.2, B.21)
//! to evaluate domain volumes `V(D_k)` and invariants `<I>_k`, `<II>_k`, `<III>_k`, `Q_k`
//! without Eulerian grid projection, without branch-cut ambiguity on T^3, and without
//! multi-stream |det(DX)| interior volume overcounting.

use crate::deposit::kuhn_tet_vertices_by_cell;
use crate::kuhn::eval_tetrahedron_fluxes;
use crate::poisson::PoissonSolver3D;
use crate::watershed::WatershedPartition;
use rayon::prelude::*;

/// Optional Stage 9 Riemannian metric and Codazzi shear fields evaluated on the `N^3` Eulerian grid.
#[derive(Clone, Copy, Debug)]
pub struct CurvatureMetricEval<'a> {
    /// Conformal 3-volume weight `\psi^6(\mathbf{x}) = \sqrt{\det g_{ij}} / a_{\mathcal{D}}^3`.
    pub psi6_grid: &'a [f64],
    /// Local 3-Ricci scalar `\mathcal{R}(\mathbf{x})` [Gyr^-2] from Lichnerowicz constraint.
    pub ricci_gyr2_grid: Option<&'a [f64]>,
    /// Local Codazzi Ricci-coupled shear invariant `\sigma^2_{\mathrm{Codazzi}}(\mathbf{x})` [Gyr^-2].
    pub codazzi_sigma2_grid: Option<&'a [f64]>,
    /// Local Ricci-induced shear shift `\sigma^2_{\mathrm{Codazzi}} - \sigma^2_{\mathrm{flat}}` [Gyr^-2].
    pub delta_sigma2_grid: Option<&'a [f64]>,
}

/// Oriented boundary triangle separating `basin_out` (outward normal +dA)
/// and `basin_in` (outward normal -dA).
/// Uses compact `u32` indices (20 B/face instead of 40 B, supporting grids up to `1625^3`),
/// halving boundary-mesh memory footprint and doubling memory bandwidth on large `512^3` runs.
#[derive(Clone, Copy, Debug)]
pub struct BoundaryFace {
    /// Vertex indices [a, b, c] in the global n_grid^3 vertex array.
    pub v: [u32; 3],
    /// Basin ID for which [a, b, c] is positively (outward) oriented.
    pub basin_out: u32,
    /// Neighboring basin ID across this interface (for which normal points inward).
    pub basin_in: u32,
}

/// Precomputed material-boundary mesh for a Lagrangian partition on `T^3`.
///
/// The vertex connectivity and `w_lagrangian` stay fixed while vertex positions evolve. The
/// `BasinBoundaryState` returned by evaluation contains the current mapped spatial volume and
/// Gauss–Stokes kinematics for that same material domain.
#[derive(Clone, Debug)]
pub struct LagrangianBoundaryMesh {
    pub n_grid: usize,
    pub n_basins: usize,
    pub box_size: f64,
    /// Initial Lagrangian coordinates q_i of all n_grid^3 vertices.
    pub q_lagrangian: Vec<[f64; 3]>,
    /// Shared interface triangles between distinct domains.
    pub faces: Vec<BoundaryFace>,
    /// Conserved Lagrangian mass/reference-volume fraction. For an equal-mass cell partition,
    /// this is the fraction of assigned Lagrangian cells; it is independent of mapped IC volume.
    pub w_lagrangian: Vec<f64>,
    /// Initial sign classification (true if expanding void `<I>_k > 0`).
    pub is_void: Vec<bool>,
    /// Exact initial comoving Lagrangian RMS gyration radius `sqrt(<|q - q_cm|^2>)` [Mpc]
    /// per basin (0.0 for tiny `< 4`-cell basins), giving a shape-independent reference for
    /// 3D cloud expansion/compression `r_gyr_comoving / r_gyr_lagrangian` (exact 1.0 at t=0
    /// for spheres, cubes, and irregular watershed basins alike).
    pub r_gyr_lagrangian: Vec<f64>,
    /// Compact vertex-to-basin lookup table for evaluating internal velocity dispersion Pi_k.
    pub vertex_basin_id: Vec<u32>,
}

/// Evaluated kinematic, volumetric, and virial state of a single Lagrangian domain at time t.
#[derive(Clone, Copy, Debug, Default)]
pub struct BasinBoundaryState {
    /// Positive-clamped Eulerian comoving volume `V_D = max(v_raw_signed, 1e-6 * v_lag)`.
    pub volume: f64,
    /// Unclamped signed Eulerian volume `V_lag + dV_flux` from the boundary 2-form integral
    /// (can become `<= 0` when a domain collapses and turns inside out across a caustic).
    pub v_raw_signed: f64,
    pub i_av: f64,
    pub ii_av: f64,
    pub iii_av: f64,
    /// Kinematical backreaction Q_D from boundary velocity gradients (BOB26 Eq. B.21).
    pub q_kin: f64,
    /// Exact boundary gravitational acceleration divergence `(1 / (a_box^4 V_k)) \int_{\partial D_k} g . dS_x` [Gyr^-2]
    /// measuring the true multi-stream Eulerian gravitational flux across the Lagrangian boundary.
    pub g_div_gyr2: f64,
    /// Internal velocity dispersion scalar `Pi_D = (1/3) (<v^2>_D - |<v>_D|^2)`.
    pub pi_disp: f64,
    /// Full 3D physical peculiar velocity dispersion tensor Pi_ij [(Mpc/Gyr)^2]
    /// measured around the subdomain mean peculiar velocity: (<u_i u_j> - <u_i><u_j>) / a_box^2.
    pub pi_tensor: [[f64; 3]; 3],
    /// Dimensionless triaxial dispersion anisotropy beta_aniso in [0, 1] from traceless Pi_tilde_ij.
    pub pi_aniso: f64,
    /// Specific internal physical kinetic energy K_k / M_k [(Mpc/Gyr)^2] relative to subdomain CM
    /// (combining Hubble flow H_box * dR + peculiar velocity dv_pec).
    pub kinetic_energy_spec: f64,
    /// Specific gravitational binding/Clausius potential energy W_k / M_k [(Mpc/Gyr)^2]
    /// from live Poisson forces + smooth background density (gauge-invariant on T^3).
    pub potential_energy_spec: f64,
    /// Live local virial ratio 2K_k / |W_k| (`0.0` when `potential_energy_spec >= 0`).
    pub virial_ratio_2k_w: f64,
    /// Mean gravitational potential depth <Phi_phys>_k - <Phi_phys>_{boundary D_k} [(Mpc/Gyr)^2]
    /// evaluated from `TetPmSimulation::last_phi_grid` (negative inside bound wells).
    pub phi_well_depth: f64,
    /// Fraction of the domain's Lagrangian boundary area whose triangles have flipped outward
    /// orientation (`(dx_ab x dx_ac) . (dq_ab x dq_ac) < 0`).
    pub folded_area_frac: f64,
    /// True when the signed Eulerian volume dropped below `1e-6 * v_lag` (multi-stream fold);
    /// singular boundary-averaged invariants (`i_av`, `ii_av`, `iii_av`, `q_kin`) are zeroed
    /// while `pi_disp` and virial observables remain live for virial relaxation.
    pub caustic_folded: bool,
    /// Comoving RMS gyration radius `sqrt(<|x - x_cm|^2>)` [Mpc] of domain vertices in 3D TetPM.
    pub r_gyr_comoving: f64,
    /// Domain-averaged Riemannian conformal volume factor `<psi^6>_k = V_Riem_k / V_Eucl_k` (1.0 in flat space).
    pub riemannian_volume_factor: f64,
    /// Domain-averaged local 3-Ricci scalar `<R>_k` [Gyr^-2] measured from the Lichnerowicz mesh (0.0 in flat space).
    pub mean_ricci_gyr2: f64,
    /// Domain-averaged Codazzi Ricci-coupled shear invariant `<sigma^2_Codazzi>_k` [Gyr^-2] (0.0 in flat/Tier 1).
    pub codazzi_sigma2_gyr2: f64,
    /// Ricci-coupled shear backreaction shift `-2 <sigma^2_Codazzi - sigma^2_flat>_k` [Gyr^-2] (0.0 in flat/Tier 1).
    pub codazzi_q_shift_gyr2: f64,
}

#[inline(always)]
fn idx3d(ix: usize, iy: usize, iz: usize, n: usize) -> usize {
    (ix * n + iy) * n + iz
}

#[inline(always)]
fn min_image_vec(a: [f64; 3], b: [f64; 3], box_size: f64, inv_box: f64) -> [f64; 3] {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    [
        dx - box_size * (dx * inv_box).round(),
        dy - box_size * (dy * inv_box).round(),
        dz - box_size * (dz * inv_box).round(),
    ]
}

#[inline(always)]
fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

#[inline(always)]
fn dot(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

/// Exact periodic center of mass on `T^3` via Bai & Breen (2008) circular mean
/// followed by one minimum-image linear refinement pass so that `\sum_v (x_v - x_cm) = 0`
/// to machine precision (preserving exact Steiner parallel-axis identities without anchor-edge wrap bias).
#[inline]
fn periodic_mean_point(verts: &[u32], coords: &[[f64; 3]], l: f64) -> [f64; 3] {
    if verts.is_empty() {
        return [0.0; 3];
    }
    let inv_l = 1.0 / l;
    let two_pi = 2.0 * std::f64::consts::PI;
    let to_rad = two_pi * inv_l;
    let to_mpc = l / two_pi;
    let mut cos_sum = [0.0_f64; 3];
    let mut sin_sum = [0.0_f64; 3];
    for &v_u32 in verts {
        let p = coords[v_u32 as usize];
        for d in 0..3 {
            let (s, c) = (p[d] * to_rad).sin_cos();
            sin_sum[d] += s;
            cos_sum[d] += c;
        }
    }
    let mut cm_circ = [0.0_f64; 3];
    for d in 0..3 {
        let angle = sin_sum[d].atan2(cos_sum[d]).rem_euclid(two_pi);
        cm_circ[d] = (angle * to_mpc).rem_euclid(l);
    }
    let mut dx_sum = [0.0_f64; 3];
    for &v_u32 in verts {
        let dp = min_image_vec(cm_circ, coords[v_u32 as usize], l, inv_l);
        for d in 0..3 {
            dx_sum[d] += dp[d];
        }
    }
    let inv_n = 1.0 / (verts.len() as f64);
    [
        (cm_circ[0] + dx_sum[0] * inv_n).rem_euclid(l),
        (cm_circ[1] + dx_sum[1] * inv_n).rem_euclid(l),
        (cm_circ[2] + dx_sum[2] * inv_n).rem_euclid(l),
    ]
}

impl LagrangianBoundaryMesh {
    /// Builds the boundary mesh for an arbitrary cell-to-domain assignment `cell_basin_id`.
    pub fn from_cell_partition(
        n_grid: usize,
        box_size: f64,
        n_basins: usize,
        cell_basin_id: Vec<usize>,
        w_lagrangian: Vec<f64>,
        is_void: Vec<bool>,
    ) -> Self {
        let n_total = n_grid * n_grid * n_grid;
        assert_eq!(cell_basin_id.len(), n_total);
        assert_eq!(w_lagrangian.len(), n_basins);
        assert_eq!(is_void.len(), n_basins);
        assert!(
            n_total <= u32::MAX as usize && n_basins <= u32::MAX as usize,
            "LagrangianBoundaryMesh u32 indexing requires n_grid^3 and n_basins <= u32::MAX"
        );

        let dx = box_size / (n_grid as f64);
        let mut q_lagrangian = Vec::with_capacity(n_total);
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    q_lagrangian.push([qx, qy, qz]);
                }
            }
        }

        // Extract shared boundary triangles conforming to KUHN_TETS diagonal [v(0,0,0) -> v(1,1,1)]
        let mut faces = Vec::new();
        for ci in 0..n_grid {
            let ci1 = (ci + 1) % n_grid;
            for cj in 0..n_grid {
                let cj1 = (cj + 1) % n_grid;
                for ck in 0..n_grid {
                    let ck1 = (ck + 1) % n_grid;
                    let b_curr = cell_basin_id[idx3d(ci, cj, ck, n_grid)] as u32;

                    // 1. +X interface shared with (ci1, cj, ck)
                    let b_px = cell_basin_id[idx3d(ci1, cj, ck, n_grid)] as u32;
                    if b_curr != b_px {
                        let v100 = idx3d(ci1, cj, ck, n_grid) as u32;
                        let v110 = idx3d(ci1, cj1, ck, n_grid) as u32;
                        let v111 = idx3d(ci1, cj1, ck1, n_grid) as u32;
                        let v101 = idx3d(ci1, cj, ck1, n_grid) as u32;
                        faces.push(BoundaryFace {
                            v: [v100, v110, v111],
                            basin_out: b_curr,
                            basin_in: b_px,
                        });
                        faces.push(BoundaryFace {
                            v: [v100, v111, v101],
                            basin_out: b_curr,
                            basin_in: b_px,
                        });
                    }

                    // 2. +Y interface shared with (ci, cj1, ck)
                    let b_py = cell_basin_id[idx3d(ci, cj1, ck, n_grid)] as u32;
                    if b_curr != b_py {
                        let v010 = idx3d(ci, cj1, ck, n_grid) as u32;
                        let v011 = idx3d(ci, cj1, ck1, n_grid) as u32;
                        let v111 = idx3d(ci1, cj1, ck1, n_grid) as u32;
                        let v110 = idx3d(ci1, cj1, ck, n_grid) as u32;
                        faces.push(BoundaryFace {
                            v: [v010, v011, v111],
                            basin_out: b_curr,
                            basin_in: b_py,
                        });
                        faces.push(BoundaryFace {
                            v: [v010, v111, v110],
                            basin_out: b_curr,
                            basin_in: b_py,
                        });
                    }

                    // 3. +Z interface shared with (ci, cj, ck1)
                    let b_pz = cell_basin_id[idx3d(ci, cj, ck1, n_grid)] as u32;
                    if b_curr != b_pz {
                        let v001 = idx3d(ci, cj, ck1, n_grid) as u32;
                        let v101 = idx3d(ci1, cj, ck1, n_grid) as u32;
                        let v111 = idx3d(ci1, cj1, ck1, n_grid) as u32;
                        let v011 = idx3d(ci, cj1, ck1, n_grid) as u32;
                        faces.push(BoundaryFace {
                            v: [v001, v101, v111],
                            basin_out: b_curr,
                            basin_in: b_pz,
                        });
                        faces.push(BoundaryFace {
                            v: [v001, v111, v011],
                            basin_out: b_curr,
                            basin_in: b_pz,
                        });
                    }
                }
            }
        }
        faces.shrink_to_fit();
        let vertex_basin_id: Vec<u32> = cell_basin_id.into_iter().map(|b| b as u32).collect();

        let mut mesh = LagrangianBoundaryMesh {
            n_grid,
            n_basins,
            box_size,
            q_lagrangian,
            faces,
            w_lagrangian,
            is_void,
            r_gyr_lagrangian: Vec::new(),
            vertex_basin_id,
        };
        mesh.r_gyr_lagrangian = mesh.lagrangian_gyration_radii();
        mesh
    }

    /// Constructs the boundary mesh from a 3D topological watershed partition.
    /// Builds the material boundary mesh from watershed labels and passes through the conserved
    /// equal-mass weights. The initial mapped spatial-volume fractions in `part` are not used as
    /// evolution weights.
    pub fn from_watershed(n_grid: usize, box_size: f64, part: &WatershedPartition) -> Self {
        let n_basins = part.basins.len();
        // `w_lagrangian` is defined from basin cell counts in the watershed partition.
        let w_lagrangian: Vec<f64> = part.basins.iter().map(|b| b.w_lagrangian).collect();
        let is_void: Vec<bool> = part.basins.iter().map(|b| b.is_void).collect();

        Self::from_cell_partition(
            n_grid,
            box_size,
            n_basins,
            part.cell_basin_id.clone(),
            w_lagrangian,
            is_void,
        )
    }

    /// Constructs the boundary mesh for a regular d^3 Lagrangian sub-cube partition.
    pub fn from_cubic_partition(
        n_grid: usize,
        box_size: f64,
        d: usize,
        initial_i_av: &[f64],
    ) -> Self {
        assert_eq!(n_grid % d, 0, "n_grid must be divisible by d");
        let n_basins = d * d * d;
        assert_eq!(initial_i_av.len(), n_basins);
        let cpd = n_grid / d;
        let mut cell_basin_id = Vec::with_capacity(n_grid * n_grid * n_grid);
        for ix in 0..n_grid {
            let dx_i = ix / cpd;
            for iy in 0..n_grid {
                let dy_i = iy / cpd;
                for iz in 0..n_grid {
                    let dz_i = iz / cpd;
                    cell_basin_id.push((dx_i * d + dy_i) * d + dz_i);
                }
            }
        }
        let w_lagrangian = vec![1.0 / (n_basins as f64); n_basins];
        let is_void: Vec<bool> = initial_i_av.iter().map(|&val| val > 0.0).collect();

        Self::from_cell_partition(
            n_grid,
            box_size,
            n_basins,
            cell_basin_id,
            w_lagrangian,
            is_void,
        )
    }

    /// Evaluates exact domain volumes `V(D_k)` and kinematic invariants `<I>_k`, `<II>_k`, `<III>_k`, `Q_k`
    /// purely from surface integrals over \partial D_k (BOB26 Eqs. B.2 & B.21), plus internal
    /// Lagrangian velocity dispersion Pi_k.
    pub fn evaluate_basins(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        unit_scale: f64,
    ) -> Vec<BasinBoundaryState> {
        self.evaluate_basins_with_forces(pos, vel, None, unit_scale)
    }

    /// Like `evaluate_basins`, additionally integrating the exact surface force flux
    /// `\int_{\partial D_k} g . dS_x` when `forces` (`g = du/dtau`) is provided.
    pub fn evaluate_basins_with_forces(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        forces: Option<&[[f64; 3]]>,
        unit_scale: f64,
    ) -> Vec<BasinBoundaryState> {
        self.evaluate_basins_with_forces_and_psi6(pos, vel, forces, None, unit_scale)
    }

    /// Evaluates exact domain boundary kinematics with optional Riemannian conformal 3-volume
    /// weighting `psi6_vert[v] = psi^6(x_v)` (Stage 9, Task 9.2).
    ///
    /// When `psi6_vert` is `Some`:
    /// - Each domain's Riemannian volume is `V_Riem(D_k) = V_Eucl(D_k) + \sum_{T \in D_k} (\bar{\psi}^6_T - 1) V_T`,
    ///   guaranteeing exact periodic `T^3` partition additivity `\sum_k V_Riem(D_k) = V_Riem(T^3)` to machine precision.
    /// - Boundary velocity/force 2-form fluxes are weighted by face-averaged `\bar{\psi}^6_f`,
    ///   implementing the exact conformal Riemannian Gauss–Stokes theorem
    ///   `\int_{\partial D_k} \psi^6 \mathbf{u}\cdot d\mathbf{A} = \int_{D_k} (\nabla^{\tilde{g}}_i u^i)\sqrt{\tilde{g}}\,d^3x`
    ///   with exact `+flux / -flux` Stokes cancellation across shared interfaces.
    pub fn evaluate_basins_with_forces_and_psi6(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        forces: Option<&[[f64; 3]]>,
        psi6_vert: Option<&[f64]>,
        unit_scale: f64,
    ) -> Vec<BasinBoundaryState> {
        let l = self.box_size;
        let inv_box = 1.0 / l;
        let nb = self.n_basins;

        // Parallel reduction over boundary triangles:
        // Each face updates `basin_out` (+flux) and `basin_in` (-flux), guaranteeing Stokes cancellation!
        // Accumulator per basin:
        // [delta_vol_flux, i_flux, ii_flux, iii_flux, lag_area, folded_lag_area, g_flux]
        let flux_totals: Vec<[f64; 7]> = self
            .faces
            .par_chunks(4096)
            .fold(
                || vec![[0.0_f64; 7]; nb],
                |mut acc, chunk| {
                    for f in chunk {
                        let ia = f.v[0] as usize;
                        let ib = f.v[1] as usize;
                        let ic = f.v[2] as usize;

                        let qa = self.q_lagrangian[ia];
                        let qb = self.q_lagrangian[ib];
                        let qc = self.q_lagrangian[ic];

                        let pa = pos[ia];
                        let pb = pos[ib];
                        let pc = pos[ic];

                        // Periodic Lagrangian displacement Psi_i = min_image(q_i, p_i)
                        let psi_a = min_image_vec(qa, pa, l, inv_box);
                        let psi_b = min_image_vec(qb, pb, l, inv_box);
                        let psi_c = min_image_vec(qc, pc, l, inv_box);

                        // Local Lagrangian edge vectors
                        let dq_ab = min_image_vec(qa, qb, l, inv_box);
                        let dq_ac = min_image_vec(qa, qc, l, inv_box);

                        // Displacement difference vectors
                        let dpsi_ab = [psi_b[0] - psi_a[0], psi_b[1] - psi_a[1], psi_b[2] - psi_a[2]];
                        let dpsi_ac = [psi_c[0] - psi_a[0], psi_c[1] - psi_a[1], psi_c[2] - psi_a[2]];

                        // Physical Eulerian edge vectors: dx = dq + dpsi
                        let dx_ab = [dq_ab[0] + dpsi_ab[0], dq_ab[1] + dpsi_ab[1], dq_ab[2] + dpsi_ab[2]];
                        let dx_ac = [dq_ac[0] + dpsi_ac[0], dq_ac[1] + dpsi_ac[1], dq_ac[2] + dpsi_ac[2]];

                        // Exact volume deformation 2-form flux:
                        // dV = omega_I(Psi, dq) + omega_II(Psi, dq) + omega_III(Psi)
                        let psi_sum = [
                            psi_a[0] + psi_b[0] + psi_c[0],
                            psi_a[1] + psi_b[1] + psi_c[1],
                            psi_a[2] + psi_b[2] + psi_c[2],
                        ];
                        let two_daq = cross(dq_ab, dq_ac);
                        let dv_1 = (1.0 / 6.0) * dot(psi_sum, two_daq);

                        let cp1 = cross(dpsi_ab, dq_ac);
                        let cp2 = cross(dpsi_ac, dq_ab);
                        let diff_cp = [cp1[0] - cp2[0], cp1[1] - cp2[1], cp1[2] - cp2[2]];
                        let dv_2 = (1.0 / 12.0) * dot(psi_sum, diff_cp);

                        let dpsi_cross = cross(dpsi_ab, dpsi_ac);
                        let dv_3 = (1.0 / 6.0) * dot(psi_a, dpsi_cross);
                        let dvol_flux = dv_1 + dv_2 + dv_3;

                        // Velocity 2-form fluxes on Eulerian boundary element 2 * dA_f = dx_ab x dx_ac.
                        // These remain unweighted on \partial D_k so that the flat Stokes integral
                        // \int_{\partial D_k} \omega_{I,II,III} is strictly Galilean-invariant; the
                        // Riemannian conformal excess (\psi^6 - 1) is added per interior Kuhn simplex
                        // below so that d(\mu \omega) boundary-gradient leakage never contaminates I, II, III.
                        let ua = vel[ia];
                        let ub = vel[ib];
                        let uc = vel[ic];
                        let du_ab = [ub[0] - ua[0], ub[1] - ua[1], ub[2] - ua[2]];
                        let du_ac = [uc[0] - ua[0], uc[1] - ua[1], uc[2] - ua[2]];

                        let two_da = cross(dx_ab, dx_ac);
                        let lag_area = dot(two_daq, two_daq).sqrt();
                        let tri_folded = dot(two_da, two_daq) < 0.0;
                        let folded_lag_area = if tri_folded { lag_area } else { 0.0 };
                        let u_sum = [ua[0] + ub[0] + uc[0], ua[1] + ub[1] + uc[1], ua[2] + ub[2] + uc[2]];

                        // 1. First invariant flux: (1/6) u_sum . (dx_ab x dx_ac)
                        let di_flux = (1.0 / 6.0) * dot(u_sum, two_da);

                        // 2. Second invariant flux: (1/12) u_sum . (du_ab x dx_ac - du_ac x dx_ab)
                        let cu1 = cross(du_ab, dx_ac);
                        let cu2 = cross(du_ac, dx_ab);
                        let diff_cu = [cu1[0] - cu2[0], cu1[1] - cu2[1], cu1[2] - cu2[2]];
                        let dii_flux = (1.0 / 12.0) * dot(u_sum, diff_cu);

                        // 3. Third invariant flux: (1/6) ua . (du_ab x du_ac)
                        let du_cross = cross(du_ab, du_ac);
                        let diii_flux = (1.0 / 6.0) * dot(ua, du_cross);

                        // 4. Optional boundary gravitational acceleration flux: (1/6) g_sum . (dx_ab x dx_ac)
                        let dg_flux = if let Some(f_arr) = forces {
                            let ga = f_arr[ia];
                            let gb = f_arr[ib];
                            let gc = f_arr[ic];
                            let g_sum = [
                                ga[0] + gb[0] + gc[0],
                                ga[1] + gb[1] + gc[1],
                                ga[2] + gb[2] + gc[2],
                            ];
                            (1.0 / 6.0) * dot(g_sum, two_da)
                        } else {
                            0.0
                        };

                        let b_out = f.basin_out as usize;
                        let b_in = f.basin_in as usize;
                        acc[b_out][0] += dvol_flux;
                        acc[b_out][1] += di_flux;
                        acc[b_out][2] += dii_flux;
                        acc[b_out][3] += diii_flux;
                        acc[b_out][4] += lag_area;
                        acc[b_out][5] += folded_lag_area;
                        acc[b_out][6] += dg_flux;

                        acc[b_in][0] -= dvol_flux;
                        acc[b_in][1] -= di_flux;
                        acc[b_in][2] -= dii_flux;
                        acc[b_in][3] -= diii_flux;
                        acc[b_in][4] += lag_area;
                        acc[b_in][5] += folded_lag_area;
                        acc[b_in][6] -= dg_flux;
                    }
                    acc
                },
            )
            .reduce(
                || vec![[0.0_f64; 7]; nb],
                |mut a, b| {
                    for k in 0..nb {
                        for m in 0..7 {
                            a[k][m] += b[k][m];
                        }
                    }
                    a
                },
            );

        // Optional exact interior Kuhn-simplex Riemannian conformal excess:
        // dX_Riem(D_k) = \sum_{c \in D_k} \sum_{s=0}^5 (\bar{\psi}^6_{T_{c,s}} - 1) F_X(T_{c,s})
        // for X in {V, I, II, III, div(g)}.
        // Combining with the flat boundary Stokes integral \int_{\partial D_k} \omega_X yields
        // \sum_{T \in D_k} \bar{\psi}^6_T F_X(T) identically, preserving exact Galilean boost
        // invariance (u -> u + u_0), exact equivalence-principle shift invariance (g -> g + g_0),
        // exact agreement with kuhn::eval_tetrahedron_fluxes_riemannian, and zero cost when flat.
        let riem_excess: Vec<[f64; 5]> = if let Some(p6) = psi6_vert {
            let n = self.n_grid;
            let n_cells = n * n * n;
            (0..n_cells)
                .into_par_iter()
                .chunks(1024)
                .fold(
                    || vec![[0.0_f64; 5]; nb],
                    |mut acc, chunk| {
                        for c_idx in chunk {
                            let b_id = self.vertex_basin_id[c_idx] as usize;
                            if b_id >= nb {
                                continue;
                            }
                            let mut cell_ex = [0.0_f64; 5];
                            for sub in 0..6 {
                                let tv = kuhn_tet_vertices_by_cell(n, c_idx, sub);
                                let p_arr = [pos[tv[0]], pos[tv[1]], pos[tv[2]], pos[tv[3]]];
                                let v_arr = [vel[tv[0]], vel[tv[1]], vel[tv[2]], vel[tv[3]]];
                                let (vol_s, f_i, f_ii, f_iii) =
                                    eval_tetrahedron_fluxes(&p_arr, &v_arr, l, inv_box);
                                let psi6_avg =
                                    0.25 * (p6[tv[0]] + p6[tv[1]] + p6[tv[2]] + p6[tv[3]]);
                                let w_ex = psi6_avg - 1.0;
                                cell_ex[0] += w_ex * vol_s;
                                cell_ex[1] += w_ex * f_i;
                                cell_ex[2] += w_ex * f_ii;
                                cell_ex[3] += w_ex * f_iii;
                                if let Some(f_arr) = forces {
                                    let g_arr = [
                                        f_arr[tv[0]],
                                        f_arr[tv[1]],
                                        f_arr[tv[2]],
                                        f_arr[tv[3]],
                                    ];
                                    let (_, f_g, _, _) =
                                        eval_tetrahedron_fluxes(&p_arr, &g_arr, l, inv_box);
                                    cell_ex[4] += w_ex * f_g;
                                }
                            }
                            for m in 0..5 {
                                acc[b_id][m] += cell_ex[m];
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![[0.0_f64; 5]; nb],
                    |mut a, b| {
                        for k in 0..nb {
                            for m in 0..5 {
                                a[k][m] += b[k][m];
                            }
                        }
                        a
                    },
                )
        } else {
            vec![[0.0_f64; 5]; nb]
        };

        // Internal Lagrangian velocity dispersion tensor Pi_ij = <v_i v_j>_k - <v_i>_k <v_j>_k
        // Accumulate [cnt, ux, uy, uz, uxx, uxy, uxz, uyy, uyz, uzz] per basin.
        let mut v_stats = vec![[0.0_f64; 10]; nb];
        for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
            let b_id = b_id_u32 as usize;
            let u = vel[v_idx];
            let s = &mut v_stats[b_id];
            s[0] += 1.0;
            s[1] += u[0];
            s[2] += u[1];
            s[3] += u[2];
            s[4] += u[0] * u[0];
            s[5] += u[0] * u[1];
            s[6] += u[0] * u[2];
            s[7] += u[1] * u[1];
            s[8] += u[1] * u[2];
            s[9] += u[2] * u[2];
        }

        let s1 = unit_scale;
        let s2 = s1 * s1;
        let s3 = s2 * s1;
        let box_vol = l * l * l;

        (0..nb)
            .map(|k| {
                let v_lag = self.w_lagrangian[k] * box_vol;
                let v_eucl_raw = v_lag + flux_totals[k][0];
                let v_raw = v_eucl_raw + riem_excess[k][0];
                let caustic_folded = v_raw <= 1e-3 * v_lag;
                let vol = v_raw.max(1e-6 * v_lag);
                let riemannian_volume_factor = if psi6_vert.is_some() && v_eucl_raw.abs() > 1e-12 * v_lag {
                    (v_raw / v_eucl_raw).clamp(0.1, 10.0)
                } else {
                    1.0
                };

                let lag_area = flux_totals[k][4];
                let folded_area_frac = if lag_area > 0.0 {
                    (flux_totals[k][5] / lag_area).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                // Zero singular boundary flux derivatives once the domain volume collapses across
                // a multi-stream caustic (preventing 1 / 1e-12 numerical spikes), while preserving
                // live particle velocity dispersion Pi_ij for smooth virial relaxation.
                let (i_av, ii_av, iii_av, q_kin, g_div_gyr2) = if caustic_folded {
                    (0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    let inv_vol = 1.0 / vol.max(1e-30);
                    let i_av = ((flux_totals[k][1] + riem_excess[k][1]) * inv_vol) * s1;
                    let ii_av = ((flux_totals[k][2] + riem_excess[k][2]) * inv_vol) * s2;
                    let iii_av = ((flux_totals[k][3] + riem_excess[k][3]) * inv_vol) * s3;
                    let q_kin = 2.0 * ii_av - (2.0 / 3.0) * i_av * i_av;
                    let g_div_gyr2 = ((flux_totals[k][6] + riem_excess[k][4]) * inv_vol) * s2;
                    (i_av, ii_av, iii_av, q_kin, g_div_gyr2)
                };

                let (pi_tensor, pi_disp, pi_aniso) = compute_pi_tensor_and_aniso(&v_stats[k]);

                BasinBoundaryState {
                    volume: vol,
                    v_raw_signed: v_raw,
                    i_av,
                    ii_av,
                    iii_av,
                    q_kin,
                    g_div_gyr2,
                    pi_disp,
                    pi_tensor,
                    pi_aniso,
                    kinetic_energy_spec: 0.0,
                    potential_energy_spec: 0.0,
                    virial_ratio_2k_w: 0.0,
                    phi_well_depth: 0.0,
                    folded_area_frac,
                    caustic_folded,
                    r_gyr_comoving: 0.0,
                    riemannian_volume_factor,
                    mean_ricci_gyr2: 0.0,
                    codazzi_sigma2_gyr2: 0.0,
                    codazzi_q_shift_gyr2: 0.0,
                }
            })
            .collect()
    }

    /// Evaluates exact domain boundary kinematics directly from `TetPM` comoving positions `x`
    /// and canonical supercomoving peculiar velocities `u = a_box^2 * dx/dt`.
    ///
    /// Converts `u` derivatives into cosmic-time peculiar gradients `d(dx_i/dt)/dx_j` via
    /// `unit_scale = 1.0 / a_box^2`, returning peculiar `<I>`, `<II>`, `<III>`, and the
    /// Hubble-invariant kinematical backreaction `Q_k = 2*<II> - (2/3)*<I>^2`.
    /// Raw particle dispersion `pi_disp` and `pi_tensor` remain in squared `vel` units (`u^2`).
    pub fn evaluate_basins_tetpm(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        a_box: f64,
    ) -> Vec<BasinBoundaryState> {
        let a_safe = a_box.abs().max(1e-8);
        self.evaluate_basins(pos, vel, 1.0 / (a_safe * a_safe))
    }

    /// Evaluates boundary kinematics together with Stage 4 physical virial energetics (`K`, `W`,
    /// `2K/|W|`), local Poisson potential well depth `phi_well_depth`, and the 3D dispersion
    /// tensor `pi_tensor` + deviatoric triaxial anisotropy `pi_aniso`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_basins_tetpm_with_virial(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        forces: &[[f64; 3]],
        phi_grid: &[f64],
        poisson: &PoissonSolver3D,
        a_box: f64,
        h_box_inv_gyr: f64,
        h0_inv_gyr: f64,
        omega_m: f64,
    ) -> Vec<BasinBoundaryState> {
        self.evaluate_basins_tetpm_with_virial_and_curvature(
            pos,
            vel,
            forces,
            phi_grid,
            poisson,
            a_box,
            h_box_inv_gyr,
            h0_inv_gyr,
            omega_m,
            None,
        )
    }

    /// Stage 9 Riemannian-metric extension of `evaluate_basins_tetpm_with_virial`:
    /// weights domain volumes and Gauss–Stokes fluxes by `\psi^6(\mathbf{x})` and projects
    /// local Lichnerowicz 3-Ricci scalar `\mathcal{R}(\mathbf{x})` and Codazzi Ricci-coupled
    /// shear corrections `-2 <\sigma^2_{\mathrm{Codazzi}} - \sigma^2_{\mathrm{flat}}>_k` onto
    /// each subdomain `BasinBoundaryState`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_basins_tetpm_with_virial_and_curvature(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        forces: &[[f64; 3]],
        phi_grid: &[f64],
        poisson: &PoissonSolver3D,
        a_box: f64,
        h_box_inv_gyr: f64,
        h0_inv_gyr: f64,
        omega_m: f64,
        metric: Option<CurvatureMetricEval<'_>>,
    ) -> Vec<BasinBoundaryState> {
        let a_safe = a_box.abs().max(1e-8);
        let forces_opt = if forces.len() == pos.len() {
            Some(forces)
        } else {
            None
        };
        let psi6_vert: Option<Vec<f64>> = metric.and_then(|m| {
            if m.psi6_grid.len() == poisson.n_grid * poisson.n_grid * poisson.n_grid {
                Some(
                    pos.par_iter()
                        .map(|&p| poisson.interpolate_scalar_at(m.psi6_grid, p).clamp(0.1, 10.0))
                        .collect(),
                )
            } else {
                None
            }
        });
        let mut states = self.evaluate_basins_with_forces_and_psi6(
            pos,
            vel,
            forces_opt,
            psi6_vert.as_deref(),
            1.0 / (a_safe * a_safe),
        );
        if pos.len() != vel.len() || forces.len() != pos.len() || phi_grid.is_empty() {
            return states;
        }

        let nb = self.n_basins;
        let l = self.box_size;
        let inv_l = 1.0 / l;
        let a2 = a_safe * a_safe;
        let h_a = h_box_inv_gyr * a_safe;
        let h02_om_inv_a = (h0_inv_gyr * h0_inv_gyr) * omega_m / a_safe;

        // Collect interior vertex lists per basin; fall back to boundary face vertices when a
        // tiny (e.g. 1-cell) domain owns fewer than 4 vertices so tensor variance stays non-zero.
        let mut basin_verts = vec![Vec::<u32>::new(); nb];
        for (v_idx, &b_id) in self.vertex_basin_id.iter().enumerate() {
            basin_verts[b_id as usize].push(v_idx as u32);
        }
        let need_face_fallback: Vec<bool> = basin_verts.iter().map(|v| v.len() < 4).collect();
        let mut bnd_face_sums = vec![[0.0_f64; 2]; nb]; // [weighted_phi_sum, weight_sum]

        // Trilinear Poisson potential at every particle position once in parallel.
        let phi_vert: Vec<f64> = pos
            .par_iter()
            .map(|&p| poisson.interpolate_scalar_at(phi_grid, p))
            .collect();

        // Optional Stage 9 per-vertex curvature and Codazzi shear fields
        let n_cells = poisson.n_grid * poisson.n_grid * poisson.n_grid;
        let ricci_vert: Option<Vec<f64>> = metric.and_then(|m| {
            m.ricci_gyr2_grid.filter(|g| g.len() == n_cells).map(|g| {
                pos.par_iter()
                    .map(|&p| poisson.interpolate_scalar_at(g, p))
                    .collect()
            })
        });
        let codazzi_s2_vert: Option<Vec<f64>> = metric.and_then(|m| {
            m.codazzi_sigma2_grid.filter(|g| g.len() == n_cells).map(|g| {
                pos.par_iter()
                    .map(|&p| poisson.interpolate_scalar_at(g, p))
                    .collect()
            })
        });
        let delta_s2_vert: Option<Vec<f64>> = metric.and_then(|m| {
            m.delta_sigma2_grid.filter(|g| g.len() == n_cells).map(|g| {
                pos.par_iter()
                    .map(|&p| poisson.interpolate_scalar_at(g, p))
                    .collect()
            })
        });

        for f in &self.faces {
            let v0 = f.v[0] as usize;
            let v1 = f.v[1] as usize;
            let v2 = f.v[2] as usize;
            let p0 = pos[v0];
            let e1 = min_image_vec(p0, pos[v1], l, inv_l);
            let e2 = min_image_vec(p0, pos[v2], l, inv_l);
            let cr = cross(e1, e2);
            let area = 0.5 * dot(cr, cr).sqrt().max(1e-18);
            let phi_face = (phi_vert[v0] + phi_vert[v1] + phi_vert[v2]) / 3.0;
            for b in [f.basin_out as usize, f.basin_in as usize] {
                if b < nb {
                    bnd_face_sums[b][0] += phi_face * area;
                    bnd_face_sums[b][1] += area;
                    if need_face_fallback[b] {
                        basin_verts[b].extend_from_slice(&f.v);
                    }
                }
            }
        }
        for (k, verts) in basin_verts.iter_mut().enumerate() {
            if need_face_fallback[k] {
                verts.sort_unstable();
                verts.dedup();
            }
        }

        states
            .par_iter_mut()
            .enumerate()
            .for_each(|(k, st)| {
                let verts = &basin_verts[k];
                if verts.is_empty() {
                    return;
                }
                let n = verts.len() as f64;
                let x_cm = periodic_mean_point(verts, pos, l);

                let mut u_sum = [0.0_f64; 3];
                let mut g_sum = [0.0_f64; 3];
                let mut phi_sum = 0.0_f64;
                let mut v_stat = [0.0_f64; 10];
                let mut p6_w_sum = 0.0_f64;
                let mut ricci_sum = 0.0_f64;
                let mut cod_s2_sum = 0.0_f64;
                let mut ds2_sum = 0.0_f64;

                for &v_u32 in verts {
                    let v = v_u32 as usize;
                    let u = vel[v];
                    let g = forces[v];
                    for d in 0..3 {
                        u_sum[d] += u[d];
                        g_sum[d] += g[d];
                    }
                    phi_sum += phi_vert[v];
                    v_stat[0] += 1.0;
                    v_stat[1] += u[0];
                    v_stat[2] += u[1];
                    v_stat[3] += u[2];
                    v_stat[4] += u[0] * u[0];
                    v_stat[5] += u[0] * u[1];
                    v_stat[6] += u[0] * u[2];
                    v_stat[7] += u[1] * u[1];
                    v_stat[8] += u[1] * u[2];
                    v_stat[9] += u[2] * u[2];

                    let w_p6 = psi6_vert.as_ref().map_or(1.0, |p6| p6[v]);
                    p6_w_sum += w_p6;
                    if let Some(ref rv) = ricci_vert {
                        ricci_sum += w_p6 * rv[v];
                    }
                    if let Some(ref cv) = codazzi_s2_vert {
                        cod_s2_sum += w_p6 * cv[v];
                    }
                    if let Some(ref dv) = delta_s2_vert {
                        ds2_sum += w_p6 * dv[v];
                    }
                }

                let u_cm = [u_sum[0] / n, u_sum[1] / n, u_sum[2] / n];
                let g_cm = [g_sum[0] / n, g_sum[1] / n, g_sum[2] / n];
                let phi_in_mean = phi_sum / n;
                let phi_bnd_mean = if bnd_face_sums[k][1] > 0.0 {
                    bnd_face_sums[k][0] / bnd_face_sums[k][1]
                } else {
                    phi_in_mean
                };

                let (pi_tensor, pi_disp, pi_aniso) = compute_pi_tensor_and_aniso(&v_stat);
                st.pi_tensor = pi_tensor;
                st.pi_disp = pi_disp;
                st.pi_aniso = pi_aniso;
                st.phi_well_depth = (phi_in_mean - phi_bnd_mean) / a2;

                if p6_w_sum > 1e-30 {
                    if ricci_vert.is_some() {
                        st.mean_ricci_gyr2 = ricci_sum / p6_w_sum;
                    }
                    if codazzi_s2_vert.is_some() {
                        st.codazzi_sigma2_gyr2 = cod_s2_sum / p6_w_sum;
                    }
                    if delta_s2_vert.is_some() {
                        let q_shift = -2.0 * (ds2_sum / p6_w_sum);
                        st.codazzi_q_shift_gyr2 = q_shift;
                        if !st.caustic_folded && q_shift.is_finite() {
                            st.q_kin += q_shift;
                        }
                    }
                }

                let mut k_sum = 0.0_f64;
                let mut x_dot_g_sum = 0.0_f64;
                let mut x2_sum = 0.0_f64;

                for &v_u32 in verts {
                    let v = v_u32 as usize;
                    let dx_cm = min_image_vec(x_cm, pos[v], l, inv_l);
                    let u = vel[v];
                    let g = forces[v];
                    let dv_phys = [
                        h_a * dx_cm[0] + (u[0] - u_cm[0]) / a_safe,
                        h_a * dx_cm[1] + (u[1] - u_cm[1]) / a_safe,
                        h_a * dx_cm[2] + (u[2] - u_cm[2]) / a_safe,
                    ];
                    let dg = [g[0] - g_cm[0], g[1] - g_cm[1], g[2] - g_cm[2]];

                    k_sum += 0.5 * dot(dv_phys, dv_phys);
                    x_dot_g_sum += dot(dx_cm, dg);
                    x2_sum += dot(dx_cm, dx_cm);
                }

                let k_spec = k_sum / n;
                let w_pec = (x_dot_g_sum / n) / a2;
                let w_bg = -0.5 * h02_om_inv_a * (x2_sum / n);
                let w_spec = w_pec + w_bg;

                st.kinetic_energy_spec = k_spec;
                st.potential_energy_spec = w_spec;
                st.r_gyr_comoving = (x2_sum / n).sqrt();
                st.virial_ratio_2k_w = if w_spec < -1e-24 {
                    (2.0 * k_spec / (-w_spec)).min(99.0)
                } else {
                    99.0
                };
            });

        states
    }

    /// Contracts the boundary mesh according to a surjective basin remap `old_to_new[k] -> new_id`
    /// in `0..new_n_basins` (Stage 9, Task 9.6). Shared internal faces whose two sides map to the
    /// same parent domain cancel identically in the Gauss–Stokes 2-form integral and are dropped,
    /// preserving exact signed volume conservation (Euclidean and Riemannian) to machine precision.
    pub fn merge_basins(&mut self, old_to_new: &[usize], new_n_basins: usize) {
        assert_eq!(old_to_new.len(), self.n_basins);
        assert!(new_n_basins > 0 && new_n_basins <= self.n_basins);

        let mut new_faces = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            let out_n = old_to_new[f.basin_out as usize];
            let in_n = old_to_new[f.basin_in as usize];
            if out_n != in_n {
                new_faces.push(BoundaryFace {
                    v: f.v,
                    basin_out: out_n as u32,
                    basin_in: in_n as u32,
                });
            }
        }
        new_faces.shrink_to_fit();
        self.faces = new_faces;

        for b in &mut self.vertex_basin_id {
            *b = old_to_new[*b as usize] as u32;
        }

        let mut new_w = vec![0.0_f64; new_n_basins];
        let mut new_is_void = vec![true; new_n_basins];
        let mut child_count = vec![0usize; new_n_basins];
        let mut new_r_gyr = vec![0.0_f64; new_n_basins];
        for (old_id, &new_id) in old_to_new.iter().enumerate() {
            new_w[new_id] += self.w_lagrangian[old_id];
            if !self.is_void[old_id] {
                new_is_void[new_id] = false;
            }
            child_count[new_id] += 1;
            if child_count[new_id] == 1 && old_id < self.r_gyr_lagrangian.len() {
                new_r_gyr[new_id] = self.r_gyr_lagrangian[old_id];
            }
        }
        self.w_lagrangian = new_w;
        self.is_void = new_is_void;
        self.n_basins = new_n_basins;

        // Recompute exact Lagrangian gyration radius only for newly merged parent basins
        // (unmerged basins retain their cached value in O(1), keeping 512^3 merges fast).
        let needs_recompute: Vec<bool> = child_count.iter().map(|&c| c > 1).collect();
        if needs_recompute.iter().any(|&f| f) && !self.q_lagrangian.is_empty() {
            let l = self.box_size;
            let inv_l = 1.0 / l;
            let two_pi = 2.0 * std::f64::consts::PI;
            let to_rad = two_pi * inv_l;
            let to_mpc = l / two_pi;
            let mut counts = vec![0usize; new_n_basins];
            let mut cos_sum = vec![[0.0_f64; 3]; new_n_basins];
            let mut sin_sum = vec![[0.0_f64; 3]; new_n_basins];
            for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
                let b_id = b_id_u32 as usize;
                if b_id < new_n_basins && needs_recompute[b_id] {
                    counts[b_id] += 1;
                    let p = self.q_lagrangian[v_idx];
                    for d in 0..3 {
                        let (s, c) = (p[d] * to_rad).sin_cos();
                        sin_sum[b_id][d] += s;
                        cos_sum[b_id][d] += c;
                    }
                }
            }
            let mut cm_circ = vec![[0.0_f64; 3]; new_n_basins];
            for k in 0..new_n_basins {
                if needs_recompute[k] && counts[k] >= 4 {
                    for d in 0..3 {
                        let angle = sin_sum[k][d].atan2(cos_sum[k][d]).rem_euclid(two_pi);
                        cm_circ[k][d] = (angle * to_mpc).rem_euclid(l);
                    }
                }
            }
            let mut dx_sum = vec![[0.0_f64; 3]; new_n_basins];
            for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
                let b_id = b_id_u32 as usize;
                if b_id < new_n_basins && needs_recompute[b_id] && counts[b_id] >= 4 {
                    let dp = min_image_vec(cm_circ[b_id], self.q_lagrangian[v_idx], l, inv_l);
                    for d in 0..3 {
                        dx_sum[b_id][d] += dp[d];
                    }
                }
            }
            let mut q_cm = vec![[0.0_f64; 3]; new_n_basins];
            for k in 0..new_n_basins {
                if needs_recompute[k] && counts[k] >= 4 {
                    let inv_n = 1.0 / (counts[k] as f64);
                    for d in 0..3 {
                        q_cm[k][d] = (cm_circ[k][d] + dx_sum[k][d] * inv_n).rem_euclid(l);
                    }
                }
            }
            let mut q2_sum = vec![0.0_f64; new_n_basins];
            for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
                let b_id = b_id_u32 as usize;
                if b_id < new_n_basins && needs_recompute[b_id] && counts[b_id] >= 4 {
                    let dq = min_image_vec(q_cm[b_id], self.q_lagrangian[v_idx], l, inv_l);
                    q2_sum[b_id] += dot(dq, dq);
                }
            }
            for k in 0..new_n_basins {
                if needs_recompute[k] {
                    new_r_gyr[k] = if counts[k] >= 4 {
                        (q2_sum[k] / (counts[k] as f64)).sqrt()
                    } else {
                        0.0
                    };
                }
            }
        }
        self.r_gyr_lagrangian = new_r_gyr;
    }

    /// Computes exact initial comoving Lagrangian RMS gyration radius
    /// `sqrt(<|q - q_cm|^2>)` [Mpc] for every current basin directly from `q_lagrangian`
    /// using `O(n_basins)` auxiliary memory.
    pub fn lagrangian_gyration_radii(&self) -> Vec<f64> {
        let nb = self.n_basins;
        if nb == 0 || self.q_lagrangian.is_empty() {
            return vec![0.0; nb];
        }
        let l = self.box_size;
        let inv_l = 1.0 / l;
        let two_pi = 2.0 * std::f64::consts::PI;
        let to_rad = two_pi * inv_l;
        let to_mpc = l / two_pi;

        let mut counts = vec![0usize; nb];
        let mut cos_sum = vec![[0.0_f64; 3]; nb];
        let mut sin_sum = vec![[0.0_f64; 3]; nb];
        for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
            let b_id = b_id_u32 as usize;
            if b_id < nb {
                counts[b_id] += 1;
                let p = self.q_lagrangian[v_idx];
                for d in 0..3 {
                    let (s, c) = (p[d] * to_rad).sin_cos();
                    sin_sum[b_id][d] += s;
                    cos_sum[b_id][d] += c;
                }
            }
        }
        let mut cm_circ = vec![[0.0_f64; 3]; nb];
        for k in 0..nb {
            if counts[k] >= 4 {
                for d in 0..3 {
                    let angle = sin_sum[k][d].atan2(cos_sum[k][d]).rem_euclid(two_pi);
                    cm_circ[k][d] = (angle * to_mpc).rem_euclid(l);
                }
            }
        }

        let mut dx_sum = vec![[0.0_f64; 3]; nb];
        for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
            let b_id = b_id_u32 as usize;
            if b_id < nb && counts[b_id] >= 4 {
                let dp = min_image_vec(cm_circ[b_id], self.q_lagrangian[v_idx], l, inv_l);
                for d in 0..3 {
                    dx_sum[b_id][d] += dp[d];
                }
            }
        }
        let mut q_cm = vec![[0.0_f64; 3]; nb];
        for k in 0..nb {
            if counts[k] >= 4 {
                let inv_n = 1.0 / (counts[k] as f64);
                for d in 0..3 {
                    q_cm[k][d] = (cm_circ[k][d] + dx_sum[k][d] * inv_n).rem_euclid(l);
                }
            }
        }

        let mut q2_sum = vec![0.0_f64; nb];
        for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
            let b_id = b_id_u32 as usize;
            if b_id < nb && counts[b_id] >= 4 {
                let dq = min_image_vec(q_cm[b_id], self.q_lagrangian[v_idx], l, inv_l);
                q2_sum[b_id] += dot(dq, dq);
            }
        }
        let mut radii = vec![0.0_f64; nb];
        for k in 0..nb {
            if counts[k] >= 4 {
                radii[k] = (q2_sum[k] / (counts[k] as f64)).sqrt();
            }
        }

        let tiny: Vec<bool> = counts.iter().map(|&c| c < 4).collect();
        if tiny.iter().any(|&t| t) {
            let mut tiny_verts: std::collections::HashMap<usize, Vec<u32>> =
                std::collections::HashMap::new();
            for (v_idx, &b_id_u32) in self.vertex_basin_id.iter().enumerate() {
                let b_id = b_id_u32 as usize;
                if b_id < nb && tiny[b_id] {
                    tiny_verts.entry(b_id).or_default().push(v_idx as u32);
                }
            }
            for f in &self.faces {
                for b in [f.basin_out as usize, f.basin_in as usize] {
                    if b < nb && tiny[b] {
                        tiny_verts.entry(b).or_default().extend_from_slice(&f.v);
                    }
                }
            }
            for (k, mut verts) in tiny_verts {
                verts.sort_unstable();
                verts.dedup();
                if verts.is_empty() {
                    continue;
                }
                let cm = periodic_mean_point(&verts, &self.q_lagrangian, l);
                let mut s2 = 0.0_f64;
                for &v_u32 in &verts {
                    let dq = min_image_vec(cm, self.q_lagrangian[v_u32 as usize], l, inv_l);
                    s2 += dot(dq, dq);
                }
                radii[k] = (s2 / (verts.len() as f64)).sqrt();
            }
        }
        radii
    }

    /// Evaluates hierarchical domain merging candidates directly from live 3D `TetPM` gravity,
    /// kinematics, and shared interface folding, using exact parallel-axis two-body virial
    /// verification `(K_{A U B}, W_{A U B})` to prevent unbound filament percolation (Task 9.6).
    ///
    /// Returns `Some((old_to_new, new_n_basins, n_merges))` when at least one bound merge occurs.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_hierarchical_merge_map(
        &self,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        forces: &[[f64; 3]],
        phi_grid: &[f64],
        poisson: &PoissonSolver3D,
        a_box: f64,
        h_box_inv_gyr: f64,
        h0_inv_gyr: f64,
        omega_m: f64,
        eligible: &[bool],
        q_merge_max: f64,
        max_cluster_w_lag: f64,
    ) -> Option<(Vec<usize>, usize, usize)> {
        let nb = self.n_basins;
        if nb <= 1
            || pos.len() != vel.len()
            || forces.len() != pos.len()
            || phi_grid.is_empty()
            || eligible.len() != nb
        {
            return None;
        }

        let l = self.box_size;
        let inv_l = 1.0 / l;
        let a_safe = a_box.abs().max(1e-8);
        let a2 = a_safe * a_safe;
        let h_a = h_box_inv_gyr * a_safe;
        let h02_om_inv_a = (h0_inv_gyr * h0_inv_gyr) * omega_m / a_safe;

        let mut basin_verts = vec![Vec::<u32>::new(); nb];
        for (v_idx, &b_id) in self.vertex_basin_id.iter().enumerate() {
            basin_verts[b_id as usize].push(v_idx as u32);
        }
        let need_face_fallback: Vec<bool> = basin_verts.iter().map(|v| v.len() < 4).collect();

        let phi_vert: Vec<f64> = pos
            .par_iter()
            .map(|&p| poisson.interpolate_scalar_at(phi_grid, p))
            .collect();

        let mut adj: std::collections::HashMap<(usize, usize), [f64; 3]> =
            std::collections::HashMap::new();

        for f in &self.faces {
            let b_out = f.basin_out as usize;
            let b_in = f.basin_in as usize;
            if b_out < nb && need_face_fallback[b_out] {
                basin_verts[b_out].extend_from_slice(&f.v);
            }
            if b_in < nb && need_face_fallback[b_in] {
                basin_verts[b_in].extend_from_slice(&f.v);
            }
            if b_out >= nb || b_in >= nb || b_out == b_in || !eligible[b_out] || !eligible[b_in] {
                continue;
            }
            let v0 = f.v[0] as usize;
            let v1 = f.v[1] as usize;
            let v2 = f.v[2] as usize;
            let p0 = pos[v0];
            let e1 = min_image_vec(p0, pos[v1], l, inv_l);
            let e2 = min_image_vec(p0, pos[v2], l, inv_l);
            let cr_x = cross(e1, e2);
            let area_x = 0.5 * dot(cr_x, cr_x).sqrt().max(1e-18);

            let q0 = self.q_lagrangian[v0];
            let qe1 = min_image_vec(q0, self.q_lagrangian[v1], l, inv_l);
            let qe2 = min_image_vec(q0, self.q_lagrangian[v2], l, inv_l);
            let cr_q = cross(qe1, qe2);
            let is_folded = dot(cr_x, cr_q) < 0.0;

            let phi_face_phys =
                ((phi_vert[v0] + phi_vert[v1] + phi_vert[v2]) / 3.0) / a2;

            let key = if b_out < b_in {
                (b_out, b_in)
            } else {
                (b_in, b_out)
            };
            let entry = adj.entry(key).or_insert([0.0; 3]);
            entry[0] += area_x;
            if is_folded {
                entry[1] += area_x;
            }
            entry[2] += phi_face_phys * area_x;
        }
        if adj.is_empty() {
            return None;
        }
        for (k, verts) in basin_verts.iter_mut().enumerate() {
            if need_face_fallback[k] {
                verts.sort_unstable();
                verts.dedup();
            }
        }

        #[derive(Clone, Copy, Default)]
        struct ClusterMoment {
            has_verts: bool,
            w_lag: f64,
            x_cm: [f64; 3],
            u_cm: [f64; 3],
            g_cm: [f64; 3],
            phi_in: f64,
            k_spec: f64,
            w_spec: f64,
            r_gyr_sq: f64,
        }

        let mut moments: Vec<ClusterMoment> = (0..nb)
            .into_par_iter()
            .map(|k| {
                let verts = &basin_verts[k];
                if !eligible[k] || verts.is_empty() {
                    return ClusterMoment {
                        w_lag: self.w_lagrangian[k],
                        ..Default::default()
                    };
                }
                let n = verts.len() as f64;
                let x_cm = periodic_mean_point(verts, pos, l);

                let mut u_sum = [0.0_f64; 3];
                let mut g_sum = [0.0_f64; 3];
                let mut phi_sum = 0.0_f64;
                for &v_u32 in verts {
                    let v = v_u32 as usize;
                    let u = vel[v];
                    let g = forces[v];
                    for d in 0..3 {
                        u_sum[d] += u[d];
                        g_sum[d] += g[d];
                    }
                    phi_sum += phi_vert[v];
                }
                let u_cm = [u_sum[0] / n, u_sum[1] / n, u_sum[2] / n];
                let g_cm = [g_sum[0] / n, g_sum[1] / n, g_sum[2] / n];
                let phi_in = (phi_sum / n) / a2;

                let mut k_sum = 0.0_f64;
                let mut x_dot_g_sum = 0.0_f64;
                let mut x2_sum = 0.0_f64;
                for &v_u32 in verts {
                    let v = v_u32 as usize;
                    let dx_cm = min_image_vec(x_cm, pos[v], l, inv_l);
                    let u = vel[v];
                    let g = forces[v];
                    let dv_phys = [
                        h_a * dx_cm[0] + (u[0] - u_cm[0]) / a_safe,
                        h_a * dx_cm[1] + (u[1] - u_cm[1]) / a_safe,
                        h_a * dx_cm[2] + (u[2] - u_cm[2]) / a_safe,
                    ];
                    let dg = [g[0] - g_cm[0], g[1] - g_cm[1], g[2] - g_cm[2]];
                    k_sum += 0.5 * dot(dv_phys, dv_phys);
                    x_dot_g_sum += dot(dx_cm, dg);
                    x2_sum += dot(dx_cm, dx_cm);
                }
                let r_gyr_sq = x2_sum / n;
                let k_spec = k_sum / n;
                let w_pec = (x_dot_g_sum / n) / a2;
                let w_bg = -0.5 * h02_om_inv_a * r_gyr_sq;
                ClusterMoment {
                    has_verts: true,
                    w_lag: self.w_lagrangian[k],
                    x_cm,
                    u_cm,
                    g_cm,
                    phi_in,
                    k_spec,
                    w_spec: w_pec + w_bg,
                    r_gyr_sq,
                }
            })
            .collect();

        struct CandidateEdge {
            a: usize,
            b: usize,
            phi_face: f64,
        }
        let mut candidates: Vec<CandidateEdge> = Vec::new();
        for (&(a, b), &[area_sum, folded_sum, phi_area_sum]) in &adj {
            if area_sum <= 1e-18 || !moments[a].has_verts || !moments[b].has_verts {
                continue;
            }
            let phi_face = phi_area_sum / area_sum;
            let folded_frac = folded_sum / area_sum;
            let (lo, hi) = if moments[a].phi_in <= moments[b].phi_in {
                (a, b)
            } else {
                (b, a)
            };
            let dx_hl = min_image_vec(moments[lo].x_cm, moments[hi].x_cm, l, inv_l);
            let v_hl = [
                h_a * dx_hl[0] + (moments[hi].u_cm[0] - moments[lo].u_cm[0]) / a_safe,
                h_a * dx_hl[1] + (moments[hi].u_cm[1] - moments[lo].u_cm[1]) / a_safe,
                h_a * dx_hl[2] + (moments[hi].u_cm[2] - moments[lo].u_cm[2]) / a_safe,
            ];
            let infalling = dot(dx_hl, v_hl) < 0.0;
            let well_engulfed =
                moments[hi].phi_in >= phi_face && moments[lo].phi_in < phi_face;
            let shared_folded = folded_frac >= 0.25;

            if (well_engulfed && (infalling || folded_frac >= 0.15)) || shared_folded {
                candidates.push(CandidateEdge {
                    a: lo,
                    b: hi,
                    phi_face,
                });
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|x, y| x.phi_face.total_cmp(&y.phi_face));

        let mut parent: Vec<usize> = (0..nb).collect();
        fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }

        // Physical, box-size-independent Gunn-Gott (1972) / B&C08 turnaround compactness
        // threshold: a merged multi-stream domain C = A U B must enclose an effective
        // spherical Eulerian overdensity Delta_eff = (r_gyr_sph_lag / r_gyr_eul)^3 >= Delta_ta,
        // where Delta_ta = 9*pi^2 / 16 = 5.55165 (zero free parameters, independent of L_box).
        // Combined with true pairwise mutual gravitational binding (no internal-well subsidy),
        // this prevents unphysical 1D filament percolation without any box-fraction volume cap.
        const DELTA_TURNAROUND_EDS: f64 = 9.0 * std::f64::consts::PI * std::f64::consts::PI / 16.0;
        let compact_ratio_sq_max = DELTA_TURNAROUND_EDS.powf(-2.0 / 3.0); // ~0.3191
        let box_vol = l * l * l;
        // Pure periodic-torus wraparound guard so min_image_vec remains unambiguous (never active for physical halos).
        let max_sep_sq = (0.40 * l) * (0.40 * l);
        let q_bound_cap = q_merge_max.min(2.0);
        let _ = max_cluster_w_lag; // deprecated box-fraction cap replaced by physical turnaround compactness
        let mut n_merges = 0usize;

        for edge in candidates {
            let ra = uf_find(&mut parent, edge.a);
            let rb = uf_find(&mut parent, edge.b);
            if ra == rb {
                continue;
            }
            let ma = moments[ra];
            let mb = moments[rb];
            let m_c = ma.w_lag + mb.w_lag;
            if m_c <= 0.0 || m_c >= 0.99 {
                continue;
            }
            let dx = min_image_vec(mb.x_cm, ma.x_cm, l, inv_l);
            let dx2 = dot(dx, dx);
            if dx2 > max_sep_sq {
                continue;
            }
            let frac_a = ma.w_lag / m_c;
            let frac_b = mb.w_lag / m_c;
            let mu = frac_a * frac_b;

            let r_gyr_sq_c = frac_a * ma.r_gyr_sq + frac_b * mb.r_gyr_sq + mu * dx2;
            // Physical Lagrangian volume V_lag_C = m_C * L_box^3 is independent of L_box;
            // equivalent uniform-sphere gyration radius squared is (3/5) * (3*V_lag_C / (4*pi))^(2/3).
            let v_lag_c = m_c * box_vol;
            let r_eq_lag_c = (3.0 * v_lag_c / (4.0 * std::f64::consts::PI)).cbrt();
            let r_gyr_sph_lag_sq_c = 0.6 * r_eq_lag_c * r_eq_lag_c;
            if r_gyr_sq_c > compact_ratio_sq_max * r_gyr_sph_lag_sq_c {
                continue;
            }

            let v_rel = [
                h_a * dx[0] + (ma.u_cm[0] - mb.u_cm[0]) / a_safe,
                h_a * dx[1] + (ma.u_cm[1] - mb.u_cm[1]) / a_safe,
                h_a * dx[2] + (ma.u_cm[2] - mb.u_cm[2]) / a_safe,
            ];
            let k_pair = 0.5 * mu * dot(v_rel, v_rel);
            let dg = [
                ma.g_cm[0] - mb.g_cm[0],
                ma.g_cm[1] - mb.g_cm[1],
                ma.g_cm[2] - mb.g_cm[2],
            ];
            let w_pair = mu * (dot(dx, dg) / a2 - 0.5 * h02_om_inv_a * dx2);
            // Pairwise mutual gravitational binding: K_pair + W_pair <= 0 (i.e. 2*K_pair/|W_pair| <= q_bound_cap).
            // Prevents deeply virialized internal wells (W_a, W_b) from subsidizing unbound filament bridges.
            if w_pair >= -1e-24 {
                continue;
            }
            let q_pair = 2.0 * k_pair / (-w_pair);
            if q_pair > q_bound_cap {
                continue;
            }

            let k_c = frac_a * ma.k_spec + frac_b * mb.k_spec + k_pair;
            let w_c = frac_a * ma.w_spec + frac_b * mb.w_spec + w_pair;
            if w_c >= -1e-24 {
                continue;
            }
            let q_c = 2.0 * k_c / (-w_c);
            if q_c > q_bound_cap {
                continue;
            }

            let (root, child) = if ma.phi_in <= mb.phi_in {
                (ra, rb)
            } else {
                (rb, ra)
            };
            parent[child] = root;
            let x_cm_c = [
                (mb.x_cm[0] + frac_a * dx[0]).rem_euclid(l),
                (mb.x_cm[1] + frac_a * dx[1]).rem_euclid(l),
                (mb.x_cm[2] + frac_a * dx[2]).rem_euclid(l),
            ];
            moments[root] = ClusterMoment {
                has_verts: true,
                w_lag: m_c,
                x_cm: x_cm_c,
                u_cm: [
                    frac_a * ma.u_cm[0] + frac_b * mb.u_cm[0],
                    frac_a * ma.u_cm[1] + frac_b * mb.u_cm[1],
                    frac_a * ma.u_cm[2] + frac_b * mb.u_cm[2],
                ],
                g_cm: [
                    frac_a * ma.g_cm[0] + frac_b * mb.g_cm[0],
                    frac_a * ma.g_cm[1] + frac_b * mb.g_cm[1],
                    frac_a * ma.g_cm[2] + frac_b * mb.g_cm[2],
                ],
                phi_in: frac_a * ma.phi_in + frac_b * mb.phi_in,
                k_spec: k_c,
                w_spec: w_c,
                r_gyr_sq: r_gyr_sq_c,
            };
            n_merges += 1;
        }

        if n_merges == 0 {
            return None;
        }

        let mut root_to_new = vec![usize::MAX; nb];
        let mut old_to_new = vec![0usize; nb];
        let mut new_n = 0usize;
        for k in 0..nb {
            let r = uf_find(&mut parent, k);
            if root_to_new[r] == usize::MAX {
                root_to_new[r] = new_n;
                new_n += 1;
            }
            old_to_new[k] = root_to_new[r];
        }

        Some((old_to_new, new_n, n_merges))
    }
}

/// Computes symmetric velocity covariance matrix `Pi_ij = <u_i u_j> - <u_i><u_j>`,
/// isotropic trace component `pi_disp = Tr(Pi)/3`, and normalised deviatoric
/// triaxial anisotropy `beta_aniso = sqrt((3/2) * Tr(S^2) / Tr(Pi)^2)` in `[0, 1]`.
fn compute_pi_tensor_and_aniso(stat: &[f64; 10]) -> ([[f64; 3]; 3], f64, f64) {
    let cnt = stat[0];
    if cnt < 1.5 {
        return ([[0.0; 3]; 3], 0.0, 0.0);
    }
    let inv = 1.0 / cnt;
    let mx = stat[1] * inv;
    let my = stat[2] * inv;
    let mz = stat[3] * inv;

    let cxx = (stat[4] * inv - mx * mx).max(0.0);
    let cxy = stat[5] * inv - mx * my;
    let cxz = stat[6] * inv - mx * mz;
    let cyy = (stat[7] * inv - my * my).max(0.0);
    let cyz = stat[8] * inv - my * mz;
    let czz = (stat[9] * inv - mz * mz).max(0.0);

    let tensor = [[cxx, cxy, cxz], [cxy, cyy, cyz], [cxz, cyz, czz]];
    let tr = cxx + cyy + czz;
    let pi_disp = (tr / 3.0).max(0.0);

    let pi_aniso = if tr > 1e-30 {
        let tr_sq = cxx * cxx + cyy * cyy + czz * czz + 2.0 * (cxy * cxy + cxz * cxz + cyz * cyz);
        let dev_sq = (tr_sq - (tr * tr) / 3.0).max(0.0);
        (1.5 * dev_sq / (tr * tr)).sqrt().clamp(0.0, 1.0)
    } else {
        0.0
    };

    (tensor, pi_disp, pi_aniso)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sheet::PhaseSpaceSheet;
    use crate::watershed::{compute_cell_quantities, compute_watershed_partition_full};
    use std::f64::consts::PI;

    #[test]
    fn test_boundary_gauss_stokes_matches_interior_kuhn_to_machine_zero() {
        let n_grid = 16usize;
        let box_size = 10.0_f64;
        let two_pi = 2.0 * PI / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let n_tot = n_grid * n_grid * n_grid;

        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            let dx = 0.05 * (two_pi * x + two_pi * y).sin();
            let dy = 0.04 * (two_pi * y - two_pi * z).cos();
            let dz = 0.05 * (two_pi * z + two_pi * x).sin();

            sheet.x[idx] = (x + dx).rem_euclid(box_size);
            sheet.y[idx] = (y + dy).rem_euclid(box_size);
            sheet.z[idx] = (z + dz).rem_euclid(box_size);

            sheet.vx[idx] = 15.0 * (two_pi * x).sin() + 10.0 * (two_pi * y + two_pi * z).cos();
            sheet.vy[idx] = 12.0 * (two_pi * y).cos() - 8.0 * (two_pi * x - two_pi * z).sin();
            sheet.vz[idx] = 14.0 * (two_pi * z).sin() + 9.0 * (two_pi * x + two_pi * y).cos();
        }

        let cells = compute_cell_quantities(&sheet, 1.0);
        let part = compute_watershed_partition_full(&sheet, &cells, 8);
        let bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &part);

        let pos: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.vx[i], sheet.vy[i], sheet.vz[i]]).collect();

        let b_states = bmesh.evaluate_basins(&pos, &vel, 1.0);

        let tot_vol_boundary: f64 = b_states.iter().map(|s| s.volume).sum();
        let expected_box_vol = box_size.powi(3);
        assert!(
            (tot_vol_boundary - expected_box_vol).abs() / expected_box_vol < 1e-14,
            "Total volume mismatch: got {}, expected {}",
            tot_vol_boundary,
            expected_box_vol
        );

        for (b, s) in part.basins.iter().zip(&b_states) {
            let rel_v_err = (s.volume - b.volume).abs() / b.volume;
            let abs_i_err = (s.i_av - b.i_av).abs();
            let abs_ii_err = (s.ii_av - b.ii_av).abs();
            let abs_iii_err = (s.iii_av - b.iii_av).abs();
            assert!(rel_v_err < 1e-13, "Basin {} volume err: {:e}", b.id, rel_v_err);
            assert!(abs_i_err < 1e-12, "Basin {} <I> err: {:e}", b.id, abs_i_err);
            assert!(abs_ii_err < 1e-12, "Basin {} <II> err: {:e}", b.id, abs_ii_err);
            assert!(abs_iii_err < 1e-12, "Basin {} <III> err: {:e}", b.id, abs_iii_err);
        }
    }

    #[test]
    fn test_evaluate_basins_tetpm_supercomoving_scaling() {
        let n_grid = 16usize;
        let box_size = 10.0_f64;
        let two_pi = 2.0 * PI / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let n_tot = n_grid * n_grid * n_grid;
        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            sheet.x[idx] = (x + 0.04 * (two_pi * x).sin()).rem_euclid(box_size);
            sheet.y[idx] = (y + 0.03 * (two_pi * y).cos()).rem_euclid(box_size);
            sheet.z[idx] = (z + 0.04 * (two_pi * z).sin()).rem_euclid(box_size);

            sheet.vx[idx] = 12.0 * (two_pi * x + two_pi * y).sin();
            sheet.vy[idx] = -9.0 * (two_pi * y - two_pi * z).cos();
            sheet.vz[idx] = 11.0 * (two_pi * z + two_pi * x).sin();
        }

        let cells = compute_cell_quantities(&sheet, 1.0);
        let part = compute_watershed_partition_full(&sheet, &cells, 8);
        let bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &part);

        let a_box = 0.25_f64;
        let a2 = a_box * a_box;
        let pos: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel_phys: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.vx[i], sheet.vy[i], sheet.vz[i]]).collect();
        let vel_supercomoving: Vec<[f64; 3]> = vel_phys
            .iter()
            .map(|v| [a2 * v[0], a2 * v[1], a2 * v[2]])
            .collect();

        let ref_states = bmesh.evaluate_basins(&pos, &vel_phys, 1.0);
        let tetpm_states = bmesh.evaluate_basins_tetpm(&pos, &vel_supercomoving, a_box);

        for (r, t) in ref_states.iter().zip(&tetpm_states) {
            assert!(!t.caustic_folded);
            assert!(t.folded_area_frac < 1e-15);
            assert!((t.volume - r.volume).abs() / r.volume < 1e-13);
            assert!((t.i_av - r.i_av).abs() < 1e-12);
            assert!((t.ii_av - r.ii_av).abs() < 1e-12);
            assert!((t.iii_av - r.iii_av).abs() < 1e-12);
            assert!((t.q_kin - r.q_kin).abs() < 1e-12);
            // pi_disp stays in squared `vel` units, scaling as a_box^4 between dx/dt and u = a^2 dx/dt.
            assert!((t.pi_disp - a2 * a2 * r.pi_disp).abs() < 1e-12);
        }
    }

    #[test]
    fn test_boundary_caustic_fold_regularization() {
        let n_grid = 8usize;
        let box_size = 10.0_f64;
        let n_tot = n_grid * n_grid * n_grid;

        let mut cell_basin_id = vec![1usize; n_tot];
        let mut inside_cells = 0usize;
        for ci in 0..n_grid {
            for cj in 0..n_grid {
                for ck in 0..n_grid {
                    if (2..6).contains(&ci) && (2..6).contains(&cj) && (2..6).contains(&ck) {
                        cell_basin_id[idx3d(ci, cj, ck, n_grid)] = 0;
                        inside_cells += 1;
                    }
                }
            }
        }
        let w0 = (inside_cells as f64) / (n_tot as f64);
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            cell_basin_id,
            vec![w0, 1.0 - w0],
            vec![false, true],
        );

        let dx = box_size / (n_grid as f64);
        let mut pos = vec![[0.0; 3]; n_tot];
        let mut vel = vec![[0.0; 3]; n_tot];
        for ix in 0..n_grid {
            for iy in 0..n_grid {
                for iz in 0..n_grid {
                    let id = idx3d(ix, iy, iz, n_grid);
                    let q = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                    // Collapse the inner cube along x through x = 5.0 so its signed volume
                    // turns negative and its y/z walls flip triangle orientation across a caustic.
                    if (2..=6).contains(&ix) && (2..=6).contains(&iy) && (2..=6).contains(&iz) {
                        pos[id] = [5.0 - 0.5 * (q[0] - 5.0), q[1], q[2]];
                    } else {
                        pos[id] = q;
                    }
                    let f = id as f64;
                    vel[id] = [80.0 * f.sin(), -60.0 * (0.7 * f).cos(), 40.0 * (1.3 * f).sin()];
                }
            }
        }

        let states = bmesh.evaluate_basins_tetpm(&pos, &vel, 0.5);
        let halo = &states[0];
        let v_lag0 = w0 * box_size.powi(3);

        assert!(halo.caustic_folded, "Expected caustic_folded=true for inverted halo");
        assert!(halo.v_raw_signed < 0.0, "Expected negative signed volume, got {}", halo.v_raw_signed);
        assert!((halo.volume - 1e-6 * v_lag0).abs() < 1e-12);
        assert!(
            halo.folded_area_frac > 0.5,
            "Expected >50% folded area fraction, got {}",
            halo.folded_area_frac
        );
        assert_eq!(halo.i_av, 0.0);
        assert_eq!(halo.ii_av, 0.0);
        assert_eq!(halo.iii_av, 0.0);
        assert_eq!(halo.q_kin, 0.0);
        assert!(halo.pi_disp.is_finite() && halo.pi_disp > 0.0);
    }

    #[test]
    fn test_pi_tensor_and_anisotropy_regimes() {
        // 1) Isotropic 3D dispersion -> pi_aniso == 0.0
        let iso = [100.0, 0.0, 0.0, 0.0, 400.0, 0.0, 0.0, 400.0, 0.0, 400.0];
        let (t_iso, pi_iso, a_iso) = compute_pi_tensor_and_aniso(&iso);
        assert!((t_iso[0][0] - 4.0).abs() < 1e-12);
        assert!((pi_iso - 4.0).abs() < 1e-12);
        assert!(a_iso < 1e-12, "Expected isotropic anisotropy ~ 0, got {}", a_iso);

        // 2) Axisymmetric 2D filament dispersion -> pi_aniso == 0.5
        let fil = [100.0, 0.0, 0.0, 0.0, 600.0, 0.0, 0.0, 600.0, 0.0, 0.0];
        let (_t_fil, pi_fil, a_fil) = compute_pi_tensor_and_aniso(&fil);
        assert!((pi_fil - 4.0).abs() < 1e-12);
        assert!((a_fil - 0.5).abs() < 1e-12, "Expected 2D filament anisotropy 0.5, got {}", a_fil);

        // 3) 1D collapsed pancake dispersion -> pi_aniso == 1.0
        let pan = [100.0, 0.0, 0.0, 0.0, 1200.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (_t_pan, pi_pan, a_pan) = compute_pi_tensor_and_aniso(&pan);
        assert!((pi_pan - 4.0).abs() < 1e-12);
        assert!((a_pan - 1.0).abs() < 1e-12, "Expected 1D pancake anisotropy 1.0, got {}", a_pan);
    }

    #[test]
    fn test_virial_energy_balance_with_poisson_potential() {
        use crate::poisson::{GravityUnits, PoissonSolver3D};

        let n_grid = 12usize;
        let box_size = 12.0_f64;
        let n_tot = n_grid * n_grid * n_grid;
        let dx = box_size / (n_grid as f64);

        // Domain 0: inner 4x4x4 cube (64 cells); Domain 1: single 1x1x1 corner cell (tests tiny-basin fallback);
        // Domain 2: ambient complement.
        let mut cell_basin_id = vec![2usize; n_tot];
        let mut counts = [0usize; 3];
        for ci in 0..n_grid {
            for cj in 0..n_grid {
                for ck in 0..n_grid {
                    let b = if (4..8).contains(&ci) && (4..8).contains(&cj) && (4..8).contains(&ck) {
                        0
                    } else if ci == 0 && cj == 0 && ck == 0 {
                        1
                    } else {
                        2
                    };
                    cell_basin_id[idx3d(ci, cj, ck, n_grid)] = b;
                    counts[b] += 1;
                }
            }
        }
        let w: Vec<f64> = counts.iter().map(|&c| (c as f64) / (n_tot as f64)).collect();
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            3,
            cell_basin_id,
            w,
            vec![false, false, true],
        );

        let a_box = 0.5_f64;
        let h0 = 0.07_f64;
        let omega_m = 1.0_f64;
        let h_eds = h0 * a_box.powf(-1.5);
        let poisson = PoissonSolver3D::new(
            n_grid,
            box_size,
            GravityUnits::Cosmological {
                h0_inv_gyr: h0,
                omega_m,
            },
        );

        let mut pos = vec![[0.0; 3]; n_tot];
        let vel_zero = vec![[0.0; 3]; n_tot];
        for ix in 0..n_grid {
            for iy in 0..n_grid {
                for iz in 0..n_grid {
                    pos[idx3d(ix, iy, iz, n_grid)] = [(ix as f64) * dx, (iy as f64) * dx, (iz as f64) * dx];
                }
            }
        }

        // Case A: Homogeneous unperturbed EdS background -> 2K/|W| == 2.0 (E_spec == 0)
        let rho_uni = vec![1.0_f64; n_tot];
        let (phi_uni, gx_uni, gy_uni, gz_uni) = poisson.solve_poisson_and_forces(&rho_uni, a_box, false);
        let forces_uni: Vec<[f64; 3]> = (0..n_tot).map(|i| [gx_uni[i], gy_uni[i], gz_uni[i]]).collect();
        let st_uni = bmesh.evaluate_basins_tetpm_with_virial(
            &pos,
            &vel_zero,
            &forces_uni,
            &phi_uni,
            &poisson,
            a_box,
            h_eds,
            h0,
            omega_m,
        );
        assert!(st_uni[0].potential_energy_spec < 0.0);
        assert!(
            (st_uni[0].virial_ratio_2k_w - 2.0).abs() < 1e-10,
            "Unperturbed EdS domain must have 2K/|W| = 2.0, got {}",
            st_uni[0].virial_ratio_2k_w
        );

        // Case B: Gaussian overdensity centered at (6,6,6) -> bound potential well (phi_well_depth < 0)
        // and self-bound 2K/|W| ~ 1.0 when internal velocities balance virial |W| and cancel Hubble flow.
        let mut rho_halo = vec![0.2_f64; n_tot];
        let mut rho_sum = 0.0_f64;
        for ix in 0..n_grid {
            for iy in 0..n_grid {
                for iz in 0..n_grid {
                    let cx = (ix as f64 + 0.5) * dx - 6.0;
                    let cy = (iy as f64 + 0.5) * dx - 6.0;
                    let cz = (iz as f64 + 0.5) * dx - 6.0;
                    let r2 = cx * cx + cy * cy + cz * cz;
                    let val = 0.2 + 80.0 * (-r2 / 3.0).exp();
                    rho_halo[idx3d(ix, iy, iz, n_grid)] = val;
                    rho_sum += val;
                }
            }
        }
        let mean_rho = rho_sum / (n_tot as f64);
        for v in &mut rho_halo {
            *v /= mean_rho;
        }
        let (phi_halo, gx_h, gy_h, gz_h) = poisson.solve_poisson_and_forces(&rho_halo, a_box, false);
        let forces_halo: Vec<[f64; 3]> = pos
            .iter()
            .map(|&p| poisson.interpolate_force_at(&gx_h, &gy_h, &gz_h, p))
            .collect();

        // First probe W with zero peculiar velocities, then set isotropic virial velocity magnitude matching |W|.
        let st_probe = bmesh.evaluate_basins_tetpm_with_virial(
            &pos,
            &vel_zero,
            &forces_halo,
            &phi_halo,
            &poisson,
            a_box,
            h_eds,
            h0,
            omega_m,
        );
        let w0_abs = (-st_probe[0].potential_energy_spec).max(1e-12);
        assert!(st_probe[0].phi_well_depth < 0.0, "Expected negative potential well depth, got {}", st_probe[0].phi_well_depth);
        assert!(st_probe[0].potential_energy_spec < st_uni[0].potential_energy_spec);

        let v_vir_phys = w0_abs.sqrt(); // so K = 0.5 * v_vir_phys^2 = 0.5 * |W| => 2K/|W| = 1.0
        let mut vel_vir = vec![[0.0; 3]; n_tot];
        let h_a2 = h_eds * a_box * a_box;
        for (i, &p) in pos.iter().enumerate() {
            // Random-like deterministic orthogonal signs on vertex id for tiny-basin & halo dispersion
            let sgn0 = if i % 2 == 0 { 1.0 } else { -1.0 };
            let sgn1 = if (i / 2) % 2 == 0 { 1.0 } else { -1.0 };
            let sgn2 = if (i / 4) % 2 == 0 { 1.0 } else { -1.0 };
            let v_pec_x = sgn0 * v_vir_phys / 3.0_f64.sqrt() * a_box;
            let v_pec_y = sgn1 * v_vir_phys / 3.0_f64.sqrt() * a_box;
            let v_pec_z = sgn2 * v_vir_phys / 3.0_f64.sqrt() * a_box;
            // Cancel Hubble flow inside basin 0 relative to (6,6,6)
            vel_vir[i] = [
                -h_a2 * (p[0] - 6.0) + v_pec_x,
                -h_a2 * (p[1] - 6.0) + v_pec_y,
                -h_a2 * (p[2] - 6.0) + v_pec_z,
            ];
        }

        let st_vir = bmesh.evaluate_basins_tetpm_with_virial(
            &pos,
            &vel_vir,
            &forces_halo,
            &phi_halo,
            &poisson,
            a_box,
            h_eds,
            h0,
            omega_m,
        );
        assert!(
            (st_vir[0].virial_ratio_2k_w - 1.0).abs() < 0.25,
            "Expected virialized halo 2K/|W| near 1.0, got {}",
            st_vir[0].virial_ratio_2k_w
        );
        assert!(
            st_vir[1].pi_disp > 0.0 && st_vir[1].virial_ratio_2k_w.is_finite(),
            "Tiny 1-cell basin fallback failed: pi_disp={}, 2K/|W|={}",
            st_vir[1].pi_disp,
            st_vir[1].virial_ratio_2k_w
        );
    }

    #[test]
    fn test_riemannian_boundary_stokes_exact_cancellation_and_volume_conservation() {
        let n_grid = 12usize;
        let box_size = 10.0_f64;
        let two_pi = 2.0 * PI / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let n_tot = n_grid * n_grid * n_grid;
        let mut psi6_vert = vec![1.0_f64; n_tot];

        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            let dx = 0.06 * (two_pi * x + two_pi * y).sin();
            let dy = 0.05 * (two_pi * y - two_pi * z).cos();
            let dz = 0.05 * (two_pi * z + two_pi * x).sin();

            sheet.x[idx] = (x + dx).rem_euclid(box_size);
            sheet.y[idx] = (y + dy).rem_euclid(box_size);
            sheet.z[idx] = (z + dz).rem_euclid(box_size);

            sheet.vx[idx] = 12.0 * (two_pi * x).sin() + 8.0 * (two_pi * y + two_pi * z).cos();
            sheet.vy[idx] = -9.0 * (two_pi * y).cos() + 6.0 * (two_pi * x - two_pi * z).sin();
            sheet.vz[idx] = 10.0 * (two_pi * z).sin() - 7.0 * (two_pi * x + two_pi * y).cos();

            // Smooth positive conformal volume weight varying by +/-18% across T^3
            psi6_vert[idx] = 1.0
                + 0.12 * (two_pi * sheet.x[idx]).cos()
                - 0.06 * (two_pi * sheet.y[idx] - two_pi * sheet.z[idx]).sin();
        }

        let cells = compute_cell_quantities(&sheet, 1.0);
        let part = compute_watershed_partition_full(&sheet, &cells, 8);
        let bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &part);

        let pos: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.vx[i], sheet.vy[i], sheet.vz[i]]).collect();

        // 1. Flat identity: psi6 == 1 matches unweighted boundary evaluation identically
        let ones = vec![1.0_f64; n_tot];
        let st_eucl = bmesh.evaluate_basins(&pos, &vel, 1.0);
        let st_ones = bmesh.evaluate_basins_with_forces_and_psi6(&pos, &vel, None, Some(&ones), 1.0);
        for (a, b) in st_eucl.iter().zip(&st_ones) {
            assert!((a.volume - b.volume).abs() < 1e-13);
            assert!((a.i_av - b.i_av).abs() < 1e-13);
            assert!((b.riemannian_volume_factor - 1.0).abs() < 1e-13);
        }

        // 2. Curved Riemannian metric: exact periodic T^3 additivity & exact agreement
        // with kuhn::eval_tetrahedron_fluxes_riemannian for V, I, II, III.
        let st_riem = bmesh.evaluate_basins_with_forces_and_psi6(&pos, &vel, None, Some(&psi6_vert), 1.0);
        let inv_box = 1.0 / box_size;
        let mut expected_riem_vol = 0.0_f64;
        let mut expected_riem_fi = 0.0_f64;
        let mut expected_riem_fii = 0.0_f64;
        let mut expected_riem_fiii = 0.0_f64;
        for c_idx in 0..n_tot {
            for sub in 0..6 {
                let tv = kuhn_tet_vertices_by_cell(n_grid, c_idx, sub);
                let p_arr = [pos[tv[0]], pos[tv[1]], pos[tv[2]], pos[tv[3]]];
                let v_arr = [vel[tv[0]], vel[tv[1]], vel[tv[2]], vel[tv[3]]];
                let p6_arr = [psi6_vert[tv[0]], psi6_vert[tv[1]], psi6_vert[tv[2]], psi6_vert[tv[3]]];
                let (v_riem, fi_r, fii_r, fiii_r) = crate::kuhn::eval_tetrahedron_fluxes_riemannian(
                    &p_arr, &v_arr, &p6_arr, box_size, inv_box,
                );
                expected_riem_vol += v_riem;
                expected_riem_fi += fi_r;
                expected_riem_fii += fii_r;
                expected_riem_fiii += fiii_r;
            }
        }
        let sum_riem_vol: f64 = st_riem.iter().map(|s| s.v_raw_signed).sum();
        assert!(
            ((sum_riem_vol - expected_riem_vol) / expected_riem_vol).abs() < 1e-13,
            "Riemannian partition volume mismatch: {} vs {}",
            sum_riem_vol,
            expected_riem_vol
        );
        let sum_riem_fi: f64 = st_riem.iter().map(|s| s.volume * s.i_av).sum();
        let sum_riem_fii: f64 = st_riem.iter().map(|s| s.volume * s.ii_av).sum();
        let sum_riem_fiii: f64 = st_riem.iter().map(|s| s.volume * s.iii_av).sum();
        assert!(
            (sum_riem_fi - expected_riem_fi).abs() < 1e-10 * (1.0 + expected_riem_fi.abs()),
            "Riemannian I flux mismatch: {} vs {}",
            sum_riem_fi,
            expected_riem_fi
        );
        assert!(
            (sum_riem_fii - expected_riem_fii).abs() < 1e-10 * (1.0 + expected_riem_fii.abs()),
            "Riemannian II flux mismatch: {} vs {}",
            sum_riem_fii,
            expected_riem_fii
        );
        assert!(
            (sum_riem_fiii - expected_riem_fiii).abs() < 1e-10 * (1.0 + expected_riem_fiii.abs()),
            "Riemannian III flux mismatch: {} vs {}",
            sum_riem_fiii,
            expected_riem_fiii
        );

        // Exact flat Gauss-Stokes flux cancellation when psi6 == 1
        let sum_flat_i_flux: f64 = st_ones.iter().map(|s| s.volume * s.i_av).sum();
        assert!(
            sum_flat_i_flux.abs() < 1e-11,
            "Flat Gauss-Stokes flux cancellation failed: {:e}",
            sum_flat_i_flux
        );
    }

    #[test]
    fn test_riemannian_galilean_velocity_boost_invariance() {
        let n_grid = 12usize;
        let box_size = 10.0_f64;
        let two_pi = 2.0 * PI / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let n_tot = n_grid * n_grid * n_grid;
        let mut psi6_vert = vec![1.0_f64; n_tot];
        let mut forces = vec![[0.0_f64; 3]; n_tot];

        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            let dx = 0.08 * (two_pi * x + two_pi * y).sin();
            let dy = 0.07 * (two_pi * y - two_pi * z).cos();
            let dz = 0.06 * (two_pi * z + two_pi * x).sin();
            sheet.x[idx] = (x + dx).rem_euclid(box_size);
            sheet.y[idx] = (y + dy).rem_euclid(box_size);
            sheet.z[idx] = (z + dz).rem_euclid(box_size);

            sheet.vx[idx] = 12.0 * (two_pi * x).sin() + 7.0 * (two_pi * y + two_pi * z).cos();
            sheet.vy[idx] = -9.0 * (two_pi * y).cos() + 5.0 * (two_pi * x - two_pi * z).sin();
            sheet.vz[idx] = 10.0 * (two_pi * z).sin() - 6.0 * (two_pi * x + two_pi * y).cos();

            forces[idx] = [
                -4.0 * (two_pi * x).cos(),
                3.0 * (two_pi * y).sin(),
                -2.5 * (two_pi * z).cos(),
            ];
            // Strongly varying positive conformal weight psi^6(x)
            psi6_vert[idx] = 1.0
                + 0.25 * (two_pi * sheet.x[idx]).cos()
                - 0.15 * (two_pi * sheet.y[idx] - two_pi * sheet.z[idx]).sin();
        }

        let cells = compute_cell_quantities(&sheet, 1.0);
        let part = compute_watershed_partition_full(&sheet, &cells, 8);
        let bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &part);

        let pos: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.vx[i], sheet.vy[i], sheet.vz[i]]).collect();
        let boost = [500.0_f64, -350.0, 420.0];
        let vel_boosted: Vec<[f64; 3]> = vel
            .iter()
            .map(|u| [u[0] + boost[0], u[1] + boost[1], u[2] + boost[2]])
            .collect();
        let g_shift = [80.0_f64, -60.0, 45.0];
        let forces_shifted: Vec<[f64; 3]> = forces
            .iter()
            .map(|g| [g[0] + g_shift[0], g[1] + g_shift[1], g[2] + g_shift[2]])
            .collect();

        let base = bmesh.evaluate_basins_with_forces_and_psi6(
            &pos,
            &vel,
            Some(&forces),
            Some(&psi6_vert),
            1.0,
        );
        let boosted = bmesh.evaluate_basins_with_forces_and_psi6(
            &pos,
            &vel_boosted,
            Some(&forces_shifted),
            Some(&psi6_vert),
            1.0,
        );

        for (k, (a, b)) in base.iter().zip(&boosted).enumerate() {
            let scale_i = 1.0 + a.i_av.abs();
            let scale_ii = 1.0 + a.ii_av.abs();
            let scale_iii = 1.0 + a.iii_av.abs();
            let scale_q = 1.0 + a.q_kin.abs();
            let scale_g = 1.0 + a.g_div_gyr2.abs();
            assert!(
                (a.i_av - b.i_av).abs() < 1e-10 * scale_i,
                "Basin {} I_av violated Galilean invariance: {} vs {}",
                k,
                a.i_av,
                b.i_av
            );
            assert!(
                (a.ii_av - b.ii_av).abs() < 1e-9 * scale_ii,
                "Basin {} II_av violated Galilean invariance: {} vs {}",
                k,
                a.ii_av,
                b.ii_av
            );
            assert!(
                (a.iii_av - b.iii_av).abs() < 1e-8 * scale_iii,
                "Basin {} III_av violated Galilean invariance: {} vs {}",
                k,
                a.iii_av,
                b.iii_av
            );
            assert!(
                (a.q_kin - b.q_kin).abs() < 1e-9 * scale_q,
                "Basin {} Q_kin violated Galilean invariance: {} vs {}",
                k,
                a.q_kin,
                b.q_kin
            );
            assert!(
                (a.g_div_gyr2 - b.g_div_gyr2).abs() < 1e-10 * scale_g,
                "Basin {} g_div violated equivalence-principle shift invariance: {} vs {}",
                k,
                a.g_div_gyr2,
                b.g_div_gyr2
            );
        }
    }

    #[test]
    fn test_merge_basins_preserves_stokes_volume_to_machine_precision() {
        let n_grid = 12usize;
        let box_size = 10.0_f64;
        let two_pi = 2.0 * PI / box_size;

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let n_tot = n_grid * n_grid * n_grid;
        let mut psi6_vert = vec![1.0_f64; n_tot];
        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            let dx = 0.65 * (two_pi * x + two_pi * y).sin();
            let dy = 0.55 * (two_pi * y - two_pi * z).cos();
            let dz = 0.60 * (two_pi * z + two_pi * x).sin();
            sheet.x[idx] = (x + dx).rem_euclid(box_size);
            sheet.y[idx] = (y + dy).rem_euclid(box_size);
            sheet.z[idx] = (z + dz).rem_euclid(box_size);
            sheet.vx[idx] = 10.0 * (two_pi * x).sin();
            sheet.vy[idx] = -8.0 * (two_pi * y).cos();
            sheet.vz[idx] = 12.0 * (two_pi * z).sin();
            psi6_vert[idx] = 1.0 + 0.08 * (two_pi * sheet.x[idx]).cos();
        }
        let mut cell_basin_id = vec![0usize; n_tot];
        let mut counts = vec![0usize; 8];
        for ix in 0..n_grid {
            let bx = if ix < n_grid / 2 { 0 } else { 1 };
            for iy in 0..n_grid {
                let by = if iy < n_grid / 2 { 0 } else { 1 };
                for iz in 0..n_grid {
                    let bz = if iz < n_grid / 2 { 0 } else { 1 };
                    let b = bx * 4 + by * 2 + bz;
                    cell_basin_id[idx3d(ix, iy, iz, n_grid)] = b;
                    counts[b] += 1;
                }
            }
        }
        let w_lag: Vec<f64> = counts.iter().map(|&c| (c as f64) / (n_tot as f64)).collect();
        let mut bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            8,
            cell_basin_id,
            w_lag,
            vec![false, false, false, false, true, true, true, true],
        );

        let pos: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.vx[i], sheet.vy[i], sheet.vz[i]]).collect();
        let before_eucl = bmesh.evaluate_basins_tetpm(&pos, &vel, 1.0);
        let before_riem =
            bmesh.evaluate_basins_with_forces_and_psi6(&pos, &vel, None, Some(&psi6_vert), 1.0);

        let old_to_new = [0usize, 0, 1, 1, 2, 3, 4, 5];
        let new_n = 6usize;
        let mut exp_eucl = vec![0.0_f64; new_n];
        let mut exp_riem = vec![0.0_f64; new_n];
        for k in 0..8 {
            exp_eucl[old_to_new[k]] += before_eucl[k].v_raw_signed;
            exp_riem[old_to_new[k]] += before_riem[k].v_raw_signed;
        }

        bmesh.merge_basins(&old_to_new, new_n);
        let after_eucl = bmesh.evaluate_basins_tetpm(&pos, &vel, 1.0);
        let after_riem =
            bmesh.evaluate_basins_with_forces_and_psi6(&pos, &vel, None, Some(&psi6_vert), 1.0);

        let v_box = box_size.powi(3);
        let sum_after: f64 = after_eucl.iter().map(|s| s.v_raw_signed).sum();
        assert!(((sum_after - v_box) / v_box).abs() < 1e-13);
        for c in 0..new_n {
            assert!((after_eucl[c].v_raw_signed - exp_eucl[c]).abs() / v_box < 1e-13);
            assert!((after_riem[c].v_raw_signed - exp_riem[c]).abs() / v_box < 1e-13);
        }

        let wrapped_coords = vec![
            [0.2, 5.0, 5.0],
            [9.8, 5.0, 5.0],
            [0.1, 5.2, 4.8],
            [9.9, 4.8, 5.2],
        ];
        let cm = periodic_mean_point(&[0, 1, 2, 3], &wrapped_coords, box_size);
        let err_x = min_image_vec([0.0, 5.0, 5.0], cm, box_size, 1.0 / box_size);
        assert!(dot(err_x, err_x).sqrt() < 1e-13);
        let radii = bmesh.lagrangian_gyration_radii();
        assert_eq!(radii.len(), new_n);
        assert!(radii.iter().all(|&r| r > 0.0 && r < 0.5 * box_size));
        assert_eq!(
            std::mem::size_of::<BoundaryFace>(),
            20,
            "BoundaryFace must stay 20 bytes (compact u32 indices) for 512^3 memory efficiency"
        );
    }

    #[test]
    fn test_hierarchical_merge_physical_compactness_no_subsidy_and_no_box_cap() {
        let ng = 8usize;
        let l = 16.0_f64;
        let nt = ng * ng * ng;
        let dx = l / (ng as f64);
        let h0 = 0.0385_f64;
        let a_box = 0.6_f64;
        let h_box = h0 / a_box.powf(1.5);
        let poisson = PoissonSolver3D::new(
            ng,
            l,
            crate::poisson::GravityUnits::Cosmological {
                h0_inv_gyr: h0,
                omega_m: 1.0,
            },
        );

        // Two adjacent 2x2x4 blocks (16 cells each -> m_c = 32/512 = 0.0625 > legacy 0.05 cap!)
        let mut c_bid = vec![2usize; nt];
        let mut cnt = [0usize; 3];
        for ix in 0..ng {
            for iy in 0..ng {
                for iz in 0..ng {
                    let idx = idx3d(ix, iy, iz, ng);
                    let b = if (2..4).contains(&ix) && (2..6).contains(&iy) && (3..5).contains(&iz) {
                        0
                    } else if (4..6).contains(&ix) && (2..6).contains(&iy) && (3..5).contains(&iz) {
                        1
                    } else {
                        2
                    };
                    c_bid[idx] = b;
                    cnt[b] += 1;
                }
            }
        }
        let w_lag: Vec<f64> = cnt.iter().map(|&c| (c as f64) / (nt as f64)).collect();
        assert!(w_lag[0] + w_lag[1] > 0.06, "Combined mass exceeds legacy 5% cap");
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            ng,
            l,
            3,
            c_bid,
            w_lag,
            vec![false, false, true],
        );
        let center = [3.0 * dx, 4.0 * dx, 4.0 * dx];
        let k_well = 5.0 * h_box * h_box * a_box * a_box;
        let build_state = |shrink: f64, kick_unbound: bool| {
            let mut pos = Vec::with_capacity(nt);
            let mut vel = vec![[0.0_f64; 3]; nt];
            let mut forces = vec![[0.0_f64; 3]; nt];
            let mut phi_grid = vec![0.0_f64; nt];
            for ix in 0..ng {
                let x = (ix as f64) * dx;
                for iy in 0..ng {
                    let y = (iy as f64) * dx;
                    for iz in 0..ng {
                        let z = (iz as f64) * dx;
                        let idx = idx3d(ix, iy, iz, ng);
                        let in_hull = (2..=6).contains(&ix) && (2..=6).contains(&iy) && (3..=5).contains(&iz);
                        let (px, py, pz) = if in_hull {
                            (
                                center[0] + shrink * (x - center[0]),
                                center[1] + shrink * (y - center[1]),
                                center[2] + shrink * (z - center[2]),
                            )
                        } else {
                            (x, y, z)
                        };
                        pos.push([px, py, pz]);
                        let gx = x - center[0];
                        let gy = y - center[1];
                        let gz = z - center[2];
                        let r2_g = gx * gx + gy * gy + gz * gz + 0.25 * dx * dx;
                        phi_grid[idx] = -k_well * 8.0 / r2_g.sqrt();
                        let rx = px - center[0];
                        let ry = py - center[1];
                        let rz = pz - center[2];
                        forces[idx] = [-k_well * rx, -k_well * ry, -k_well * rz];
                        let bid = bmesh.vertex_basin_id[idx];
                        if bid < 2 {
                            if kick_unbound {
                                // Fast opposite relative velocity so K_pair + W_pair > 0 (unbound!)
                                // even though internal wells are deeply bound.
                                let sign = if bid == 0 { -1.0 } else { 1.0 };
                                vel[idx] = [sign * 20.0 * h_box * a_box * a_box * dx, 0.0, 0.0];
                            } else {
                                vel[idx] = [
                                    -1.2 * h_box * a_box * a_box * rx,
                                    -1.2 * h_box * a_box * a_box * ry,
                                    -1.2 * h_box * a_box * a_box * rz,
                                ];
                            }
                        }
                    }
                }
            }
            (pos, vel, forces, phi_grid)
        };

        let eligible = [true, true, false];

        // Case A: Compact (shrink=0.35 -> Delta_eff > Delta_ta) & mutually bound with m_c=6.25% > 5% -> MUST MERGE
        let (pos_a, vel_a, f_a, phi_a) = build_state(0.35, false);
        let res_a = bmesh.compute_hierarchical_merge_map(
            &pos_a, &vel_a, &f_a, &phi_a, &poisson, a_box, h_box, h0, 1.0, &eligible, 2.0, 0.05,
        );
        assert!(res_a.is_some(), "Compact mutually bound pair with m_c=6.25% must merge without legacy 5% cap");

        // Case B: Uncontracted/extended filament (shrink=1.0 -> Delta_eff < Delta_ta) -> MUST NOT MERGE
        let (pos_b, vel_b, f_b, phi_b) = build_state(1.0, false);
        let res_b = bmesh.compute_hierarchical_merge_map(
            &pos_b, &vel_b, &f_b, &phi_b, &poisson, a_box, h_box, h0, 1.0, &eligible, 2.0, 0.05,
        );
        assert!(res_b.is_none(), "Uncompact filamentary pair below Gunn-Gott turnaround overdensity must not merge");

        // Case C: Compact but mutually unbound pair (K_pair + W_pair > 0) -> MUST NOT MERGE (no internal-well subsidy)
        let (pos_c, vel_c, f_c, phi_c) = build_state(0.35, true);
        let res_c = bmesh.compute_hierarchical_merge_map(
            &pos_c, &vel_c, &f_c, &phi_c, &poisson, a_box, h_box, h0, 1.0, &eligible, 2.0, 0.05,
        );
        assert!(res_c.is_none(), "Mutually unbound pair must not merge via internal-well subsidy");
    }
}
