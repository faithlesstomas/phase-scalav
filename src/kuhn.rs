//! Kuhn simplicial decomposition of Lagrangian cubes on a 3-torus T^3.

/// 6 Kuhn tetrahedra spanning [0, 1]^3.
/// Vertices are ordered to guarantee strictly positive orientation (det(DX) > 0)
/// in an unperturbed Lagrangian grid.
pub const KUHN_TETS: [[(usize, usize, usize); 4]; 6] = [
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)], // permutation (x, y, z)
    [(0, 0, 0), (1, 0, 1), (1, 0, 0), (1, 1, 1)], // permutation (x, z, y) [reordered for +1]
    [(0, 0, 0), (1, 1, 0), (0, 1, 0), (1, 1, 1)], // permutation (y, x, z) [reordered for +1]
    [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)], // permutation (y, z, x)
    [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)], // permutation (z, x, y)
    [(0, 0, 0), (0, 1, 1), (0, 0, 1), (1, 1, 1)], // permutation (z, y, x) [reordered for +1]
];

#[inline]
fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Evaluates a single tetrahedron on a periodic 3-torus T^3 and returns the raw
/// polynomial cofactor numerators alongside the signed determinant:
/// `(det_dx, num_I, num_II, num_III)` where `vol_signed = det_dx / 6`,
/// and away from `det_dx = 0`, `(I, II, III) = (num_I, num_II, num_III) / det_dx`.
///
/// Uses the trilinear expansion of `det(lambda * DX + DV)` so no division by `det(DX)` occurs.
#[inline]
fn eval_tetrahedron_cofactors(
    pos: &[[f64; 3]; 4],
    vel: &[[f64; 3]; 4],
    box_size: f64,
    inv_box: f64,
) -> (f64, f64, f64, f64) {
    let p0 = pos[0];
    let v0 = vel[0];

    // Minimum image convention on periodic T^3 for edge vectors relative to v0.
    let mut dx = [[0.0_f64; 3]; 3];
    let mut dv = [[0.0_f64; 3]; 3];

    for a in 0..3 {
        let pa = pos[a + 1];
        let va = vel[a + 1];
        for k in 0..3 {
            let d = pa[k] - p0[k];
            dx[a][k] = d - box_size * (d * inv_box).round();
            dv[a][k] = va[k] - v0[k];
        }
    }

    // Cofactors (edge cross products) of DX and DV.
    let c1 = cross3(&dx[1], &dx[2]);
    let c2 = cross3(&dx[2], &dx[0]);
    let c3 = cross3(&dx[0], &dx[1]);

    let cv1 = cross3(&dv[1], &dv[2]);
    let cv2 = cross3(&dv[2], &dv[0]);
    let cv3 = cross3(&dv[0], &dv[1]);

    // Exact polynomial coefficients from det(lambda * DX + DV) = det(DX) * det(lambda * I + U):
    //   det(DX) * I   = tr(DV * adj(DX)) = dv_1 . c_1 + dv_2 . c_2 + dv_3 . c_3
    //   det(DX) * II  = dx_1 . cv_1 + dx_2 . cv_2 + dx_3 . cv_3
    //   det(DX) * III = det(DV) = dv_1 . cv_1
    let det_dx = dot3(&dx[0], &c1);
    let num_i = dot3(&dv[0], &c1) + dot3(&dv[1], &c2) + dot3(&dv[2], &c3);
    let num_ii = dot3(&dx[0], &cv1) + dot3(&dx[1], &cv2) + dot3(&dx[2], &cv3);
    let num_iii = dot3(&dv[0], &cv1);

    (det_dx, num_i, num_ii, num_iii)
}

/// Evaluates division-free extensive tetrahedral fluxes on a periodic 3-torus T^3:
/// `(vol_signed, vol_signed * inv_I, vol_signed * inv_II, vol_signed * inv_III)`.
///
/// Because every output is a degree-3 multilinear polynomial in vertex edges, this remains
/// finite and non-singular even at exact shell-crossing caustics (`vol_signed == 0`), avoiding
/// O(1/det^2) and O(1/det^3) catastrophic cancellation in principal minors and determinants.
#[inline]
pub fn eval_tetrahedron_fluxes(
    pos: &[[f64; 3]; 4],
    vel: &[[f64; 3]; 4],
    box_size: f64,
    inv_box: f64,
) -> (f64, f64, f64, f64) {
    let (det_dx, num_i, num_ii, num_iii) = eval_tetrahedron_cofactors(pos, vel, box_size, inv_box);
    let sixth = 1.0 / 6.0;
    (
        det_dx * sixth,
        num_i * sixth,
        num_ii * sixth,
        num_iii * sixth,
    )
}

/// Evaluates a single tetrahedron given its 4 vertex positions and velocities on a periodic torus T^3.
///
/// Returns:
/// `(vol_signed, inv_I, inv_II, inv_III)`
#[inline]
pub fn eval_tetrahedron(
    pos: &[[f64; 3]; 4],
    vel: &[[f64; 3]; 4],
    box_size: f64,
    inv_box: f64,
) -> (f64, f64, f64, f64) {
    let (det_dx, num_i, num_ii, num_iii) = eval_tetrahedron_cofactors(pos, vel, box_size, inv_box);
    let vol_signed = det_dx * (1.0 / 6.0);

    if det_dx.abs() > 1e-30 {
        let inv_det = 1.0 / det_dx;
        (
            vol_signed,
            num_i * inv_det,
            num_ii * inv_det,
            num_iii * inv_det,
        )
    } else {
        (vol_signed, 0.0, 0.0, 0.0)
    }
}

/// Evaluates division-free extensive tetrahedral fluxes weighted by the Riemannian conformal
/// 3-volume element `\sqrt{\det g_{ij}} / a_D^3 = \psi^6(\mathbf{x})` (Stage 9, Task 9.2):
/// `(vol_riem, vol_riem * inv_I, vol_riem * inv_II, vol_riem * inv_III)`.
///
/// Uses the midpoint-exact 4-vertex simplex average `\bar{\psi}^6_T = (1/4) \sum_{a=0}^3 \psi^6_a`
/// (exact for any affine `\psi^6` over tetrahedron `T`). Reduces identically to
/// `eval_tetrahedron_fluxes` when `\psi_a^6 == 1.0`.
#[inline]
pub fn eval_tetrahedron_fluxes_riemannian(
    pos: &[[f64; 3]; 4],
    vel: &[[f64; 3]; 4],
    psi6_verts: &[f64; 4],
    box_size: f64,
    inv_box: f64,
) -> (f64, f64, f64, f64) {
    let (vol, f_i, f_ii, f_iii) = eval_tetrahedron_fluxes(pos, vel, box_size, inv_box);
    let psi6_avg = 0.25 * (psi6_verts[0] + psi6_verts[1] + psi6_verts[2] + psi6_verts[3]);
    (
        vol * psi6_avg,
        f_i * psi6_avg,
        f_ii * psi6_avg,
        f_iii * psi6_avg,
    )
}

/// Evaluates a single tetrahedron with Riemannian conformal volume weighting `\psi^6(\mathbf{x})`.
/// Returns `(vol_riem_signed, inv_I, inv_II, inv_III)`.
#[inline]
pub fn eval_tetrahedron_riemannian(
    pos: &[[f64; 3]; 4],
    vel: &[[f64; 3]; 4],
    psi6_verts: &[f64; 4],
    box_size: f64,
    inv_box: f64,
) -> (f64, f64, f64, f64) {
    let (vol_eucl, inv_i, inv_ii, inv_iii) = eval_tetrahedron(pos, vel, box_size, inv_box);
    let psi6_avg = 0.25 * (psi6_verts[0] + psi6_verts[1] + psi6_verts[2] + psi6_verts[3]);
    (vol_eucl * psi6_avg, inv_i, inv_ii, inv_iii)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unperturbed_cube_volume() {
        let box_size = 10.0;
        let inv_box = 0.1;
        let mut total_vol = 0.0;

        for tet in &KUHN_TETS {
            let mut pos = [[0.0; 3]; 4];
            let vel = [[0.0; 3]; 4];
            for (k, &(ix, iy, iz)) in tet.iter().enumerate() {
                pos[k] = [ix as f64, iy as f64, iz as f64];
            }
            let (vol, inv_i, inv_ii, inv_iii) = eval_tetrahedron(&pos, &vel, box_size, inv_box);
            assert!(vol > 0.0, "Volume must be strictly positive");
            assert!((vol - 1.0 / 6.0).abs() < 1e-12);
            assert_eq!(inv_i, 0.0);
            assert_eq!(inv_ii, 0.0);
            assert_eq!(inv_iii, 0.0);
            total_vol += vol;
        }

        assert!((total_vol - 1.0).abs() < 1e-12, "6 tets must sum to 1.0");
    }

    #[test]
    fn test_cofactor_invariants_match_linear_velocity_gradient() {
        let box_size = 100.0;
        let inv_box = 0.01;
        // Arbitrary non-degenerate simplex edges (wrapping well within box_size / 2)
        let pos = [
            [1.0, 2.0, 3.0],
            [2.3, 2.1, 2.8],
            [0.9, 3.7, 3.4],
            [1.4, 2.5, 4.9],
        ];
        // General non-symmetric gradient tensor U
        let u = [
            [0.7, -0.3, 0.25],
            [0.4, -0.2, 0.15],
            [-0.5, 0.6, 0.8],
        ];
        let mut vel = [[0.0; 3]; 4];
        for (a, p) in pos.iter().enumerate() {
            for i in 0..3 {
                vel[a][i] = u[i][0] * p[0] + u[i][1] * p[1] + u[i][2] * p[2];
            }
        }

        let expected_i = u[0][0] + u[1][1] + u[2][2];
        let expected_ii = (u[0][0] * u[1][1] - u[0][1] * u[1][0])
            + (u[0][0] * u[2][2] - u[0][2] * u[2][0])
            + (u[1][1] * u[2][2] - u[1][2] * u[2][1]);
        let expected_iii = u[0][0] * (u[1][1] * u[2][2] - u[1][2] * u[2][1])
            - u[0][1] * (u[1][0] * u[2][2] - u[1][2] * u[2][0])
            + u[0][2] * (u[1][0] * u[2][1] - u[1][1] * u[2][0]);

        let (vol, inv_i, inv_ii, inv_iii) = eval_tetrahedron(&pos, &vel, box_size, inv_box);
        assert!((inv_i - expected_i).abs() < 1e-13);
        assert!((inv_ii - expected_ii).abs() < 1e-13);
        assert!((inv_iii - expected_iii).abs() < 1e-13);

        let (v_flux, f_i, f_ii, f_iii) = eval_tetrahedron_fluxes(&pos, &vel, box_size, inv_box);
        assert_eq!(v_flux, vol);
        assert!((f_i - vol * expected_i).abs() < 1e-13);
        assert!((f_ii - vol * expected_ii).abs() < 1e-13);
        assert!((f_iii - vol * expected_iii).abs() < 1e-13);
    }

    #[test]
    fn test_caustic_fluxes_remain_accurate_near_and_at_zero_det() {
        let box_size = 100.0;
        let inv_box = 0.01;
        let vel = [
            [0.0, 0.0, 0.0],
            [1.0, 0.2, -0.3],
            [-0.4, 1.5, 0.7],
            [0.5, -0.8, 1.2],
        ];
        // Construct a family approaching planar collapse: dx3 -> dx1 + dx2 as eps -> 0.
        // Analytic polynomial limit at eps == 0:
        //   det_dx = 0
        //   c1 = dx1 x (dx0 + dx1) = [0, 1, 0] x [1, 1, 0] = [0, 0, -1]
        //   c2 = (dx0 + dx1) x dx0 = [1, 1, 0] x [1, 0, 0] = [0, 0, -1]
        //   c3 = dx0 x dx1 = [0, 0, 1]
        //   num_II = dx0.(dv1 x dv2) + dx1.(dv2 x dv0) + (dx0+dx1).(dv0 x dv1)
        let dv0 = vel[1];
        let dv1 = vel[2];
        let dv2 = vel[3];
        let cv0 = cross3(&dv1, &dv2);
        let cv1 = cross3(&dv2, &dv0);
        let cv2 = cross3(&dv0, &dv1);
        let exact_f_ii_zero = ([1.0, 0.0, 0.0][0] * cv0[0]
            + [0.0, 1.0, 0.0][1] * cv1[1]
            + (cv2[0] + cv2[1]))
            / 6.0;

        for &eps in &[1e-12, 1e-16, 0.0, -1e-12] {
            let pos = [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, eps],
            ];
            let (vol, f_i, f_ii, f_iii) = eval_tetrahedron_fluxes(&pos, &vel, box_size, inv_box);
            assert!(vol.is_finite() && f_i.is_finite() && f_ii.is_finite() && f_iii.is_finite());
            assert!((vol - eps / 6.0).abs() < 1e-16);
            assert!(
                (f_ii - exact_f_ii_zero).abs() < 1e-10,
                "eps={eps}: f_ii={f_ii} vs exact={exact_f_ii_zero}"
            );

            if eps != 0.0 {
                // Verify intensive II has no O(1/det^2) blowup: vol * inv_ii agrees to < 1e-10 even at eps=1e-16!
                let (v2, _i1, i2, _i3) = eval_tetrahedron(&pos, &vel, box_size, inv_box);
                assert!((v2 * i2 - f_ii).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_riemannian_tetrahedron_volume_weighting_and_flat_identity() {
        let box_size = 10.0_f64;
        let inv_box = 0.1_f64;
        let ones = [1.0_f64; 4];

        // 1. Exact flat-metric identity (psi^6 == 1)
        let mut total_vol_flat = 0.0;
        let mut total_vol_linear = 0.0;
        // Affine conformal weight: psi^6(x,y,z) = 1.0 + 0.1*x - 0.05*y + 0.08*z
        // Exact integral over [0,1]^3 is 1.0 + 0.05 - 0.025 + 0.04 = 1.065
        let psi6_fn = |p: [f64; 3]| 1.0 + 0.1 * p[0] - 0.05 * p[1] + 0.08 * p[2];

        for tet in &KUHN_TETS {
            let mut pos = [[0.0; 3]; 4];
            let mut vel = [[0.0; 3]; 4];
            let mut psi6_v = [0.0; 4];
            for (k, &(ix, iy, iz)) in tet.iter().enumerate() {
                pos[k] = [ix as f64, iy as f64, iz as f64];
                vel[k] = [0.2 * pos[k][0], -0.1 * pos[k][1], 0.3 * pos[k][2]];
                psi6_v[k] = psi6_fn(pos[k]);
            }
            let f_eucl = eval_tetrahedron_fluxes(&pos, &vel, box_size, inv_box);
            let f_flat = eval_tetrahedron_fluxes_riemannian(&pos, &vel, &ones, box_size, inv_box);
            assert_eq!(f_eucl, f_flat);
            total_vol_flat += f_flat.0;

            let (v_riem, _, _, _) =
                eval_tetrahedron_fluxes_riemannian(&pos, &vel, &psi6_v, box_size, inv_box);
            let (v_r2, _, _, _) =
                eval_tetrahedron_riemannian(&pos, &vel, &psi6_v, box_size, inv_box);
            assert!((v_riem - v_r2).abs() < 1e-15);
            total_vol_linear += v_riem;
        }

        assert!((total_vol_flat - 1.0).abs() < 1e-14);
        assert!(
            (total_vol_linear - 1.065).abs() < 1e-14,
            "Exact affine psi^6 integral over Kuhn cube failed: got {}, expected 1.065",
            total_vol_linear
        );
    }
}
