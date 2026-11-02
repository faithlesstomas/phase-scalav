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
    let p0 = pos[0];
    let v0 = vel[0];

    // Minimum image convention on periodic T^3 for edge vectors relative to v0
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

    // Cofactors of DX (dx_a x dx_b)
    // c1 = dx2 x dx3
    let c1 = [
        dx[1][1] * dx[2][2] - dx[1][2] * dx[2][1],
        dx[1][2] * dx[2][0] - dx[1][0] * dx[2][2],
        dx[1][0] * dx[2][1] - dx[1][1] * dx[2][0],
    ];
    // c2 = dx3 x dx1
    let c2 = [
        dx[2][1] * dx[0][2] - dx[2][2] * dx[0][1],
        dx[2][2] * dx[0][0] - dx[2][0] * dx[0][2],
        dx[2][0] * dx[0][1] - dx[2][1] * dx[0][0],
    ];
    // c3 = dx1 x dx2
    let c3 = [
        dx[0][1] * dx[1][2] - dx[0][2] * dx[1][1],
        dx[0][2] * dx[1][0] - dx[0][0] * dx[1][2],
        dx[0][0] * dx[1][1] - dx[0][1] * dx[1][0],
    ];

    // Determinant: det(DX) = dx1 . c1 = 6 * V_tet
    let det_dx = dx[0][0] * c1[0] + dx[0][1] * c1[1] + dx[0][2] * c1[2];
    let vol_signed = det_dx * (1.0 / 6.0);

    let inv_det = if det_dx.abs() > 1e-30 {
        1.0 / det_dx
    } else {
        0.0
    };

    // Velocity gradient tensor: u_{i,j} = (DV * DX^{-1})_{i,j}
    // where row i is component of v, column j is derivative direction d/dx_j
    let mut u = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            u[i][j] = (dv[0][i] * c1[j] + dv[1][i] * c2[j] + dv[2][i] * c3[j]) * inv_det;
        }
    }

    // Invariant I: trace(u)
    let inv_i = u[0][0] + u[1][1] + u[2][2];

    // Invariant II: sum of 2x2 principal minors
    let m01 = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let m02 = u[0][0] * u[2][2] - u[0][2] * u[2][0];
    let m12 = u[1][1] * u[2][2] - u[1][2] * u[2][1];
    let inv_ii = m01 + m02 + m12;

    // Invariant III: det(u)
    let inv_iii = u[0][0] * (u[1][1] * u[2][2] - u[1][2] * u[2][1])
        - u[0][1] * (u[1][0] * u[2][2] - u[1][2] * u[2][0])
        + u[0][2] * (u[1][0] * u[2][1] - u[1][1] * u[2][0]);

    (vol_signed, inv_i, inv_ii, inv_iii)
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
}
