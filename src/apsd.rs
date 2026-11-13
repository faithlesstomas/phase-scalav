//! Adaptive Phase-Space Density (APSD) refinement for Kuhn simplicial phase-space sheets.
//!
//! Based on the adaptive phase-space tessellation framework of Abel, Hahn & Kaehler (2012)
//! and Hahn & Angulo (2016).
//!
//! As cosmological structure evolves, the 3D phase-space sheet folds and undergoes intense
//! tidal stretching near caustics and virialized halo cores. A static Kuhn simplicial mesh
//! with fixed initial particle connectivity can suffer from artificial stream thickening
//! if a single coarse tetrahedron spans across multiple curved folds.
//!
//! APSD monitors phase-space edge elongation metrics:
//!   \Delta s_{ij}^2 = \frac{|\Delta \mathbf{x}_{ij}|^2}{\Delta x_0^2} + \alpha_v \frac{|\Delta \mathbf{v}_{ij}|^2}{\sigma_{v,0}^2}
//!
//! When \Delta s_{ij} exceeds a configurable threshold, the tetrahedron is adaptively
//! bisected along its longest phase-space edge using recursive simplicial bisection.
//!
//! Features:
//! - Exact machine-precision mass conservation (\sum m_sub = m_tet).
//! - Orientation-preserving longest-edge bisection (LEB).
//! - Configurable threshold and max depth with zero-overhead toggle (--no-apsd vs --enable-apsd).
//! - Periodic boundary unwrapping for correct geodesic distances on T^3.

use std::f64;

/// Configuration options for Adaptive Phase-Space Density (APSD).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApsdConfig {
    /// Whether APSD refinement is active.
    pub enabled: bool,
    /// Edge elongation threshold (relative to initial mean inter-particle spacing \Delta x_0).
    /// Typically between 1.5 and 3.0.
    pub edge_threshold: f64,
    /// Maximum recursive bisection depth (depth k produces up to 2^k sub-tetrahedra).
    /// Typically 2 (up to 4x sub-resolution) or 3 (up to 8x sub-resolution).
    pub max_depth: usize,
    /// Phase-space velocity weight \alpha_v. 0.0 corresponds to pure configuration-space distortion.
    pub velocity_weight: f64,
}

impl Default for ApsdConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl ApsdConfig {
    /// Disabled APSD: static Kuhn simplicial mesh, zero overhead.
    pub fn disabled() -> Self {
        ApsdConfig {
            enabled: false,
            edge_threshold: 2.0,
            max_depth: 0,
            velocity_weight: 0.0,
        }
    }

    /// Enabled APSD with specified threshold and max refinement depth.
    pub fn enabled(edge_threshold: f64, max_depth: usize) -> Self {
        ApsdConfig {
            enabled: true,
            edge_threshold: edge_threshold.max(1.05),
            max_depth: max_depth.clamp(1, 6),
            velocity_weight: 0.05,
        }
    }
}

/// Statistics collected during an APSD deposition / diagnostic pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct ApsdStats {
    pub total_base_tets: usize,
    pub refined_tets: usize,
    pub sub_tets_generated: usize,
    pub max_depth_reached: usize,
}

/// A sub-tetrahedron generated during recursive bisection, carrying unwrapped positions and velocities.
#[derive(Clone, Copy, Debug)]
pub struct SubTet {
    pub pos: [[f64; 3]; 4],
    pub vel: [[f64; 3]; 4],
    pub mass_fraction: f64,
    pub depth: usize,
}

/// Computes the 6 edge indices of a tetrahedron: (v0-v1, v0-v2, v0-v3, v1-v2, v1-v3, v2-v3).
pub const TET_EDGES: [(usize, usize); 6] = [
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
];

/// Finds the edge of a tetrahedron with the largest phase-space distortion.
///
/// Returns `(longest_edge_index, (i, j), max_metric)`.
pub fn find_longest_phase_space_edge(
    pos: &[[f64; 3]; 4],
    vel: &[[f64; 3]; 4],
    dx0_sq: f64,
    sigma_v0_sq: f64,
    alpha_v: f64,
) -> (usize, (usize, usize), f64) {
    let mut max_sq = -1.0_f64;
    let mut best_edge_idx = 0;
    let mut best_pair = (0, 1);
    let inv_dx0_sq = 1.0 / dx0_sq.max(1e-30);
    let inv_sv0_sq = 1.0 / sigma_v0_sq.max(1e-30);

    for (idx, &(i, j)) in TET_EDGES.iter().enumerate() {
        let dx = pos[i][0] - pos[j][0];
        let dy = pos[i][1] - pos[j][1];
        let dz = pos[i][2] - pos[j][2];
        let dist_x_sq = dx * dx + dy * dy + dz * dz;

        let dvx = vel[i][0] - vel[j][0];
        let dvy = vel[i][1] - vel[j][1];
        let dvz = vel[i][2] - vel[j][2];
        let dist_v_sq = dvx * dvx + dvy * dvy + dvz * dvz;

        let metric_sq = dist_x_sq * inv_dx0_sq + alpha_v * dist_v_sq * inv_sv0_sq;
        if metric_sq > max_sq {
            max_sq = metric_sq;
            best_edge_idx = idx;
            best_pair = (i, j);
        }
    }

    (best_edge_idx, best_pair, max_sq.sqrt())
}

/// Recursively bisects a tetrahedron along its longest phase-space edge.
///
/// Orientation preservation:
/// If the original tetrahedron (v0, v1, v2, v3) is positively oriented, bisecting
/// edge (i, j) at midpoint m creates two child tetrahedra:
/// Child 1 replaces v_i with m.
/// Child 2 replaces v_j with m, keeping other vertices in identical relative order.
pub fn bisect_tetrahedron(
    sub_tet: &SubTet,
    edge: (usize, usize),
) -> (SubTet, SubTet) {
    let (i, j) = edge;
    let m_pos = [
        0.5 * (sub_tet.pos[i][0] + sub_tet.pos[j][0]),
        0.5 * (sub_tet.pos[i][1] + sub_tet.pos[j][1]),
        0.5 * (sub_tet.pos[i][2] + sub_tet.pos[j][2]),
    ];
    let m_vel = [
        0.5 * (sub_tet.vel[i][0] + sub_tet.vel[j][0]),
        0.5 * (sub_tet.vel[i][1] + sub_tet.vel[j][1]),
        0.5 * (sub_tet.vel[i][2] + sub_tet.vel[j][2]),
    ];

    let mut pos1 = sub_tet.pos;
    let mut vel1 = sub_tet.vel;
    pos1[i] = m_pos;
    vel1[i] = m_vel;

    let mut pos2 = sub_tet.pos;
    let mut vel2 = sub_tet.vel;
    pos2[j] = m_pos;
    vel2[j] = m_vel;

    let child_mass = 0.5 * sub_tet.mass_fraction;
    let next_depth = sub_tet.depth + 1;

    (
        SubTet {
            pos: pos1,
            vel: vel1,
            mass_fraction: child_mass,
            depth: next_depth,
        },
        SubTet {
            pos: pos2,
            vel: vel2,
            mass_fraction: child_mass,
            depth: next_depth,
        },
    )
}

/// Refines a tetrahedron adaptively into sub-tetrahedra up to `config.max_depth`.
///
/// Output simplices are appended to the provided `output` buffer.
pub fn refine_tetrahedron_adaptive(
    root: SubTet,
    config: &ApsdConfig,
    dx0_sq: f64,
    sigma_v0_sq: f64,
    output: &mut Vec<SubTet>,
    stats: &mut ApsdStats,
) {
    if !config.enabled || root.depth >= config.max_depth {
        output.push(root);
        return;
    }

    let (_, edge, metric) = find_longest_phase_space_edge(
        &root.pos,
        &root.vel,
        dx0_sq,
        sigma_v0_sq,
        config.velocity_weight,
    );

    if metric > config.edge_threshold {
        let (child1, child2) = bisect_tetrahedron(&root, edge);
        if root.depth == 0 {
            stats.refined_tets += 1;
        }
        stats.max_depth_reached = stats.max_depth_reached.max(child1.depth);

        refine_tetrahedron_adaptive(child1, config, dx0_sq, sigma_v0_sq, output, stats);
        refine_tetrahedron_adaptive(child2, config, dx0_sq, sigma_v0_sq, output, stats);
    } else {
        output.push(root);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deposit::compute_tet_volume;

    #[test]
    fn test_bisection_volume_and_mass_conservation() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let vel = [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
        ];
        let v_orig = compute_tet_volume(pos[0], pos[1], pos[2], pos[3]);
        assert!((v_orig - 1.0 / 6.0).abs() < 1e-14);

        let root = SubTet {
            pos,
            vel,
            mass_fraction: 1.0,
            depth: 0,
        };

        // Longest edge is between (1,0,0) and (0,1,0), length sqrt(2)
        let (_, edge, _) = find_longest_phase_space_edge(&pos, &vel, 1.0, 1.0, 0.0);
        let (c1, c2) = bisect_tetrahedron(&root, edge);

        let v1 = compute_tet_volume(c1.pos[0], c1.pos[1], c1.pos[2], c1.pos[3]);
        let v2 = compute_tet_volume(c2.pos[0], c2.pos[1], c2.pos[2], c2.pos[3]);

        assert!(
            (v1 + v2 - v_orig).abs() < 1e-14,
            "Volume conservation failed: v1={}, v2={}, v_orig={}",
            v1,
            v2,
            v_orig
        );
        assert_eq!(c1.mass_fraction + c2.mass_fraction, 1.0);
    }

    #[test]
    fn test_recursive_refinement_depth() {
        // Highly elongated tetrahedron
        let pos = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let vel = [[0.0; 3]; 4];
        let root = SubTet {
            pos,
            vel,
            mass_fraction: 1.0,
            depth: 0,
        };

        let config = ApsdConfig::enabled(1.5, 3);
        let mut output = Vec::new();
        let mut stats = ApsdStats::default();

        refine_tetrahedron_adaptive(root, &config, 1.0, 1.0, &mut output, &mut stats);

        assert!(output.len() > 1);
        assert_eq!(stats.refined_tets, 1);
        assert!(stats.max_depth_reached <= 3);

        let total_mass_fraction: f64 = output.iter().map(|s| s.mass_fraction).sum();
        assert!((total_mass_fraction - 1.0).abs() < 1e-13);
    }

    #[test]
    fn test_phase_space_metric_dimensionless_velocity_invariance() {
        let pos = [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ];
        let vel1 = [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let vel2 = [
            [0.0, 0.0, 0.0],
            [30.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ];
        let (_, p1, m1) = find_longest_phase_space_edge(&pos, &vel1, 1.0, 4.0, 0.05);
        let (_, p2, m2) = find_longest_phase_space_edge(&pos, &vel2, 1.0, 400.0, 0.05);
        assert_eq!(p1, p2);
        assert!((m1 - m2).abs() < 1e-14);
    }
}
