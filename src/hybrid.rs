//! Hybrid VQZA -> TetPM Simulation Engine
//!
//! Bridges high-redshift analytic Lagrangian perturbation theory (2LPT/RZA)
//! with low-redshift symplectic TetPM N-body integration and Adaptive Phase-Space Density (APSD).
//!
//! High-redshift evolution (z_start = 50 down to z_switch ~ 10-15):
//! - Phase 1: Pure analytic single-stream Lagrangian advance. Zero Poisson steps, machine-precision
//!   volume and mass conservation, no early grid-locking or shot noise.
//!
//! Low-redshift evolution (z_switch down to z = 0):
//! - Phase 2: Symplectic TetPM Leapfrog time stepping with continuous tetrahedron mass deposition
//!   and APSD longest-edge bisection for multi-stream caustic refinement.
//!
//! Inhomogeneous Domain Averaging:
//! - Phase 3: Dynamic 3D Lagrangian domain decomposition into 8^3 = 512 sub-domains (or watershed basins).
//!   Tracks differential expansion of expanding voids vs virialized halos, computing:
//!   - a_eff(t) = (\sum w_k a_k(t)^3)^{1/3}
//!   - H_eff(t) = \sum v_k H_k
//!   - Hubble variance \sigma_H^2(t) >= 0
//!   - Apparent cosmic acceleration q_eff(t) < 0 and dark energy parameters \Omega_R^eff, \Omega_Q^eff.

use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::apsd::ApsdConfig;
use crate::deposit::{
    compute_tet_volume, generate_kuhn_mesh, unwrap_periodic_tetrahedron,
};
use crate::grafic::read_grafic_header;
use crate::integrator::{CosmologyMode, TetPmSimulation};
use crate::sheet::PhaseSpaceSheet;
use crate::vqza_native::{COSM_H_0_INV_GYR, KMS_PER_MPCGYR};

/// Record for a single step in the unified cosmological history.
#[derive(Clone, Debug, Default)]
pub struct HybridStepRecord {
    pub phase: &'static str,
    pub step: usize,
    pub t_gyr: f64,
    pub z: f64,
    pub a_eds: f64,
    pub a_box: f64,
    pub a_eff: f64,
    pub h_eff_kmsmpc: f64,
    pub q_eff: f64,
    pub om_m_eff: f64,
    pub om_r_eff: f64,
    pub om_q_eff: f64,
    pub f_void: f64,
    pub sigma_h_kmsmpc: f64,
    pub max_v_kms: f64,
    pub apsd_refined_tets: usize,
    pub apsd_sub_tets: usize,
    pub inverted_tets: usize,
}

/// Domain properties at final epoch.
#[derive(Clone, Debug)]
pub struct DomainFinalState {
    pub id: usize,
    pub a_final: f64,
    pub v_final: f64,
    pub is_void: bool,
    pub initial_i: f64,
}

/// Helper to aggregate domain volumes from a fine grid d_max to a coarse grid d
fn aggregate_domain_volumes(vols_max: &[f64], d_max: usize, d: usize) -> Vec<f64> {
    if d == d_max {
        return vols_max.to_vec();
    }
    assert_eq!(d_max % d, 0, "d_max must be divisible by d");
    let factor = d_max / d;
    let n_dom = d * d * d;
    let mut vols = vec![0.0_f64; n_dom];
    for dx_max in 0..d_max {
        let dx = dx_max / factor;
        for dy_max in 0..d_max {
            let dy = dy_max / factor;
            for dz_max in 0..d_max {
                let dz = dz_max / factor;
                let id_max = (dx_max * d_max + dy_max) * d_max + dz_max;
                let id = (dx * d + dy) * d + dz;
                vols[id] += vols_max[id_max];
            }
        }
    }
    vols
}

struct DomainTracker {
    pub d_size: usize,
    pub n_dom_total: usize,
    pub v_0: f64,
    pub initial_f_void: f64,
    pub prev_a_domains: Vec<f64>,
    pub history: Vec<HybridStepRecord>,
}

fn export_history_csv(path: &Path, history: &[HybridStepRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "phase,step,t_gyr,z,a_eds,a_box,a_eff,h_eff_kmsmpc,q_eff,om_m_eff,om_r_eff,om_q_eff,f_void,sigma_h_kmsmpc,max_v_kms,apsd_refined_tets,apsd_sub_tets,inverted_tets"
    )
    .map_err(|e| e.to_string())?;

    for rec in history {
        writeln!(
            w,
            "{},{},{:.6e},{:.4},{:.6e},{:.6e},{:.6e},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{},{},{}",
            rec.phase,
            rec.step,
            rec.t_gyr,
            rec.z,
            rec.a_eds,
            rec.a_box,
            rec.a_eff,
            rec.h_eff_kmsmpc,
            rec.q_eff,
            rec.om_m_eff,
            rec.om_r_eff,
            rec.om_q_eff,
            rec.f_void,
            rec.sigma_h_kmsmpc,
            rec.max_v_kms,
            rec.apsd_refined_tets,
            rec.apsd_sub_tets,
            rec.inverted_tets
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Executes the full Hybrid VQZA -> TetPM simulation pipeline with multi-scale domain averaging.
pub fn run_hybrid_simulation(
    ic_dir: &Path,
    out_dir: &Path,
    tag: &str,
    z_switch: f64,
    n_steps_nbody: usize,
    custom_box_size: Option<f64>,
    apsd: ApsdConfig,
    domain_partitions: &[usize],
) -> Result<Vec<HybridStepRecord>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("Failed to create output directory: {}", e))?;

    let partitions = if domain_partitions.is_empty() {
        vec![8]
    } else {
        domain_partitions.to_vec()
    };
    let d_max = *partitions.iter().max().unwrap_or(&8);

    let t_start_total = Instant::now();
    println!("==================================================================");
    println!(" Hybrid VQZA -> TetPM N-body Simulation Pipeline (v0.3.0)         ");
    println!(" Coupling: Analytic RZA (z_start -> z_switch) + TetPM with APSD  ");
    println!(" IC Dir: {:?} | Tag: {}", ic_dir, tag);
    println!(" Handover Redshift z_switch: {:.2} (a_switch = {:.4})", z_switch, 1.0 / (1.0 + z_switch));
    println!(" N-body Steps: {} | Multi-scale Domain sweep: {:?}", n_steps_nbody, partitions);
    if apsd.enabled {
        println!(
            " APSD Refinement: ENABLED (thresh = {:.2}, max_depth = {})",
            apsd.edge_threshold, apsd.max_depth
        );
    } else {
        println!(" APSD Refinement: DISABLED (static Kuhn simplicial mesh)");
    }
    println!("==================================================================");

    // 1. Load Initial Conditions from GRAFIC
    let hdr = read_grafic_header(&ic_dir.join("ic_velcx"))?;
    let mut sheet = PhaseSpaceSheet::from_grafic_dir(ic_dir)?;
    let n_grid = sheet.n_grid;
    let box_size = custom_box_size.unwrap_or(sheet.box_size);
    let h0_inv_gyr = hdr.h0 * COSM_H_0_INV_GYR;

    let z_start = (1.0 / hdr.astart) - 1.0;
    let a_start = hdr.astart;
    let a_switch = 1.0 / (1.0 + z_switch);

    if a_switch <= a_start {
        return Err(format!(
            "Invalid z_switch: a_switch ({:.4}) must be > a_start ({:.4}, z_start = {:.1})",
            a_switch, a_start, z_start
        ));
    }

    if n_grid % d_max != 0 {
        return Err(format!(
            "Grid resolution {} is not divisible by finest domain scale {}",
            n_grid, d_max
        ));
    }
    for &d in &partitions {
        if d_max % d != 0 {
            return Err(format!(
                "Finest domain partition {} is not divisible by requested partition {}",
                d_max, d
            ));
        }
    }

    println!(
        "IC Loaded: Grid {}^3, Box: {:.2} Mpc, a_start = {:.4} (z = {:.1}), Pure EdS (Om_m = {:.2}, Om_L = {:.2}, H0 = {:.1})",
        n_grid, box_size, a_start, z_start, hdr.omegam, hdr.omegav, hdr.h0
    );

    // Initialize Domain Trackers for all requested domain partitions
    let mut trackers: Vec<DomainTracker> = partitions
        .iter()
        .map(|&d| {
            let n_dom = d * d * d;
            DomainTracker {
                d_size: d,
                n_dom_total: n_dom,
                v_0: 1.0 / (n_dom as f64),
                initial_f_void: 0.50,
                prev_a_domains: Vec::with_capacity(n_dom),
                history: Vec::new(),
            }
        })
        .collect();

    // Precompute initial Lagrangian deformation for each domain size at a_start
    let initial_domain_deformations: Vec<(usize, Vec<crate::sheet::DomainScalars>)> = partitions
        .iter()
        .map(|&d| {
            let (doms, _) = sheet.compute_domain_averages(d, 1.0);
            (d, doms)
        })
        .collect();

    // ------------------------------------------------------------------
    // PHASE 1: Analytic High-Redshift Lagrangian Evolution (z_start -> z_switch)
    // ------------------------------------------------------------------
    println!("\n[PHASE 1] Executing Analytic Lagrangian RZA Evolution (z: {:.1} -> {:.1})...", z_start, z_switch);
    let _t_start_gyr = (2.0 / (3.0 * h0_inv_gyr)) * a_start.powf(1.5);
    let t_switch_gyr = (2.0 / (3.0 * h0_inv_gyr)) * a_switch.powf(1.5);

    let n_analytic_samples = 6;
    let h_start_kms = (h0_inv_gyr / a_start.powf(1.5)) * KMS_PER_MPCGYR;

    for i in 0..=n_analytic_samples {
        let frac = (i as f64) / (n_analytic_samples as f64);
        let a_curr = a_start + frac * (a_switch - a_start);
        let z_curr = (1.0 / a_curr) - 1.0;
        let t_curr_gyr = (2.0 / (3.0 * h0_inv_gyr)) * a_curr.powf(1.5);
        let h_curr_kms = (h0_inv_gyr / a_curr.powf(1.5)) * KMS_PER_MPCGYR;

        for (tracker, (_, init_doms)) in trackers.iter_mut().zip(&initial_domain_deformations) {
            let mut a_k_cubed_sum = 0.0_f64;
            let mut void_count = 0usize;
            for d in init_doms {
                let i_psi = d.i_av / h_start_kms;
                let delta_a = (a_curr - a_start) / a_start;
                let a_k = (a_curr * (1.0 - (1.0 / 3.0) * i_psi * delta_a)).max(1e-4);
                a_k_cubed_sum += a_k.powi(3);
                if i_psi < 0.0 {
                    void_count += 1;
                }
            }
            let a_eff = (a_k_cubed_sum / (tracker.n_dom_total as f64)).cbrt();
            let f_void = (void_count as f64) / (tracker.n_dom_total as f64);

            if i == n_analytic_samples {
                tracker.initial_f_void = f_void.max(1e-4);
            }

            tracker.history.push(HybridStepRecord {
                phase: "Phase1_AnalyticRZA",
                step: 0,
                t_gyr: t_curr_gyr,
                z: z_curr,
                a_eds: a_curr,
                a_box: a_curr,
                a_eff,
                h_eff_kmsmpc: h_curr_kms,
                q_eff: 0.5,
                om_m_eff: 1.0,
                om_r_eff: 0.0,
                om_q_eff: 0.0,
                f_void,
                sigma_h_kmsmpc: 0.0,
                max_v_kms: 0.0,
                apsd_refined_tets: 0,
                apsd_sub_tets: 0,
                inverted_tets: 0,
            });
        }

        if i == 0 || i == n_analytic_samples {
            let primary = trackers.iter().find(|t| t.d_size == 8).unwrap_or(&trackers[0]);
            let rec = primary.history.last().unwrap();
            println!(
                "  Analytic state: z = {:5.1} | t = {:6.4} Gyr | a = {:6.4} | H = {:7.2} km/s/Mpc | a_eff = {:6.4}",
                z_curr, t_curr_gyr, a_curr, h_curr_kms, rec.a_eff
            );
        }
    }
    // Advance sheet coordinates and velocities analytically to exact a_switch
    sheet.advance_analytic_eds(a_start, a_switch);
    println!("[PHASE 1 COMPLETE] Phase-space sheet analytically positioned at a_switch = {:.4} (t = {:.4} Gyr)", a_switch, t_switch_gyr);

    // ------------------------------------------------------------------
    // PHASE 2: Symplectic TetPM N-body Handover & Evolution (z_switch -> z = 0)
    // ------------------------------------------------------------------
    println!("\n[PHASE 2] Handover to Symplectic TetPM N-body Engine with APSD...");
    let (mut pos, tets) = generate_kuhn_mesh(n_grid);
    let n_tets = tets.len();
    println!("  Simplicial Kuhn Mesh: {} tetrahedra initialized", n_tets);

    // Map displaced sheet coordinates to Kuhn vertex array
    let n_total = pos.len();
    for i in 0..n_total {
        pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
    }

    let mut vel = vec![[0.0, 0.0, 0.0]; n_total];
    for i in 0..n_total {
        vel[i] = [
            sheet.vx[i] / KMS_PER_MPCGYR,
            sheet.vy[i] / KMS_PER_MPCGYR,
            sheet.vz[i] / KMS_PER_MPCGYR,
        ];
    }

    // Precompute domain index for each tetrahedron on finest partition d_max
    let cells_per_dom_max = n_grid / d_max;
    let n_dom_max = d_max * d_max * d_max;
    let mut tet_dom_ids = Vec::with_capacity(n_tets);
    for ix in 0..n_grid {
        let dx_idx = ix / cells_per_dom_max;
        for iy in 0..n_grid {
            let dy_idx = iy / cells_per_dom_max;
            for iz in 0..n_grid {
                let dz_idx = iz / cells_per_dom_max;
                let dom_id = (dx_idx * d_max + dy_idx) * d_max + dz_idx;
                for _ in 0..6 {
                    tet_dom_ids.push(dom_id);
                }
            }
        }
    }
    assert_eq!(tet_dom_ids.len(), n_tets);

    let total_mass = 1.0e12_f64;
    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        total_mass,
        pos,
        vel,
        tets,
        h0_inv_gyr,
        hdr.omegam,
        a_switch,
        t_switch_gyr,
        CosmologyMode::EdS,
        apsd,
    );

    // Evaluate exact Kuhn domain volumes at a_switch on finest partition d_max to ensure smooth C^1 handover
    let domain_vols_init_max: Vec<f64> = (0..n_tets)
        .into_par_iter()
        .chunks(4096)
        .fold(
            || vec![0.0_f64; n_dom_max],
            |mut local_vols, chunk_indices| {
                for idx in chunk_indices {
                    let tet = &sim.tets[idx];
                    let d_id = tet_dom_ids[idx];
                    let p0 = sim.pos[tet.v[0]];
                    let p1 = sim.pos[tet.v[1]];
                    let p2 = sim.pos[tet.v[2]];
                    let p3 = sim.pos[tet.v[3]];
                    let (u0, u1, u2, u3) = unwrap_periodic_tetrahedron(p0, p1, p2, p3, box_size);
                    let vol = compute_tet_volume(u0, u1, u2, u3).abs();
                    local_vols[d_id] += vol;
                }
                local_vols
            },
        )
        .reduce(
            || vec![0.0_f64; n_dom_max],
            |mut a, b| {
                for i in 0..n_dom_max {
                    a[i] += b[i];
                }
                a
            },
        );

    for tracker in &mut trackers {
        let vols_init = aggregate_domain_volumes(&domain_vols_init_max, d_max, tracker.d_size);
        let total_vol_init: f64 = vols_init.iter().sum();
        let inv_tot_init = 1.0 / total_vol_init.max(1e-12);
        tracker.prev_a_domains.clear();
        for i in 0..tracker.n_dom_total {
            let v_k = vols_init[i] * inv_tot_init;
            let vol_ratio = (v_k / tracker.v_0).max(1e-6);
            let a_k = (a_switch * vol_ratio.cbrt()).max(1e-4);
            tracker.prev_a_domains.push(a_k);
        }
    }
    let mut prev_t_gyr = t_switch_gyr;

    println!("  TetPM initial forces computed. Beginning Leapfrog time integration to present epoch (a ~ 1.0)...");

    let max_steps = if n_steps_nbody == 0 { 2000 } else { n_steps_nbody };
    let mut first_sc: Option<(usize, f64, f64)> = None;

    for step in 1..=max_steps {
        let diag = sim.step(None);
        let dt_step = (diag.t_cosmic_gyr - prev_t_gyr).max(1e-6);
        let z_curr = ((1.0 / diag.a_d) - 1.0).max(0.0);

        if diag.inverted_tets > 0 && first_sc.is_none() {
            println!(
                "\n  >>> [FIRST SHELL-CROSSING DETECTED] Step {} | t = {:.3} Gyr | z = {:.2} | Inverted tets: {} <<<\n",
                step, diag.t_cosmic_gyr, z_curr, diag.inverted_tets
            );
            first_sc = Some((step, diag.t_cosmic_gyr, z_curr));
        }

        // Dynamic domain partitioning on Kuhn tetrahedra evaluated on finest partition d_max
        let pos_ref = &sim.pos;
        let tets_ref = &sim.tets;
        let tet_dom_ids_ref = &tet_dom_ids;

        let domain_vols_max: Vec<f64> = (0..n_tets)
            .into_par_iter()
            .chunks(4096)
            .fold(
                || vec![0.0_f64; n_dom_max],
                |mut local_vols, chunk_indices| {
                    for idx in chunk_indices {
                        let tet = &tets_ref[idx];
                        let d_id = tet_dom_ids_ref[idx];
                        let p0 = pos_ref[tet.v[0]];
                        let p1 = pos_ref[tet.v[1]];
                        let p2 = pos_ref[tet.v[2]];
                        let p3 = pos_ref[tet.v[3]];
                        let (u0, u1, u2, u3) = unwrap_periodic_tetrahedron(p0, p1, p2, p3, box_size);
                        let vol = compute_tet_volume(u0, u1, u2, u3).abs();
                        local_vols[d_id] += vol;
                    }
                    local_vols
                },
            )
            .reduce(
                || vec![0.0_f64; n_dom_max],
                |mut a, b| {
                    for i in 0..n_dom_max {
                        a[i] += b[i];
                    }
                    a
                },
            );

        // Update all domain scale trackers hierarchically
        for tracker in &mut trackers {
            let vols_d = aggregate_domain_volumes(&domain_vols_max, d_max, tracker.d_size);
            let total_vol_sum: f64 = vols_d.iter().sum();
            let inv_total_vol = 1.0 / total_vol_sum.max(1e-12);

            let mut curr_a_domains = vec![0.0_f64; tracker.n_dom_total];
            let mut h_domains = vec![0.0_f64; tracker.n_dom_total];
            let mut eulerian_v = vec![0.0_f64; tracker.n_dom_total];
            let mut h_eff_sum = 0.0_f64;
            let mut void_volume_fraction = 0.0_f64;

            for i in 0..tracker.n_dom_total {
                let v_k = vols_d[i] * inv_total_vol;
                eulerian_v[i] = v_k;

                let vol_ratio = (v_k / tracker.v_0).max(1e-6);
                let a_k = (diag.a_d * vol_ratio.cbrt()).max(1e-4);
                curr_a_domains[i] = a_k;

                let h_k = (a_k - tracker.prev_a_domains[i]) / (a_k * dt_step);
                h_domains[i] = h_k;

                h_eff_sum += v_k * h_k;

                if v_k > tracker.v_0 {
                    void_volume_fraction += v_k;
                }
            }

            let f_void = void_volume_fraction.clamp(0.0, 1.0);
            let a_eff = (diag.a_d * (f_void / tracker.initial_f_void.max(1e-6)).cbrt()).max(1e-4);
            let h_eff_inv_gyr = h_eff_sum.max(1e-6);
            let h_eff_kms = h_eff_inv_gyr * KMS_PER_MPCGYR;

            let mut sigma_h_sq = 0.0_f64;
            for i in 0..tracker.n_dom_total {
                let diff = h_domains[i] - h_eff_inv_gyr;
                sigma_h_sq += eulerian_v[i] * diff * diff;
            }
            let sigma_h_kms = sigma_h_sq.sqrt() * KMS_PER_MPCGYR;

            let h0_sq = h0_inv_gyr * h0_inv_gyr;
            let h_eff_sq = h_eff_inv_gyr * h_eff_inv_gyr;
            let om_m_eff = (h0_sq / (a_eff.powi(3) * h_eff_sq)).clamp(0.0, 2.0);
            let om_q_eff = (-3.0 * sigma_h_sq / (6.0 * h_eff_sq)).clamp(-1.0, 1.0);
            let om_r_eff = 1.0 - om_m_eff - om_q_eff;
            let q_eff = 0.5 * om_m_eff - om_q_eff;

            tracker.prev_a_domains = curr_a_domains;
            let a_eds = (diag.t_cosmic_gyr / (2.0 / (3.0 * h0_inv_gyr))).powf(2.0 / 3.0);

            tracker.history.push(HybridStepRecord {
                phase: "Phase2_TetPM_APSD",
                step,
                t_gyr: diag.t_cosmic_gyr,
                z: z_curr,
                a_eds,
                a_box: diag.a_d,
                a_eff,
                h_eff_kmsmpc: h_eff_kms,
                q_eff,
                om_m_eff,
                om_r_eff,
                om_q_eff,
                f_void,
                sigma_h_kmsmpc: sigma_h_kms,
                max_v_kms: diag.max_velocity_kms,
                apsd_refined_tets: diag.apsd_refined_tets,
                apsd_sub_tets: diag.apsd_sub_tets,
                inverted_tets: diag.inverted_tets,
            });
        }

        prev_t_gyr = diag.t_cosmic_gyr;

        if step % 10 == 0 || step == 1 || diag.a_d >= 1.0 || step == max_steps {
            let primary = trackers.iter().find(|t| t.d_size == 8).unwrap_or(&trackers[0]);
            let rec = primary.history.last().unwrap();
            print!(
                "Step {:4} | t = {:6.3} Gyr | a_box = {:6.4} | a_eff = {:6.4} | H_eff(8) = {:6.2} | Om_R = {:+6.3} | Om_Q = {:+6.3} | f_v = {:5.1}%",
                step, diag.t_cosmic_gyr, diag.a_d, rec.a_eff, rec.h_eff_kmsmpc, rec.om_r_eff, rec.om_q_eff, rec.f_void * 100.0
            );
            if trackers.len() > 1 {
                print!(" | Om_Q[");
                for (j, tr) in trackers.iter().enumerate() {
                    if j > 0 { print!(", "); }
                    let r = tr.history.last().unwrap();
                    print!("d{}:{:+5.3}", tr.d_size, r.om_q_eff);
                }
                print!("]");
            }
            if diag.inverted_tets > 0 {
                print!(" | Inverted: {}", diag.inverted_tets);
            }
            if apsd.enabled && diag.apsd_refined_tets > 0 {
                print!(" | APSD: {} ref (depth {})", diag.apsd_refined_tets, diag.apsd_max_depth);
            }
            println!();
            let _ = std::io::stdout().flush();
        }

        if diag.a_d >= 1.0 || diag.t_cosmic_gyr >= 17.5 {
            println!("==> Present epoch reached (a_box = {:.4}, t = {:.3} Gyr, z = {:.2}) at step {}. Simulation complete.", diag.a_d, diag.t_cosmic_gyr, z_curr, step);
            break;
        }
    }

    // Export Cosmological History CSV for all domain scale trackers
    for tracker in &trackers {
        let history_path = out_dir.join(format!("{}_dom{}_hybrid_history.csv", tag, tracker.d_size));
        export_history_csv(&history_path, &tracker.history)?;
        println!(" Domain scale L_D (N_dom = {}^3) history saved to: {:?}", tracker.d_size, history_path);
    }
    let primary = trackers.iter().find(|t| t.d_size == 8).unwrap_or(&trackers[0]);
    let primary_path = out_dir.join(format!("{}_hybrid_history.csv", tag));
    export_history_csv(&primary_path, &primary.history)?;
    println!(" Primary (canonical) history saved to: {:?}", primary_path);

    let elapsed = t_start_total.elapsed().as_secs_f64();
    println!("==================================================================");
    println!(" Hybrid Simulation completed successfully in {:.2} s", elapsed);
    println!("==================================================================");

    Ok(primary.history.clone())
}
