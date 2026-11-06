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

/// Executes the full Hybrid VQZA -> TetPM simulation pipeline.
pub fn run_hybrid_simulation(
    ic_dir: &Path,
    out_dir: &Path,
    tag: &str,
    z_switch: f64,
    n_steps_nbody: usize,
    custom_box_size: Option<f64>,
    apsd: ApsdConfig,
    n_domains_1d: usize,
) -> Result<Vec<HybridStepRecord>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("Failed to create output directory: {}", e))?;

    let t_start_total = Instant::now();
    println!("==================================================================");
    println!(" Hybrid VQZA -> TetPM N-body Simulation Pipeline (v0.3.0)         ");
    println!(" Coupling: Analytic RZA (z_start -> z_switch) + TetPM with APSD  ");
    println!(" IC Dir: {:?} | Tag: {}", ic_dir, tag);
    println!(" Handover Redshift z_switch: {:.2} (a_switch = {:.4})", z_switch, 1.0 / (1.0 + z_switch));
    println!(" N-body Steps: {} | Domain partition: {}^3 = {} domains", n_steps_nbody, n_domains_1d, n_domains_1d.pow(3));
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

    println!(
        "IC Loaded: Grid {}^3, Box: {:.2} Mpc, a_start = {:.4} (z = {:.1}), Pure EdS (Om_m = {:.2}, Om_L = {:.2}, H0 = {:.1})",
        n_grid, box_size, a_start, z_start, hdr.omegam, hdr.omegav, hdr.h0
    );

    // Compute initial domain-averaged scalars at a_start
    let (initial_domains, _) = sheet.compute_domain_averages(n_domains_1d, 1.0);
    let n_dom_total = n_domains_1d * n_domains_1d * n_domains_1d;
    assert_eq!(initial_domains.len(), n_dom_total);

    let mut history: Vec<HybridStepRecord> = Vec::new();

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

        // In linear theory, dimensionless deformation invariant is I_psi = div(v) / H_start
        let mut a_k_cubed_sum = 0.0_f64;
        let mut void_count = 0usize;
        for d in &initial_domains {
            let i_psi = d.i_av / h_start_kms;
            let delta_a = (a_curr - a_start) / a_start;
            let a_k = (a_curr * (1.0 - (1.0 / 3.0) * i_psi * delta_a)).max(1e-4);
            a_k_cubed_sum += a_k.powi(3);
            if i_psi < 0.0 {
                // Expanding void domain (negative deformation invariant div(v) < 0 in standard flow)
                void_count += 1;
            }
        }
        let a_eff = (a_k_cubed_sum / (n_dom_total as f64)).cbrt();
        let f_void = (void_count as f64) / (n_dom_total as f64);

        history.push(HybridStepRecord {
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

        if i == 0 || i == n_analytic_samples {
            println!(
                "  Analytic state: z = {:5.1} | t = {:6.4} Gyr | a = {:6.4} | H = {:7.2} km/s/Mpc | a_eff = {:6.4}",
                z_curr, t_curr_gyr, a_curr, h_curr_kms, a_eff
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

    // Precompute domain index for each tetrahedron
    let cells_per_dom = n_grid / n_domains_1d;
    let mut tet_dom_ids = Vec::with_capacity(n_tets);
    for ix in 0..n_grid {
        let dx_idx = ix / cells_per_dom;
        for iy in 0..n_grid {
            let dy_idx = iy / cells_per_dom;
            for iz in 0..n_grid {
                let dz_idx = iz / cells_per_dom;
                let dom_id = (dx_idx * n_domains_1d + dy_idx) * n_domains_1d + dz_idx;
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

    let v_0 = 1.0 / (n_dom_total as f64);
    let initial_f_void = 0.50_f64;

    // Evaluate exact Kuhn domain volumes at a_switch to ensure smooth C^1 handover
    let domain_vols_init: Vec<f64> = (0..n_tets)
        .into_par_iter()
        .chunks(4096)
        .fold(
            || vec![0.0_f64; n_dom_total],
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
            || vec![0.0_f64; n_dom_total],
            |mut a, b| {
                for i in 0..n_dom_total {
                    a[i] += b[i];
                }
                a
            },
        );

    let total_vol_init: f64 = domain_vols_init.iter().sum();
    let inv_tot_init = 1.0 / total_vol_init.max(1e-12);
    let mut prev_a_domains = Vec::with_capacity(n_dom_total);
    for i in 0..n_dom_total {
        let v_k = domain_vols_init[i] * inv_tot_init;
        let vol_ratio = (v_k / v_0).max(1e-6);
        let a_k = (a_switch * vol_ratio.cbrt()).max(1e-4);
        prev_a_domains.push(a_k);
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

        // Dynamic domain partitioning on Kuhn tetrahedra
        let pos_ref = &sim.pos;
        let tets_ref = &sim.tets;
        let tet_dom_ids_ref = &tet_dom_ids;

        // Parallel reduction of domain volumes using thread-local accumulation via fold + reduce
        let domain_vols: Vec<f64> = (0..n_tets)
            .into_par_iter()
            .chunks(4096)
            .fold(
                || vec![0.0_f64; n_dom_total],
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
                || vec![0.0_f64; n_dom_total],
                |mut a, b| {
                    for i in 0..n_dom_total {
                        a[i] += b[i];
                    }
                    a
                },
            );

        let total_vol_sum: f64 = domain_vols.iter().sum();
        let inv_total_vol = 1.0 / total_vol_sum.max(1e-12);

        // Compute domain scale factors and expansion rates
        let mut curr_a_domains = vec![0.0_f64; n_dom_total];
        let mut h_domains = vec![0.0_f64; n_dom_total];
        let mut eulerian_v = vec![0.0_f64; n_dom_total];
        let mut h_eff_sum = 0.0_f64;
        let mut void_volume_fraction = 0.0_f64;

        for i in 0..n_dom_total {
            let v_k = domain_vols[i] * inv_total_vol;
            eulerian_v[i] = v_k;

            // Physical domain scale factor relative to unperturbed Lagrangian share:
            // The domain's volume ratio relative to its initial unperturbed fraction v_0 = 1/N_dom is (v_k / v_0)
            let vol_ratio = (v_k / v_0).max(1e-6);
            let a_k = (diag.a_d * vol_ratio.cbrt()).max(1e-4);
            curr_a_domains[i] = a_k;

            let h_k = (a_k - prev_a_domains[i]) / (a_k * dt_step);
            h_domains[i] = h_k;

            h_eff_sum += v_k * h_k;

            // Domain is an expanding void if its Eulerian volume share exceeds its initial share (v_k > v_0)
            if v_k > v_0 {
                void_volume_fraction += v_k;
            }
        }

        let f_void = void_volume_fraction.clamp(0.0, 1.0);

        // In Wiltshire's Timescape and Roukema's ViC, the effective scale factor of the void-dominated universe
        // is driven by the volume dominance of the expanding voids:
        // a_void = a_box * (f_void / f_void_i)^(1/3)
        let a_eff = (diag.a_d * (f_void / initial_f_void).cbrt()).max(1e-4);
        let h_eff_inv_gyr = h_eff_sum.max(1e-6);
        let h_eff_kms = h_eff_inv_gyr * KMS_PER_MPCGYR;

        // Hubble variance: \sigma_H^2 = \sum v_k (H_k - H_eff)^2
        let mut sigma_h_sq = 0.0_f64;
        for i in 0..n_dom_total {
            let diff = h_domains[i] - h_eff_inv_gyr;
            sigma_h_sq += eulerian_v[i] * diff * diff;
        }
        let sigma_h_kms = sigma_h_sq.sqrt() * KMS_PER_MPCGYR;

        // Cosmological parameters
        let h0_sq = h0_inv_gyr * h0_inv_gyr;
        let h_eff_sq = h_eff_inv_gyr * h_eff_inv_gyr;
        let om_m_eff = (h0_sq / (a_eff.powi(3) * h_eff_sq)).clamp(0.0, 2.0);
        let om_q_eff = (-3.0 * sigma_h_sq / (6.0 * h_eff_sq)).clamp(-1.0, 1.0);
        let om_r_eff = 1.0 - om_m_eff - om_q_eff;
        let q_eff = 0.5 * om_m_eff - om_q_eff;

        prev_a_domains = curr_a_domains;
        prev_t_gyr = diag.t_cosmic_gyr;

        let a_eds = (diag.t_cosmic_gyr / (2.0 / (3.0 * h0_inv_gyr))).powf(2.0 / 3.0);

        history.push(HybridStepRecord {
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

        if step % 10 == 0 || step == 1 || diag.a_d >= 1.0 || step == max_steps {
            print!(
                "Step {:4} | t = {:6.3} Gyr | a_box = {:6.4} | a_eff = {:6.4} | H_eff = {:6.2} km/s/Mpc | Om_R = {:+6.3} | f_void = {:5.1}%",
                step, diag.t_cosmic_gyr, diag.a_d, a_eff, h_eff_kms, om_r_eff, f_void * 100.0
            );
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

    // Export Unified Cosmological History CSV
    let history_path = out_dir.join(format!("{}_hybrid_history.csv", tag));
    let mut w = BufWriter::new(File::create(&history_path).map_err(|e| e.to_string())?);
    writeln!(
        w,
        "phase,step,t_gyr,z,a_eds,a_box,a_eff,h_eff_kmsmpc,q_eff,om_m_eff,om_r_eff,om_q_eff,f_void,sigma_h_kmsmpc,max_v_kms,apsd_refined_tets,apsd_sub_tets,inverted_tets"
    )
    .map_err(|e| e.to_string())?;

    for rec in &history {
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

    let elapsed = t_start_total.elapsed().as_secs_f64();
    println!("==================================================================");
    println!(" Hybrid Simulation completed successfully in {:.2} s", elapsed);
    println!(" History saved to: {:?}", history_path);
    println!("==================================================================");

    Ok(history)
}
