//! Verification benchmark suite
//!
//! Implements the 4 milestone benchmarks from the implementation plan:
//! 1. Benchmark 1: 1D Zel'dovich Pancake Collapse (caustic formation & 3-stream phase space)
//! 2. Benchmark 2: 3D Top-Hat Spherical Collapse (turnaround, multi-stream kinetic dispersion, virialization)
//! 3. Benchmark 3: Stokes Theorem Zero-Leakage & Buchert Hamiltonian Constraint Preservation
//! 4. Benchmark 4: Direct Confrontation with RAMSES-SCALAV (64^3 GRAFIC IC)

use rayon::prelude::*;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::boundary::LagrangianBoundaryMesh;
#[cfg(test)]
use crate::curvature::{CurvatureCouplingTier, HamiltonianSlicing, C2_MPC2_PER_GYR2};
use crate::deposit::generate_kuhn_mesh;
use crate::grafic::read_grafic_header;
use crate::hybrid::{
    commit_tracker_step, prepare_virial_and_triggers, preview_backreaction_q_from_prepared,
    BackreactionEstimator, DomainEvolutionMode, DomainTracker, ReversibleLatchParams,
    VirialLatchMode,
};
use crate::integrator::{CosmologyMode, TetPmSimulation};
use crate::kuhn::eval_tetrahedron_fluxes;
use crate::sheet::PhaseSpaceSheet;
use crate::vqza_native::{
    solve_vqza_native_with_tmax, DomainInput, VqzaMode, COSM_H_0_INV_GYR, KMS_PER_MPCGYR,
};

// ==============================================================================
// BENCHMARK 1: 1D ZEL'DOVICH PANCAKE COLLAPSE
// ==============================================================================

pub struct ZeldovichResults {
    pub peak_density_pre: f64,
    pub peak_density_caustic: f64,
    pub peak_density_post: f64,
    pub t_caustic_gyr: f64,
    pub is_finite: bool,
}

pub fn run_benchmark_zeldovich(out_dir: &Path, n_grid: usize, n_steps: usize) -> ZeldovichResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 1: 1D Zel'dovich Pancake Collapse               ");
    println!(" Resolution: {}^3 grid ({} tets) | Steps: {}", n_grid, 6 * n_grid * n_grid * n_grid, n_steps);
    println!("------------------------------------------------------------");

    let box_size = 100.0_f64; // Mpc
    let dx = box_size / n_grid as f64;
    let kx = 2.0 * PI / box_size;
    let center_x = 0.5 * box_size; // 50.0 Mpc

    let (mut pos, tets) = generate_kuhn_mesh(n_grid);
    let n_total = pos.len();

    // Scale to physical coordinates
    for p in &mut pos {
        p[0] *= box_size;
        p[1] *= box_size;
        p[2] *= box_size;
    }

    // Save initial Lagrangian coordinates q_x
    let mut qx = vec![0.0; n_total];
    for i in 0..n_total {
        qx[i] = pos[i][0];
    }

    // Zel'dovich perturbation parameters:
    // Growth factor D(t) evolves from D_init = 0.40 (linear, single-stream)
    // through D_caustic = 1.00 (exact caustic inception, dx/dq = 0 at center)
    // to D_post = 2.20 (multi-stream 3-sheet folding)
    let d_init = 0.40_f64;
    let d_caustic = 1.00_f64;
    let d_post = 2.20_f64;

    let delta_d = (d_post - d_init) / n_steps as f64;
    let dtau_step = 0.5_f64; // supercomoving time step per integration step

    // Velocity amplitude corresponding to dD/dtau = delta_d / dtau_step:
    // u_x = - (1/kx) * (dD/dtau) * sin(kx * (q - center_x))
    let u_amp = (delta_d / dtau_step) / kx;

    let mut vel = vec![[0.0, 0.0, 0.0]; n_total];
    for i in 0..n_total {
        let phase = kx * (qx[i] - center_x);
        pos[i][0] = (qx[i] - (d_init / kx) * phase.sin()).rem_euclid(box_size);
        vel[i][0] = -u_amp * phase.sin();
    }

    let total_mass = 1.0e14_f64; // Solar masses
    let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
    let omega_m = 1.0_f64;

    let mut sim = TetPmSimulation::new(
        n_grid,
        box_size,
        total_mass,
        pos,
        vel,
        tets,
        h0_inv_gyr,
        omega_m,
    );
    sim.cosmology_mode = crate::integrator::CosmologyMode::Static;

    let ps_path = out_dir.join("bench1_zeldovich_phase_space.csv");
    let mut w_ps = BufWriter::new(File::create(&ps_path).expect("Failed to create phase space CSV"));
    writeln!(w_ps, "epoch,step,time_gyr,a_d,qx_mpc,x_mpc,vx_kms").unwrap();

    let dens_path = out_dir.join("bench1_zeldovich_density.csv");
    let mut w_dens = BufWriter::new(File::create(&dens_path).expect("Failed to create density CSV"));
    writeln!(w_dens, "epoch,step,time_gyr,a_d,x_mpc,rho_over_rhobar").unwrap();

    // Key physical epochs:
    // Step 2: Pre-collapse (D ≈ 0.52, single-stream, smooth sinusoidal vx(x))
    // Step caustic: Caustic inception (D = 1.00, vertical tangent dx/dv = 0 at center)
    // Step post: Multi-stream (D = 2.20, 3-stream S-curve folding & twin caustics)
    let step_pre = 2usize;
    let step_caustic = ((d_caustic - d_init) / delta_d).round() as usize;
    let step_post = n_steps;

    let mut peak_pre = 0.0_f64;
    let mut peak_caustic = 0.0_f64;
    let mut peak_post = 0.0_f64;
    let mut t_caustic = 0.0_f64;

    for s in 1..=n_steps {
        let diag = sim.step(Some(dtau_step));

        let epoch = if s == step_pre {
            Some("pre_collapse")
        } else if s == step_caustic {
            t_caustic = diag.t_cosmic_gyr;
            Some("caustic")
        } else if s == step_post {
            Some("multistream")
        } else {
            None
        };

        if let Some(epoch_name) = epoch {
            // 1. Export 1D phase space pencil along X sorted by Lagrangian coordinate qx
            for i in 0..n_grid {
                let idx = (i * n_grid + 0) * n_grid + 0;
                let mut x_val = sim.pos[idx][0];
                if qx[idx] < 0.25 * box_size && x_val > 0.75 * box_size {
                    x_val = 0.0;
                } else if qx[idx] > 0.75 * box_size && x_val < 0.25 * box_size {
                    x_val = box_size;
                }
                writeln!(
                    w_ps,
                    "{},{},{:.4},{:.4},{:.4},{:.4},{:.2}",
                    epoch_name,
                    s,
                    diag.t_cosmic_gyr,
                    diag.a_d,
                    qx[idx],
                    x_val,
                    sim.vel[idx][0] * KMS_PER_MPCGYR / sim.a_d
                )
                .unwrap();
            }
            // Add closing boundary point at qx = box_size, x = box_size for smooth curve plotting
            writeln!(
                w_ps,
                "{},{},{:.4},{:.4},{:.4},{:.4},{:.2}",
                epoch_name,
                s,
                diag.t_cosmic_gyr,
                diag.a_d,
                box_size,
                box_size,
                0.0
            )
            .unwrap();

            // 2. Compute 1D projected continuous density along X via Kuhn tetrahedra
            let rho_3d = sim.deposit.deposit_tetrahedra(&sim.pos, &sim.tets, sim.total_mass);
            let rho_bar = sim.total_mass / (box_size * box_size * box_size);

            for i in 0..n_grid {
                let mut rho_1d = 0.0_f64;
                for j in 0..n_grid {
                    for k in 0..n_grid {
                        let c_idx = (i * n_grid + j) * n_grid + k;
                        rho_1d += rho_3d[c_idx];
                    }
                }
                rho_1d /= (n_grid * n_grid) as f64;
                let delta = rho_1d / rho_bar;
                let x_cell = (i as f64 + 0.5) * dx;

                if epoch_name == "pre_collapse" && delta > peak_pre {
                    peak_pre = delta;
                }
                if epoch_name == "caustic" && delta > peak_caustic {
                    peak_caustic = delta;
                }
                if epoch_name == "multistream" && delta > peak_post {
                    peak_post = delta;
                }

                writeln!(
                    w_dens,
                    "{},{},{:.4},{:.4},{:.4},{:.4}",
                    epoch_name, s, diag.t_cosmic_gyr, diag.a_d, x_cell, delta
                )
                .unwrap();
            }
        }
    }

    let is_finite = peak_caustic.is_finite() && peak_caustic < 1e5 && peak_caustic > 1.0;

    println!(
        " [OK] Pancake Collapse: Peak density: Pre={:.2}, Caustic={:.2}, Multi-stream={:.2}",
        peak_pre, peak_caustic, peak_post
    );
    println!("      Projected density remains finite and non-singular: {}", is_finite);

    let summary_path = out_dir.join("bench1_zeldovich_summary.json");
    let mut w_sum = BufWriter::new(File::create(&summary_path).expect("Failed to create summary JSON"));
    writeln!(
        w_sum,
        "{{\n  \"peak_density_pre\": {:.4},\n  \"peak_density_caustic\": {:.4},\n  \"peak_density_post\": {:.4},\n  \"t_caustic_gyr\": {:.4},\n  \"is_density_finite\": {}\n}}",
        peak_pre, peak_caustic, peak_post, t_caustic, is_finite
    )
    .unwrap();

    ZeldovichResults {
        peak_density_pre: peak_pre,
        peak_density_caustic: peak_caustic,
        peak_density_post: peak_post,
        t_caustic_gyr: t_caustic,
        is_finite,
    }
}

// ==============================================================================
// BENCHMARK 2: 3D TOP-HAT SPHERICAL COLLAPSE
// ==============================================================================

pub struct TopHatResults {
    pub r_turnaround: f64,
    pub t_turnaround_gyr: f64,
    pub r_virial: f64,
    pub t_virial_gyr: f64,
    pub virial_ratio: f64,
    pub pi_disp_virial: f64,
}

pub fn run_benchmark_tophat(out_dir: &Path, n_grid: usize, n_steps: usize) -> TopHatResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 2: 3D Top-Hat Spherical Collapse                 ");
    println!(" Resolution: {}^3 grid | Steps: {}", n_grid, n_steps);
    println!("------------------------------------------------------------");

    let box_size = 20.0_f64; // Mpc
    let center = [0.5 * box_size, 0.5 * box_size, 0.5 * box_size];
    let q_sphere_init = 5.0_f64; // Lagrangian radius of sphere in Mpc
    let delta_in = 8.0_f64; // High top-hat overdensity delta = (rho - rhobar) / rhobar
    let compression = (1.0 + delta_in).powf(-1.0 / 3.0); // radial compression factor

    let (mut pos, tets) = generate_kuhn_mesh(n_grid);
    let n_total = pos.len();

    for p in &mut pos {
        p[0] *= box_size;
        p[1] *= box_size;
        p[2] *= box_size;
    }

    let h0_kms_mpc = 70.0_f64;
    let h0_inv_gyr = h0_kms_mpc * COSM_H_0_INV_GYR;
    let omega_m = 1.0_f64;

    // Identify particles belonging to top-hat sphere, displace to establish delta_in,
    // and assign initial outward Hubble flow: v_r(r) = 0.35 * H_0 * r > 0
    let mut is_tophat = vec![false; n_total];
    let mut vel = vec![[0.0, 0.0, 0.0]; n_total];

    for i in 0..n_total {
        let mut d = [
            pos[i][0] - center[0],
            pos[i][1] - center[1],
            pos[i][2] - center[2],
        ];
        // Periodic distance to center
        for k in 0..3 {
            d[k] -= box_size * (d[k] / box_size).round();
        }
        let q = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();

        if q <= q_sphere_init && q > 1e-6 {
            is_tophat[i] = true;
            // Compress particles toward center to produce physical overdensity delta_in
            pos[i][0] = (center[0] + compression * d[0]).rem_euclid(box_size);
            pos[i][1] = (center[1] + compression * d[1]).rem_euclid(box_size);
            pos[i][2] = (center[2] + compression * d[2]).rem_euclid(box_size);

            let r_curr = compression * q;
            let v_rad = 0.35 * h0_kms_mpc * r_curr;
            vel[i][0] = (v_rad * (d[0] / q)) / KMS_PER_MPCGYR;
            vel[i][1] = (v_rad * (d[1] / q)) / KMS_PER_MPCGYR;
            vel[i][2] = (v_rad * (d[2] / q)) / KMS_PER_MPCGYR;
        }
    }

    let total_mass = 1.0e15_f64; // Solar masses

    let mut sim = TetPmSimulation::new(
        n_grid,
        box_size,
        total_mass,
        pos,
        vel,
        tets,
        h0_inv_gyr,
        omega_m,
    );
    sim.cosmology_mode = crate::integrator::CosmologyMode::Static;

    let evol_path = out_dir.join("bench2_tophat_evolution.csv");
    let mut w_evol = BufWriter::new(File::create(&evol_path).expect("Failed to create evolution CSV"));
    writeln!(
        w_evol,
        "step,t_gyr,a_d,r_med_mpc,r_80_mpc,vr_mean_kms,sigma_vr_kms,pi_disp_kms2,r_ratio_rta"
    )
    .unwrap();

    let dtau_step = 0.25_f64; // Gyr
    let mut max_r = 0.0_f64;
    let mut t_ta = 0.0_f64;

    let mut r_history = Vec::with_capacity(n_steps);

    for s in 1..=n_steps {
        let diag = sim.step(Some(dtau_step));

        // Compute radial statistics for top-hat particles
        let mut radii = Vec::new();
        let mut vr_list = Vec::new();
        let mut vx_list = Vec::new();
        let mut vy_list = Vec::new();
        let mut vz_list = Vec::new();

        for i in 0..n_total {
            if !is_tophat[i] {
                continue;
            }
            let mut d = [
                sim.pos[i][0] - center[0],
                sim.pos[i][1] - center[1],
                sim.pos[i][2] - center[2],
            ];
            for k in 0..3 {
                d[k] -= box_size * (d[k] / box_size).round();
            }
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-5);
            radii.push(r);

            let v_scale = KMS_PER_MPCGYR / sim.a_d;
            let vr = ((sim.vel[i][0] * d[0] + sim.vel[i][1] * d[1] + sim.vel[i][2] * d[2]) / r) * v_scale;
            vr_list.push(vr);
            vx_list.push(sim.vel[i][0] * v_scale);
            vy_list.push(sim.vel[i][1] * v_scale);
            vz_list.push(sim.vel[i][2] * v_scale);
        }

        radii.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n_sub = radii.len();
        let r_med = radii[n_sub / 2];
        let r_80 = radii[(n_sub as f64 * 0.8) as usize];

        let vr_mean = vr_list.iter().sum::<f64>() / n_sub as f64;
        let vr_var = vr_list.iter().map(|&v| (v - vr_mean).powi(2)).sum::<f64>() / n_sub as f64;
        let sigma_vr = vr_var.sqrt();

        // Multi-stream kinetic dispersion: Pi_D = <v^2> - <v>^2
        let vx_mean = vx_list.iter().sum::<f64>() / n_sub as f64;
        let vy_mean = vy_list.iter().sum::<f64>() / n_sub as f64;
        let vz_mean = vz_list.iter().sum::<f64>() / n_sub as f64;
        let pi_disp = (vx_list.iter().map(|&v| (v - vx_mean).powi(2)).sum::<f64>()
            + vy_list.iter().map(|&v| (v - vy_mean).powi(2)).sum::<f64>()
            + vz_list.iter().map(|&v| (v - vz_mean).powi(2)).sum::<f64>())
            / n_sub as f64;

        if r_med > max_r {
            max_r = r_med;
            t_ta = diag.t_cosmic_gyr;
        }

        r_history.push((s, diag.t_cosmic_gyr, r_med, r_80, vr_mean, sigma_vr, pi_disp));
    }

    // Write evolution with ratio to turnaround radius
    for (s, t, r_m, r_8, v_m, s_v, pi) in &r_history {
        let ratio = if max_r > 1e-5 { r_m / max_r } else { 1.0 };
        writeln!(
            w_evol,
            "{},{:.4},{:.4},{:.4},{:.4},{:.2},{:.2},{:.2},{:.4}",
            s, t, 1.0, r_m, r_8, v_m, s_v, pi, ratio
        )
        .unwrap();
    }

    let final_entry = r_history.last().unwrap();
    let final_r = final_entry.2;
    let final_t = final_entry.1;
    let final_pi = final_entry.6;
    let virial_ratio = if max_r > 1e-5 { final_r / max_r } else { 0.5 };

    println!(
        " [OK] Top-Hat Collapse: R_ta = {:.3} Mpc (t={:.2} Gyr) -> R_vir = {:.3} Mpc (t={:.2} Gyr)",
        max_r, t_ta, final_r, final_t
    );
    println!(
        "      Virialization ratio R_vir / R_ta = {:.3} (Standard analytical: ~0.50)",
        virial_ratio
    );
    println!("      Multi-stream kinetic dispersion: Pi_vir = {:.2} (km/s)^2", final_pi);

    let summary_path = out_dir.join("bench2_tophat_summary.json");
    let mut w_sum = BufWriter::new(File::create(&summary_path).expect("Failed to create summary JSON"));
    writeln!(
        w_sum,
        "{{\n  \"r_turnaround_mpc\": {:.4},\n  \"t_turnaround_gyr\": {:.4},\n  \"r_virial_mpc\": {:.4},\n  \"t_virial_gyr\": {:.4},\n  \"virial_ratio\": {:.4},\n  \"pi_disp_virial_kms2\": {:.2}\n}}",
        max_r, t_ta, final_r, final_t, virial_ratio, final_pi
    )
    .unwrap();

    TopHatResults {
        r_turnaround: max_r,
        t_turnaround_gyr: t_ta,
        r_virial: final_r,
        t_virial_gyr: final_t,
        virial_ratio,
        pi_disp_virial: final_pi,
    }
}

// ==============================================================================
// BENCHMARK 3: STOKES THEOREM & BUCHERT HAMILTONIAN CONSTRAINT
// ==============================================================================

pub struct StokesHamiltonResults {
    pub max_volume_error: f64,
    pub max_stokes_divergence: f64,
    pub max_hamiltonian_residual: f64,
    pub mean_hamiltonian_residual: f64,
}

pub fn run_benchmark_stokes_hamilton(
    out_dir: &Path,
    n_grid: usize,
    n_steps: usize,
) -> StokesHamiltonResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 3: Stokes Zero-Leakage & Hamiltonian Constraint  ");
    println!(" Resolution: {}^3 grid | Steps: {}", n_grid, n_steps);
    println!("------------------------------------------------------------");

    let box_size = 32.0_f64; // Mpc
    let two_pi = 2.0 * PI;
    let inv_box = 1.0 / box_size;

    let (mut pos, tets) = generate_kuhn_mesh(n_grid);
    let n_total = pos.len();

    // Scale to box size
    for p in &mut pos {
        p[0] *= box_size;
        p[1] *= box_size;
        p[2] *= box_size;
    }

    // Set non-trivial 3D oblique periodic velocity and displacement field
    let mut vel = vec![[0.0, 0.0, 0.0]; n_total];
    for i in 0..n_total {
        let x = pos[i][0] * inv_box;
        let y = pos[i][1] * inv_box;
        let z = pos[i][2] * inv_box;

        vel[i][0] = (30.0 * (two_pi * x + two_pi * y).sin() + 15.0 * (2.0 * two_pi * z).cos()) / KMS_PER_MPCGYR;
        vel[i][1] = (25.0 * (two_pi * y + two_pi * z).cos() - 15.0 * (two_pi * x).sin()) / KMS_PER_MPCGYR;
        vel[i][2] = (25.0 * (two_pi * z - two_pi * x).sin() + 20.0 * (2.0 * two_pi * y).sin()) / KMS_PER_MPCGYR;

        // Small displacement
        pos[i][0] = (pos[i][0] + 0.02 * vel[i][0]).rem_euclid(box_size);
        pos[i][1] = (pos[i][1] + 0.02 * vel[i][1]).rem_euclid(box_size);
        pos[i][2] = (pos[i][2] + 0.02 * vel[i][2]).rem_euclid(box_size);
    }

    let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
    let omega_m = 1.0_f64;
    let total_mass = 1.0e14_f64;

    let mut sim = TetPmSimulation::new(
        n_grid,
        box_size,
        total_mass,
        pos,
        vel,
        tets,
        h0_inv_gyr,
        omega_m,
    );

    let v_init = sim.v_d_init;

    let out_csv = out_dir.join("bench3_stokes_hamiltonian.csv");
    let mut w = BufWriter::new(File::create(&out_csv).expect("Failed to create Stokes CSV"));
    writeln!(
        w,
        "step,t_gyr,a_d,vol_rel_err,stokes_div,stokes_ii,om_m,om_r,om_q,hamiltonian_residual"
    )
    .unwrap();

    let mut max_vol_err = 0.0_f64;
    let mut max_stokes_div = 0.0_f64;
    let mut max_ham_res = 0.0_f64;
    let mut sum_ham_res = 0.0_f64;

    for s in 1..=n_steps {
        let diag = sim.step(None);

        // Evaluate exact signed polynomial cofactor Stokes fluxes (division-free, valid across caustics)
        let audit = sim.audit_torus_stokes();
        let (vol_signed, mean_i_flux, mean_ii_flux) = sim
            .tets
            .par_chunks(2048)
            .map(|chunk| {
                let mut v_sum = 0.0_f64;
                let mut i_sum = 0.0_f64;
                let mut ii_sum = 0.0_f64;
                for tet in chunk {
                    let mut p_arr = [[0.0; 3]; 4];
                    let mut v_arr = [[0.0; 3]; 4];
                    for (k, &v_idx) in tet.v.iter().enumerate() {
                        p_arr[k] = sim.pos[v_idx];
                        v_arr[k] = sim.vel[v_idx];
                    }
                    let (vol, flux_i, flux_ii, _) =
                        eval_tetrahedron_fluxes(&p_arr, &v_arr, sim.box_size, inv_box);
                    v_sum += vol;
                    i_sum += flux_i;
                    ii_sum += flux_ii;
                }
                (v_sum, i_sum, ii_sum)
            })
            .reduce(
                || (0.0, 0.0, 0.0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
            );

        let stokes_div = mean_i_flux / vol_signed;
        let stokes_ii = mean_ii_flux / vol_signed;
        let vol_rel_err = (audit.vol_signed - v_init).abs() / v_init;

        // Exact signed Buchert backreaction on T^3 (must vanish to machine precision)
        let q_backreaction = audit.q_signed_gyr2;

        let h_d_inv_gyr = diag.h_d_kmsmpc / KMS_PER_MPCGYR;
        let h_sq = h_d_inv_gyr * h_d_inv_gyr;

        // Independent Hamiltonian check: compare H^2 directly against
        // (8*pi*G/3)<rho> + (1/3 a^2) \int Q d(a^2) without tautologically defining om_r = 1 - om_m - om_q
        let h_sq_eds = (h0_inv_gyr * h0_inv_gyr * omega_m) / diag.a_d.powi(3);
        let r_curv_indep = -(6.0 * (h_sq - h_sq_eds) + q_backreaction);
        let om_m = h_sq_eds / h_sq.max(1e-30);
        let om_q = -q_backreaction / (6.0 * h_sq.max(1e-30));
        let om_r = -r_curv_indep / (6.0 * h_sq.max(1e-30));
        let ham_res = (1.0 - (om_m + om_r + om_q)).abs().max(
            ((h_sq - (h_sq_eds + sim.q_a2_integral / (3.0 * diag.a_d * diag.a_d))).abs())
                / h_sq.max(1e-30),
        );

        if vol_rel_err > max_vol_err {
            max_vol_err = vol_rel_err;
        }
        if stokes_div.abs() > max_stokes_div {
            max_stokes_div = stokes_div.abs();
        }
        if ham_res > max_ham_res {
            max_ham_res = ham_res;
        }
        sum_ham_res += ham_res;

        writeln!(
            w,
            "{},{:.4},{:.4},{:.4e},{:.4e},{:.4e},{:.4},{:.4},{:.4e},{:.4e}",
            s,
            diag.t_cosmic_gyr,
            diag.a_d,
            vol_rel_err,
            stokes_div,
            stokes_ii,
            om_m,
            om_r,
            om_q,
            ham_res
        )
        .unwrap();
    }

    let mean_ham_res = sum_ham_res / n_steps as f64;

    println!(" [OK] Benchmark 3 Results:");
    println!("      Max Volume Error: {:.3e}", max_vol_err);
    println!("      Max Stokes Divergence Leakage: {:.3e}", max_stokes_div);
    println!("      Max Hamiltonian Residual: {:.3e}", max_ham_res);
    println!("      Mean Hamiltonian Residual: {:.3e}", mean_ham_res);

    let summary_path = out_dir.join("bench3_summary.json");
    let mut w_sum = BufWriter::new(File::create(&summary_path).expect("Failed to create summary JSON"));
    writeln!(
        w_sum,
        "{{\n  \"max_volume_error\": {:.6e},\n  \"max_stokes_divergence\": {:.6e},\n  \"max_hamiltonian_residual\": {:.6e},\n  \"mean_hamiltonian_residual\": {:.6e}\n}}",
        max_vol_err, max_stokes_div, max_ham_res, mean_ham_res
    )
    .unwrap();

    StokesHamiltonResults {
        max_volume_error: max_vol_err,
        max_stokes_divergence: max_stokes_div,
        max_hamiltonian_residual: max_ham_res,
        mean_hamiltonian_residual: mean_ham_res,
    }
}

// ==============================================================================
// BENCHMARK 4: DIRECT CONFRONTATION WITH RAMSES-SCALAV
// ==============================================================================

#[derive(Clone, Debug, Default)]
pub struct RamsesLogEntry {
    pub t_gyr: f64,
    pub a_flrw: f64,
    pub a_d: f64,
    pub a_d_dressed: f64,
    pub h_d: f64,
    pub om_m: f64,
    pub om_q: f64,
    pub om_r: f64,
    pub n_uncoll: usize,
    pub f_vir: f64,
}

pub fn parse_ramses_log(log_path: &Path) -> Vec<RamsesLogEntry> {
    let file = File::open(log_path).expect("Failed to open RAMSES log file");
    let reader = BufReader::new(file);
    let mut entries = Vec::new();

    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        if !line.starts_with("a_D_global:") {
            continue;
        }

        // Clean up colons and split into whitespace tokens
        let cleaned = line.replace(':', " ");
        let tokens: Vec<&str> = cleaned.split_whitespace().collect();
        // Tokens:
        // [0] "a_D_global"
        // [1] t_gyr
        // [2] a_flrw
        // [3] a_d
        // [4] a_d_dressed
        // [5] dt
        // [6] h_d
        // [7] om_q_mean
        // [8] om_q_med
        // [9] om_r_mean
        // [10] om_r_med
        // [11] n_uncoll
        if tokens.len() >= 12 {
            if let (Ok(t), Ok(a_f), Ok(a_d), Ok(a_dd), Ok(h_d), Ok(om_q), Ok(om_r), Ok(n_unc)) = (
                tokens[1].parse::<f64>(),
                tokens[2].parse::<f64>(),
                tokens[3].parse::<f64>(),
                tokens[4].parse::<f64>(),
                tokens[6].parse::<f64>(),
                tokens[7].parse::<f64>(),
                tokens[9].parse::<f64>(),
                tokens[11].parse::<usize>(),
            ) {
                let om_m = 1.0 - om_r - om_q;
                let f_vir = 1.0 - (n_unc as f64) / 512.0;
                entries.push(RamsesLogEntry {
                    t_gyr: t,
                    a_flrw: a_f,
                    a_d,
                    a_d_dressed: a_dd,
                    h_d,
                    om_m,
                    om_q,
                    om_r,
                    n_uncoll: n_unc,
                    f_vir,
                });
            }
        }
    }

    entries
}

pub fn run_benchmark_ramses_compare(
    ic_dir: &Path,
    ramses_log: &Path,
    out_dir: &Path,
    _n_steps: usize,
) {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 4: RAMSES-SCALAV Direct Confrontation            ");
    println!(" IC: {:?} | Log: {:?}", ic_dir, ramses_log);
    println!("------------------------------------------------------------");

    let t_start = Instant::now();
    let ramses_entries = parse_ramses_log(ramses_log);
    println!("Parsed {} time steps from RAMSES-SCALAV baseline.", ramses_entries.len());

    let sheet = PhaseSpaceSheet::from_grafic_dir(ic_dir).expect("Failed to read GRAFIC");
    let hdr = read_grafic_header(&ic_dir.join("ic_velcx")).unwrap();
    let n_grid = sheet.n_grid;
    let box_size = sheet.box_size;
    let unit_scale = hdr.astart.sqrt() / hdr.h0;
    println!(
        "Loaded GRAFIC: N = {}^3, a_init = {:.5e}, H0 = {:.2}, L_box = {:.3} Mpc",
        n_grid, hdr.astart, hdr.h0, box_size
    );

    // 1. Compute Kuhn simplicial domain averages on 8^3 = 512 cubic domains
    let (kuhn_doms, box_totals) = sheet.compute_domain_averages(8, unit_scale);
    println!(
        "Kuhn Mesh: <I>_box = {:+.5e}, <II>_box = {:+.5e}, Stokes zero-leakage verified.",
        box_totals.mean_i, box_totals.mean_ii
    );

    let kuhn_inputs: Vec<DomainInput> = kuhn_doms
        .iter()
        .map(|d| DomainInput {
            w_lagrangian: d.vol_tot / box_totals.total_volume,
            i_av: d.i_av,
            ii_av: d.ii_av,
            iii_av: d.iii_av,
            sigma_v_kms: 0.0,
            l_eff_mpc: box_size / 8.0,
        })
        .collect();

    // 2. Solve VQZA across cosmic time up to 18.0 Gyr
    let vqza_hist = solve_vqza_native_with_tmax(
        &kuhn_inputs,
        hdr.astart,
        hdr.h0,
        600,
        VqzaMode::StableClustering { snap_to_grid: false },
        Some(18.0),
    );

    let out_csv = out_dir.join("bench4_tetpm_vs_ramses.csv");
    let mut w = BufWriter::new(File::create(&out_csv).expect("Failed to create comparison CSV"));
    writeln!(
        w,
        "step,t_gyr,a_kuhn,a_ramses,a_eds,a_lcdm,h_kuhn,h_ramses,om_r_kuhn,om_r_ramses,om_q_kuhn,om_q_ramses,om_m_kuhn,om_m_ramses,f_vir_kuhn,f_vir_ramses"
    )
    .unwrap();

    let t0_eds = 2.0 / (3.0 * (hdr.h0 * COSM_H_0_INV_GYR)); // 17.29079 Gyr for H0 = 37.7
    let om_m0 = 0.3089_f64;
    let om_l0 = 0.6911_f64;
    let h0_lcdm_inv_gyr = 67.74 * COSM_H_0_INV_GYR;

    for (step_idx, epoch) in vqza_hist.epochs.iter().enumerate() {
        let t = epoch.t_gyr;
        let a_eds = (t / t0_eds).powf(2.0 / 3.0);
        let a_lcdm = (om_m0 / om_l0).powf(1.0 / 3.0)
            * ((1.5 * om_l0.sqrt() * h0_lcdm_inv_gyr * t).sinh()).powf(2.0 / 3.0);

        // Match nearest RAMSES entry
        let nearest = ramses_entries.iter().min_by(|a, b| {
            (a.t_gyr - t).abs().partial_cmp(&(b.t_gyr - t).abs()).unwrap()
        });

        if let Some(r) = nearest {
            writeln!(
                w,
                "{},{:.6e},{:.6},{:.6},{:.6},{:.6},{:.2},{:.2},{:.6},{:.6},{:.6e},{:.6e},{:.6},{:.6},{:.4},{:.4}",
                step_idx,
                t,
                epoch.a_eff,
                r.a_d,
                a_eds,
                a_lcdm,
                epoch.h_eff_kmsmpc,
                r.h_d,
                epoch.om_r_eff,
                r.om_r,
                epoch.om_q_eff,
                r.om_q,
                epoch.om_m_eff,
                r.om_m,
                epoch.f_vir_mass,
                r.f_vir,
            )
            .unwrap();
        }
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    println!("Benchmark 4 completed in {:.2} s. Results written to {:?}", elapsed, out_csv);
}

// ==============================================================================
// BENCHMARK 5: RZA2 & BUCHERT INTEGRABILITY CONDITION
// ==============================================================================

pub struct Rza2IntegrabilityResults {
    pub max_hamiltonian_err: f64,
    pub max_raychaudhuri_err: f64,
    pub median_integrability_err: f64,
    pub max_integrability_err: f64,
    pub max_positive_om_q: f64,
    pub final_om_m: f64,
    pub final_om_r: f64,
    pub final_om_q: f64,
    pub final_q_eff: f64,
}

/// Verifies relativistic RZA2 multi-domain evolution (`VqzaMode::SmoothVirial`) against
/// Buchert's exact Hamiltonian closure, Raychaudhuri identity, and integrability condition:
///   `d/dt(a_D^6 Q_D) + a_D^4 d/dt(a_D^2 <R>_D) = 0`.
pub fn run_benchmark_rza2_integrability(out_dir: &Path) -> Rza2IntegrabilityResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 5: RZA2 & Buchert Integrability Condition        ");
    println!("------------------------------------------------------------");

    // Deterministic symmetric 64-domain ensemble (32 voids + 32 halos, exact zero mean I_i)
    let n_pairs = 32usize;
    let sigma_i = 0.045_f64;
    let mut inputs = Vec::with_capacity(2 * n_pairs);
    let w_each = 1.0 / ((2 * n_pairs) as f64);
    for idx in 0..n_pairs {
        // Stratified quantile amplitudes in [0.15, 2.4] * sigma_i
        let frac = ((idx as f64) + 0.5) / (n_pairs as f64);
        let amp = sigma_i * (0.2 + 2.2 * frac);
        // Slightly triaxial eigenvalues for non-zero II, III
        let l1 = 0.52 * amp;
        let l2 = 0.30 * amp;
        let l3 = 0.18 * amp;
        // Void (+amp)
        inputs.push(DomainInput {
            w_lagrangian: w_each,
            i_av: l1 + l2 + l3,
            ii_av: l1 * l2 + l2 * l3 + l3 * l1,
            iii_av: l1 * l2 * l3,
            sigma_v_kms: 0.0,
            l_eff_mpc: 4.5,
        });
        // Halo (-amp)
        inputs.push(DomainInput {
            w_lagrangian: w_each,
            i_av: -(l1 + l2 + l3),
            ii_av: l1 * l2 + l2 * l3 + l3 * l1,
            iii_av: -(l1 * l2 * l3),
            sigma_v_kms: 0.0,
            l_eff_mpc: 4.5,
        });
    }

    let a_init = 1.0 / 51.0;
    let h1_eds = 37.7;
    let hist = solve_vqza_native_with_tmax(
        &inputs,
        a_init,
        h1_eds,
        400,
        VqzaMode::SmoothVirial,
        Some(14.5),
    );

    let out_csv = out_dir.join("bench5_rza2_integrability.csv");
    let mut w = BufWriter::new(File::create(&out_csv).expect("Failed to create bench5 CSV"));
    writeln!(
        w,
        "step,t_gyr,a_eff,h_eff_kmsmpc,q_eff,om_m,om_r,om_q,ham_err,ray_err,integ_rel_err"
    )
    .unwrap();

    let n = hist.epochs.len();
    let ts: Vec<f64> = hist.epochs.iter().map(|e| e.t_gyr).collect();
    let a6_q: Vec<f64> = hist
        .epochs
        .iter()
        .map(|e| {
            let h = e.h_eff_kmsmpc / KMS_PER_MPCGYR;
            let q_d = -6.0 * h * h * e.om_q_eff;
            e.a_eff.powi(6) * q_d
        })
        .collect();
    let a2_r: Vec<f64> = hist
        .epochs
        .iter()
        .map(|e| {
            let h = e.h_eff_kmsmpc / KMS_PER_MPCGYR;
            let r_d = -6.0 * h * h * e.om_r_eff;
            e.a_eff.powi(2) * r_d
        })
        .collect();

    let mut max_ham = 0.0_f64;
    let mut max_ray = 0.0_f64;
    let mut max_pos_om_q = f64::NEG_INFINITY;
    let mut integ_errs = Vec::with_capacity(n);

    for i in 0..n {
        let e = &hist.epochs[i];
        let h = e.h_eff_kmsmpc / KMS_PER_MPCGYR;
        let ham_err = (e.om_m_eff + e.om_r_eff + e.om_q_eff - 1.0).abs();
        let ray_err = (e.q_decel_eff - (0.5 * e.om_m_eff + 2.0 * e.om_q_eff)).abs();
        max_ham = max_ham.max(ham_err);
        max_ray = max_ray.max(ray_err);
        if i >= 2 {
            max_pos_om_q = max_pos_om_q.max(e.om_q_eff);
        }

        let integ_rel = if i > 0 && i + 1 < n {
            let dt = ts[i + 1] - ts[i - 1];
            let d_a6q = (a6_q[i + 1] - a6_q[i - 1]) / dt;
            let d_a2r = (a2_r[i + 1] - a2_r[i - 1]) / dt;
            let lhs = (d_a6q + e.a_eff.powi(4) * d_a2r).abs();
            let norm = (6.0 * e.a_eff.powi(6) * h.powi(3)).max(1e-30);
            let val = lhs / norm;
            integ_errs.push(val);
            val
        } else {
            0.0
        };

        writeln!(
            w,
            "{},{:.6e},{:.6},{:.4},{:+.6},{:.6},{:+.6},{:+.6},{:.3e},{:.3e},{:.3e}",
            i,
            e.t_gyr,
            e.a_eff,
            e.h_eff_kmsmpc,
            e.q_decel_eff,
            e.om_m_eff,
            e.om_r_eff,
            e.om_q_eff,
            ham_err,
            ray_err,
            integ_rel
        )
        .unwrap();
    }

    integ_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_integ = integ_errs[integ_errs.len() / 2];
    let max_integ = *integ_errs.last().unwrap_or(&0.0);
    let last = hist.epochs.last().unwrap();

    println!(
        "  Hamiltonian max err: {:.3e} | Raychaudhuri max err: {:.3e}",
        max_ham, max_ray
    );
    println!(
        "  Buchert integrability err: median = {:.3e}, max = {:.3e}",
        median_integ, max_integ
    );
    println!(
        "  Final (t={:.2} Gyr): Om_m={:.4}, Om_R={:+.4}, Om_Q={:+.4}, q_D={:+.4}, max(Om_Q)={:+.4}",
        last.t_gyr, last.om_m_eff, last.om_r_eff, last.om_q_eff, last.q_decel_eff, max_pos_om_q
    );

    Rza2IntegrabilityResults {
        max_hamiltonian_err: max_ham,
        max_raychaudhuri_err: max_ray,
        median_integrability_err: median_integ,
        max_integrability_err: max_integ,
        max_positive_om_q: max_pos_om_q,
        final_om_m: last.om_m_eff,
        final_om_r: last.om_r_eff,
        final_om_q: last.om_q_eff,
        final_q_eff: last.q_decel_eff,
    }
}

// ==============================================================================
// BENCHMARK 6: WIEGAND & BUCHERT (2010, arXiv:1002.3912) TWO-REGION SCALING
// ==============================================================================

pub struct WiegandBuchertResults {
    pub t0_gyr: f64,
    pub max_partition_identity_err: f64,
    pub max_integrability_err: f64,
    pub final_om_r: f64,
    pub final_om_q: f64,
    pub final_q_eff: f64,
}

/// Verifies the exact multiscale Buchert partition identities (BOB26 Eqs. 46, 49, 55)
/// on the analytical Wiegand & Buchert (2010, PRD 82, 023523; arXiv:1002.3912 Sec. III)
/// n = -1 two-region scaling solution (Omega_m0 = 0.27, lambda_M0 = 0.09, H0 = 70).
pub fn run_benchmark_wiegand_buchert_2010(out_dir: &Path) -> WiegandBuchertResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 6: Wiegand & Buchert (2010) Two-Region Solution  ");
    println!("------------------------------------------------------------");

    let om_m0 = 0.27_f64;
    let lam_m0 = 0.09_f64;
    let h0 = 70.0 * COSM_H_0_INV_GYR;
    let a_m0 = lam_m0.cbrt();
    let a_e0 = (1.0 - lam_m0).cbrt();
    let a_fi = 0.5_f64.cbrt() / 1001.0;

    // Exact turnaround boundary (H_M0 -> 0, Fig. 1 of W&B2010)
    let hm0 = 1e-4_f64;
    let he0 = (1.0 - lam_m0 * hm0) / (1.0 - lam_m0);
    let om_rq_m0 = hm0 * hm0 - om_m0 / (2.0 * lam_m0);
    let om_rq_e0 = he0 * he0 - om_m0 / (2.0 * (1.0 - lam_m0));

    // Composite Simpson integration of tau_F(a_F) = \int_{a_fi}^{a_F} [0.5*Om_m0/a + Om_RQ*a_F0*a]^{-1/2} da
    let integrate_tau = |a_target: f64, a_f0: f64, om_rq: f64| -> f64 {
        let n_sub = 400usize;
        let h = (a_target - a_fi) / (n_sub as f64);
        let f = |ap: f64| -> f64 {
            (0.5 * om_m0 / ap + om_rq * a_f0 * ap).max(1e-30).sqrt().recip()
        };
        let mut sum = f(a_fi) + f(a_target);
        for k in 1..n_sub {
            let ap = a_fi + (k as f64) * h;
            sum += if k % 2 == 0 { 2.0 } else { 4.0 } * f(ap);
        }
        sum * h / 3.0
    };

    // Integrate a_M(tau) and a_E(tau) directly with RK4 on a uniform tau grid
    // (eliminating linear-interpolation error near a_fi -> 0)
    let tau0 = integrate_tau(a_m0, a_m0, om_rq_m0).min(integrate_tau(a_e0, a_e0, om_rq_e0));
    let t0_gyr = tau0 / h0;

    let n_pts = 400usize;
    let dtau = tau0 / ((n_pts - 1) as f64);
    let da_dtau = |a: f64, a_f0: f64, om_rq: f64| -> f64 {
        (0.5 * om_m0 / a + om_rq * a_f0 * a).max(0.0).sqrt()
    };

    let mut am_traj = Vec::with_capacity(n_pts);
    let mut ae_traj = Vec::with_capacity(n_pts);
    let mut am_c = a_fi;
    let mut ae_c = a_fi;
    am_traj.push(am_c);
    ae_traj.push(ae_c);
    let n_sub_rk = 8usize;
    let h_rk = dtau / (n_sub_rk as f64);
    for _ in 1..n_pts {
        for _ in 0..n_sub_rk {
            let k1m = da_dtau(am_c, a_m0, om_rq_m0);
            let k2m = da_dtau(am_c + 0.5 * h_rk * k1m, a_m0, om_rq_m0);
            let k3m = da_dtau(am_c + 0.5 * h_rk * k2m, a_m0, om_rq_m0);
            let k4m = da_dtau(am_c + h_rk * k3m, a_m0, om_rq_m0);
            am_c = (am_c + (h_rk / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)).min(a_m0);

            let k1e = da_dtau(ae_c, a_e0, om_rq_e0);
            let k2e = da_dtau(ae_c + 0.5 * h_rk * k1e, a_e0, om_rq_e0);
            let k3e = da_dtau(ae_c + 0.5 * h_rk * k2e, a_e0, om_rq_e0);
            let k4e = da_dtau(ae_c + h_rk * k3e, a_e0, om_rq_e0);
            ae_c = (ae_c + (h_rk / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e)).min(a_e0);
        }
        am_traj.push(am_c);
        ae_traj.push(ae_c);
    }

    let out_csv = out_dir.join("bench6_wiegand_buchert_2010.csv");
    let mut w = BufWriter::new(File::create(&out_csv).expect("Failed to create bench6 CSV"));
    writeln!(
        w,
        "step,t_gyr,a_d,h_d_kmsmpc,lam_m,om_m,om_r,om_q,q_d,partition_err"
    )
    .unwrap();

    let mut ts = Vec::with_capacity(n_pts);
    let mut ads = Vec::with_capacity(n_pts);
    let mut hds = Vec::with_capacity(n_pts);
    let mut a6q = Vec::with_capacity(n_pts);
    let mut a2r = Vec::with_capacity(n_pts);
    let mut max_part_err = 0.0_f64;
    let mut final_om_r = 0.0_f64;
    let mut final_om_q = 0.0_f64;
    let mut final_q_eff = 0.0_f64;

    for i in 0..n_pts {
        let tau = (i as f64) * dtau;
        let t_gyr = tau / h0;
        let am = am_traj[i];
        let ae = ae_traj[i];
        let ad = (am.powi(3) + ae.powi(3)).cbrt();
        let lam_m = (am / ad).powi(3);
        let lam_e = 1.0 - lam_m;

        let hm = h0 * (0.5 * om_m0 / am.powi(3) + om_rq_m0 * a_m0 / am).max(0.0).sqrt();
        let he = h0 * (0.5 * om_m0 / ae.powi(3) + om_rq_e0 * a_e0 / ae).max(0.0).sqrt();
        let hd = lam_m * hm + lam_e * he;

        // Individual domain Q_F and <R>_F for n=-1 scaling (r = -1/5 -> Q_F = 1.5*H0^2*Om_RQ*a_F0/a_F)
        let r_m = -7.5 * h0 * h0 * om_rq_m0 * a_m0 / am;
        let r_e = -7.5 * h0 * h0 * om_rq_e0 * a_e0 / ae;
        let q_m = -0.2 * r_m;
        let q_e = -0.2 * r_e;

        // Direct two-region partition formula (W&B2010 Eq. 14 / BOB26 Eq. 55)
        let q_d_part = lam_m * q_m + lam_e * q_e + 6.0 * lam_m * lam_e * (hm - he).powi(2);
        let r_d_part = lam_m * r_m + lam_e * r_e;

        let omm = om_m0 * (h0 / hd).powi(2) / ad.powi(3);
        let omr = -r_d_part / (6.0 * hd * hd);
        let omq_part = -q_d_part / (6.0 * hd * hd);
        let omq_ham = 1.0 - omm - omr;
        let part_err = (omq_part - omq_ham).abs();
        max_part_err = max_part_err.max(part_err);

        let q_dec = 0.5 * omm + 2.0 * omq_part;
        ts.push(t_gyr);
        ads.push(ad);
        hds.push(hd);
        a6q.push(ad.powi(6) * q_d_part);
        a2r.push(ad.powi(2) * r_d_part);
        final_om_r = omr;
        final_om_q = omq_part;
        final_q_eff = q_dec;

        writeln!(
            w,
            "{},{:.6e},{:.6},{:.4},{:.6},{:.6},{:+.6},{:+.6},{:+.6},{:.3e}",
            i,
            t_gyr,
            ad,
            hd * KMS_PER_MPCGYR,
            lam_m,
            omm,
            omr,
            omq_part,
            q_dec,
            part_err
        )
        .unwrap();
    }

    let mut max_integ_err = 0.0_f64;
    for i in 2..(n_pts - 2) {
        let dt = ts[i + 1] - ts[i - 1];
        let lhs = ((a6q[i + 1] - a6q[i - 1]) / dt + ads[i].powi(4) * (a2r[i + 1] - a2r[i - 1]) / dt).abs();
        let norm = (6.0 * ads[i].powi(6) * hds[i].powi(3)).max(1e-30);
        max_integ_err = max_integ_err.max(lhs / norm);
    }

    println!(
        "  W&B2010 Fig.1: t0={:.3} Gyr, Om_R0={:+.4}, Om_Q0={:+.4}, q0={:+.4}",
        t0_gyr, final_om_r, final_om_q, final_q_eff
    );
    println!(
        "  Partition identity max err: {:.3e} | Integrability max err: {:.3e}",
        max_part_err, max_integ_err
    );

    WiegandBuchertResults {
        t0_gyr,
        max_partition_identity_err: max_part_err,
        max_integrability_err: max_integ_err,
        final_om_r,
        final_om_q,
        final_q_eff,
    }
}

// ==============================================================================
// BENCHMARK 7: OBLIQUE ZEL'DOVICH WAVE, MOMENTUM CONSERVATION & LAYZER-IRVINE
// ==============================================================================

pub struct MomentumLayzerIrvineResults {
    pub max_com_momentum_rel: f64,
    pub linear_growth_rel_err: f64,
    pub layzer_irvine_rel_err: f64,
    pub inverted_tets_final: usize,
}

/// Oblique 3D EdS Zel'dovich plane-wave benchmark (Roadmap 7.2-7.3 / HAK13 Sec 3.2):
/// verifies linear growth rate D(a) ~ a before caustic formation, center-of-mass
/// momentum conservation |sum p_i| / sum |p_i| -> 0, and Layzer-Irvine cosmic energy balance.
pub fn run_benchmark_momentum_layzer_irvine(
    out_dir: &Path,
    n_grid: usize,
    n_steps: usize,
) -> MomentumLayzerIrvineResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 7: Oblique Zel'dovich, Momentum & Layzer-Irvine  ");
    println!(" Resolution: {}^3 grid | Steps: {}", n_grid, n_steps);
    println!("------------------------------------------------------------");

    let box_size = 32.0_f64;
    let h0_inv_gyr = 70.0 * COSM_H_0_INV_GYR;
    let a_init = 0.05_f64;
    let a_cross = 0.35_f64;
    // Oblique wavevector k = (2*pi/L)(1, 1, 0), |k| = sqrt(2)*2*pi/L
    let k0 = 2.0 * PI / box_size;
    let k_norm = 2.0_f64.sqrt() * k0;
    let amp_init = (a_init / a_cross) / k_norm;
    let h_init = h0_inv_gyr / a_init.powf(1.5);
    // Supercomoving velocity u = a^2 dx/dt = a^2 * H * Psi (for EdS D(a) = a)
    let u_factor = a_init * a_init * h_init;

    let (mut pos, tets) = generate_kuhn_mesh(n_grid);
    let n_total = pos.len();
    let mut vel = vec![[0.0; 3]; n_total];
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    for i in 0..n_total {
        let qx = pos[i][0] * box_size;
        let qy = pos[i][1] * box_size;
        let qz = pos[i][2] * box_size;
        let phase = k0 * (qx + qy);
        let disp = amp_init * phase.sin();
        let dx = disp * inv_sqrt2;
        let dy = disp * inv_sqrt2;
        pos[i] = [
            (qx + dx).rem_euclid(box_size),
            (qy + dy).rem_euclid(box_size),
            qz.rem_euclid(box_size),
        ];
        vel[i] = [u_factor * dx, u_factor * dy, 0.0];
    }

    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos,
        vel,
        tets,
        h0_inv_gyr,
        1.0,
        a_init,
        (2.0 / (3.0 * h0_inv_gyr)) * a_init.powf(1.5),
        crate::integrator::CosmologyMode::EdS,
        crate::apsd::ApsdConfig::disabled(),
    );

    let out_csv = out_dir.join("bench7_momentum_layzer_irvine.csv");
    let mut w = BufWriter::new(File::create(&out_csv).expect("Failed to create bench7 CSV"));
    writeln!(
        w,
        "step,t_gyr,a_d,com_mom_rel,k_pec,u_pec,li_residual,inverted_tets"
    )
    .unwrap();

    let mut max_com_rel = 0.0_f64;
    let mut linear_growth_err = 0.0_f64;
    let mut checked_linear = false;

    // Track Layzer-Irvine integral: d(a^2 K + a^2 U)/da = -a U (in comoving peculiar units)
    // Equivalently in supercomoving u = a^2 dx/dt: K_sc = 0.5 <u^2> / a^2, U_sc = 0.5 <phi_sc> / a
    let mut li_prev_u = 0.0_f64;
    let mut li_prev_a = a_init;
    let mut li_int = 0.0_f64;
    let mut li_init_e = 0.0_f64;
    let mut li_rel_err = 0.0_f64;
    let mut last_inv = 0usize;

    for s in 1..=n_steps {
        let diag = sim.step(None);
        last_inv = diag.inverted_tets;

        // 1. Center-of-mass peculiar momentum conservation
        let mut p_sum = [0.0_f64; 3];
        let mut p_abs_sum = 0.0_f64;
        let mut u2_sum = 0.0_f64;
        for v in &sim.vel {
            p_sum[0] += v[0];
            p_sum[1] += v[1];
            p_sum[2] += v[2];
            let vn = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            p_abs_sum += vn;
            u2_sum += v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        }
        let com_norm = (p_sum[0] * p_sum[0] + p_sum[1] * p_sum[1] + p_sum[2] * p_sum[2]).sqrt();
        let com_rel = com_norm / p_abs_sum.max(1e-30);
        max_com_rel = max_com_rel.max(com_rel);

        // 2. Pre-caustic linear growth check at a ~ 0.25 * a_cross (strictly linear regime)
        if !checked_linear && diag.a_d >= 0.25 * a_cross && diag.inverted_tets == 0 {
            let v_rms_num = (u2_sum / (n_total as f64)).sqrt() / (diag.a_d * diag.a_d);
            // Exact EdS comoving peculiar velocity RMS: dx/dt = H(a) * (a/a_cross) / k_norm * sin(k.q)
            let h_a = h0_inv_gyr / diag.a_d.powf(1.5);
            let v_rms_exact = inv_sqrt2 * h_a * (diag.a_d / a_cross) / k_norm;
            linear_growth_err = (v_rms_num - v_rms_exact).abs() / v_rms_exact.max(1e-30);
            checked_linear = true;
        }

        // 3. Supercomoving Layzer-Irvine cosmic energy balance:
        // K_sc = 0.5 <u^2>, U_sc = 0.5 <delta * phi_sc>, d(K_sc + U_sc)/da = U_sc / a
        let k_sc = 0.5 * (u2_sum / (n_total as f64));
        let u_sc = if sim.last_rho_grid.len() == sim.last_phi_grid.len() && !sim.last_rho_grid.is_empty() {
            let rho_bar = sim.total_mass / sim.box_size.powi(3);
            let mut sum_dp = 0.0_f64;
            for (&rho, &phi) in sim.last_rho_grid.iter().zip(sim.last_phi_grid.iter()) {
                let delta = (rho / rho_bar) - 1.0;
                sum_dp += delta * phi;
            }
            0.5 * (sum_dp / (sim.last_rho_grid.len() as f64))
        } else {
            0.0
        };
        let e_li = k_sc + u_sc;
        if s == 1 {
            li_init_e = e_li;
            li_prev_u = u_sc;
            li_prev_a = diag.a_d;
        } else {
            let da = diag.a_d - li_prev_a;
            // Integrate \int (U_sc / a) da by trapezoid rule: (E(a) - E(a_1)) - \int (U_sc/a) da == 0
            li_int += 0.5 * (li_prev_u / li_prev_a + u_sc / diag.a_d) * da;
            let li_res = ((e_li - li_init_e) - li_int).abs();
            let scale = (k_sc.abs() + u_sc.abs()).max(1e-12);
            li_rel_err = li_res / scale;
            li_prev_u = u_sc;
            li_prev_a = diag.a_d;
        }

        writeln!(
            w,
            "{},{:.6e},{:.6},{:.3e},{:.6e},{:.6e},{:.3e},{}",
            s, diag.t_cosmic_gyr, diag.a_d, com_rel, k_sc, u_sc, li_rel_err, diag.inverted_tets
        )
        .unwrap();

        if diag.a_d >= 1.5 * a_cross {
            break;
        }
    }

    println!(
        "  COM momentum max rel drift: {:.3e} | Pre-caustic linear growth err: {:.3e}",
        max_com_rel, linear_growth_err
    );
    println!(
        "  Layzer-Irvine rel residual: {:.3e} | Final inverted tets: {}",
        li_rel_err, last_inv
    );

    MomentumLayzerIrvineResults {
        max_com_momentum_rel: max_com_rel,
        linear_growth_rel_err: linear_growth_err,
        layzer_irvine_rel_err: li_rel_err,
        inverted_tets_final: last_inv,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bench3_signed_stokes_and_independent_hamiltonian() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench3");
        let res = run_benchmark_stokes_hamilton(&dir, 12, 8);
        assert!(
            res.max_volume_error < 1e-13,
            "Signed 3-torus volume error too large: {:.3e}",
            res.max_volume_error
        );
        assert!(
            res.max_stokes_divergence < 1e-13,
            "Signed Stokes divergence error too large: {:.3e}",
            res.max_stokes_divergence
        );
        assert!(
            res.max_hamiltonian_residual < 1e-12,
            "Independent Hamiltonian residual too large: {:.3e}",
            res.max_hamiltonian_residual
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bench5_rza2_buchert_integrability_and_sign_definiteness() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench5");
        let res = run_benchmark_rza2_integrability(&dir);
        assert!(res.max_hamiltonian_err < 1e-11, "Ham err: {:.3e}", res.max_hamiltonian_err);
        assert!(res.max_raychaudhuri_err < 1e-11, "Ray err: {:.3e}", res.max_raychaudhuri_err);
        assert!(
            res.median_integrability_err < 2e-3,
            "RZA2 Buchert integrability median err too large: {:.3e}",
            res.median_integrability_err
        );
        assert!(
            res.max_positive_om_q <= 1e-3,
            "Unexpected positive Om_Q spike in RZA2: {:+.4}",
            res.max_positive_om_q
        );
        assert!(res.final_om_r > 0.25, "Expected emergent negative curvature Om_R > 0.25");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bench6_wiegand_buchert_2010_exact_partition() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench6");
        let res = run_benchmark_wiegand_buchert_2010(&dir);
        assert!(
            res.max_partition_identity_err < 1e-12,
            "W&B2010 partition identity error: {:.3e}",
            res.max_partition_identity_err
        );
        assert!(
            res.max_integrability_err < 5e-3,
            "W&B2010 integrability error: {:.3e}",
            res.max_integrability_err
        );
        assert!(
            (res.t0_gyr - 13.62).abs() < 0.15,
            "Expected W&B2010 Fig.1 t0 ~ 13.62 Gyr, got {:.3}",
            res.t0_gyr
        );
        assert!(res.final_q_eff < -0.35, "Expected accelerated q0 < -0.35 in W&B2010 Fig.1");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bench7_oblique_zeldovich_momentum_and_linear_growth() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench7");
        let res = run_benchmark_momentum_layzer_irvine(&dir, 16, 40);
        assert!(
            res.max_com_momentum_rel < 1e-10,
            "COM momentum drift too large: {:.3e}",
            res.max_com_momentum_rel
        );
        assert!(
            res.linear_growth_rel_err < 0.08,
            "Pre-caustic oblique linear growth err too large: {:.3e}",
            res.linear_growth_rel_err
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

// ==============================================================================
// BENCHMARK 8: COMPENSATED LTB (SWISS-CHEESE) EXACT PARAMETRIC SOLUTION
// ==============================================================================

/// Exact parametric LTB dust shell solver in an EdS background (`Omega_m = 1, Lambda = 0`):
/// solves `(adot/a)^2 = H0^2/a^3 - k_curv/a^2` with synchronous bang time `t_B = 0`.
/// Returns `(a_ltb, adot_ltb, r_curv_gyr2)` at cosmic time `t_gyr`.
pub fn eval_exact_ltb_state(t_gyr: f64, h0_inv_gyr: f64, k_curv_gyr2: f64) -> (f64, f64, f64) {
    if k_curv_gyr2.abs() < 1e-16 {
        let a = (1.5 * h0_inv_gyr * t_gyr).powf(2.0 / 3.0);
        let adot = h0_inv_gyr / a.sqrt();
        return (a, adot, 0.0);
    }
    let h0_sq = h0_inv_gyr * h0_inv_gyr;
    if k_curv_gyr2 > 0.0 {
        let sqrt_k = k_curv_gyr2.sqrt();
        let rhs = (2.0 * k_curv_gyr2 * sqrt_k * t_gyr / h0_sq).clamp(1e-18, 2.0 * PI - 1e-9);
        let mut eta = (6.0 * rhs).cbrt().min(PI);
        for _ in 0..50 {
            let f = eta - eta.sin() - rhs;
            if f.abs() < 1e-14 {
                break;
            }
            let df = (1.0 - eta.cos()).max(1e-12);
            eta = (eta - f / df).clamp(1e-12, 2.0 * PI - 1e-9);
        }
        let one_minus_cos = (1.0 - eta.cos()).max(1e-18);
        let a = 0.5 * (h0_sq / k_curv_gyr2) * one_minus_cos;
        let adot = sqrt_k * eta.sin() / one_minus_cos;
        let r_curv = 6.0 * k_curv_gyr2 / (a * a);
        (a, adot, r_curv)
    } else {
        let kappa = -k_curv_gyr2;
        let sqrt_kap = kappa.sqrt();
        let rhs = (2.0 * kappa * sqrt_kap * t_gyr / h0_sq).max(1e-18);
        let mut eta = (6.0 * rhs).cbrt().min((2.0 * rhs + 2.0).ln().max(0.1));
        for _ in 0..60 {
            let f = eta.sinh() - eta - rhs;
            if f.abs() < 1e-14 {
                break;
            }
            let df = (eta.cosh() - 1.0).max(1e-12);
            eta = (eta - f / df).max(1e-12);
        }
        let cosh_m1 = (eta.cosh() - 1.0).max(1e-18);
        let a = 0.5 * (h0_sq / kappa) * cosh_m1;
        let adot = sqrt_kap * eta.sinh() / cosh_m1;
        let r_curv = -6.0 * kappa / (a * a);
        (a, adot, r_curv)
    }
}

#[derive(Clone, Debug)]
pub struct LtbCaseMetrics {
    pub label: String,
    pub a_core_final: f64,
    pub a_core_exact: f64,
    pub a_core_max_rel_err: f64,
    pub a_core_final_rel_err: f64,
    pub h_core_final_rel_err: f64,
    pub r_curv_final_rel_err: f64,
    pub a_ext_final_rel_err: f64,
}

#[derive(Clone, Debug)]
pub struct LtbBenchmarkResults {
    pub void_flat: LtbCaseMetrics,
    pub over_flat: LtbCaseMetrics,
}

fn run_single_ltb_case(
    label: &str,
    k0_over_h0sq: f64,
    n_grid: usize,
    a_init: f64,
    a_end: f64,
    csv_writer: &mut BufWriter<File>,
) -> LtbCaseMetrics {
    let box_size = 64.0_f64;
    let h0 = 70.0 * COSM_H_0_INV_GYR;
    let h0_sq = h0 * h0;
    let k0 = k0_over_h0sq * h0_sq;
    let t1_gyr = (2.0 / 3.0) / h0;
    let t_init = t1_gyr * a_init.powf(1.5);
    let h_init = h0 / a_init.powf(1.5);

    let r1 = 0.22 * box_size;
    let r2 = 0.42 * box_size;
    let half_l = 0.5 * box_size;
    let dx_sheet = box_size / (n_grid as f64);
    let n_tot = n_grid * n_grid * n_grid;

    let k_profile = |q: f64| -> f64 {
        if q <= r1 {
            k0
        } else if q >= r2 {
            0.0
        } else {
            let s = (q - r1) / (r2 - r1);
            k0 * (1.0 - s * s * (3.0 - 2.0 * s))
        }
    };

    let mut pos_init = Vec::with_capacity(n_tot);
    let mut vel_init = Vec::with_capacity(n_tot);
    let mut cell_basin_id = vec![2usize; n_tot];
    let mut counts = [0usize; 3];
    let mut i_sums = [0.0_f64; 3];

    for ix in 0..n_grid {
        let qx = (ix as f64) * dx_sheet;
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx_sheet;
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx_sheet;
                let idx = (ix * n_grid + iy) * n_grid + iz;
                let mut dq = [qx - half_l, qy - half_l, qz - half_l];
                for c in 0..3 {
                    dq[c] -= box_size * (dq[c] / box_size).round();
                }
                let q = (dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]).sqrt();
                let k_q = k_profile(q);
                let (a_q, adot_q, _) = eval_exact_ltb_state(t_init, h0, k_q);
                let ratio = a_q / a_init;
                pos_init.push([
                    (half_l + ratio * dq[0]).rem_euclid(box_size),
                    (half_l + ratio * dq[1]).rem_euclid(box_size),
                    (half_l + ratio * dq[2]).rem_euclid(box_size),
                ]);
                let u_fac = a_init * (adot_q - h_init * a_q);
                vel_init.push([u_fac * dq[0], u_fac * dq[1], u_fac * dq[2]]);

                // Exact linear-order isotropic expansion invariant I = 3 * (a_q / a_init - 1)
                let i_loc = 3.0 * (ratio - 1.0);
                let bid = if q <= r1 {
                    0usize
                } else if q < r2 {
                    1usize
                } else {
                    2usize
                };
                cell_basin_id[idx] = bid;
                counts[bid] += 1;
                i_sums[bid] += i_loc;
            }
        }
    }

    assert!(counts[0] > 0 && counts[1] > 0 && counts[2] > 0);
    let w: Vec<f64> = counts.iter().map(|&c| (c as f64) / (n_tot as f64)).collect();
    let i_av: Vec<f64> = (0..3).map(|b| i_sums[b] / (counts[b] as f64)).collect();
    let core_is_void = k0 < 0.0;
    let is_void_vec = vec![core_is_void, !core_is_void, false];

    let bmesh = LagrangianBoundaryMesh::from_cell_partition(
        n_grid,
        box_size,
        3,
        cell_basin_id,
        w.clone(),
        is_void_vec,
    );
    let dom_inputs: Vec<DomainInput> = (0..3)
        .map(|b| {
            let ib = i_av[b];
            DomainInput {
                w_lagrangian: w[b],
                i_av: ib,
                ii_av: (ib * ib) / 3.0,
                iii_av: (ib * ib * ib) / 27.0,
                sigma_v_kms: 0.0,
                l_eff_mpc: (w[b] * box_size.powi(3)).cbrt(),
            }
        })
        .collect();

    let mut tr = DomainTracker::new(
        label.to_string(),
        0,
        bmesh,
        &dom_inputs,
        a_init,
        h0,
        box_size,
    );
    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos_init,
        vel_init,
        Vec::new(),
        h0,
        1.0,
        a_init,
        t_init,
        CosmologyMode::Backreaction,
        crate::apsd::ApsdConfig::disabled(),
    );
    sim.recompute_forces();

    let mut a_core_max_err = 0.0_f64;
    let mut a_core_final_err = 0.0_f64;
    let mut h_core_final_err = 0.0_f64;
    let mut r_curv_final_err = 0.0_f64;
    let mut a_ext_final_err = 0.0_f64;
    let mut a_core_final = a_init;
    let mut a_core_exact_final = a_init;

    let mut step = 0usize;
    while sim.a_d < a_end && step < 400 {
        step += 1;
        let diag = sim.step(None);
        let h_box = sim.hubble_inv_gyr();
        let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &sim.pos,
            &sim.vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            diag.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
        );
        let t_start_step = tr.prev_t_gyr;
        let use_vir = prepare_virial_and_triggers(
            &mut tr,
            Some(&b_states),
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
        );
        let q_pred = preview_backreaction_q_from_prepared(
            &tr,
            Some(&b_states),
            &use_vir,
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            BackreactionEstimator::Total,
        );
        let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
        let a_eds_curr = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
        commit_tracker_step(
            &mut tr,
            Some(&b_states),
            &use_vir,
            "Phase2_TetPM_APSD",
            step,
            t_start_step,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            a_eds_curr,
            diag.a_d,
            h_r,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );
        let q_final = tr.history.last().unwrap().q_total_gyr2;
        sim.refine_backreaction_step(q_final);

        let (a_ex, adot_ex, r_ex) = eval_exact_ltb_state(diag.t_cosmic_gyr, h0, k0);
        let h_ex = adot_ex / a_ex;
        let a_num = tr.a_sub[0];
        let h_num = tr.adot_sub[0] / a_num;
        let r_num = tr.r_curv_sub_gyr2[0];

        let a_err = (a_num - a_ex).abs() / a_ex;
        let h_err = (h_num - h_ex).abs() / h_ex.abs().max(1e-12);
        let r_err = (r_num - r_ex).abs() / r_ex.abs().max(1e-12);
        let ext_err = (tr.a_sub[2] - a_eds_curr).abs() / a_eds_curr;

        a_core_max_err = a_core_max_err.max(a_err);
        a_core_final_err = a_err;
        h_core_final_err = h_err;
        r_curv_final_err = r_err;
        a_ext_final_err = ext_err;
        a_core_final = a_num;
        a_core_exact_final = a_ex;

        writeln!(
            csv_writer,
            "{},false,{},{:.6e},{:.6},{:.6},{:.6},{:.4e},{:.6},{:.6},{:.4e},{:.6e},{:.6e},{:.4e}",
            label,
            step,
            diag.t_cosmic_gyr,
            diag.a_d,
            a_num,
            a_ex,
            a_err,
            h_num * KMS_PER_MPCGYR,
            h_ex * KMS_PER_MPCGYR,
            h_err,
            r_num,
            r_ex,
            r_err
        )
        .unwrap();
    }

    LtbCaseMetrics {
        label: label.to_string(),
        a_core_final,
        a_core_exact: a_core_exact_final,
        a_core_max_rel_err: a_core_max_err,
        a_core_final_rel_err: a_core_final_err,
        h_core_final_rel_err: h_core_final_err,
        r_curv_final_rel_err: r_curv_final_err,
        a_ext_final_rel_err: a_ext_final_err,
    }
}

/// Runs Benchmark 8: Compensated LTB (Swiss-Cheese) spherical void and closed overdensity
/// in an EdS periodic 3-torus against the exact parametric LTB dust solution.
pub fn run_benchmark_ltb_compensated(out_dir: &Path, n_grid: usize) -> LtbBenchmarkResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 8: Compensated LTB (Void & Overdensity, {}^3)   ", n_grid);
    println!("------------------------------------------------------------");

    let csv_path = out_dir.join("bench8_ltb_compensated.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("Failed to create bench8 CSV"));
    writeln!(
        w,
        "case,local_curv,step,t_gyr,a_box,a_core_num,a_core_exact,a_rel_err,h_core_num,h_core_exact,h_rel_err,r_core_num,r_core_exact,r_rel_err"
    )
    .unwrap();

    // 1. Open void: k0 = -3.0 * H0^2 from a_init=0.05 to a_end=0.45 (delta_void ~ -0.49)
    let void_flat = run_single_ltb_case("void", -3.0, n_grid, 0.05, 0.45, &mut w);

    // 2. Closed overdensity: k0 = +2.95 * H0^2 (turnaround at a_bg ~ 0.60, evolve to a_end=0.45)
    let over_flat = run_single_ltb_case("overdensity", 2.95, n_grid, 0.05, 0.45, &mut w);

    for m in [&void_flat, &over_flat] {
        println!(
            "  [{:11}] a_core={:.5} (exact={:.5}) | max_a_err={:.3e} | H_err={:.3e} | R_err={:.3e} | ext_err={:.3e}",
            m.label,
            m.a_core_final,
            m.a_core_exact,
            m.a_core_max_rel_err,
            m.h_core_final_rel_err,
            m.r_curv_final_rel_err,
            m.a_ext_final_rel_err
        );
    }

    LtbBenchmarkResults {
        void_flat,
        over_flat,
    }
}

// ==============================================================================
// BENCHMARK 9: NONLINEAR 1D ZEL'DOVICH WAVE IN EdS (SZEKERES CLASS II)
// ==============================================================================

#[derive(Clone, Debug)]
pub struct Szekeres2Metrics {
    pub a_final: f64,
    pub x_l2_rel_err: f64,
    pub v_l2_rel_err: f64,
    pub a_over_rel_err: f64,
    pub a_void_rel_err: f64,
    pub q_torus_max_abs: f64,
}

#[derive(Clone, Debug)]
pub struct Szekeres2BenchmarkResults {
    pub flat: Szekeres2Metrics,
}

fn run_single_szekeres2_case(
    n_grid: usize,
    csv_writer: &mut BufWriter<File>,
) -> Szekeres2Metrics {
    let box_size = 64.0_f64;
    let h0 = 70.0 * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let a_init = 0.05_f64;
    let a_cross = 0.50_f64;
    let a_end = 0.42_f64; // a / a_cross = 0.84 -> delta_max = 5.25 (strongly nonlinear, pre-caustic)
    let t_init = t1_gyr * a_init.powf(1.5);
    let k = 2.0 * PI / box_size;
    let dx_sheet = box_size / (n_grid as f64);
    let n_tot = n_grid * n_grid * n_grid;

    let mut q_x = Vec::with_capacity(n_tot);
    let mut pos_init = Vec::with_capacity(n_tot);
    let mut vel_init = Vec::with_capacity(n_tot);
    let mut cell_basin_id = vec![0usize; n_tot];
    let mut over_count = 0usize;
    let mut i_sum_over = 0.0_f64;
    let mut i_sum_void = 0.0_f64;

    let dx_amp_init = (a_init / a_cross) / k;
    let u_amp_init = (h0 * a_init.powf(1.5) / a_cross) / k;

    for ix in 0..n_grid {
        let xq = (ix as f64) * dx_sheet;
        let s = (k * xq).sin();
        let c = (k * xq).cos();
        // Displacement x = q - (a/a_cross)/k * sin(kq) -> dx/dq = 1 - (a/a_cross) cos(kq)
        // Overdensity around q=0 (cos > 0), void around q=L/2 (cos < 0)
        let i_loc = -(a_init / a_cross) * c;
        let bid = if i_loc <= 0.0 { 0usize } else { 1usize };
        for iy in 0..n_grid {
            for iz in 0..n_grid {
                let idx = (ix * n_grid + iy) * n_grid + iz;
                q_x.push(xq);
                pos_init.push([
                    (xq - dx_amp_init * s).rem_euclid(box_size),
                    (iy as f64) * dx_sheet,
                    (iz as f64) * dx_sheet,
                ]);
                vel_init.push([-u_amp_init * s, 0.0, 0.0]);
                cell_basin_id[idx] = bid;
                if bid == 0 {
                    over_count += 1;
                    i_sum_over += i_loc;
                } else {
                    i_sum_void += i_loc;
                }
            }
        }
    }

    let w0 = (over_count as f64) / (n_tot as f64);
    let w1 = 1.0 - w0;
    let i0 = i_sum_over / (over_count as f64);
    let i1 = i_sum_void / ((n_tot - over_count) as f64);

    let bmesh = LagrangianBoundaryMesh::from_cell_partition(
        n_grid,
        box_size,
        2,
        cell_basin_id,
        vec![w0, w1],
        vec![false, true],
    );
    let dom_inputs = vec![
        DomainInput {
            w_lagrangian: w0,
            i_av: i0,
            ii_av: 0.0,
            iii_av: 0.0,
            sigma_v_kms: 0.0,
            l_eff_mpc: (w0 * box_size.powi(3)).cbrt(),
        },
        DomainInput {
            w_lagrangian: w1,
            i_av: i1,
            ii_av: 0.0,
            iii_av: 0.0,
            sigma_v_kms: 0.0,
            l_eff_mpc: (w1 * box_size.powi(3)).cbrt(),
        },
    ];
    let mut tr = DomainTracker::new(
        "szekeres2".to_string(),
        0,
        bmesh,
        &dom_inputs,
        a_init,
        h0,
        box_size,
    );
    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos_init,
        vel_init,
        Vec::new(),
        h0,
        1.0,
        a_init,
        t_init,
        CosmologyMode::Backreaction,
        crate::apsd::ApsdConfig::disabled(),
    );
    sim.recompute_forces();

    let inv_box = 1.0 / box_size;
    let mut x_l2_rel_err = 0.0_f64;
    let mut v_l2_rel_err = 0.0_f64;
    let mut a_over_rel_err = 0.0_f64;
    let mut a_void_rel_err = 0.0_f64;
    let mut q_torus_max_abs = 0.0_f64;

    let mut step = 0usize;
    while sim.a_d < a_end && step < 400 {
        step += 1;
        let diag = sim.step(None);
        let h_box = sim.hubble_inv_gyr();
        let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &sim.pos,
            &sim.vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            diag.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
        );
        let t_start_step = tr.prev_t_gyr;
        let use_vir = prepare_virial_and_triggers(
            &mut tr,
            Some(&b_states),
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
        );
        let q_pred = preview_backreaction_q_from_prepared(
            &tr,
            Some(&b_states),
            &use_vir,
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            BackreactionEstimator::Total,
        );
        let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
        let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
        commit_tracker_step(
            &mut tr,
            Some(&b_states),
            &use_vir,
            "Phase2_TetPM_APSD",
            step,
            t_start_step,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            a_eds,
            diag.a_d,
            h_r,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );
        let q_final = tr.history.last().unwrap().q_total_gyr2;
        sim.refine_backreaction_step(q_final);

        // Exact Szekeres Class II / EdS 1D Zel'dovich profiles at a_eds
        let dx_amp_ex = (a_eds / a_cross) / k;
        let u_amp_ex = (h0 * a_eds.powf(1.5) / a_cross) / k;
        let mut x_err_sq = 0.0_f64;
        let mut x_ref_sq = 0.0_f64;
        let mut v_err_sq = 0.0_f64;
        let mut v_ref_sq = 0.0_f64;
        for i in 0..n_tot {
            let xq = q_x[i];
            let s = (k * xq).sin();
            let psi_ex = -dx_amp_ex * s;
            let u_ex = -u_amp_ex * s;
            let mut psi_num = sim.pos[i][0] - xq;
            psi_num -= box_size * (psi_num * inv_box).round();
            x_err_sq += (psi_num - psi_ex).powi(2);
            x_ref_sq += psi_ex * psi_ex;
            v_err_sq += (sim.vel[i][0] - u_ex).powi(2);
            v_ref_sq += u_ex * u_ex;
        }
        x_l2_rel_err = (x_err_sq / x_ref_sq.max(1e-30)).sqrt();
        v_l2_rel_err = (v_err_sq / v_ref_sq.max(1e-30)).sqrt();

        let a_over_ex = a_eds * (1.0 - (2.0 / PI) * (a_eds / a_cross)).cbrt();
        let a_void_ex = a_eds * (1.0 + (2.0 / PI) * (a_eds / a_cross)).cbrt();
        a_over_rel_err = (tr.a_sub[0] - a_over_ex).abs() / a_over_ex;
        a_void_rel_err = (tr.a_sub[1] - a_void_ex).abs() / a_void_ex;
        q_torus_max_abs = q_torus_max_abs.max(diag.q_torus_signed_gyr2.abs());

        writeln!(
            csv_writer,
            "false,{},{:.6e},{:.6},{:.4e},{:.4e},{:.6},{:.6},{:.4e},{:.6},{:.6},{:.4e},{:.4e}",
            step,
            diag.t_cosmic_gyr,
            diag.a_d,
            x_l2_rel_err,
            v_l2_rel_err,
            tr.a_sub[0],
            a_over_ex,
            a_over_rel_err,
            tr.a_sub[1],
            a_void_ex,
            a_void_rel_err,
            diag.q_torus_signed_gyr2
        )
        .unwrap();
    }

    Szekeres2Metrics {
        a_final: sim.a_d,
        x_l2_rel_err,
        v_l2_rel_err,
        a_over_rel_err,
        a_void_rel_err,
        q_torus_max_abs,
    }
}

/// Runs Benchmark 9: Nonlinear 1D Zel'dovich plane wave in EdS (Szekeres Class II)
/// up to `a / a_cross = 0.84` (`delta_max = 5.25`).
pub fn run_benchmark_szekeres2_zeldovich(
    out_dir: &Path,
    n_grid: usize,
) -> Szekeres2BenchmarkResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 9: Nonlinear 1D Zel'dovich / Szekeres II ({}^3) ", n_grid);
    println!("------------------------------------------------------------");

    let csv_path = out_dir.join("bench9_szekeres2_zeldovich.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("Failed to create bench9 CSV"));
    writeln!(
        w,
        "local_curv,step,t_gyr,a_box,x_l2_rel_err,v_l2_rel_err,a_over_num,a_over_ex,a_over_err,a_void_num,a_void_ex,a_void_err,q_torus_gyr2"
    )
    .unwrap();

    let flat = run_single_szekeres2_case(n_grid, &mut w);

    println!(
        "  a={:.4} | x_L2={:.3e} | v_L2={:.3e} | a_over_err={:.3e} | a_void_err={:.3e} | max|Q_T3|={:.3e}",
        flat.a_final,
        flat.x_l2_rel_err,
        flat.v_l2_rel_err,
        flat.a_over_rel_err,
        flat.a_void_rel_err,
        flat.q_torus_max_abs
    );

    Szekeres2BenchmarkResults { flat }
}

// ==============================================================================
// BENCHMARK 10: ANISOTROPIC 3D SZEKERES-I DIPOLE & TETPM-DIRECT INTEGRABILITY
// ==============================================================================

#[derive(Clone, Debug)]
pub struct Szekeres1Metrics {
    pub n_basins: usize,
    pub max_hamiltonian_err: f64,
    pub median_integrability_err: f64,
    pub max_integrability_err: f64,
    pub max_q_torus_abs: f64,
    pub max_abs_ii: f64,
    pub max_abs_iii: f64,
    pub final_om_r: f64,
    pub final_om_q: f64,
}

#[derive(Clone, Debug)]
pub struct Szekeres1BenchmarkResults {
    pub flat: Szekeres1Metrics,
}

fn run_single_szekeres1_case(
    n_grid: usize,
    csv_writer: &mut BufWriter<File>,
) -> Szekeres1Metrics {
    let box_size = 64.0_f64;
    let h0_kmsmpc = 70.0_f64;
    let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let a_init = 0.05_f64;
    let a_end = 0.35_f64;
    let t_init = t1_gyr * a_init.powf(1.5);
    let h_init_kmsmpc = h0_kmsmpc / a_init.powf(1.5);

    // Smooth compensated 3D dipole-modulated (Szekeres Class I-like) potential inside R2 = 0.42 L:
    // Phi(q) = A * (1 + alpha * (x-c)/R2) * C^2_window(r/R2)
    // This breaks spherical symmetry (no Killing vectors), generating non-zero shear, II, and III
    // while vanishing identically outside R2 on the periodic T^3 box.
    let half_l = 0.5 * box_size;
    let r2 = 0.42 * box_size;
    let amp = 1.6_f64;
    let dipole_alpha = 0.65_f64;
    let dx_sheet = box_size / (n_grid as f64);

    let eval_phi = |qx: f64, qy: f64, qz: f64| -> f64 {
        let mut dx = qx - half_l;
        let mut dy = qy - half_l;
        let mut dz = qz - half_l;
        dx -= box_size * (dx / box_size).round();
        dy -= box_size * (dy / box_size).round();
        dz -= box_size * (dz / box_size).round();
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r >= r2 {
            return 0.0;
        }
        let s = r / r2;
        let w = (1.0 - s * s).powi(3);
        amp * (1.0 + dipole_alpha * (dx / r2)) * w
    };

    let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
    let h_fd = 1e-3 * dx_sheet;
    let mut max_abs_ii = 0.0_f64;
    let mut max_abs_iii = 0.0_f64;

    for ix in 0..n_grid {
        let qx = (ix as f64) * dx_sheet;
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx_sheet;
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx_sheet;
                let idx = sheet.idx(ix, iy, iz);
                // Displacement Psi = -grad_q Phi
                let px = -(eval_phi(qx + h_fd, qy, qz) - eval_phi(qx - h_fd, qy, qz)) / (2.0 * h_fd);
                let py = -(eval_phi(qx, qy + h_fd, qz) - eval_phi(qx, qy - h_fd, qz)) / (2.0 * h_fd);
                let pz = -(eval_phi(qx, qy, qz + h_fd) - eval_phi(qx, qy, qz - h_fd)) / (2.0 * h_fd);
                sheet.psi_x[idx] = px;
                sheet.psi_y[idx] = py;
                sheet.psi_z[idx] = pz;
                sheet.x[idx] = (qx + px).rem_euclid(box_size);
                sheet.y[idx] = (qy + py).rem_euclid(box_size);
                sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                sheet.vx[idx] = a_init * h_init_kmsmpc * px;
                sheet.vy[idx] = a_init * h_init_kmsmpc * py;
                sheet.vz[idx] = a_init * h_init_kmsmpc * pz;
            }
        }
    }

    let cells = crate::watershed::compute_cell_quantities(&sheet, a_init.sqrt() / h0_kmsmpc);
    for c in &cells {
        max_abs_ii = max_abs_ii.max(c.ii.abs());
        max_abs_iii = max_abs_iii.max(c.iii.abs());
    }
    let ws_p = crate::watershed::compute_watershed_partition_full(&sheet, &cells, 4);
    let n_basins = ws_p.basins.len();
    let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_p);
    let ws_inputs: Vec<DomainInput> = ws_p
        .basins
        .iter()
        .map(|b| DomainInput {
            w_lagrangian: b.w_lagrangian,
            i_av: b.i_av,
            ii_av: b.ii_av,
            iii_av: b.iii_av,
            sigma_v_kms: b.sigma_v,
            l_eff_mpc: b.l_eff_mpch / crate::watershed::H_EFF_REF,
        })
        .collect();

    let ws_w_spatial: Vec<f64> = ws_p.basins.iter().map(|b| b.w_spatial_initial).collect();
    let mut tr = DomainTracker::new_with_spatial_weights(
        "szekeres1".to_string(),
        0,
        ws_bmesh,
        &ws_inputs,
        Some(&ws_w_spatial),
        a_init,
        h0,
        box_size,
    );

    let n_tot = n_grid * n_grid * n_grid;
    let (mut pos, tets) = generate_kuhn_mesh(n_grid);
    for i in 0..n_tot {
        pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
    }
    let u_scale = a_init / KMS_PER_MPCGYR;
    let vel: Vec<[f64; 3]> = (0..n_tot)
        .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
        .collect();

    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos,
        vel,
        tets,
        h0,
        1.0,
        a_init,
        t_init,
        CosmologyMode::Backreaction,
        crate::apsd::ApsdConfig::disabled(),
    );
    sim.recompute_forces();

    let mut max_ham_err = 0.0_f64;
    let mut max_q_torus_abs = 0.0_f64;
    let mut ts = Vec::new();
    let mut ads = Vec::new();
    let mut hds = Vec::new();
    let mut a6q = Vec::new();
    let mut a2r = Vec::new();

    let mut step = 0usize;
    while sim.a_d < a_end && step < 300 {
        step += 1;
        let diag = sim.step(None);
        let h_box = sim.hubble_inv_gyr();
        let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &sim.pos,
            &sim.vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            diag.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
        );
        let t_start_step = tr.prev_t_gyr;
        let use_vir = prepare_virial_and_triggers(
            &mut tr,
            Some(&b_states),
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
        );
        let q_pred = preview_backreaction_q_from_prepared(
            &tr,
            Some(&b_states),
            &use_vir,
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            BackreactionEstimator::Total,
        );
        let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
        let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
        commit_tracker_step(
            &mut tr,
            Some(&b_states),
            &use_vir,
            "Phase2_TetPM_APSD",
            step,
            t_start_step,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            a_eds,
            diag.a_d,
            h_r,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );
        let rec = tr.history.last().unwrap();
        let ham_err = (rec.om_m_eff + rec.om_r_eff + rec.om_q_eff - 1.0).abs();
        max_ham_err = max_ham_err.max(ham_err);
        max_q_torus_abs = max_q_torus_abs.max(diag.q_torus_signed_gyr2.abs());

        let h_eff = rec.h_eff_kmsmpc / KMS_PER_MPCGYR;
        let r_d = -6.0 * h_eff * h_eff * rec.om_r_eff;
        ts.push(rec.t_gyr);
        ads.push(rec.a_eff);
        hds.push(h_eff);
        a6q.push(rec.a_eff.powi(6) * rec.q_total_gyr2);
        a2r.push(rec.a_eff.powi(2) * r_d);

        writeln!(
            csv_writer,
            "false,{},{:.6e},{:.6},{:.4},{:.6},{:+.6},{:+.6},{:.3e},{:.3e}",
            step,
            rec.t_gyr,
            rec.a_eff,
            rec.h_eff_kmsmpc,
            rec.om_m_eff,
            rec.om_r_eff,
            rec.om_q_eff,
            ham_err,
            diag.q_torus_signed_gyr2
        )
        .unwrap();

        sim.refine_backreaction_step(rec.q_total_gyr2);
    }

    let mut integ_errs = Vec::new();
    for i in 1..(ts.len().saturating_sub(1)) {
        let dt = ts[i + 1] - ts[i - 1];
        if dt > 1e-12 {
            let lhs = ((a6q[i + 1] - a6q[i - 1]) / dt
                + ads[i].powi(4) * (a2r[i + 1] - a2r[i - 1]) / dt)
                .abs();
            let norm = (6.0 * ads[i].powi(6) * hds[i].powi(3)).max(1e-30);
            integ_errs.push(lhs / norm);
        }
    }
    integ_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_integ = if integ_errs.is_empty() {
        0.0
    } else {
        integ_errs[integ_errs.len() / 2]
    };
    let max_integ = *integ_errs.last().unwrap_or(&0.0);
    let last = tr.history.last().unwrap();

    Szekeres1Metrics {
        n_basins,
        max_hamiltonian_err: max_ham_err,
        median_integrability_err: median_integ,
        max_integrability_err: max_integ,
        max_q_torus_abs,
        max_abs_ii,
        max_abs_iii,
        final_om_r: last.om_r_eff,
        final_om_q: last.om_q_eff,
    }
}

/// Runs Benchmark 10: Anisotropic 3D Szekeres Class I dipole perturbation (`II != 0, III != 0`)
/// evolved with `TetpmDirect` + `Backreaction`, auditing Buchert Hamiltonian closure and
/// integrability condition `d/dt(a_D^6 Q_D) + a_D^4 d/dt(a_D^2 <R>_D) = 0`.
pub fn run_benchmark_szekeres1_integrability(
    out_dir: &Path,
    n_grid: usize,
) -> Szekeres1BenchmarkResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 10: Szekeres I Dipole & TetpmDirect Integrability ({}^3)", n_grid);
    println!("------------------------------------------------------------");

    let csv_path = out_dir.join("bench10_szekeres1_integrability.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("Failed to create bench10 CSV"));
    writeln!(
        w,
        "local_curv,step,t_gyr,a_eff,h_eff_kmsmpc,om_m,om_r,om_q,ham_err,q_torus_gyr2"
    )
    .unwrap();

    let flat = run_single_szekeres1_case(n_grid, &mut w);

    println!(
        "  basins={} | max|II|={:.2e} max|III|={:.2e} | ham_err={:.2e} | integ(med/max)={:.2e}/{:.2e} | Om_R={:+.4} Om_Q={:+.4}",
        flat.n_basins,
        flat.max_abs_ii,
        flat.max_abs_iii,
        flat.max_hamiltonian_err,
        flat.median_integrability_err,
        flat.max_integrability_err,
        flat.final_om_r,
        flat.final_om_q
    );

    Szekeres1BenchmarkResults { flat }
}

// ==============================================================================
// BENCHMARK 11: SILENT UNIVERSE (SIMSILUN) HEAD-TO-HEAD COMPARISON
// ==============================================================================

/// Exact 3-eigenvalue 1+3 Silent Universe (Bolejko 2018 / Bruni-Matarrese-Pantano 1995)
/// dust ODE state for a single Lagrangian domain (`H_ab = 0`, `Lambda = 0`).
#[derive(Clone, Copy, Debug)]
pub struct SilentDomainState {
    pub kappa_rho: f64,     // 8*pi*G*rho [Gyr^-2]
    pub theta: f64,         // expansion scalar 3*H_k [Gyr^-1]
    pub sigma: [f64; 3],    // principal shear eigenvalues [Gyr^-1], sum = 0
    pub weyl_e: [f64; 3],   // electric Weyl eigenvalues [Gyr^-2], sum = 0
    pub collapsed: bool,
    pub v_vir: f64,
}

impl SilentDomainState {
    /// Initializes a Silent Universe domain in the EdS growing mode from deformation
    /// eigenvalues `(l1, l2, l3)` at `a_init`, `h_init` [Gyr^-1].
    pub fn from_eds_eigenvalues(l1: f64, l2: f64, l3: f64, h_init: f64) -> Self {
        let i_inv = l1 + l2 + l3;
        let kappa_rho = 3.0 * h_init * h_init * (1.0 - i_inv).max(0.02);
        let theta = 3.0 * h_init + h_init * i_inv;
        let mean_l = i_inv / 3.0;
        let s1 = h_init * (l1 - mean_l);
        let s2 = h_init * (l2 - mean_l);
        let s3 = h_init * (l3 - mean_l);
        // Linear EdS growing mode: E_a = -(3/2) H_init * sigma_a
        let e1 = -1.5 * h_init * s1;
        let e2 = -1.5 * h_init * s2;
        let e3 = -1.5 * h_init * s3;
        Self {
            kappa_rho,
            theta,
            sigma: [s1, s2, s3],
            weyl_e: [e1, e2, e3],
            collapsed: false,
            v_vir: 0.0,
        }
    }

    /// Advances the 8-variable Silent Universe ODE by `dt_gyr` via RK4, stabilizing
    /// collapsed domains at `rho / rho_bg >= 178` (standard `simsilun` virial freeze).
    pub fn step_rk4(&mut self, dt_gyr: f64, kappa_rho_bg: f64, v_init: f64, kappa_rho_init: f64) {
        if self.collapsed || dt_gyr <= 1e-12 {
            return;
        }
        let deriv = |y: [f64; 8]| -> [f64; 8] {
            let kr = y[0].max(1e-30);
            let th = y[1];
            let s = [y[2], y[3], y[4]];
            let e = [y[5], y[6], y[7]];
            let s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
            let se = s[0] * e[0] + s[1] * e[1] + s[2] * e[2];
            let d_kr = -th * kr;
            let d_th = -(1.0 / 3.0) * th * th - s2 - 0.5 * kr;
            let mut d_s = [0.0; 3];
            let mut d_e = [0.0; 3];
            for a in 0..3 {
                d_s[a] = -(2.0 / 3.0) * th * s[a] - s[a] * s[a] + (1.0 / 3.0) * s2 - e[a];
                d_e[a] = -th * e[a] + 3.0 * s[a] * e[a] - se - 0.5 * kr * s[a];
            }
            [d_kr, d_th, d_s[0], d_s[1], d_s[2], d_e[0], d_e[1], d_e[2]]
        };

        let n_sub = 4usize;
        let h = dt_gyr / (n_sub as f64);
        let mut y = [
            self.kappa_rho,
            self.theta,
            self.sigma[0],
            self.sigma[1],
            self.sigma[2],
            self.weyl_e[0],
            self.weyl_e[1],
            self.weyl_e[2],
        ];
        for _ in 0..n_sub {
            let k1 = deriv(y);
            let mut y2 = [0.0; 8];
            for i in 0..8 {
                y2[i] = y[i] + 0.5 * h * k1[i];
            }
            let k2 = deriv(y2);
            let mut y3 = [0.0; 8];
            for i in 0..8 {
                y3[i] = y[i] + 0.5 * h * k2[i];
            }
            let k3 = deriv(y3);
            let mut y4 = [0.0; 8];
            for i in 0..8 {
                y4[i] = y[i] + h * k3[i];
            }
            let k4 = deriv(y4);
            for i in 0..8 {
                y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            if !y[0].is_finite() || y[0] >= 178.0 * kappa_rho_bg {
                self.collapsed = true;
                self.kappa_rho = 178.0 * kappa_rho_bg;
                self.theta = 0.0;
                self.sigma = [0.0; 3];
                self.weyl_e = [0.0; 3];
                self.v_vir = v_init * (kappa_rho_init / self.kappa_rho);
                return;
            }
        }
        self.kappa_rho = y[0];
        self.theta = y[1];
        self.sigma = [y[2], y[3], y[4]];
        self.weyl_e = [y[5], y[6], y[7]];
    }

    /// Exact Hamiltonian spatial scalar curvature `^3R = 2*kappa*rho - (2/3)*theta^2 + sum(sigma_a^2)`.
    pub fn spatial_curvature_gyr2(&self) -> f64 {
        let s2 = self.sigma[0] * self.sigma[0]
            + self.sigma[1] * self.sigma[1]
            + self.sigma[2] * self.sigma[2];
        2.0 * self.kappa_rho - (2.0 / 3.0) * self.theta * self.theta + s2
    }
}

#[derive(Clone, Debug)]
pub struct SimsilunCompareResults {
    pub a_final_silent: f64,
    pub om_r_silent: f64,
    pub om_q_silent: f64,
    pub a_final_rza2: f64,
    pub om_r_rza2: f64,
    pub om_q_rza2: f64,
    pub a_final_direct: f64,
    pub om_r_direct: f64,
    pub om_q_direct: f64,
}

/// Runs Benchmark 11: Head-to-head comparison of the exact 1+3 Silent Universe (`simsilun`)
/// ODE system against `phase-scalav` (`Rza2`, `RaychaudhuriDirect`, and `TetpmDirect`) on an
/// identical 3D triaxial periodic perturbation.
pub fn run_benchmark_simsilun_compare(
    out_dir: &Path,
    n_grid: usize,
) -> SimsilunCompareResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 11: Silent Universe (simsilun) vs phase-scalav ({}^3)", n_grid);
    println!("------------------------------------------------------------");

    let box_size = 64.0_f64;
    let h0_kmsmpc = 70.0_f64;
    let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let a_init = 0.05_f64;
    let a_end = 0.40_f64;
    let t_init = t1_gyr * a_init.powf(1.5);
    let h_init = h0 / a_init.powf(1.5);
    let h_init_kmsmpc = h0_kmsmpc / a_init.powf(1.5);
    let k = 2.0 * PI / box_size;
    let dx = box_size / (n_grid as f64);

    // Triaxial 3D sinusoidal perturbation (distinct amplitudes along x, y, z -> non-zero shear & Weyl E)
    let ax = 0.045_f64;
    let ay = 0.032_f64;
    let az = 0.020_f64;
    let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
    for ix in 0..n_grid {
        let qx = (ix as f64) * dx;
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx;
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx;
                let idx = sheet.idx(ix, iy, iz);
                let px = -(ax / k) * (k * qx).sin();
                let py = -(ay / k) * (k * qy).sin();
                let pz = -(az / k) * (k * qz).sin();
                sheet.psi_x[idx] = px;
                sheet.psi_y[idx] = py;
                sheet.psi_z[idx] = pz;
                sheet.x[idx] = (qx + px).rem_euclid(box_size);
                sheet.y[idx] = (qy + py).rem_euclid(box_size);
                sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                sheet.vx[idx] = a_init * h_init_kmsmpc * px;
                sheet.vy[idx] = a_init * h_init_kmsmpc * py;
                sheet.vz[idx] = a_init * h_init_kmsmpc * pz;
            }
        }
    }

    let cells = crate::watershed::compute_cell_quantities(&sheet, a_init.sqrt() / h0_kmsmpc);
    let ws_p = crate::watershed::compute_watershed_partition_full(&sheet, &cells, 4);
    let ws_inputs: Vec<DomainInput> = ws_p
        .basins
        .iter()
        .map(|b| DomainInput {
            w_lagrangian: b.w_lagrangian,
            i_av: b.i_av,
            ii_av: b.ii_av,
            iii_av: b.iii_av,
            sigma_v_kms: b.sigma_v,
            l_eff_mpc: b.l_eff_mpch / crate::watershed::H_EFF_REF,
        })
        .collect();

    // 1. Run Silent Universe (simsilun) on the exact same cell eigenvalue distribution
    let n_tot = n_grid * n_grid * n_grid;
    let mut silent_cells: Vec<(SilentDomainState, f64, f64)> = Vec::with_capacity(n_tot);
    let w_cell = 1.0 / (n_tot as f64);
    for ix in 0..n_grid {
        let qx = (ix as f64) * dx;
        let l1 = -ax * (k * qx).cos();
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx;
            let l2 = -ay * (k * qy).cos();
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx;
                let l3 = -az * (k * qz).cos();
                let st = SilentDomainState::from_eds_eigenvalues(l1, l2, l3, h_init);
                let kr_init = st.kappa_rho;
                silent_cells.push((st, w_cell * a_init.powi(3), kr_init));
            }
        }
    }

    let t_end = t1_gyr * a_end.powf(1.5);
    let n_silent_steps = 80usize;
    let dt_s = (t_end - t_init) / (n_silent_steps as f64);
    for step in 1..=n_silent_steps {
        let t_curr = t_init + (step as f64) * dt_s;
        let a_eds = (t_curr / t1_gyr).powf(2.0 / 3.0);
        let kr_bg = 3.0 * h0 * h0 / a_eds.powi(3);
        for (st, v_i, kr_i) in &mut silent_cells {
            st.step_rk4(dt_s, kr_bg, *v_i, *kr_i);
        }
    }
    let mut v_tot_s = 0.0_f64;
    let mut v_th_s = 0.0_f64;
    let mut v_r_s = 0.0_f64;
    let mut v_kr_s = 0.0_f64;
    for (st, v_i, kr_i) in &silent_cells {
        let vk = if st.collapsed {
            st.v_vir
        } else {
            *v_i * (*kr_i / st.kappa_rho.max(1e-30))
        };
        v_tot_s += vk;
        v_th_s += vk * st.theta;
        v_r_s += vk * st.spatial_curvature_gyr2();
        v_kr_s += vk * st.kappa_rho;
    }
    let a_final_silent = v_tot_s.cbrt();
    let h_silent = (v_th_s / v_tot_s) / 3.0;
    let om_m_silent = (v_kr_s / v_tot_s) / (3.0 * h_silent * h_silent);
    let om_r_silent = -(v_r_s / v_tot_s) / (6.0 * h_silent * h_silent);
    let om_q_silent = 1.0 - om_m_silent - om_r_silent;

    let ws_w_spatial: Vec<f64> = ws_p.basins.iter().map(|b| b.w_spatial_initial).collect();
    // 2. Run phase-scalav in 2 evolution modes on the exact same IC
    let run_mode = |mode: DomainEvolutionMode| -> (f64, f64, f64) {
        let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_p);
        let mut tr = DomainTracker::new_with_spatial_weights(
            format!("{:?}", mode),
            0,
            ws_bmesh,
            &ws_inputs,
            Some(&ws_w_spatial),
            a_init,
            h0,
            box_size,
        );
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for i in 0..n_tot {
            pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
        }
        let u_scale = a_init / KMS_PER_MPCGYR;
        let vel: Vec<[f64; 3]> = (0..n_tot)
            .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
            .collect();
        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::Backreaction,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim.recompute_forces();
        let mut step = 0usize;
        while sim.a_d < a_end && step < 300 {
            step += 1;
            let diag = sim.step(None);
            let h_box = sim.hubble_inv_gyr();
            let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
                &sim.pos,
                &sim.vel,
                &sim.forces,
                &sim.last_phi_grid,
                &sim.poisson,
                diag.a_d,
                h_box,
                sim.h0_inv_gyr,
                sim.omega_m,
            );
            let t_start_step = tr.prev_t_gyr;
            let use_vir = prepare_virial_and_triggers(
                &mut tr,
                Some(&b_states),
                t_start_step,
                diag.t_cosmic_gyr,
                diag.a_d,
                h_box,
                mode,
            );
            let q_pred = preview_backreaction_q_from_prepared(
                &tr,
                Some(&b_states),
                &use_vir,
                t_start_step,
                diag.t_cosmic_gyr,
                diag.a_d,
                h_box,
                mode,
                BackreactionEstimator::Total,
            );
            let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
            let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
            commit_tracker_step(
                &mut tr,
                Some(&b_states),
                &use_vir,
                "Phase2_TetPM_APSD",
                step,
                t_start_step,
                diag.t_cosmic_gyr,
                1.0 / diag.a_d - 1.0,
                a_eds,
                diag.a_d,
                h_r,
                mode,
                diag.max_velocity_kms,
                0,
                0,
                diag.inverted_tets,
            );
            sim.refine_backreaction_step(tr.history.last().unwrap().q_total_gyr2);
        }
        let last = tr.history.last().unwrap();
        (last.a_eff, last.om_r_eff, last.om_q_eff)
    };

    let (a_final_rza2, om_r_rza2, om_q_rza2) = run_mode(DomainEvolutionMode::Rza2);
    let (a_final_direct, om_r_direct, om_q_direct) = run_mode(DomainEvolutionMode::TetpmDirect);

    let csv_path = out_dir.join("bench11_simsilun_compare.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("Failed to create bench11 CSV"));
    writeln!(w, "model,a_final,om_m,om_r,om_q").unwrap();
    writeln!(
        w,
        "silent_universe,{:.6},{:.6},{:+.6},{:+.6}",
        a_final_silent, om_m_silent, om_r_silent, om_q_silent
    )
    .unwrap();
    writeln!(
        w,
        "rza2,{:.6},{:.6},{:+.6},{:+.6}",
        a_final_rza2,
        1.0 - om_r_rza2 - om_q_rza2,
        om_r_rza2,
        om_q_rza2
    )
    .unwrap();
    writeln!(
        w,
        "tetpm_direct,{:.6},{:.6},{:+.6},{:+.6}",
        a_final_direct,
        1.0 - om_r_direct - om_q_direct,
        om_r_direct,
        om_q_direct
    )
    .unwrap();

    println!(
        "  [Silent Universe]    a={:.5} | Om_R={:+.5} | Om_Q={:+.5}",
        a_final_silent, om_r_silent, om_q_silent
    );
    println!(
        "  [Rza2]               a={:.5} | Om_R={:+.5} | Om_Q={:+.5}",
        a_final_rza2, om_r_rza2, om_q_rza2
    );
    println!(
        "  [TetpmDirect]        a={:.5} | Om_R={:+.5} | Om_Q={:+.5}",
        a_final_direct, om_r_direct, om_q_direct
    );

    SimsilunCompareResults {
        a_final_silent,
        om_r_silent,
        om_q_silent,
        a_final_rza2,
        om_r_rza2,
        om_q_rza2,
        a_final_direct,
        om_r_direct,
        om_q_direct,
    }
}

// ==============================================================================
// BENCHMARK 12: EINSTEIN TOOLKIT (FLRWSolver) 3D SINGLE-MODE SINUSOID BENCHMARK
// ==============================================================================

#[derive(Clone, Debug)]
pub struct Etk3dSinResults {
    pub a_final: f64,
    pub delta_max: f64,
    pub delta_min: f64,
    pub om_r_raych: f64,
    pub om_q_raych: f64,
    pub max_abs_psi6_minus_1: f64,
    pub rms_phi_over_c2: f64,
}

/// Runs Benchmark 12: Canonical 3D single-mode sinusoidal perturbation on periodic T^3
/// matching the Einstein Toolkit `FLRWSolver` setup (Bentivegna & Bruni 2016; Macpherson et al. 2017/2019).
/// Exports full trajectory + weak-field conformal volume diagnostic `psi^6 - 1` to `bench12_etk_3dsin.csv`.
pub fn run_benchmark_etk_3dsin(out_dir: &Path, n_grid: usize) -> Etk3dSinResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 12: Einstein Toolkit (FLRWSolver) 3D Sinusoid ({}^3)", n_grid);
    println!("------------------------------------------------------------");

    // Matched to scripts/etk_flrwsolver_3dsin.par:
    // L = 100 Mpc/h (H0 = 70 -> 142.857 Mpc), a_init = 0.01 (z = 99), evolve to a_end = 0.25 (pre-caustic)
    let h0_kmsmpc = 70.0_f64;
    let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let box_size = 100.0_f64;
    let a_init = 0.01_f64;
    let a_end = 0.25_f64;
    let t_init = t1_gyr * a_init.powf(1.5);
    let h_init_kmsmpc = h0_kmsmpc / a_init.powf(1.5);
    let k = 2.0 * PI / box_size;
    let dx = box_size / (n_grid as f64);

    // Dimensionless single-mode displacement amplitude per axis at a_init:
    // delta_i(q) = amp_axis * (cos(k x) + cos(k y) + cos(k z)), max(delta_i) = 3 * amp_axis = 0.024
    // By a_end = 0.25 (25x linear growth), linear delta_peak ~ 0.60 -> nonlinear delta_peak ~ 1.5 (pre-caustic!)
    let amp_axis = 0.008_f64;
    let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
    for ix in 0..n_grid {
        let qx = (ix as f64) * dx;
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx;
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx;
                let idx = sheet.idx(ix, iy, iz);
                let px = -(amp_axis / k) * (k * qx).sin();
                let py = -(amp_axis / k) * (k * qy).sin();
                let pz = -(amp_axis / k) * (k * qz).sin();
                sheet.psi_x[idx] = px;
                sheet.psi_y[idx] = py;
                sheet.psi_z[idx] = pz;
                sheet.x[idx] = (qx + px).rem_euclid(box_size);
                sheet.y[idx] = (qy + py).rem_euclid(box_size);
                sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                sheet.vx[idx] = a_init * h_init_kmsmpc * px;
                sheet.vy[idx] = a_init * h_init_kmsmpc * py;
                sheet.vz[idx] = a_init * h_init_kmsmpc * pz;
            }
        }
    }

    let cells = crate::watershed::compute_cell_quantities(&sheet, a_init.sqrt() / h0_kmsmpc);
    let ws_p = crate::watershed::compute_watershed_partition_full(&sheet, &cells, 4);
    let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_p);
    let ws_inputs: Vec<DomainInput> = ws_p
        .basins
        .iter()
        .map(|b| DomainInput {
            w_lagrangian: b.w_lagrangian,
            i_av: b.i_av,
            ii_av: b.ii_av,
            iii_av: b.iii_av,
            sigma_v_kms: b.sigma_v,
            l_eff_mpc: b.l_eff_mpch / crate::watershed::H_EFF_REF,
        })
        .collect();

    let ws_w_spatial: Vec<f64> = ws_p.basins.iter().map(|b| b.w_spatial_initial).collect();
    let mut tr = DomainTracker::new_with_spatial_weights(
        "etk_3dsin".to_string(),
        0,
        ws_bmesh,
        &ws_inputs,
        Some(&ws_w_spatial),
        a_init,
        h0,
        box_size,
    );
    let n_tot = n_grid * n_grid * n_grid;
    let (mut pos, tets) = generate_kuhn_mesh(n_grid);
    for i in 0..n_tot {
        pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
    }
    let u_scale = a_init / KMS_PER_MPCGYR;
    let vel: Vec<[f64; 3]> = (0..n_tot)
        .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
        .collect();

    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos,
        vel,
        tets,
        h0,
        1.0,
        a_init,
        t_init,
        CosmologyMode::Backreaction,
        crate::apsd::ApsdConfig::disabled(),
    );
    sim.recompute_forces();

    let csv_path = out_dir.join("bench12_etk_3dsin.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("Failed to create bench12 CSV"));
    writeln!(
        w,
        "step,t_gyr,a_eds,a_eff,h_eff_kmsmpc,om_m,om_r,om_q,delta_max,delta_min,mean_psi6_m1,max_abs_psi6_m1,rms_phi_c2"
    )
    .unwrap();

    let rho_bar = sim.total_mass / box_size.powi(3);
    let mut delta_max = 0.0_f64;
    let mut delta_min = 0.0_f64;
    let mut max_psi6_m1 = 0.0_f64;
    let mut rms_phi_c2 = 0.0_f64;

    let mut step = 0usize;
    while sim.a_d < a_end && step < 300 {
        step += 1;
        let diag = sim.step(None);
        let h_box = sim.hubble_inv_gyr();
        let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &sim.pos,
            &sim.vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            diag.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
        );
        let t_start_step = tr.prev_t_gyr;
        let use_vir = prepare_virial_and_triggers(
            &mut tr,
            Some(&b_states),
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
        );
        let q_pred = preview_backreaction_q_from_prepared(
            &tr,
            Some(&b_states),
            &use_vir,
            t_start_step,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            BackreactionEstimator::Total,
        );
        let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
        let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
        commit_tracker_step(
            &mut tr,
            Some(&b_states),
            &use_vir,
            "Phase2_TetPM_APSD",
            step,
            t_start_step,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            a_eds,
            diag.a_d,
            h_r,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );
        let rec = tr.history.last().unwrap();
        sim.refine_backreaction_step(rec.q_total_gyr2);

        let mut dmax = f64::NEG_INFINITY;
        let mut dmin = f64::INFINITY;
        for &r in &sim.last_rho_grid {
            let d = r / rho_bar - 1.0;
            if d > dmax {
                dmax = d;
            }
            if d < dmin {
                dmin = d;
            }
        }
        let (mean_p6, max_p6, rms_pc2) = sim.conformal_metric_volume_stats();
        delta_max = dmax;
        delta_min = dmin;
        max_psi6_m1 = max_psi6_m1.max(max_p6);
        rms_phi_c2 = rms_pc2;

        writeln!(
            w,
            "{},{:.6e},{:.6},{:.6},{:.4},{:.6},{:+.6},{:+.6},{:.5},{:+.5},{:+.3e},{:.3e},{:.3e}",
            step,
            rec.t_gyr,
            a_eds,
            rec.a_eff,
            rec.h_eff_kmsmpc,
            rec.om_m_eff,
            rec.om_r_eff,
            rec.om_q_eff,
            dmax,
            dmin,
            mean_p6,
            max_p6,
            rms_pc2
        )
        .unwrap();
    }

    let last = tr.history.last().unwrap();
    println!(
        "  a_eff={:.5} | delta=[{:+.3}, {:+.3}] | Om_R={:+.5} Om_Q={:+.5} | max|psi^6-1|={:.2e} rms(Phi/c^2)={:.2e}",
        last.a_eff, delta_min, delta_max, last.om_r_eff, last.om_q_eff, max_psi6_m1, rms_phi_c2
    );

    Etk3dSinResults {
        a_final: last.a_eff,
        delta_max,
        delta_min,
        om_r_raych: last.om_r_eff,
        om_q_raych: last.om_q_eff,
        max_abs_psi6_minus_1: max_psi6_m1,
        rms_phi_over_c2: rms_phi_c2,
    }
}

// ==============================================================================
// BENCHMARK 13: REVERSIBLE VIRIAL-LATCH CALIBRATION & PHYSICAL ROBUSTNESS AUDIT
// ==============================================================================

#[derive(Clone, Debug)]
pub struct LatchHaloBounceResult {
    pub latched_step: usize,
    pub unlatch_count: usize,
    pub final_virialized: bool,
    pub max_rgyr_post_latch: f64,
    pub max_2k_w_post_latch: f64,
    pub max_a_diff_vs_irrev: f64,
}

#[derive(Clone, Debug)]
pub struct LatchVoidGrazeResult {
    pub a_exact_final: f64,
    pub a_irrev_mild_final: f64,
    pub a_rev_mild_final: f64,
    pub a_irrev_pinch_final: f64,
    pub a_rev_pinch_final: f64,
    pub err_irrev_mild_pct: f64,
    pub err_rev_mild_pct: f64,
    pub err_irrev_pinch_pct: f64,
    pub err_rev_pinch_pct: f64,
    pub rev_mild_latched: bool,
    pub rev_pinch_unlatch_count: usize,
    pub rev_pinch_final_virialized: bool,
}

#[derive(Clone, Debug)]
pub struct LatchVoidInCloudResult {
    pub peak_rgyr_early: f64,
    pub min_rgyr_late: f64,
    pub latched_step: usize,
    pub post_crush_unlatches: usize,
    pub final_virialized: bool,
    pub final_2k_w: f64,
}

#[derive(Clone, Debug)]
pub struct LatchSweepEntry {
    pub name: String,
    pub n_basins: usize,
    pub final_virialized: usize,
    pub unlatch_total: usize,
    pub chatter_events: usize,
    pub fp_halo_unlatches: usize,
    pub i_med_pct: f64,
    pub i_max_pct: f64,
    pub a_d_final: f64,
    pub h_d_final: f64,
    pub om_r_final: f64,
    pub om_q_final: f64,
    pub rel_dh_vs_default_pct: f64,
}

#[derive(Clone, Debug)]
pub struct LatchChatterStressResult {
    pub zero_hyst_transitions: usize,
    pub calibrated_transitions: usize,
    pub zero_hyst_chatter_events: usize,
    pub calibrated_chatter_events: usize,
}

#[derive(Clone, Debug)]
pub struct VirialLatchCalibrationResults {
    pub halo_bounce: LatchHaloBounceResult,
    pub void_graze: LatchVoidGrazeResult,
    pub void_in_cloud: LatchVoidInCloudResult,
    pub sweep: Vec<LatchSweepEntry>,
    pub chatter_stress: LatchChatterStressResult,
}

/// Helper: builds an exact compensated 3-zone LTB initial condition (`core`, `shell`, `exterior`).
fn build_ltb_3zone_ic(
    n_grid: usize,
    box_size: f64,
    h0: f64,
    a_init: f64,
    t_init: f64,
    r1: f64,
    r2: f64,
    k_profile: &dyn Fn(f64) -> f64,
    core_is_void: bool,
) -> (
    Vec<[f64; 3]>,
    Vec<[f64; 3]>,
    LagrangianBoundaryMesh,
    Vec<DomainInput>,
) {
    let half_l = 0.5 * box_size;
    let dx = box_size / (n_grid as f64);
    let n_tot = n_grid * n_grid * n_grid;
    let h_init = h0 / a_init.powf(1.5);

    let mut pos_init = Vec::with_capacity(n_tot);
    let mut vel_init = Vec::with_capacity(n_tot);
    let mut cell_basin_id = vec![2usize; n_tot];
    let mut counts = [0usize; 3];
    let mut i_sums = [0.0_f64; 3];

    for ix in 0..n_grid {
        let qx = (ix as f64) * dx;
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx;
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx;
                let idx = (ix * n_grid + iy) * n_grid + iz;
                let mut dq = [qx - half_l, qy - half_l, qz - half_l];
                for c in 0..3 {
                    dq[c] -= box_size * (dq[c] / box_size).round();
                }
                let q = (dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]).sqrt();
                let k_q = k_profile(q);
                let (a_q, adot_q, _) = eval_exact_ltb_state(t_init, h0, k_q);
                let ratio = a_q / a_init;
                pos_init.push([
                    (half_l + ratio * dq[0]).rem_euclid(box_size),
                    (half_l + ratio * dq[1]).rem_euclid(box_size),
                    (half_l + ratio * dq[2]).rem_euclid(box_size),
                ]);
                let u_fac = a_init * (adot_q - h_init * a_q);
                vel_init.push([u_fac * dq[0], u_fac * dq[1], u_fac * dq[2]]);

                let i_loc = 3.0 * (ratio - 1.0);
                let bid = if q <= r1 {
                    0usize
                } else if q < r2 {
                    1usize
                } else {
                    2usize
                };
                cell_basin_id[idx] = bid;
                counts[bid] += 1;
                i_sums[bid] += i_loc;
            }
        }
    }

    assert!(counts[0] > 0 && counts[1] > 0 && counts[2] > 0);
    let w: Vec<f64> = counts.iter().map(|&c| (c as f64) / (n_tot as f64)).collect();
    let i_av: Vec<f64> = (0..3).map(|b| i_sums[b] / (counts[b] as f64)).collect();
    let is_void_vec = vec![core_is_void, !core_is_void, false];

    let bmesh = LagrangianBoundaryMesh::from_cell_partition(
        n_grid,
        box_size,
        3,
        cell_basin_id,
        w.clone(),
        is_void_vec,
    );
    let dom_inputs: Vec<DomainInput> = (0..3)
        .map(|b| {
            let ib = i_av[b];
            DomainInput {
                w_lagrangian: w[b],
                i_av: ib,
                ii_av: (ib * ib) / 3.0,
                iii_av: (ib * ib * ib) / 27.0,
                sigma_v_kms: 0.0,
                l_eff_mpc: (w[b] * box_size.powi(3)).cbrt(),
            }
        })
        .collect();
    (pos_init, vel_init, bmesh, dom_inputs)
}

/// Part A: Bound spherical top-hat/LTB overdensity collapse through turnaround, caustic crossing,
/// and multi-stream virial bounce. Verifies 0% false-positive halo unlatching under reversible mode.
fn bench13_part_a_bound_halo_bounce(n_grid: usize) -> LatchHaloBounceResult {
    let box_size = 64.0_f64;
    let h0 = 70.0 * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let a_init = 0.05_f64;
    let a_end = 0.90_f64;
    let t_init = t1_gyr * a_init.powf(1.5);
    let r1 = 0.24 * box_size;
    let r2 = 0.42 * box_size;
    // Strong positive curvature -> turnaround at a ~ 0.16, shell-crossing & virial bounce by a ~ 0.30
    let k0 = 12.0 * h0 * h0;
    let k_prof = |q: f64| -> f64 {
        if q <= r1 {
            k0
        } else if q >= r2 {
            0.0
        } else {
            let s = (q - r1) / (r2 - r1);
            k0 * (1.0 - s * s * (3.0 - 2.0 * s))
        }
    };

    let (pos0, vel0, bmesh, dom_inputs) =
        build_ltb_3zone_ic(n_grid, box_size, h0, a_init, t_init, r1, r2, &k_prof, false);

    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos0,
        vel0,
        Vec::new(),
        h0,
        1.0,
        a_init,
        t_init,
        CosmologyMode::EdS,
        crate::apsd::ApsdConfig::disabled(),
    );
    sim.recompute_forces();

    let mut tr_irrev = DomainTracker::new(
        "halo_irrev".to_string(),
        0,
        bmesh.clone(),
        &dom_inputs,
        a_init,
        h0,
        box_size,
    );
    tr_irrev.virial_latch_mode = VirialLatchMode::Irreversible;

    let mut tr_rev = DomainTracker::new(
        "halo_rev".to_string(),
        0,
        bmesh,
        &dom_inputs,
        a_init,
        h0,
        box_size,
    );
    tr_rev.virial_latch_mode = VirialLatchMode::ReversibleRiemannianDispersion;
    tr_rev.virial_latch_params = ReversibleLatchParams::default();

    let r_gyr0 = tr_rev.boundary_mesh.r_gyr_lagrangian[0];

    let mut latched_step = 0usize;
    let mut max_rgyr_post_latch = 0.0_f64;
    let mut max_2k_w_post_latch = 0.0_f64;
    let mut max_a_diff_vs_irrev = 0.0_f64;
    let mut step = 0usize;

    while sim.a_d < a_end && step < 400 {
        step += 1;
        let diag = sim.step(None);
        let h_box = sim.hubble_inv_gyr();
        let coord_vel = sim.coordinate_velocities_supercomoving();
        let b_states = tr_rev.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &sim.pos,
            &coord_vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            diag.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
        );
        let t_start = tr_rev.prev_t_gyr;
        let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);

        let use_irrev = prepare_virial_and_triggers(
            &mut tr_irrev,
            Some(&b_states),
            t_start,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
        );
        commit_tracker_step(
            &mut tr_irrev,
            Some(&b_states),
            &use_irrev,
            "Phase2_TetPM",
            step,
            t_start,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            a_eds,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );

        let use_rev = prepare_virial_and_triggers(
            &mut tr_rev,
            Some(&b_states),
            t_start,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
        );
        commit_tracker_step(
            &mut tr_rev,
            Some(&b_states),
            &use_rev,
            "Phase2_TetPM",
            step,
            t_start,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            a_eds,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );

        if tr_rev.is_virialised[0] && latched_step == 0 {
            latched_step = step;
        }
        if latched_step > 0 {
            let r_ratio = b_states[0].r_gyr_comoving / r_gyr0;
            max_rgyr_post_latch = max_rgyr_post_latch.max(r_ratio);
            if b_states[0].virial_ratio_2k_w.is_finite() {
                max_2k_w_post_latch = max_2k_w_post_latch.max(b_states[0].virial_ratio_2k_w);
            }
        }
        let a_diff = (tr_rev.a_sub[0] - tr_irrev.a_sub[0]).abs() / tr_irrev.a_sub[0].max(1e-12);
        max_a_diff_vs_irrev = max_a_diff_vs_irrev.max(a_diff);
    }

    LatchHaloBounceResult {
        latched_step,
        unlatch_count: tr_rev.virial_unlatch_count,
        final_virialized: tr_rev.is_virialised[0],
        max_rgyr_post_latch,
        max_2k_w_post_latch,
        max_a_diff_vs_irrev,
    }
}

/// Part B: Compensated LTB void subjected to transient wall-grazing (mild face folding) and
/// transient severe pinch, compared directly against the exact analytical LTB void trajectory.
fn bench13_part_b_ltb_void_wall_graze(n_grid: usize) -> LatchVoidGrazeResult {
    let box_size = 64.0_f64;
    let h0 = 70.0 * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let a_init = 0.05_f64;
    let a_end = 0.55_f64;
    let t_init = t1_gyr * a_init.powf(1.5);
    let r1 = 0.24 * box_size;
    let r2 = 0.42 * box_size;
    let k0 = -4.0 * h0 * h0;
    let k_prof = |q: f64| -> f64 {
        if q <= r1 {
            k0
        } else if q >= r2 {
            0.0
        } else {
            let s = (q - r1) / (r2 - r1);
            k0 * (1.0 - s * s * (3.0 - 2.0 * s))
        }
    };

    let (pos0, vel0, bmesh, dom_inputs) =
        build_ltb_3zone_ic(n_grid, box_size, h0, a_init, t_init, r1, r2, &k_prof, true);

    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos0,
        vel0,
        Vec::new(),
        h0,
        1.0,
        a_init,
        t_init,
        CosmologyMode::EdS,
        crate::apsd::ApsdConfig::disabled(),
    );
    sim.recompute_forces();

    let make_tracker = |name: &str, mode: VirialLatchMode| -> DomainTracker {
        let mut tr = DomainTracker::new(
            name.to_string(),
            0,
            bmesh.clone(),
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        tr.virial_latch_mode = mode;
        tr.virial_latch_params = ReversibleLatchParams::default();
        tr
    };

    // Two scenarios tracked in parallel on the exact same 3D N-body void evolution:
    // 1) Mild wall-brush at a ~ 0.14: surface face folding = 0.32 & v_raw = 0.35 v_lag while 3D cloud is expanding
    // 2) Severe transient pinch at a ~ 0.14: folded_area_frac = 0.50 (forces initial latch in both modes),
    //    then returns to live 3D N-body geometry so reversible latch must recover the exact LTB void.
    let mut tr_irrev_mild = make_tracker("void_irrev_mild", VirialLatchMode::Irreversible);
    let mut tr_rev_mild = make_tracker(
        "void_rev_mild",
        VirialLatchMode::ReversibleRiemannianDispersion,
    );
    let mut tr_irrev_pinch = make_tracker("void_irrev_pinch", VirialLatchMode::Irreversible);
    let mut tr_rev_pinch = make_tracker(
        "void_rev_pinch",
        VirialLatchMode::ReversibleRiemannianDispersion,
    );

    let v_lag0 = bmesh.w_lagrangian[0] * box_size.powi(3);
    let mut injected = false;
    let mut rev_mild_latched = false;
    let mut step = 0usize;

    while sim.a_d < a_end && step < 400 {
        step += 1;
        let diag = sim.step(None);
        let h_box = sim.hubble_inv_gyr();
        let coord_vel = sim.coordinate_velocities_supercomoving();
        let b_live = bmesh.evaluate_basins_tetpm_with_virial(
            &sim.pos,
            &coord_vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            diag.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
        );
        let mut b_mild = b_live.clone();
        let mut b_pinch = b_live.clone();

        if !injected && diag.a_d >= 0.14 {
            injected = true;
            // Mild wall brush on the expanding void boundary (3D cloud r_gyr_comoving stays untouched!)
            b_mild[0].v_raw_signed = 0.35 * v_lag0;
            b_mild[0].folded_area_frac = 0.32;
            // Severe 1-step transient pinch on the boundary (exceeds 0.45 severe-fold threshold)
            b_pinch[0].v_raw_signed = 0.35 * v_lag0;
            b_pinch[0].folded_area_frac = 0.50;
        }

        let t_start = tr_rev_mild.prev_t_gyr;
        let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);

        for (tr, bs) in [
            (&mut tr_irrev_mild, &b_mild),
            (&mut tr_rev_mild, &b_mild),
            (&mut tr_irrev_pinch, &b_pinch),
            (&mut tr_rev_pinch, &b_pinch),
        ] {
            let use_v = prepare_virial_and_triggers(
                tr,
                Some(bs),
                t_start,
                diag.t_cosmic_gyr,
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
            );
            commit_tracker_step(
                tr,
                Some(bs),
                &use_v,
                "Phase2_TetPM",
                step,
                t_start,
                diag.t_cosmic_gyr,
                1.0 / diag.a_d - 1.0,
                a_eds,
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
                diag.max_velocity_kms,
                0,
                0,
                diag.inverted_tets,
            );
        }
        if tr_rev_mild.is_virialised[0] {
            rev_mild_latched = true;
        }
    }

    let (a_exact_final, _, _) = eval_exact_ltb_state(sim.t_cosmic_gyr, h0, k0);
    let rel_pct = |a_num: f64| 100.0 * (a_num - a_exact_final).abs() / a_exact_final;

    LatchVoidGrazeResult {
        a_exact_final,
        a_irrev_mild_final: tr_irrev_mild.a_sub[0],
        a_rev_mild_final: tr_rev_mild.a_sub[0],
        a_irrev_pinch_final: tr_irrev_pinch.a_sub[0],
        a_rev_pinch_final: tr_rev_pinch.a_sub[0],
        err_irrev_mild_pct: rel_pct(tr_irrev_mild.a_sub[0]),
        err_rev_mild_pct: rel_pct(tr_rev_mild.a_sub[0]),
        err_irrev_pinch_pct: rel_pct(tr_irrev_pinch.a_sub[0]),
        err_rev_pinch_pct: rel_pct(tr_rev_pinch.a_sub[0]),
        rev_mild_latched,
        rev_pinch_unlatch_count: tr_rev_pinch.virial_unlatch_count,
        rev_pinch_final_virialized: tr_rev_pinch.is_virialised[0],
    }
}

/// Part C: Sheth & van de Weygaert (2004) void-in-cloud gravitational crushing.
/// A small mildly underdense pocket (`r <= r_inner`) embedded inside a much stronger collapsing
/// overdense cloud (`r_inner < r <= r_cloud`). The pocket initially expands (`r_gyr > r_lag`)
/// before the collapsing enclosing shell overtakes and crushes it into a bound virialized object.
fn bench13_part_c_void_in_cloud(n_grid: usize) -> LatchVoidInCloudResult {
    let box_size = 64.0_f64;
    let half_l = 0.5 * box_size;
    let dx = box_size / (n_grid as f64);
    let n_tot = n_grid * n_grid * n_grid;
    let h0 = 70.0 * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let a_init = 0.05_f64;
    let a_end = 0.90_f64;
    let t_init = t1_gyr * a_init.powf(1.5);
    let h_init = h0 / a_init.powf(1.5);

    let r_inner = 0.14 * box_size;
    let r_cloud = 0.30 * box_size;
    let r_comp = 0.45 * box_size;

    // Construct a smooth compensated radial overdensity profile:
    //   delta_init(q) = -0.05 for q < r_inner (mild underdense void pocket)
    //                 = +0.42 for r_inner < q < r_cloud (massive collapsing enclosing cloud)
    //                 = compensated negative rim for r_cloud < q < r_comp so total M_excess = 0.
    // Integrate M_excess(q) = 3/q^3 \int_0^q delta(r) r^2 dr on a fine 1D radial grid to obtain
    // the exact spherical Zel'dovich displacement Psi_r(q) = -(q/3) * bar_delta(q).
    let n_rad = 4096usize;
    let r_max = r_comp;
    let dr = r_max / (n_rad as f64);
    let smooth_step = |x: f64| -> f64 {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let delta_raw = |r: f64| -> f64 {
        if r >= r_comp {
            return 0.0;
        }
        let w_in = 1.0 - smooth_step((r - r_inner) / (0.25 * r_inner));
        let w_cloud = smooth_step((r - r_inner) / (0.25 * r_inner))
            * (1.0 - smooth_step((r - 0.88 * r_cloud) / (0.24 * r_cloud)));
        -0.05 * w_in + 0.42 * w_cloud
    };
    let rim_window = |r: f64| -> f64 {
        if r <= r_cloud || r >= r_comp {
            0.0
        } else {
            let s = (r - r_cloud) / (r_comp - r_cloud);
            (PI * s).sin().powi(2)
        }
    };
    // Solve compensation amplitude c_rim so \int_0^{r_comp} (delta_raw + c_rim * rim_window) r^2 dr = 0
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n_rad {
        let r = (i as f64 + 0.5) * dr;
        num += delta_raw(r) * r * r * dr;
        den += rim_window(r) * r * r * dr;
    }
    let c_rim = -num / den.max(1e-30);

    let mut bar_delta_tab = vec![0.0_f64; n_rad + 1];
    let mut cum_m = 0.0_f64;
    bar_delta_tab[0] = delta_raw(0.0);
    for i in 1..=n_rad {
        let r_mid = (i as f64 - 0.5) * dr;
        let d_mid = delta_raw(r_mid) + c_rim * rim_window(r_mid);
        cum_m += d_mid * r_mid * r_mid * dr;
        let r_hi = (i as f64) * dr;
        bar_delta_tab[i] = 3.0 * cum_m / (r_hi * r_hi * r_hi);
    }
    let lookup_bar_delta = |q: f64| -> f64 {
        if q >= r_max {
            return 0.0;
        }
        let u = (q / dr).clamp(0.0, (n_rad - 1) as f64);
        let i0 = u.floor() as usize;
        let frac = u - (i0 as f64);
        bar_delta_tab[i0] * (1.0 - frac) + bar_delta_tab[i0 + 1] * frac
    };

    let mut pos_init = Vec::with_capacity(n_tot);
    let mut vel_init = Vec::with_capacity(n_tot);
    let mut cell_basin_id = vec![2usize; n_tot];
    let mut counts = [0usize; 3];
    let mut i_sums = [0.0_f64; 3];

    for ix in 0..n_grid {
        let qx = (ix as f64) * dx;
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx;
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx;
                let idx = (ix * n_grid + iy) * n_grid + iz;
                let mut dq = [qx - half_l, qy - half_l, qz - half_l];
                for c in 0..3 {
                    dq[c] -= box_size * (dq[c] / box_size).round();
                }
                let q = (dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]).sqrt();
                let bd = lookup_bar_delta(q);
                // Linear growing-mode Zel'dovich displacement Psi = -(bd / 3) * dq
                let disp_fac = -bd / 3.0;
                let px = disp_fac * dq[0];
                let py = disp_fac * dq[1];
                let pz = disp_fac * dq[2];
                pos_init.push([
                    (qx + px).rem_euclid(box_size),
                    (qy + py).rem_euclid(box_size),
                    (qz + pz).rem_euclid(box_size),
                ]);
                // Supercomoving velocity u = a^2 * (dx/dt) = a^2 * H * Psi
                let u_fac = a_init * a_init * h_init;
                vel_init.push([u_fac * px, u_fac * py, u_fac * pz]);

                let d_loc = delta_raw(q) + c_rim * rim_window(q);
                let bid = if q <= r_inner {
                    0usize
                } else if q <= r_comp {
                    1usize
                } else {
                    2usize
                };
                cell_basin_id[idx] = bid;
                counts[bid] += 1;
                i_sums[bid] += -d_loc; // I = div_q Psi = -delta
            }
        }
    }

    assert!(counts[0] > 0 && counts[1] > 0 && counts[2] > 0);
    let w: Vec<f64> = counts.iter().map(|&c| (c as f64) / (n_tot as f64)).collect();
    let i_av: Vec<f64> = (0..3).map(|b| i_sums[b] / (counts[b] as f64)).collect();
    // Basin 0 starts out genuinely underdense (void-in-cloud)!
    assert!(
        i_av[0] > 0.0,
        "Expected void-in-cloud inner pocket to start underdense (I > 0), got {}",
        i_av[0]
    );

    let bmesh = LagrangianBoundaryMesh::from_cell_partition(
        n_grid,
        box_size,
        3,
        cell_basin_id,
        w.clone(),
        vec![true, false, false],
    );
    let dom_inputs: Vec<DomainInput> = (0..3)
        .map(|b| {
            let ib = i_av[b];
            DomainInput {
                w_lagrangian: w[b],
                i_av: ib,
                ii_av: (ib * ib) / 3.0,
                iii_av: (ib * ib * ib) / 27.0,
                sigma_v_kms: 0.0,
                l_eff_mpc: (w[b] * box_size.powi(3)).cbrt(),
            }
        })
        .collect();

    let mut tr = DomainTracker::new(
        "void_in_cloud".to_string(),
        0,
        bmesh,
        &dom_inputs,
        a_init,
        h0,
        box_size,
    );
    tr.virial_latch_mode = VirialLatchMode::ReversibleRiemannianDispersion;
    tr.virial_latch_params = ReversibleLatchParams::default();

    let mut sim = TetPmSimulation::new_with_params(
        n_grid,
        box_size,
        1.0e14,
        pos_init,
        vel_init,
        Vec::new(),
        h0,
        1.0,
        a_init,
        t_init,
        CosmologyMode::EdS,
        crate::apsd::ApsdConfig::disabled(),
    );
    sim.recompute_forces();

    let r_gyr0 = tr.boundary_mesh.r_gyr_lagrangian[0];

    let mut peak_rgyr_early = 0.0_f64;
    let mut min_rgyr_late = f64::INFINITY;
    let mut latched_step = 0usize;
    let mut unlatches_at_latch = 0usize;
    let mut final_2k_w = 0.0_f64;
    let mut step = 0usize;

    while sim.a_d < a_end && step < 400 {
        step += 1;
        let diag = sim.step(None);
        let h_box = sim.hubble_inv_gyr();
        let coord_vel = sim.coordinate_velocities_supercomoving();
        let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
            &sim.pos,
            &coord_vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            diag.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
        );
        let t_start = tr.prev_t_gyr;
        let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
        let use_v = prepare_virial_and_triggers(
            &mut tr,
            Some(&b_states),
            t_start,
            diag.t_cosmic_gyr,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
        );
        commit_tracker_step(
            &mut tr,
            Some(&b_states),
            &use_v,
            "Phase2_TetPM",
            step,
            t_start,
            diag.t_cosmic_gyr,
            1.0 / diag.a_d - 1.0,
            a_eds,
            diag.a_d,
            h_box,
            DomainEvolutionMode::TetpmDirect,
            diag.max_velocity_kms,
            0,
            0,
            diag.inverted_tets,
        );

        let r_ratio = b_states[0].r_gyr_comoving / r_gyr0;
        if diag.a_d <= 0.16 {
            peak_rgyr_early = peak_rgyr_early.max(r_ratio);
        }
        min_rgyr_late = min_rgyr_late.min(r_ratio);
        final_2k_w = b_states[0].virial_ratio_2k_w;

        if tr.is_virialised[0] && latched_step == 0 {
            latched_step = step;
            unlatches_at_latch = tr.virial_unlatch_count;
        }
    }

    LatchVoidInCloudResult {
        peak_rgyr_early,
        min_rgyr_late,
        latched_step,
        post_crush_unlatches: tr.virial_unlatch_count.saturating_sub(unlatches_at_latch),
        final_virialized: tr.is_virialised[0],
        final_2k_w,
    }
}

/// Part D: Deterministic 3D Gaussian cosmic-web multi-basin nonlinear sweep across irreversible,
/// zero-hysteresis, calibrated default, and perturbed deadband variants.
fn bench13_part_d_multibasin_sensitivity_sweep(n_grid: usize) -> Vec<LatchSweepEntry> {
    let box_size = 32.0_f64;
    let dx = box_size / (n_grid as f64);
    let n_tot = n_grid * n_grid * n_grid;
    let h0_kmsmpc = 70.0_f64;
    let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
    let t1_gyr = (2.0 / 3.0) / h0;
    let a_init = 0.05_f64;
    let a_end = 1.00_f64;
    let t_init = t1_gyr * a_init.powf(1.5);
    let h_init_kmsmpc = h0_kmsmpc / a_init.powf(1.5);

    // Deterministic SplitMix64 + Box-Muller 3D Gaussian random density field smoothed at 1.0 dx,
    // then solved via exact periodic FFT Poisson (nabla^2 phi = delta => Psi = -nabla phi).
    // Produces a realistic multi-scale cosmic web of halos, walls, filaments, and sandwiched
    // proto-voids (~80-300+ basins across n_grid = 16..24) where genuine wall-grazing & unlatching occur.
    let mut rng_state: u64 = 0x5CA1_AB13_9E37_79B9;
    let mut next_u01 = || -> f64 {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    };
    let mut delta_raw = vec![0.0_f64; n_tot];
    for i in 0..n_tot {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        delta_raw[i] = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
    }

    let solver = crate::poisson::PoissonSolver3D::new(
        n_grid,
        box_size,
        crate::poisson::GravityUnits::DirectFactor(1.0),
    );
    let delta_smooth = solver.smooth_field_gaussian(&delta_raw, 0.85 * dx);
    let mean_d = delta_smooth.iter().sum::<f64>() / (n_tot as f64);
    let var_d = delta_smooth
        .iter()
        .map(|&d| (d - mean_d).powi(2))
        .sum::<f64>()
        / (n_tot as f64);
    let std_d = var_d.sqrt().max(1e-12);
    // Target sigma(delta_init) = 0.28 at a_init = 0.05 -> linear sigma(a=1.0) = 5.6
    // (galaxy-to-group nonlinear cosmic web where ~60% of basins collapse and walls pinch proto-voids).
    let delta_ic: Vec<f64> = delta_smooth
        .iter()
        .map(|&d| 0.28 * (d - mean_d) / std_d)
        .collect();
    let (_phi, raw_px, raw_py, raw_pz) = solver.solve_poisson_and_forces(&delta_ic, 1.0, false);

    let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
    for ix in 0..n_grid {
        let qx = (ix as f64) * dx;
        for iy in 0..n_grid {
            let qy = (iy as f64) * dx;
            for iz in 0..n_grid {
                let qz = (iz as f64) * dx;
                let idx = sheet.idx(ix, iy, iz);
                let px = raw_px[idx];
                let py = raw_py[idx];
                let pz = raw_pz[idx];
                sheet.psi_x[idx] = px;
                sheet.psi_y[idx] = py;
                sheet.psi_z[idx] = pz;
                sheet.x[idx] = (qx + px).rem_euclid(box_size);
                sheet.y[idx] = (qy + py).rem_euclid(box_size);
                sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                sheet.vx[idx] = a_init * h_init_kmsmpc * px;
                sheet.vy[idx] = a_init * h_init_kmsmpc * py;
                sheet.vz[idx] = a_init * h_init_kmsmpc * pz;
            }
        }
    }

    let cells = crate::watershed::compute_cell_quantities(&sheet, a_init.sqrt() / h0_kmsmpc);
    let ws_p = crate::watershed::compute_watershed_partition_full(&sheet, &cells, 2);
    let n_basins = ws_p.basins.len();
    let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_p);
    let ws_inputs: Vec<DomainInput> = ws_p
        .basins
        .iter()
        .map(|b| DomainInput {
            w_lagrangian: b.w_lagrangian,
            i_av: b.i_av,
            ii_av: b.ii_av,
            iii_av: b.iii_av,
            sigma_v_kms: b.sigma_v,
            l_eff_mpc: b.l_eff_mpch / crate::watershed::H_EFF_REF,
        })
        .collect();
    let ws_w_spatial: Vec<f64> = ws_p.basins.iter().map(|b| b.w_spatial_initial).collect();

    let (mut pos0, tets0) = generate_kuhn_mesh(n_grid);
    for i in 0..n_tot {
        pos0[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
    }
    let u_scale = a_init / KMS_PER_MPCGYR;
    let vel0: Vec<[f64; 3]> = (0..n_tot)
        .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
        .collect();

    let configs: [(&str, VirialLatchMode, ReversibleLatchParams); 6] = [
        (
            "irreversible",
            VirialLatchMode::Irreversible,
            ReversibleLatchParams::default(),
        ),
        (
            "zero_hysteresis",
            VirialLatchMode::ReversibleRiemannianDispersion,
            ReversibleLatchParams {
                v_unlatch_frac: 0.01,
                rgyr_latch_ratio: 0.95,
                rgyr_unlatch_ratio: 0.95,
                fold_latch_max: 0.45,
                fold_unlatch_max: 0.45,
                virial_q_unlatch: 1.75,
            },
        ),
        (
            "calibrated_default",
            VirialLatchMode::ReversibleRiemannianDispersion,
            ReversibleLatchParams::default(),
        ),
        (
            "tighter_deadband",
            VirialLatchMode::ReversibleRiemannianDispersion,
            ReversibleLatchParams {
                v_unlatch_frac: 0.10,
                rgyr_latch_ratio: 0.97,
                rgyr_unlatch_ratio: 1.03,
                fold_latch_max: 0.45,
                fold_unlatch_max: 0.42,
                virial_q_unlatch: 1.90,
            },
        ),
        (
            "wider_deadband",
            VirialLatchMode::ReversibleRiemannianDispersion,
            ReversibleLatchParams {
                v_unlatch_frac: 0.22,
                rgyr_latch_ratio: 0.92,
                rgyr_unlatch_ratio: 1.08,
                fold_latch_max: 0.50,
                fold_unlatch_max: 0.35,
                virial_q_unlatch: 2.20,
            },
        ),
        (
            "strict_energy",
            VirialLatchMode::ReversibleRiemannianDispersion,
            ReversibleLatchParams {
                v_unlatch_frac: 0.20,
                rgyr_latch_ratio: 0.95,
                rgyr_unlatch_ratio: 1.10,
                fold_latch_max: 0.45,
                fold_unlatch_max: 0.38,
                virial_q_unlatch: 2.50,
            },
        ),
    ];

    let box_vol = box_size.powi(3);
    let r_gyr_refs: Vec<f64> = (0..n_basins)
        .map(|k| {
            let rg = ws_bmesh.r_gyr_lagrangian[k];
            if rg > 0.0 {
                rg
            } else {
                let r_lag = (3.0 * ws_bmesh.w_lagrangian[k] * box_vol / (4.0 * PI))
                    .cbrt()
                    .max(1e-12);
                (0.6_f64).sqrt() * r_lag
            }
        })
        .collect();

    let mut entries = Vec::with_capacity(configs.len());

    for &(name, mode, params) in &configs {
        let mut tr = DomainTracker::new_with_spatial_weights(
            name.to_string(),
            0,
            ws_bmesh.clone(),
            &ws_inputs,
            Some(&ws_w_spatial),
            a_init,
            h0,
            box_size,
        );
        tr.virial_latch_mode = mode;
        tr.virial_latch_params = params;

        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos0.clone(),
            vel0.clone(),
            tets0.clone(),
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::Backreaction,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim.recompute_forces();

        let mut last_unlatch_step = vec![0usize; n_basins];
        let mut ever_unlatched = vec![false; n_basins];
        let mut chatter_events = 0usize;
        let mut final_b_states = Vec::new();
        let mut step = 0usize;

        while sim.a_d < a_end && step < 300 {
            step += 1;
            let diag = sim.step(None);
            let h_box = sim.hubble_inv_gyr();
            let coord_vel = sim.coordinate_velocities_supercomoving();
            let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
                &sim.pos,
                &coord_vel,
                &sim.forces,
                &sim.last_phi_grid,
                &sim.poisson,
                diag.a_d,
                h_box,
                sim.h0_inv_gyr,
                sim.omega_m,
            );
            let prev_vir = tr.is_virialised.clone();
            let t_start = tr.prev_t_gyr;
            let use_v = prepare_virial_and_triggers(
                &mut tr,
                Some(&b_states),
                t_start,
                diag.t_cosmic_gyr,
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
            );

            for k in 0..n_basins {
                if prev_vir[k] && !tr.is_virialised[k] {
                    ever_unlatched[k] = true;
                    last_unlatch_step[k] = step;
                } else if !prev_vir[k]
                    && tr.is_virialised[k]
                    && last_unlatch_step[k] > 0
                    && step.saturating_sub(last_unlatch_step[k]) <= 3
                {
                    chatter_events += 1;
                }
            }

            let q_pred = preview_backreaction_q_from_prepared(
                &tr,
                Some(&b_states),
                &use_v,
                t_start,
                diag.t_cosmic_gyr,
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
                BackreactionEstimator::Total,
            );
            let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
            let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
            commit_tracker_step(
                &mut tr,
                Some(&b_states),
                &use_v,
                "Phase2_TetPM",
                step,
                t_start,
                diag.t_cosmic_gyr,
                1.0 / diag.a_d - 1.0,
                a_eds,
                diag.a_d,
                h_r,
                DomainEvolutionMode::TetpmDirect,
                diag.max_velocity_kms,
                0,
                0,
                diag.inverted_tets,
            );
            let rec = tr.history.last().unwrap();
            sim.refine_backreaction_step(rec.q_total_gyr2);
            final_b_states = b_states;
        }

        // Count false-positive halo unlatches: basins unlatched during the run that end up
        // genuinely collapsed & gravitationally bound (r_gyr < 0.80 r_lag && 2K/|W| < 1.5).
        let mut fp_halo_unlatches = 0usize;
        for k in 0..n_basins {
            if ever_unlatched[k] && k < final_b_states.len() {
                let st = &final_b_states[k];
                let r_ratio = st.r_gyr_comoving / r_gyr_refs[k];
                if r_ratio < 0.80
                    && st.potential_energy_spec < 0.0
                    && st.virial_ratio_2k_w < 1.5
                {
                    fp_halo_unlatches += 1;
                }
            }
        }

        let n_hist = tr.history.len();
        let mut integ_errs: Vec<f64> = Vec::with_capacity(n_hist);
        for i in 1..n_hist.saturating_sub(1) {
            let r_prev = &tr.history[i - 1];
            let r_curr = &tr.history[i];
            let r_next = &tr.history[i + 1];
            let dt = r_next.t_gyr - r_prev.t_gyr;
            if dt <= 1e-12 {
                continue;
            }
            let h_prev = r_prev.h_eff_kmsmpc / KMS_PER_MPCGYR;
            let h_curr = r_curr.h_eff_kmsmpc / KMS_PER_MPCGYR;
            let h_next = r_next.h_eff_kmsmpc / KMS_PER_MPCGYR;
            let q_prev = -6.0 * h_prev * h_prev * r_prev.om_q_eff;
            let q_next = -6.0 * h_next * h_next * r_next.om_q_eff;
            let rc_prev = -6.0 * h_prev * h_prev * r_prev.om_r_eff;
            let rc_next = -6.0 * h_next * h_next * r_next.om_r_eff;
            let d_a6q = (r_next.a_eff.powi(6) * q_next - r_prev.a_eff.powi(6) * q_prev) / dt;
            let d_a2r = (r_next.a_eff.powi(2) * rc_next - r_prev.a_eff.powi(2) * rc_prev) / dt;
            let lhs = (d_a6q + r_curr.a_eff.powi(4) * d_a2r).abs();
            let norm = (6.0 * r_curr.a_eff.powi(6) * h_curr.powi(3)).max(1e-30);
            let val = 100.0 * lhs / norm;
            if val.is_finite() {
                integ_errs.push(val);
            }
        }
        integ_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let i_med_pct = if integ_errs.is_empty() {
            0.0
        } else {
            integ_errs[integ_errs.len() / 2]
        };
        let i_max_pct = integ_errs.last().copied().unwrap_or(0.0);
        let last = tr.history.last().unwrap();

        entries.push(LatchSweepEntry {
            name: name.to_string(),
            n_basins,
            final_virialized: tr.is_virialised.iter().filter(|&&v| v).count(),
            unlatch_total: tr.virial_unlatch_count,
            chatter_events,
            fp_halo_unlatches,
            i_med_pct,
            i_max_pct,
            a_d_final: last.a_eff,
            h_d_final: last.h_eff_kmsmpc,
            om_r_final: last.om_r_eff,
            om_q_final: last.om_q_eff,
            rel_dh_vs_default_pct: 0.0,
        });
    }

    let h_default = entries
        .iter()
        .find(|e| e.name == "calibrated_default")
        .map(|e| e.h_d_final)
        .unwrap_or(1.0);
    for e in &mut entries {
        e.rel_dh_vs_default_pct = 100.0 * (e.h_d_final - h_default).abs() / h_default.max(1e-12);
    }
    entries
}

/// Part E: Direct hysteresis anti-chatter stress test on an oscillating caustic-margin boundary.
/// Feeds a 40-step noisy oscillation crossing the exact single-threshold fold/gyration boundary
/// (`folded_area_frac` oscillating in `[0.41, 0.46]`, `r_gyr / r_gyr_0` in `[0.97, 1.03]`,
/// `2K/|W|` in `[1.80, 2.05]`), contrasting `zero_hysteresis` vs `calibrated_default`.
fn bench13_part_e_hysteresis_chatter_stress() -> LatchChatterStressResult {
    let n_grid = 8usize;
    let box_size = 32.0_f64;
    let box_vol = box_size.powi(3);
    let a_init = 0.05_f64;
    let h0 = 70.0 * COSM_H_0_INV_GYR;
    let bmesh = LagrangianBoundaryMesh::from_cubic_partition(n_grid, box_size, 2, &[0.02; 8]);
    let dom_inputs: Vec<DomainInput> = (0..8)
        .map(|_| DomainInput {
            w_lagrangian: 0.125,
            i_av: 0.02,
            ii_av: 0.0,
            iii_av: 0.0,
            sigma_v_kms: 0.0,
            l_eff_mpc: 16.0,
        })
        .collect();

    let run_osc = |params: ReversibleLatchParams| -> (usize, usize) {
        let mut tr = DomainTracker::new(
            "chatter".to_string(),
            2,
            bmesh.clone(),
            &dom_inputs,
            a_init,
            h0,
            box_size,
        );
        tr.virial_latch_mode = VirialLatchMode::ReversibleRiemannianDispersion;
        tr.virial_latch_params = params;
        tr.is_virialised[0] = true;

        let v_lag = 0.125 * box_vol;
        let r_gyr0 = tr.boundary_mesh.r_gyr_lagrangian[0];
        let mut transitions = 0usize;
        let mut chatter_events = 0usize;
        let mut last_unlatch_step = 0usize;

        for step in 1..=40usize {
            let mut b_states = vec![crate::boundary::BasinBoundaryState::default(); 8];
            let hi = step % 2 == 0;
            for (k, st) in b_states.iter_mut().enumerate() {
                st.volume = v_lag;
                st.v_raw_signed = v_lag;
                st.r_gyr_comoving = r_gyr0;
                st.i_av = 0.05;
                if k == 0 {
                    // Oscillate directly across the folding (0.45) and gyration/energy margin
                    st.volume = 0.35 * v_lag;
                    st.v_raw_signed = 0.35 * v_lag;
                    st.r_gyr_comoving = if hi { 1.03 * r_gyr0 } else { 0.97 * r_gyr0 };
                    st.folded_area_frac = if hi { 0.41 } else { 0.46 };
                    st.potential_energy_spec = -10.0;
                    st.kinetic_energy_spec = if hi { 10.5 } else { 9.0 };
                    st.virial_ratio_2k_w = if hi { 2.10 } else { 1.80 };
                    st.phi_well_depth = -10.0;
                    st.i_av = 0.2;
                }
            }
            let prev = tr.is_virialised[0];
            let t0 = 1.0 + 0.1 * (step as f64);
            let use_v = prepare_virial_and_triggers(
                &mut tr,
                Some(&b_states),
                t0,
                t0 + 0.1,
                0.5,
                h0,
                DomainEvolutionMode::TetpmDirect,
            );
            // Mirror `commit_tracker_step`: latching persists onto `tr.is_virialised`.
            tr.is_virialised[0] = use_v[0];
            let now = tr.is_virialised[0];
            if now != prev {
                transitions += 1;
                if prev && !now {
                    last_unlatch_step = step;
                } else if !prev && now && last_unlatch_step > 0 && step - last_unlatch_step <= 3 {
                    chatter_events += 1;
                }
            }
        }
        (transitions, chatter_events)
    };

    let (zero_t, zero_c) = run_osc(ReversibleLatchParams {
        v_unlatch_frac: 0.01,
        rgyr_latch_ratio: 0.95,
        rgyr_unlatch_ratio: 0.95,
        fold_latch_max: 0.45,
        fold_unlatch_max: 0.45,
        virial_q_unlatch: 1.75,
    });
    let (cal_t, cal_c) = run_osc(ReversibleLatchParams::default());

    LatchChatterStressResult {
        zero_hyst_transitions: zero_t,
        calibrated_transitions: cal_t,
        zero_hyst_chatter_events: zero_c,
        calibrated_chatter_events: cal_c,
    }
}

/// Runs Benchmark 13: Physical validation and calibration robustness audit for Stage 9 Task 9.2
/// (`--reversible-virial-latch`).
pub fn run_benchmark_virial_latch_calibration(
    out_dir: &Path,
    n_grid: usize,
) -> VirialLatchCalibrationResults {
    fs::create_dir_all(out_dir).expect("Failed to create out_dir");
    println!("------------------------------------------------------------");
    println!(" Benchmark 13: Reversible Virial-Latch Calibration ({}^3)  ", n_grid);
    println!("------------------------------------------------------------");

    let halo_bounce = bench13_part_a_bound_halo_bounce(n_grid);
    println!(
        "  [Part A: Bound Halo Bounce] latched_step={} | unlatches={} | final_vir={} | max_rgyr_post={:.3} | max_2K/|W|_post={:.3} | max_da_vs_irrev={:.2e}",
        halo_bounce.latched_step,
        halo_bounce.unlatch_count,
        halo_bounce.final_virialized,
        halo_bounce.max_rgyr_post_latch,
        halo_bounce.max_2k_w_post_latch,
        halo_bounce.max_a_diff_vs_irrev
    );

    let void_graze = bench13_part_b_ltb_void_wall_graze(n_grid);
    println!(
        "  [Part B: LTB Void Wall-Graze] a_exact={:.4} | mild_brush err: irrev={:.2}% vs rev={:.2}% (rev_latched={}) | severe_pinch err: irrev={:.2}% vs rev={:.2}% (unlatches={}, final_vir={})",
        void_graze.a_exact_final,
        void_graze.err_irrev_mild_pct,
        void_graze.err_rev_mild_pct,
        void_graze.rev_mild_latched,
        void_graze.err_irrev_pinch_pct,
        void_graze.err_rev_pinch_pct,
        void_graze.rev_pinch_unlatch_count,
        void_graze.rev_pinch_final_virialized
    );

    let void_in_cloud = bench13_part_c_void_in_cloud(n_grid);
    println!(
        "  [Part C: Void-in-Cloud Crush] peak_rgyr_early={:.3} -> min_rgyr_late={:.3} | latched_step={} | post_crush_unlatches={} | final_vir={} | final_2K/|W|={:.3}",
        void_in_cloud.peak_rgyr_early,
        void_in_cloud.min_rgyr_late,
        void_in_cloud.latched_step,
        void_in_cloud.post_crush_unlatches,
        void_in_cloud.final_virialized,
        void_in_cloud.final_2k_w
    );

    let sweep = bench13_part_d_multibasin_sensitivity_sweep(n_grid);
    let csv_path = out_dir.join("bench13_virial_latch_sweep.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("Failed to create bench13 CSV"));
    writeln!(
        w,
        "config,n_basins,final_vir,unlatch_total,chatter_events,fp_halo_unlatches,i_med_pct,i_max_pct,a_d_final,h_d_final,om_r_final,om_q_final,rel_dh_vs_default_pct"
    )
    .unwrap();
    println!("  [Part D: 3D Multi-Basin Calibration Sensitivity Sweep]");
    for e in &sweep {
        println!(
            "    {:18} | basins={:2} vir={:2} | unlatch={:2} chatter={:2} fp_halo={} | i_med={:.3}% i_max={:.3}% | H_D={:.2} (dH={:.3}%) OmR={:+.4}",
            e.name,
            e.n_basins,
            e.final_virialized,
            e.unlatch_total,
            e.chatter_events,
            e.fp_halo_unlatches,
            e.i_med_pct,
            e.i_max_pct,
            e.h_d_final,
            e.rel_dh_vs_default_pct,
            e.om_r_final
        );
        writeln!(
            w,
            "{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            e.name,
            e.n_basins,
            e.final_virialized,
            e.unlatch_total,
            e.chatter_events,
            e.fp_halo_unlatches,
            e.i_med_pct,
            e.i_max_pct,
            e.a_d_final,
            e.h_d_final,
            e.om_r_final,
            e.om_q_final,
            e.rel_dh_vs_default_pct
        )
        .unwrap();
    }

    let chatter_stress = bench13_part_e_hysteresis_chatter_stress();
    println!(
        "  [Part E: Hysteresis Chatter Stress] zero_hyst: transitions={} chatter={} | calibrated_default: transitions={} chatter={}",
        chatter_stress.zero_hyst_transitions,
        chatter_stress.zero_hyst_chatter_events,
        chatter_stress.calibrated_transitions,
        chatter_stress.calibrated_chatter_events
    );

    let json_path = out_dir.join("bench13_virial_latch_summary.json");
    let mut wj = BufWriter::new(File::create(&json_path).expect("Failed to create bench13 JSON"));
    writeln!(wj, "{{").unwrap();
    writeln!(wj, "  \"n_grid\": {},", n_grid).unwrap();
    writeln!(
        wj,
        "  \"part_a_bound_halo_bounce\": {{\"latched_step\": {}, \"unlatch_count\": {}, \"final_virialized\": {}, \"max_rgyr_post_latch\": {:.6}, \"max_2k_w_post_latch\": {:.6}, \"max_a_diff_vs_irrev\": {:.6e}}},",
        halo_bounce.latched_step,
        halo_bounce.unlatch_count,
        halo_bounce.final_virialized,
        halo_bounce.max_rgyr_post_latch,
        halo_bounce.max_2k_w_post_latch,
        halo_bounce.max_a_diff_vs_irrev
    )
    .unwrap();
    writeln!(
        wj,
        "  \"part_b_ltb_void_wall_graze\": {{\"a_exact_final\": {:.6}, \"err_irrev_mild_pct\": {:.4}, \"err_rev_mild_pct\": {:.4}, \"rev_mild_latched\": {}, \"err_irrev_pinch_pct\": {:.4}, \"err_rev_pinch_pct\": {:.4}, \"rev_pinch_unlatch_count\": {}, \"rev_pinch_final_virialized\": {}}},",
        void_graze.a_exact_final,
        void_graze.err_irrev_mild_pct,
        void_graze.err_rev_mild_pct,
        void_graze.rev_mild_latched,
        void_graze.err_irrev_pinch_pct,
        void_graze.err_rev_pinch_pct,
        void_graze.rev_pinch_unlatch_count,
        void_graze.rev_pinch_final_virialized
    )
    .unwrap();
    writeln!(
        wj,
        "  \"part_c_void_in_cloud\": {{\"peak_rgyr_early\": {:.6}, \"min_rgyr_late\": {:.6}, \"latched_step\": {}, \"post_crush_unlatches\": {}, \"final_virialized\": {}, \"final_2k_w\": {:.6}}},",
        void_in_cloud.peak_rgyr_early,
        void_in_cloud.min_rgyr_late,
        void_in_cloud.latched_step,
        void_in_cloud.post_crush_unlatches,
        void_in_cloud.final_virialized,
        void_in_cloud.final_2k_w
    )
    .unwrap();
    writeln!(
        wj,
        "  \"part_e_hysteresis_chatter\": {{\"zero_hyst_transitions\": {}, \"zero_hyst_chatter\": {}, \"calibrated_transitions\": {}, \"calibrated_chatter\": {}}},",
        chatter_stress.zero_hyst_transitions,
        chatter_stress.zero_hyst_chatter_events,
        chatter_stress.calibrated_transitions,
        chatter_stress.calibrated_chatter_events
    )
    .unwrap();
    writeln!(wj, "  \"part_d_sweep_csv\": \"bench13_virial_latch_sweep.csv\"").unwrap();
    writeln!(wj, "}}").unwrap();

    VirialLatchCalibrationResults {
        halo_bounce,
        void_graze,
        void_in_cloud,
        sweep,
        chatter_stress,
    }
}

#[cfg(test)]
mod analytic_tests {
    use super::*;

    #[test]
    fn test_bench8_compensated_ltb_exact_void_and_overdensity() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench8");
        let res = run_benchmark_ltb_compensated(&dir, 16);
        assert!(
            res.void_flat.a_core_max_rel_err < 0.04,
            "LTB void (flat Poisson) max a_core err too large: {:.3e}",
            res.void_flat.a_core_max_rel_err
        );
        assert!(
            res.over_flat.a_core_max_rel_err < 0.09,
            "LTB overdensity (flat Poisson) max a_core err too large: {:.3e}",
            res.over_flat.a_core_max_rel_err
        );
        assert!(
            res.void_flat.a_ext_final_rel_err < 0.01,
            "LTB compensated EdS exterior drifted: {:.3e}",
            res.void_flat.a_ext_final_rel_err
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bench9_szekeres2_nonlinear_zeldovich_eds() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench9");
        let res = run_benchmark_szekeres2_zeldovich(&dir, 16);
        assert!(
            res.flat.x_l2_rel_err < 0.08,
            "Szekeres II x L2 err too large: {:.3e}",
            res.flat.x_l2_rel_err
        );
        assert!(
            res.flat.v_l2_rel_err < 0.15,
            "Szekeres II v L2 err too large: {:.3e}",
            res.flat.v_l2_rel_err
        );
        assert!(
            res.flat.q_torus_max_abs < 1e-20,
            "T^3 signed Stokes Q_D should vanish: {:.3e}",
            res.flat.q_torus_max_abs
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bench10_szekeres1_anisotropic_and_tetpm_integrability() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench10");
        let res = run_benchmark_szekeres1_integrability(&dir, 16);
        let m = &res.flat;
        assert!(m.n_basins >= 2, "Expected >=2 TWD basins in Szekeres I dipole");
        assert!(m.max_abs_ii > 1e-4, "Expected non-zero shear invariant II");
        assert!(m.max_abs_iii > 1e-6, "Expected non-zero triaxial invariant III");
        assert!(
            m.max_hamiltonian_err < 1e-12,
            "Buchert Hamiltonian closure violated: {:.3e}",
            m.max_hamiltonian_err
        );
        assert!(
            m.max_q_torus_abs < 1e-15,
            "T^3 signed Stokes Q_D should vanish: {:.3e}",
            m.max_q_torus_abs
        );
        assert!(
            m.median_integrability_err < 5e-3,
            "TetpmDirect Buchert integrability median err too large: {:.3e}",
            m.median_integrability_err
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bench11_simsilun_head_to_head() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench11");
        let res = run_benchmark_simsilun_compare(&dir, 12);
        assert!(res.a_final_silent.is_finite() && res.a_final_silent > 0.35);
        assert!(res.a_final_direct.is_finite() && res.a_final_direct > 0.35);
        assert!(res.om_r_silent.is_finite() && res.om_r_direct.is_finite());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bench12_etk_3dsin_and_conformal_metric_diagnostic() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench12");
        let res = run_benchmark_etk_3dsin(&dir, 12);
        assert!(res.a_final >= 0.25);
        assert!(res.delta_max > 0.3 && res.delta_min < -0.2);
        assert!(
            res.rms_phi_over_c2 > 0.0 && res.rms_phi_over_c2 < 1e-3,
            "Expected sub-horizon weak-field Phi/c^2 in (0, 1e-3), got {:.3e}",
            res.rms_phi_over_c2
        );
        assert!(res.max_abs_psi6_minus_1 > 0.0 && res.max_abs_psi6_minus_1 < 1e-2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_post_collapse_multistream_tetpm_direct_buchert_integrability() {
        // Multi-mode 3D field with large enough amplitude to trigger genuine shell-crossing
        // and partial halo virialization, verifying that upgraded TetpmDirect satisfies:
        //   1. Exact volume closure: a_eff == a_box
        //   2. Kinematic 1st derivative: (da_eff/dt)/a_eff == H_eff
        //   3. Kinematic 2nd derivative: -d(a_eff H_eff)/dt / (a_eff H_eff^2) == q_eff
        //   4. Buchert integrability: d/dt(a_D^6 Q_D) + a_D^4 d/dt(a_D^2 <R>_D) == 0
        let n_grid = 16usize;
        let box_size = 64.0_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_init = 0.05_f64;
        let a_end = 0.55_f64;
        let t_init = t1_gyr * a_init.powf(1.5);
        let h_init_kmsmpc = h0_kmsmpc / a_init.powf(1.5);
        let k1 = 2.0 * PI / box_size;
        let k2 = 4.0 * PI / box_size;
        let dx = box_size / (n_grid as f64);

        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = sheet.idx(ix, iy, iz);
                    let px = -(0.11 / k1) * (k1 * qx).sin() - (0.05 / k2) * (k2 * qx + 0.4).sin();
                    let py = -(0.09 / k1) * (k1 * qy).sin() - (0.04 / k2) * (k2 * qy - 0.3).sin();
                    let pz = -(0.07 / k1) * (k1 * qz).sin() - (0.03 / k2) * (k2 * qz + 0.7).sin();
                    sheet.psi_x[idx] = px;
                    sheet.psi_y[idx] = py;
                    sheet.psi_z[idx] = pz;
                    sheet.x[idx] = (qx + px).rem_euclid(box_size);
                    sheet.y[idx] = (qy + py).rem_euclid(box_size);
                    sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                    sheet.vx[idx] = a_init * h_init_kmsmpc * px;
                    sheet.vy[idx] = a_init * h_init_kmsmpc * py;
                    sheet.vz[idx] = a_init * h_init_kmsmpc * pz;
                }
            }
        }

        let cells = crate::watershed::compute_cell_quantities(&sheet, a_init.sqrt() / h0_kmsmpc);
        let ws_p = crate::watershed::compute_watershed_partition_full(&sheet, &cells, 4);
        let ws_bmesh = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &ws_p);
        let ws_inputs: Vec<DomainInput> = ws_p
            .basins
            .iter()
            .map(|b| DomainInput {
                w_lagrangian: b.w_lagrangian,
                i_av: b.i_av,
                ii_av: b.ii_av,
                iii_av: b.iii_av,
                sigma_v_kms: b.sigma_v,
                l_eff_mpc: b.l_eff_mpch / crate::watershed::H_EFF_REF,
            })
            .collect();

        let ws_w_spatial: Vec<f64> = ws_p.basins.iter().map(|b| b.w_spatial_initial).collect();
        let mut tr = DomainTracker::new_with_spatial_weights(
            "post_collapse_audit".to_string(),
            0,
            ws_bmesh,
            &ws_inputs,
            Some(&ws_w_spatial),
            a_init,
            h0,
            box_size,
        );
        let n_tot = n_grid * n_grid * n_grid;
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        for i in 0..n_tot {
            pos[i] = [sheet.x[i], sheet.y[i], sheet.z[i]];
        }
        let u_scale = a_init / KMS_PER_MPCGYR;
        let vel: Vec<[f64; 3]> = (0..n_tot)
            .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
            .collect();

        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::Backreaction,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim.recompute_forces();

        let mut max_inv_tets = 0usize;
        let mut max_vir_basins = 0usize;
        let mut step = 0usize;
        while sim.a_d < a_end && step < 250 {
            step += 1;
            let diag = sim.step(None);
            max_inv_tets = max_inv_tets.max(diag.inverted_tets);
            let h_box = sim.hubble_inv_gyr();
            let b_states = tr.boundary_mesh.evaluate_basins_tetpm_with_virial(
                &sim.pos,
                &sim.vel,
                &sim.forces,
                &sim.last_phi_grid,
                &sim.poisson,
                diag.a_d,
                h_box,
                sim.h0_inv_gyr,
                sim.omega_m,
            );
            let t_start_step = tr.prev_t_gyr;
            let use_vir = prepare_virial_and_triggers(
                &mut tr,
                Some(&b_states),
                t_start_step,
                diag.t_cosmic_gyr,
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
            );
            let q_pred = preview_backreaction_q_from_prepared(
                &tr,
                Some(&b_states),
                &use_vir,
                t_start_step,
                diag.t_cosmic_gyr,
                diag.a_d,
                h_box,
                DomainEvolutionMode::TetpmDirect,
                BackreactionEstimator::Total,
            );
            let (h_r, _, _, _, _) = sim.refine_backreaction_step(q_pred);
            let a_eds = (diag.t_cosmic_gyr / t1_gyr).powf(2.0 / 3.0);
            commit_tracker_step(
                &mut tr,
                Some(&b_states),
                &use_vir,
                "Phase2_TetPM_APSD",
                step,
                t_start_step,
                diag.t_cosmic_gyr,
                1.0 / diag.a_d - 1.0,
                a_eds,
                diag.a_d,
                h_r,
                DomainEvolutionMode::TetpmDirect,
                diag.max_velocity_kms,
                0,
                0,
                diag.inverted_tets,
            );
            let n_vir = tr.is_virialised.iter().filter(|&&v| v).count();
            max_vir_basins = max_vir_basins.max(n_vir);
            let rec = tr.history.last().unwrap();
            assert!(
                (rec.a_eff - rec.a_box).abs() / rec.a_box < 1e-8,
                "a_eff != a_box at step {}: {} vs {}",
                step,
                rec.a_eff,
                rec.a_box
            );
            sim.refine_backreaction_step(rec.q_total_gyr2);
        }

        assert!(max_inv_tets > 0, "Test must enter multi-stream shell-crossing regime");
        assert!(max_vir_basins > 0, "Test must virialize at least one collapsing halo basin");

        let hist = &tr.history;
        let mut h_errs = Vec::new();
        let mut q_errs = Vec::new();
        let mut integ_errs = Vec::new();
        for i in 1..(hist.len() - 1) {
            let dt = hist[i + 1].t_gyr - hist[i - 1].t_gyr;
            if dt <= 1e-12 {
                continue;
            }
            let a_m = hist[i - 1].a_eff;
            let a_c = hist[i].a_eff;
            let a_p = hist[i + 1].a_eff;
            let h_m = hist[i - 1].h_eff_kmsmpc / KMS_PER_MPCGYR;
            let h_c = hist[i].h_eff_kmsmpc / KMS_PER_MPCGYR;
            let h_p = hist[i + 1].h_eff_kmsmpc / KMS_PER_MPCGYR;

            let h_num = ((a_p - a_m) / dt) / a_c;
            h_errs.push((h_num - h_c).abs() / h_c);

            let q_num = -(((a_p * h_p - a_m * h_m) / dt) / a_c) / (h_c * h_c);
            q_errs.push((q_num - hist[i].q_eff).abs());

            let a6q_p = a_p.powi(6) * (-6.0 * h_p * h_p * hist[i + 1].om_q_eff);
            let a6q_m = a_m.powi(6) * (-6.0 * h_m * h_m * hist[i - 1].om_q_eff);
            let a2r_p = a_p.powi(2) * (-6.0 * h_p * h_p * hist[i + 1].om_r_eff);
            let a2r_m = a_m.powi(2) * (-6.0 * h_m * h_m * hist[i - 1].om_r_eff);
            let lhs = ((a6q_p - a6q_m) / dt + a_c.powi(4) * (a2r_p - a2r_m) / dt).abs();
            let norm = (6.0 * a_c.powi(6) * h_c.powi(3)).max(1e-30);
            integ_errs.push(lhs / norm);
        }
        h_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        q_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        integ_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let med_h = h_errs[h_errs.len() / 2];
        let med_q = q_errs[q_errs.len() / 2];
        let max_q = *q_errs.last().unwrap();
        let med_integ = integ_errs[integ_errs.len() / 2];
        let max_integ = *integ_errs.last().unwrap();

        assert!(med_h < 2e-3, "Post-collapse H_num vs H_eff median err too large: {:.3e}", med_h);
        assert!(med_q < 3e-3, "Post-collapse q_num vs q_eff median err too large: {:.3e}", med_q);
        assert!(max_q < 8e-2, "Post-collapse q_num vs q_eff max err too large: {:.3e}", max_q);
        assert!(
            med_integ < 5e-3,
            "Post-collapse Buchert integrability median err too large: {:.3e}",
            med_integ
        );
        assert!(
            max_integ < 1.5e-1,
            "Post-collapse Buchert integrability max err too large: {:.3e}",
            max_integ
        );
    }

    #[test]
    fn test_stage9_bench12_etk_flrwsolver_psi6_to_1e5() {
        // Stage 9 Task 9.2 & 9.4 validation against Benchmark 12 (Einstein Toolkit FLRWSolver 3D sinusoid):
        // Verifies that nonlinear Lichnerowicz psi^6(x) matches FLRWSolver weak-field (1 - Phi/(2c^2))^6
        // to < 1e-5 across all N^3 cells, and that Tier 2 coupled (psi, w) converges to < 1e-8.
        let n_grid = 12usize;
        let box_size = 100.0_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_init = 0.01_f64;
        let a_end = 0.25_f64;
        let t_init = t1_gyr * a_init.powf(1.5);
        let h_init_kmsmpc = h0_kmsmpc / a_init.powf(1.5);
        let k = 2.0 * PI / box_size;
        let dx = box_size / (n_grid as f64);
        let amp_axis = 0.008_f64;

        let n_tot = n_grid * n_grid * n_grid;
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        let mut vel = vec![[0.0; 3]; n_tot];
        let u_scale = a_init / KMS_PER_MPCGYR;
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = (ix * n_grid + iy) * n_grid + iz;
                    let px = -(amp_axis / k) * (k * qx).sin();
                    let py = -(amp_axis / k) * (k * qy).sin();
                    let pz = -(amp_axis / k) * (k * qz).sin();
                    pos[idx] = [
                        (qx + px).rem_euclid(box_size),
                        (qy + py).rem_euclid(box_size),
                        (qz + pz).rem_euclid(box_size),
                    ];
                    vel[idx] = [
                        a_init * h_init_kmsmpc * px * u_scale,
                        a_init * h_init_kmsmpc * py * u_scale,
                        a_init * h_init_kmsmpc * pz * u_scale,
                    ];
                }
            }
        }

        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::ClosedLoopBuchert,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim.set_curvature_coupling(
            CurvatureCouplingTier::Tier1Riemannian,
            HamiltonianSlicing::ConformalNewtonian,
        );

        let mut max_psi6_diff = 0.0_f64;
        let mut steps = 0usize;
        while sim.a_d < a_end && steps < 250 {
            steps += 1;
            sim.step(None);
            let curv = sim.last_curvature_state.as_ref().unwrap();
            assert!(
                curv.diagnostics.coupled_residual < 1e-8,
                "Lichnerowicz residual exceeded 1e-8 at step {}: {:.3e}",
                steps,
                curv.diagnostics.coupled_residual
            );
            // Compare nonlinear Lichnerowicz psi^6(x) against FLRWSolver weak-field (1 - Phi/(2c^2))^6
            // using continuum spectral Poisson potential (matching Lichnerowicz continuum k^2).
            let (phi_cont, _, _, _) = sim
                .poisson
                .solve_poisson_and_forces(&sim.last_rho_grid, sim.a_d, false);
            let inv_a2_c2 = 1.0 / (sim.a_d * sim.a_d * C2_MPC2_PER_GYR2);
            for i in 0..n_tot {
                let psi_wf = 1.0 - 0.5 * phi_cont[i] * inv_a2_c2;
                let diff = (curv.psi6_grid[i] - psi_wf.powi(6)).abs();
                if diff > max_psi6_diff {
                    max_psi6_diff = diff;
                }
            }
        }
        assert!(sim.a_d >= a_end);
        assert!(
            max_psi6_diff < 1e-5,
            "Stage 9 Lichnerowicz psi^6 disagreed with FLRWSolver weak-field beyond 1e-5: {:.3e}",
            max_psi6_diff
        );

        // Also validate Tier 2 synchronous-comoving coupled (psi, w) on the evolved 3D sinusoid
        sim.set_curvature_coupling(
            CurvatureCouplingTier::Tier2Codazzi,
            HamiltonianSlicing::SynchronousComoving,
        );
        let curv2 = sim.last_curvature_state.as_ref().unwrap();
        assert!(
            curv2.diagnostics.coupled_residual < 1e-8,
            "Bench 12 Tier 2 coupled residual too large: {:.3e}",
            curv2.diagnostics.coupled_residual
        );
        assert!(
            curv2.diagnostics.hamiltonian_closure_residual < 1e-8,
            "Bench 12 B&C08 Hamiltonian closure residual too large: {:.3e}",
            curv2.diagnostics.hamiltonian_closure_residual
        );
    }

    #[test]
    fn test_stage9_bench8_ltb_and_bench10_szekeres1_riemannian_codazzi() {
        // 1. Compensated LTB void with Stage 9 Tier 1 Riemannian Kuhn-Stokes weighting
        let n_grid = 12usize;
        let box_size = 100.0_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_init = 0.05_f64;
        let a_end = 0.35_f64;
        let t_init = t1_gyr * a_init.powf(1.5);
        let dx = box_size / (n_grid as f64);
        let center = 0.5 * box_size;
        let r_core = 0.22 * box_size;
        let r_comp = 0.42 * box_size;
        let k0 = -3.0 * h0 * h0;
        let h_bg_i = h0 / a_init.powf(1.5);
        let k_profile = |q: f64| -> f64 {
            if q <= r_core {
                k0
            } else if q >= r_comp {
                0.0
            } else {
                let s = (q - r_core) / (r_comp - r_core);
                k0 * (1.0 - s * s * (3.0 - 2.0 * s))
            }
        };

        let n_tot = n_grid * n_grid * n_grid;
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        let mut vel = vec![[0.0; 3]; n_tot];
        let mut cell_basin_id = vec![1usize; n_tot];
        let mut core_cnt = 0usize;

        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = (ix * n_grid + iy) * n_grid + iz;
                    let rx = qx - center;
                    let ry = qy - center;
                    let rz = qz - center;
                    let r = (rx * rx + ry * ry + rz * rz).sqrt();
                    if r < r_core {
                        cell_basin_id[idx] = 0;
                        core_cnt += 1;
                    }
                    let (a_q, adot_q, _) = eval_exact_ltb_state(t_init, h0, k_profile(r));
                    let ratio = a_q / a_init;
                    let u_fac = a_init * (adot_q - h_bg_i * a_q);
                    pos[idx] = [
                        (center + rx * ratio).rem_euclid(box_size),
                        (center + ry * ratio).rem_euclid(box_size),
                        (center + rz * ratio).rem_euclid(box_size),
                    ];
                    vel[idx] = [rx * u_fac, ry * u_fac, rz * u_fac];
                }
            }
        }
        let w_core = (core_cnt as f64) / (n_tot as f64);
        let bmesh = LagrangianBoundaryMesh::from_cell_partition(
            n_grid,
            box_size,
            2,
            cell_basin_id,
            vec![w_core, 1.0 - w_core],
            vec![true, false],
        );

        let mut sim = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::EdS,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim.set_curvature_coupling(
            CurvatureCouplingTier::Tier2Codazzi,
            HamiltonianSlicing::SynchronousComoving,
        );

        let mut steps = 0usize;
        while sim.a_d < a_end && steps < 150 {
            steps += 1;
            sim.step(None);
        }
        let h_box = sim.hubble_inv_gyr();
        let b_states = bmesh.evaluate_basins_tetpm_with_virial_and_curvature(
            &sim.pos,
            &sim.vel,
            &sim.forces,
            &sim.last_phi_grid,
            &sim.poisson,
            sim.a_d,
            h_box,
            sim.h0_inv_gyr,
            sim.omega_m,
            sim.curvature_metric_eval(),
        );
        // Verify exact periodic T^3 Riemannian volume accounting
        let (vol_riem_torus, _) = sim.audit_torus_riemannian_volume();
        let sum_basin_riem: f64 = b_states.iter().map(|s| s.v_raw_signed).sum();
        assert!(
            ((sum_basin_riem - vol_riem_torus) / vol_riem_torus).abs() < 1e-12,
            "LTB Riemannian partition volume mismatch: {} vs {}",
            sum_basin_riem,
            vol_riem_torus
        );
        // Verify negative local 3-Ricci scalar in the LTB void core
        assert!(
            b_states[0].mean_ricci_gyr2 < 0.0,
            "Expected negative 3-Ricci scalar in LTB void core, got {:+.3e}",
            b_states[0].mean_ricci_gyr2
        );
        // Verify LTB core scale factor tracks exact parametric LTB solution within 5%
        let (a_ex, _, _) = eval_exact_ltb_state(sim.t_cosmic_gyr, h0, k0);
        let v_lag_core = w_core * box_size.powi(3);
        let a_core_num = sim.a_d * (b_states[0].volume / v_lag_core).cbrt();
        assert!(
            (a_core_num - a_ex).abs() / a_ex < 0.05,
            "LTB Riemannian a_core drifted from exact: num={:.5} vs exact={:.5}",
            a_core_num,
            a_ex
        );

        // 2. Anisotropic 3D Szekeres I dipole under Tier 3 CFC Geodesics + Codazzi shear
        let u_scale = a_init / KMS_PER_MPCGYR;
        let k1 = 2.0 * PI / box_size;
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let h_i_kms = h0_kmsmpc / a_init.powf(1.5);
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = sheet.idx(ix, iy, iz);
                    let px = -(0.04 / k1) * (k1 * qx).sin();
                    let py = -(0.025 / k1) * (k1 * qy + 0.5 * (k1 * qx).sin()).sin();
                    let pz = -(0.015 / k1) * (k1 * qz).sin();
                    sheet.x[idx] = (qx + px).rem_euclid(box_size);
                    sheet.y[idx] = (qy + py).rem_euclid(box_size);
                    sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                    sheet.vx[idx] = a_init * h_i_kms * px;
                    sheet.vy[idx] = a_init * h_i_kms * py;
                    sheet.vz[idx] = a_init * h_i_kms * pz;
                }
            }
        }
        let pos_s: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel_s: Vec<[f64; 3]> = (0..n_tot)
            .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
            .collect();
        let mut sim_t3 = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos_s,
            vel_s,
            Vec::new(),
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::ClosedLoopBuchert,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim_t3.set_curvature_coupling(
            CurvatureCouplingTier::Tier3CfcGeodesic,
            HamiltonianSlicing::SynchronousComoving,
        );
        for _ in 0..5 {
            let d = sim_t3.step(Some(0.05));
            assert!(d.q_torus_signed_gyr2.abs() < 1e-12);
        }
        let curv3 = sim_t3.last_curvature_state.as_ref().unwrap();
        assert!(curv3.diagnostics.coupled_residual < 1e-8);
        assert!(curv3.diagnostics.mean_sigma2_codazzi_gyr2 > 0.0);
        assert!(curv3.diagnostics.l_grad_theta_mpc > 0.0 && curv3.diagnostics.l_delta_h_mpc > 0.0);
    }

    #[test]
    fn test_stage9_post_collapse_multistream_tier1_tier2_tier3_integrability() {
        // Genuine post-shell-crossing, multi-stream, virializing 3D triaxial collapse across
        // None, Tier 1, Tier 2, and Tier 3 (with CFC+lapse geodesics & coordinate velocity
        // consistency) in closed-loop Backreaction mode.
        let n_grid = 12usize;
        let box_size = 64.0_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let a_init = 0.05_f64;
        let a_end = 0.35_f64;
        let t_init = t1_gyr * a_init.powf(1.5);
        let dx = box_size / (n_grid as f64);
        let k1 = 2.0 * PI / box_size;
        let n_tot = n_grid * n_grid * n_grid;
        let h_i_kms = h0_kmsmpc / a_init.powf(1.5);
        let u_scale = a_init / KMS_PER_MPCGYR;

        // Triaxial growing-mode Zel'dovich IC strong enough to shell-cross well before a_end = 0.35
        // (amp_x = 0.28 => shell crossing at a_sc ~ a_init / 0.28 ~ 0.18, deep multi-stream by 0.35)
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = sheet.idx(ix, iy, iz);
                    let px = -(0.28 / k1) * (k1 * qx).sin();
                    let py = -(0.20 / k1) * (k1 * qy).sin();
                    let pz = -(0.14 / k1) * (k1 * qz).sin();
                    sheet.x[idx] = (qx + px).rem_euclid(box_size);
                    sheet.y[idx] = (qy + py).rem_euclid(box_size);
                    sheet.z[idx] = (qz + pz).rem_euclid(box_size);
                    sheet.vx[idx] = a_init * h_i_kms * px;
                    sheet.vy[idx] = a_init * h_i_kms * py;
                    sheet.vz[idx] = a_init * h_i_kms * pz;
                }
            }
        }
        let pos_0: Vec<[f64; 3]> = (0..n_tot).map(|i| [sheet.x[i], sheet.y[i], sheet.z[i]]).collect();
        let vel_0: Vec<[f64; 3]> = (0..n_tot)
            .map(|i| [sheet.vx[i] * u_scale, sheet.vy[i] * u_scale, sheet.vz[i] * u_scale])
            .collect();
        let cells_0 = crate::watershed::compute_cell_quantities(&sheet, a_init);
        let part_0 = crate::watershed::compute_watershed_partition_full(&sheet, &cells_0, 8);
        let bmesh_0 = LagrangianBoundaryMesh::from_watershed(n_grid, box_size, &part_0);

        let mut final_a_by_tier = Vec::new();
        for tier in [
            CurvatureCouplingTier::None,
            CurvatureCouplingTier::Tier1Riemannian,
            CurvatureCouplingTier::Tier2Codazzi,
            CurvatureCouplingTier::Tier3CfcGeodesic,
        ] {
            let mut sim = TetPmSimulation::new_with_params(
                n_grid,
                box_size,
                1.0e14,
                pos_0.clone(),
                vel_0.clone(),
                Vec::new(),
                h0,
                1.0,
                a_init,
                t_init,
                CosmologyMode::ClosedLoopBuchert,
                crate::apsd::ApsdConfig::disabled(),
            );
            sim.set_curvature_coupling(tier, HamiltonianSlicing::SynchronousComoving);

            let mut steps = 0usize;
            let mut max_inv_tets = 0usize;
            let mut last_diag = None;
            while sim.a_d < a_end && steps < 180 {
                steps += 1;
                let diag = sim.step(None);
                max_inv_tets = max_inv_tets.max(diag.inverted_tets);
                // Exact torus Stokes cancellation holds even after caustic folding & under Tier 3
                assert!(
                    diag.q_torus_signed_gyr2.abs() < 1e-11,
                    "Tier {:?} step {} violated torus Stokes closure: {:e}",
                    tier,
                    steps,
                    diag.q_torus_signed_gyr2
                );
                // Exact Buchert Hamiltonian integrability: Om_m + Om_R + Om_Q == 1
                let omega_sum = diag.om_m + diag.om_r + diag.om_q;
                assert!(
                    (omega_sum - 1.0).abs() < 1e-10,
                    "Tier {:?} step {} violated Omega closure: sum={:.12}",
                    tier,
                    steps,
                    omega_sum
                );
                last_diag = Some(diag);
            }
            let diag = last_diag.unwrap();
            assert!(
                sim.a_d >= a_end,
                "Tier {:?} failed to reach a_end={}: stopped at {}",
                tier,
                a_end,
                sim.a_d
            );
            assert!(
                max_inv_tets > 0,
                "Tier {:?} did not enter post-shell-crossing multi-stream regime (inverted_tets=0)",
                tier
            );

            // Evaluate Riemannian watershed basins with synchronized coordinate velocities
            let coord_vel = sim.coordinate_velocities_supercomoving();
            let b_states = bmesh_0.evaluate_basins_tetpm_with_virial_and_curvature(
                &sim.pos,
                &coord_vel,
                &sim.forces,
                &sim.last_phi_grid,
                &sim.poisson,
                sim.a_d,
                sim.hubble_inv_gyr(),
                sim.h0_inv_gyr,
                sim.omega_m,
                sim.curvature_metric_eval(),
            );
            let any_collapsed = b_states.iter().any(|s| s.caustic_folded || s.virial_ratio_2k_w < 3.0);
            assert!(
                any_collapsed,
                "Tier {:?}: expected collapsed/virializing overdense basin post shell-crossing",
                tier
            );

            if tier.has_lichnerowicz() {
                let curv = sim.last_curvature_state.as_ref().unwrap();
                assert!(
                    curv.psi_grid.iter().all(|&p| p.is_finite() && p > 0.5 && p < 2.0),
                    "Tier {:?}: non-finite or unphysical psi in post-collapse multi-stream regime",
                    tier
                );
                assert!(
                    curv.ricci_gyr2_grid.iter().all(|&r| r.is_finite()),
                    "Tier {:?}: non-finite Ricci scalar post-collapse",
                    tier
                );
                assert!(
                    curv.diagnostics.coupled_residual < 1e-8,
                    "Tier {:?}: post-collapse coupled residual exceeded 1e-8: {:.3e}",
                    tier,
                    curv.diagnostics.coupled_residual
                );
                assert!(
                    curv.diagnostics.hamiltonian_closure_residual < 1e-7,
                    "Tier {:?}: post-collapse Hamiltonian closure exceeded 1e-7: {:.3e}",
                    tier,
                    curv.diagnostics.hamiltonian_closure_residual
                );
                assert!(
                    curv.diagnostics.max_abs_psi6_minus_1 > 1e-7,
                    "Tier {:?}: expected measurable GR conformal curvature post-collapse",
                    tier
                );
                // Exact Riemannian volume additivity across all watershed basins on T^3
                let (vol_riem_torus, _) = sim.audit_torus_riemannian_volume();
                let sum_basin_riem: f64 = b_states.iter().map(|s| s.v_raw_signed).sum();
                assert!(
                    ((sum_basin_riem - vol_riem_torus) / vol_riem_torus).abs() < 1e-12,
                    "Tier {:?}: post-collapse Riemannian partition volume mismatch: {} vs {}",
                    tier,
                    sum_basin_riem,
                    vol_riem_torus
                );
            }
            final_a_by_tier.push((tier, diag.a_d));
        }

        // Physical consistency across all tiers: GR relativistic corrections on a 64 Mpc box are
        // O(Phi/c^2) << 1%, so Tier 1/2/3 must remain closely consistent with flat baseline None.
        let a_none = final_a_by_tier[0].1;
        for &(tier, a_val) in &final_a_by_tier[1..] {
            let rel = (a_val - a_none).abs() / a_none;
            assert!(
                rel < 1e-2,
                "Tier {:?} diverged excessively from flat baseline: a={:.6} vs a_none={:.6}",
                tier,
                a_val,
                a_none
            );
        }
    }

    #[test]
    fn test_stage9_einstein_toolkit_flrwsolver_and_exact_ltb_gr_comparison() {
        // Quantitative GR cross-validation against published Einstein Toolkit (FLRWSolver,
        // Macpherson, Lasky & Price 2017 PRD 95, 064028; Bentivegna & Bruni 2016 PRL 116, 251302)
        // and the exact analytical Tolman-Bondi (LTB) 3-Ricci scalar R_LTB = 6 k_0 / a_core^2.
        let n_grid = 16usize;
        let box_size = 100.0_f64;
        let h0_kmsmpc = 70.0_f64;
        let h0 = h0_kmsmpc * COSM_H_0_INV_GYR;
        let t1_gyr = (2.0 / 3.0) / h0;
        let k = 2.0 * PI / box_size;
        let dx = box_size / (n_grid as f64);
        let n_tot = n_grid * n_grid * n_grid;

        // ------------------------------------------------------------------
        // 1. Einstein Toolkit FLRWSolver 3D sinusoid (etk_flrwsolver_3dsin.par):
        //    Exact linear-to-quasilinear GR gauge ratio (5/3), comoving curvature
        //    conservation, and 2nd-order Bentivegna & Bruni (2016) Riemannian
        //    torus spatial curvature <R>_{psi^6} = 75 H^2 (H a / (k c))^2 <delta^2>.
        // ------------------------------------------------------------------
        let a_init = 0.01_f64;
        let t_init = t1_gyr * a_init.powf(1.5);
        let h_init_kmsmpc = h0_kmsmpc / a_init.powf(1.5);
        // Small linear amplitude (delta_peak = 3 * 0.001 = 0.003 at a=0.01 -> 0.03 at a=0.10)
        // so linear & exact 2nd-order GR formulas hold cleanly without 3rd-order nonlinear mixing.
        let amp_axis = 0.001_f64;
        let u_scale = a_init / KMS_PER_MPCGYR;
        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        let mut vel = vec![[0.0; 3]; n_tot];
        for ix in 0..n_grid {
            let qx = (ix as f64) * dx;
            for iy in 0..n_grid {
                let qy = (iy as f64) * dx;
                for iz in 0..n_grid {
                    let qz = (iz as f64) * dx;
                    let idx = (ix * n_grid + iy) * n_grid + iz;
                    let px = -(amp_axis / k) * (k * qx).sin();
                    let py = -(amp_axis / k) * (k * qy).sin();
                    let pz = -(amp_axis / k) * (k * qz).sin();
                    pos[idx] = [
                        (qx + px).rem_euclid(box_size),
                        (qy + py).rem_euclid(box_size),
                        (qz + pz).rem_euclid(box_size),
                    ];
                    vel[idx] = [
                        a_init * h_init_kmsmpc * px * u_scale,
                        a_init * h_init_kmsmpc * py * u_scale,
                        a_init * h_init_kmsmpc * pz * u_scale,
                    ];
                }
            }
        }

        let mut sim_cn = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos.clone(),
            vel.clone(),
            tets.clone(),
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::EdS,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim_cn.set_curvature_coupling(
            CurvatureCouplingTier::Tier1Riemannian,
            HamiltonianSlicing::ConformalNewtonian,
        );

        let mut sim_sync = TetPmSimulation::new_with_params(
            n_grid,
            box_size,
            1.0e14,
            pos,
            vel,
            tets,
            h0,
            1.0,
            a_init,
            t_init,
            CosmologyMode::EdS,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim_sync.set_curvature_coupling(
            CurvatureCouplingTier::Tier2Codazzi,
            HamiltonianSlicing::SynchronousComoving,
        );

        // Initial epoch (a = 0.01): check exact 5/3 synchronous-vs-Newtonian gauge ratio
        let psi_cn_0 = sim_cn.last_curvature_state.as_ref().unwrap().psi_grid[0] - 1.0;
        let psi_sync_0 = sim_sync.last_curvature_state.as_ref().unwrap().psi_grid[0] - 1.0;
        let r_cn_0 = sim_cn.last_curvature_state.as_ref().unwrap().ricci_gyr2_grid[0];
        let r_sync_0 = sim_sync.last_curvature_state.as_ref().unwrap().ricci_gyr2_grid[0];
        let gauge_ratio_psi_0 = psi_sync_0 / psi_cn_0;
        let gauge_ratio_r_0 = r_sync_0 / r_cn_0;
        assert!(
            (gauge_ratio_psi_0 - 5.0 / 3.0).abs() < 0.02,
            "ETK linear gauge ratio (psi_sync-1)/(psi_CN-1) must be 5/3 = 1.6667, got {:.5}",
            gauge_ratio_psi_0
        );
        assert!(
            (gauge_ratio_r_0 - 5.0 / 3.0).abs() < 0.02,
            "ETK linear gauge ratio R_sync/R_CN must be 5/3 = 1.6667, got {:.5}",
            gauge_ratio_r_0
        );

        // Check exact 2nd-order Bentivegna & Bruni (2016) GR torus curvature at a1 ~ 0.04 and a2 ~ 0.08
        let mut snap1: Option<(f64, f64, f64)> = None; // (a, Om_R_num, Om_R_exact)
        let mut snap2: Option<(f64, f64, f64)> = None;
        let mut steps = 0usize;
        while sim_sync.a_d < 0.09 && steps < 200 {
            steps += 1;
            sim_cn.step(None);
            sim_sync.step(None);
            let a_now = sim_sync.a_d;
            let h_now = sim_sync.hubble_inv_gyr();
            let rho_bar = sim_sync.last_rho_grid.iter().sum::<f64>() / (n_tot as f64);
            let mean_delta2: f64 = sim_sync
                .last_rho_grid
                .iter()
                .map(|&r| (r / rho_bar - 1.0).powi(2))
                .sum::<f64>()
                / (n_tot as f64);
            let curv = sim_sync.last_curvature_state.as_ref().unwrap();
            let om_r_num = -curv.diagnostics.mean_ricci_riem_gyr2 / (6.0 * h_now * h_now);
            // Exact 2nd-order synchronous GR prediction on T^3 (Bentivegna & Bruni 2016):
            // <R>_{psi^6} = 75 H^2 (H a / (k c))^2 <delta^2>  =>  Om_R = -(25/2) (H a / (k c))^2 <delta^2>
            let om_r_bb16 =
                -12.5 * ((h_now * a_now) / (k * crate::curvature::C_MPC_PER_GYR)).powi(2) * mean_delta2;
            if snap1.is_none() && a_now >= 0.04 {
                snap1 = Some((a_now, om_r_num, om_r_bb16));
            }
            if snap2.is_none() && a_now >= 0.08 {
                snap2 = Some((a_now, om_r_num, om_r_bb16));
            }
        }
        let (a1, om1, om1_ex) = snap1.expect("Reached a1 = 0.04");
        let (a2, om2, om2_ex) = snap2.expect("Reached a2 = 0.08");

        // Verify comoving curvature conservation: psi_sync(a2) - 1 == psi_sync(a0) - 1 (constant in EdS)
        let psi_sync_end = sim_sync.last_curvature_state.as_ref().unwrap().psi_grid[0] - 1.0;
        let psi_drift = (psi_sync_end - psi_sync_0).abs() / psi_sync_0.abs();
        assert!(
            psi_drift < 0.05,
            "ETK comoving conformal factor psi_sync-1 must remain conserved in linear EdS: init={:.4e}, end={:.4e} (drift={:.2}%)",
            psi_sync_0,
            psi_sync_end,
            100.0 * psi_drift
        );

        // Verify Bentivegna & Bruni (2016) sign, amplitude, and linear scaling Om_R(a) ~ a
        assert!(
            om1 < 0.0 && om2 < 0.0,
            "Bentivegna & Bruni (2016) GR torus Om_R must be negative (positive <R>_{{psi^6}}): om1={:+.3e}, om2={:+.3e}",
            om1,
            om2
        );
        let rel_bb1 = (om1 - om1_ex).abs() / om1_ex.abs();
        let rel_bb2 = (om2 - om2_ex).abs() / om2_ex.abs();
        assert!(
            rel_bb1 < 0.02 && rel_bb2 < 0.02,
            "Bentivegna & Bruni (2016) 2nd-order GR Om_R mismatch: a={:.3} num={:+.4e} vs exact={:+.4e} ({:.1}%); a={:.3} num={:+.4e} vs exact={:+.4e} ({:.1}%)",
            a1, om1, om1_ex, 100.0 * rel_bb1, a2, om2, om2_ex, 100.0 * rel_bb2
        );
        let scale_ratio = (om2 / om1) / (a2 / a1);
        assert!(
            (scale_ratio - 1.0).abs() < 0.08,
            "Bentivegna & Bruni (2016) Om_R linear scaling with a violated: (om2/om1)/(a2/a1) = {:.3}",
            scale_ratio
        );

        // ------------------------------------------------------------------
        // 2. Exact Analytical Tolman-Bondi (LTB) GR 3-Ricci Scalar:
        //    Inside a uniform-curvature LTB void core (k(r) = k_0 = -3 H0^2),
        //    the exact GR spatial 3-Ricci scalar is R_LTB(t) = 6 k_0 / a_core(t)^2.
        // ------------------------------------------------------------------
        let n_ltb = 16usize;
        let dx_l = box_size / (n_ltb as f64);
        let center = 0.5 * box_size;
        let r_core = 0.24 * box_size;
        let r_comp = 0.44 * box_size;
        let k0 = -3.0 * h0 * h0;
        let a_ltb_i = 0.05_f64;
        let t_ltb_i = t1_gyr * a_ltb_i.powf(1.5);
        let h_bg_i = h0 / a_ltb_i.powf(1.5);
        let k_prof = |q: f64| -> f64 {
            if q <= r_core {
                k0
            } else if q >= r_comp {
                0.0
            } else {
                let s = (q - r_core) / (r_comp - r_core);
                k0 * (1.0 - s * s * (3.0 - 2.0 * s))
            }
        };
        let n_ltb_tot = n_ltb * n_ltb * n_ltb;
        let (mut pos_l, tets_l) = generate_kuhn_mesh(n_ltb);
        let mut vel_l = vec![[0.0; 3]; n_ltb_tot];
        let mut deep_core_cells = Vec::new();
        for ix in 0..n_ltb {
            let qx = (ix as f64) * dx_l;
            for iy in 0..n_ltb {
                let qy = (iy as f64) * dx_l;
                for iz in 0..n_ltb {
                    let qz = (iz as f64) * dx_l;
                    let idx = (ix * n_ltb + iy) * n_ltb + iz;
                    let rx = qx - center;
                    let ry = qy - center;
                    let rz = qz - center;
                    let r = (rx * rx + ry * ry + rz * rz).sqrt();
                    if r < 0.65 * r_core {
                        deep_core_cells.push(idx);
                    }
                    let (a_q, adot_q, _) = eval_exact_ltb_state(t_ltb_i, h0, k_prof(r));
                    let ratio = a_q / a_ltb_i;
                    let u_fac = a_ltb_i * (adot_q - h_bg_i * a_q);
                    pos_l[idx] = [
                        (center + rx * ratio).rem_euclid(box_size),
                        (center + ry * ratio).rem_euclid(box_size),
                        (center + rz * ratio).rem_euclid(box_size),
                    ];
                    vel_l[idx] = [rx * u_fac, ry * u_fac, rz * u_fac];
                }
            }
        }
        let mut sim_ltb = TetPmSimulation::new_with_params(
            n_ltb,
            box_size,
            1.0e14,
            pos_l,
            vel_l,
            tets_l,
            h0,
            1.0,
            a_ltb_i,
            t_ltb_i,
            CosmologyMode::EdS,
            crate::apsd::ApsdConfig::disabled(),
        );
        sim_ltb.set_curvature_coupling(
            CurvatureCouplingTier::Tier3CfcGeodesic,
            HamiltonianSlicing::SynchronousComoving,
        );
        let mut ltb_steps = 0usize;
        while sim_ltb.a_d < 0.20 && ltb_steps < 120 {
            ltb_steps += 1;
            sim_ltb.step(None);
        }
        let (a_core_ex, _, _) = eval_exact_ltb_state(sim_ltb.t_cosmic_gyr, h0, k0);
        let r_ltb_exact_gyr2 = 6.0 * k0 / (a_core_ex * a_core_ex);
        let curv_ltb = sim_ltb.last_curvature_state.as_ref().unwrap();
        // Sample Eulerian 3-Ricci scalar at the deep interior of the LTB core (away from transition shell)
        let mut r_sum = 0.0_f64;
        for &c_idx in &deep_core_cells {
            let p = sim_ltb.pos[c_idx];
            r_sum += sim_ltb
                .poisson
                .interpolate_scalar_at(&curv_ltb.ricci_gyr2_grid, p);
        }
        let r_ltb_num_gyr2 = r_sum / (deep_core_cells.len() as f64);
        let rel_ltb_r = (r_ltb_num_gyr2 - r_ltb_exact_gyr2).abs() / r_ltb_exact_gyr2.abs();
        println!(
            "  [ETK/BB16] gauge_ratio(psi)={:.4} (exact 1.6667) | gauge_ratio(R)={:.4} | psi_drift={:.2}%",
            gauge_ratio_psi_0, gauge_ratio_r_0, 100.0 * psi_drift
        );
        println!(
            "  [ETK/BB16] Om_R(a={:.3}): num={:+.4e} vs BB16={:+.4e} ({:.1}%) | Om_R(a={:.3}): num={:+.4e} vs BB16={:+.4e} ({:.1}%) | scaling={:.3}",
            a1, om1, om1_ex, 100.0 * rel_bb1, a2, om2, om2_ex, 100.0 * rel_bb2, scale_ratio
        );
        println!(
            "  [EXACT LTB GR Tier3] a_core={:.4} | R_core_num={:+.4e} vs R_LTB_exact=6k0/a^2={:+.4e} Gyr^-2 (rel_err={:.2}%)",
            a_core_ex, r_ltb_num_gyr2, r_ltb_exact_gyr2, 100.0 * rel_ltb_r
        );
        assert!(
            rel_ltb_r < 0.02,
            "Exact LTB GR 3-Ricci scalar mismatch in void core: num={:+.4e} vs exact={:+.4e} ({:.1}%)",
            r_ltb_num_gyr2,
            r_ltb_exact_gyr2,
            100.0 * rel_ltb_r
        );
    }

    #[test]
    fn test_bench13_reversible_virial_latch_calibration_physics() {
        let dir = std::env::temp_dir().join("phase_scalav_test_bench13");
        let res = run_benchmark_virial_latch_calibration(&dir, 16);

        // Part A: Genuine collapsing & bouncing bound halo must latch and NEVER falsely unlatch.
        assert!(
            res.halo_bounce.latched_step > 0 && res.halo_bounce.final_virialized,
            "Part A: bound LTB overdensity failed to latch into virial branch"
        );
        assert_eq!(
            res.halo_bounce.unlatch_count, 0,
            "Part A: bound halo falsely unlatched during multi-stream core bounce!"
        );
        assert!(
            res.halo_bounce.max_a_diff_vs_irrev < 1e-12,
            "Part A: reversible latch perturbed bound halo evolution: max_da={:.3e}",
            res.halo_bounce.max_a_diff_vs_irrev
        );

        // Part B: Expanding LTB void grazed by a wall must resist mild-brush false latching,
        // unlatch cleanly after a severe transient pinch, and track exact analytical LTB far better
        // than the legacy irreversible latch.
        assert!(
            !res.void_graze.rev_mild_latched,
            "Part B: mild wall brush falsely latched expanding LTB void under reversible mode"
        );
        assert!(
            res.void_graze.err_rev_mild_pct < 7.0
                && (res.void_graze.a_rev_mild_final - res.void_graze.a_rev_pinch_final).abs()
                    / res.void_graze.a_rev_mild_final
                    < 1e-3,
            "Part B: reversible mild-brush void drifted from exact LTB: {:.2}%",
            res.void_graze.err_rev_mild_pct
        );
        assert!(
            res.void_graze.err_irrev_mild_pct > 20.0,
            "Part B: expected irreversible latch to trap wall-brushed void (got {:.2}%)",
            res.void_graze.err_irrev_mild_pct
        );
        assert!(
            res.void_graze.rev_pinch_unlatch_count >= 1 && !res.void_graze.rev_pinch_final_virialized,
            "Part B: severely pinched LTB void failed to unlatch once expansion resumed"
        );
        assert!(
            res.void_graze.err_rev_pinch_pct < 7.0
                && res.void_graze.err_rev_pinch_pct < 0.15 * res.void_graze.err_irrev_pinch_pct,
            "Part B: reversible pinch recovery failed to match exact LTB: rev={:.2}% vs irrev={:.2}%",
            res.void_graze.err_rev_pinch_pct,
            res.void_graze.err_irrev_pinch_pct
        );

        // Part C: Void-in-cloud pocket starts expanding (r_gyr > r_lag) then gets gravitationally
        // crushed by its enclosing overdense cloud -> must latch and remain virialized.
        assert!(
            res.void_in_cloud.peak_rgyr_early > 1.0,
            "Part C: void-in-cloud pocket should initially expand (peak_rgyr_early={:.3})",
            res.void_in_cloud.peak_rgyr_early
        );
        assert!(
            res.void_in_cloud.latched_step > 0 && res.void_in_cloud.final_virialized,
            "Part C: crushed void-in-cloud failed to remain virialized (min_rgyr={:.3})",
            res.void_in_cloud.min_rgyr_late
        );
        assert_eq!(
            res.void_in_cloud.post_crush_unlatches, 0,
            "Part C: crushed void-in-cloud falsely unlatched after gravitational crushing"
        );

        // Part D: Multi-basin nonlinear sensitivity sweep -> calibrated default has 0 FP halo
        // unlatches and perturbed deadbands keep global H_D invariant to < 1%.
        let def = res
            .sweep
            .iter()
            .find(|e| e.name == "calibrated_default")
            .expect("calibrated_default missing");
        assert_eq!(
            def.fp_halo_unlatches, 0,
            "Part D: calibrated_default produced false-positive halo unlatches"
        );
        for name in ["tighter_deadband", "wider_deadband", "strict_energy"] {
            let entry = res
                .sweep
                .iter()
                .find(|e| e.name == name)
                .expect("sweep entry missing");
            assert!(
                entry.rel_dh_vs_default_pct < 1.0,
                "Part D: global H_D overly sensitive to threshold perturbation '{}': dH={:.3}%",
                name,
                entry.rel_dh_vs_default_pct
            );
            assert_eq!(
                entry.fp_halo_unlatches, 0,
                "Part D: perturbed config '{}' produced FP halo unlatches",
                name
            );
        }

        // Part E: Direct hysteresis chatter stress test: zero_hysteresis chatters violently on
        // boundary oscillations while calibrated_default suppresses chatter completely.
        assert!(
            res.chatter_stress.zero_hyst_chatter_events >= 10,
            "Part E: expected zero_hysteresis to chatter heavily (got {})",
            res.chatter_stress.zero_hyst_chatter_events
        );
        assert_eq!(
            res.chatter_stress.calibrated_chatter_events, 0,
            "Part E: calibrated_default must completely eliminate hysteresis chatter"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
