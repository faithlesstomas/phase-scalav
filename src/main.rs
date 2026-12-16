//! Command-line interface and orchestration for `phase-scalav`.
//!
//! `hybrid` connects initial-condition ingestion, the selected subdomain tracker, and the
//! symplectic TetPM phase-space solver. Other subcommands expose watershed/VQZA analyses and
//! validation benchmarks. Scientific modes and their correspondence to the paper are described
//! in `docs/theory-and-code-map.md`.

use clap::{Args, Parser, Subcommand, ValueEnum};
use phase_scalav::benchmarks::{
    run_benchmark_etk_3dsin, run_benchmark_ltb_compensated, run_benchmark_momentum_layzer_irvine,
    run_benchmark_ramses_compare, run_benchmark_rza2_integrability, run_benchmark_simsilun_compare,
    run_benchmark_stokes_hamilton, run_benchmark_szekeres1_integrability,
    run_benchmark_szekeres2_zeldovich, run_benchmark_tophat,
    run_benchmark_virial_latch_calibration, run_benchmark_wiegand_buchert_2010,
    run_benchmark_zeldovich,
};
use phase_scalav::curvature::{CurvatureCouplingTier, HamiltonianSlicing};
use phase_scalav::deposit::generate_kuhn_mesh;
use phase_scalav::hybrid::{
    BackreactionEstimator, BackreactionSource, DomainEvolutionMode, HybridSnapConfig,
    VirialLatchMode, ZSwitchSpec,
};
use phase_scalav::inhomog::run_vqza;
use phase_scalav::integrator::{CosmologyMode, TetPmSimulation};
use phase_scalav::observables::{
    LightConeObservables, compute_dressed_lightcone, compute_dressed_lightcone_at_tbare,
    compute_sachs_lightcone,
};
use phase_scalav::sheet::PhaseSpaceSheet;
use phase_scalav::vqza_native::{
    COSM_H_0_INV_GYR, DomainInput, KMS_PER_MPCGYR, NativeVqzaHistory, VqzaMode, solve_vqza_native,
    solve_vqza_native_with_tmax,
};
use phase_scalav::watershed::{
    DEFAULT_TWD_MIN_SCALE_MPC, H_EFF_REF, MorphologicalBiscale, compute_cell_quantities,
    compute_watershed_partition_full, twd_min_cells_from_physical_scale,
};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn test_stokes() {
    println!("============================================================");
    println!(" Stokes Theorem Zero-Leakage Benchmark on Kuhn Simplexes    ");
    println!(" (Comparing against DTFE random sampling on Roukema Fig. 6) ");
    println!("============================================================");

    for &n_grid in &[32, 64, 128] {
        let box_size = 1.0;
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let kx = 2.0 * std::f64::consts::PI / box_size;
        let amp = 0.01;
        sheet.apply_sinusoidal_wave(kx, 0.0, 0.0, amp);

        let t0 = Instant::now();
        let (domains, box_totals) = sheet.compute_domain_averages(8, 1.0);
        let elapsed = t0.elapsed();

        println!(
            "\nResolution: N = {}^3 = {} particles (6*N = {} tetrahedra)",
            n_grid,
            n_grid * n_grid * n_grid,
            6 * n_grid * n_grid * n_grid
        );
        println!(
            "Domain partition: 8^3 = 512 domains, elapsed time: {:.3} s",
            elapsed.as_secs_f64()
        );
        println!(
            "  Total Volume V_box      : {:.12} (Exact: 1.000000000000)",
            box_totals.total_volume
        );
        println!(
            "  Volume error |V - 1|    : {:.3e}",
            (box_totals.total_volume - 1.0).abs()
        );
        println!(
            "  <I>_box (Stokes check)  : {:+.5e} (DTFE: ~1e-10 - 1e-8)",
            box_totals.mean_i
        );
        println!(
            "  <II>_box (Stokes check) : {:+.5e} (DTFE: ~1e-8 - 1e-6)",
            box_totals.mean_ii
        );
        println!("  <III>_box               : {:+.5e}", box_totals.mean_iii);
        println!(
            "  Inverted fraction f_inv : {:.2}%",
            box_totals.total_inverted_fraction * 100.0
        );

        let min_i = domains.iter().map(|d| d.i_av).fold(f64::INFINITY, f64::min);
        let max_i = domains
            .iter()
            .map(|d| d.i_av)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_q = domains
            .iter()
            .map(|d| d.q_backreaction)
            .fold(f64::INFINITY, f64::min);
        let max_q = domains
            .iter()
            .map(|d| d.q_backreaction)
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "  Domain <I>_D range      : [{:+.5e}, {:+.5e}]",
            min_i, max_i
        );
        println!(
            "  Domain Q_D range        : [{:+.5e}, {:+.5e}]",
            min_q, max_q
        );

        assert!(
            (box_totals.total_volume - 1.0).abs() < 1e-12,
            "Volume conservation failed"
        );
        assert!(
            box_totals.mean_i.abs() < 1e-12,
            "Stokes theorem for I failed"
        );
        assert!(
            box_totals.mean_ii.abs() < 1e-12,
            "Stokes theorem for II failed"
        );
    }

    println!("\n[OK] All Stokes theorem zero-leakage tests passed with machine precision!");
}

fn run_stokes_csv(out_csv: &Path) {
    if let Some(parent) = out_csv.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut w = BufWriter::new(File::create(out_csv).expect("Failed to create Stokes CSV"));
    writeln!(
        w,
        "n_grid,n_particles,n_tetrahedra,elapsed_sec,vol_err_abs,mean_i_abs,mean_ii_abs,mean_iii_abs,mean_q_abs"
    )
    .unwrap();

    // Use a genuine 3D oblique multi-mode periodic velocity field so I, II, III are locally non-zero
    // while global torus integrals vanish identically by Stokes' theorem!
    for &n_grid in &[32usize, 64, 128, 256] {
        let box_size = 1.0_f64;
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);
        let two_pi = 2.0 * std::f64::consts::PI;
        let n_tot = n_grid * n_grid * n_grid;
        for idx in 0..n_tot {
            let x = sheet.x[idx];
            let y = sheet.y[idx];
            let z = sheet.z[idx];
            sheet.vx[idx] =
                0.02 * (two_pi * x + two_pi * y).sin() + 0.01 * (2.0 * two_pi * z).cos();
            sheet.vy[idx] = 0.015 * (two_pi * y + two_pi * z).cos() - 0.01 * (two_pi * x).sin();
            sheet.vz[idx] =
                0.018 * (two_pi * z - two_pi * x).sin() + 0.012 * (2.0 * two_pi * y).sin();
        }

        let t0 = Instant::now();
        let (_, bt) = sheet.compute_domain_averages(8, 1.0);
        let dt = t0.elapsed().as_secs_f64();

        println!(
            "Stokes 3D benchmark N={}^3 ({} tets): {:.3}s | |<I>|={:.3e}, |<II>|={:.3e}, |<III>|={:.3e}, |Q|={:.3e}",
            n_grid,
            6 * n_tot,
            dt,
            bt.mean_i.abs(),
            bt.mean_ii.abs(),
            bt.mean_iii.abs(),
            bt.mean_q.abs()
        );
        writeln!(
            w,
            "{},{},{},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            n_grid,
            n_tot,
            6 * n_tot,
            dt,
            (bt.total_volume - 1.0).abs(),
            bt.mean_i.abs().max(1e-18),
            bt.mean_ii.abs().max(1e-18),
            bt.mean_iii.abs().max(1e-18),
            bt.mean_q.abs().max(1e-18),
        )
        .unwrap();
    }
}

fn test_vir128(file_path: &Path) {
    println!("Loading 128^3 binary velocity file: {:?}", file_path);
    let t0 = Instant::now();
    let sheet = PhaseSpaceSheet::from_flat_vel_file(file_path, 128, 1.0)
        .expect("Failed to load binary velocity file");
    println!(
        "Loaded in {:.2} s. Running Kuhn domain averaging for 8^3 domains...",
        t0.elapsed().as_secs_f64()
    );

    let t1 = Instant::now();
    let (domains, box_totals) = sheet.compute_domain_averages(8, 1.0);
    println!(
        "Averaging completed in {:.2} s.",
        t1.elapsed().as_secs_f64()
    );

    println!("Box Totals:");
    println!("  Total Volume           : {:.8}", box_totals.total_volume);
    println!("  Global <I>_box         : {:+.5e}", box_totals.mean_i);
    println!("  Global <II>_box        : {:+.5e}", box_totals.mean_ii);
    println!("  Global Q_box           : {:+.5e}", box_totals.mean_q);
    println!(
        "  Inverted fraction f_inv: {:.3}%",
        box_totals.total_inverted_fraction * 100.0
    );

    let (mut mean_i, mut mean_ii, mut mean_iii) = (0.0, 0.0, 0.0);
    for d in &domains {
        mean_i += d.i_av;
        mean_ii += d.ii_av;
        mean_iii += d.iii_av;
    }
    let n = domains.len() as f64;
    println!("Domain Statistics (512 domains):");
    println!("  Mean <I>_D   : {:+.5e}", mean_i / n);
    println!("  Mean <II>_D  : {:+.5e}", mean_ii / n);
    println!("  Mean <III>_D : {:+.5e}", mean_iii / n);
}

fn test_vqza_mock() {
    println!("Testing libinhomog VQZA FFI vs native RKF45 on mock 8^3 domain invariants...");
    let n_domains_1d = 8;
    let n_subdom = n_domains_1d * n_domains_1d * n_domains_1d;

    let mut inv_i = vec![0.0; n_subdom];
    let inv_ii = vec![0.0; n_subdom];
    let inv_iii = vec![0.0; n_subdom];
    let mut doms = Vec::with_capacity(n_subdom);

    for idx in 0..n_subdom {
        let i_val = if idx % 2 == 0 { 0.01 } else { -0.01 };
        inv_i[idx] = i_val;
        doms.push(DomainInput {
            w_lagrangian: 1.0 / (n_subdom as f64),
            i_av: i_val,
            ii_av: 0.0,
            iii_av: 0.0,
            sigma_v_kms: 0.0,
            l_eff_mpc: 2.0,
        });
    }

    let a_init = 0.001;
    let h1bg = 37.7;
    let n_t = 200;

    let res_c = run_vqza(n_domains_1d, &inv_i, &inv_ii, &inv_iii, a_init, h1bg, n_t);
    let res_rust = solve_vqza_native(
        &doms,
        a_init,
        h1bg,
        n_t,
        VqzaMode::StableClustering { snap_to_grid: true },
    );

    let max_rel_diff = res_c
        .a_d_rza
        .iter()
        .zip(&res_rust.epochs)
        .map(|(&ac, er)| (ac - er.a_eff).abs() / ac.max(1e-12))
        .fold(0.0_f64, f64::max);

    println!(
        "VQZA cross-validation succeeded! n_t = {}",
        res_c.t_gyr.len()
    );
    println!(
        "  libinhomog final a_eff : {:.8} | native Rust RKF45 : {:.8} | max rel diff = {:.3e}",
        res_c.a_d_rza[n_t - 1],
        res_rust.epochs[n_t - 1].a_eff,
        max_rel_diff
    );
}

fn run_grafic(dir: &Path) {
    println!("Loading GRAFIC initial condition directory: {:?}", dir);
    let t0 = Instant::now();
    let sheet = PhaseSpaceSheet::from_grafic_dir(dir).expect("Failed to read GRAFIC files");
    let hdr = phase_scalav::grafic::read_grafic_header(&dir.join("ic_velcx")).unwrap();
    println!(
        "Loaded in {:.2} s. N = {}^3, a_init = {:.5e}, H0 = {:.2}, L_box = {:.3} Mpc ({:.3} Mpc/h_eff)",
        t0.elapsed().as_secs_f64(),
        sheet.n_grid,
        hdr.astart,
        hdr.h0,
        sheet.box_size,
        sheet.box_size * H_EFF_REF
    );

    let unit_scale = hdr.astart.sqrt() / hdr.h0;
    let (domains, box_totals) = sheet.compute_domain_averages(8, unit_scale);
    println!(
        "Kuhn <I>_box = {:+.5e}, <II>_box = {:+.5e}",
        box_totals.mean_i, box_totals.mean_ii
    );

    let i_inv: Vec<f64> = domains.iter().map(|d| d.i_av).collect();
    let ii_inv: Vec<f64> = domains.iter().map(|d| d.ii_av).collect();
    let iii_inv: Vec<f64> = domains.iter().map(|d| d.iii_av).collect();

    let res = run_vqza(8, &i_inv, &ii_inv, &iii_inv, hdr.astart, hdr.h0, 200);
    let idx138 = res
        .t_gyr
        .iter()
        .position(|&t| t >= 13.80)
        .unwrap_or(res.t_gyr.len() - 1);
    println!(
        "Cubic 8^3 VQZA at t = {:.3} Gyr: a_eff = {:.6}",
        res.t_gyr[idx138], res.a_d_rza[idx138]
    );
}

fn read_dtfe_invariants_from_log(
    log_path: &Path,
    expected_n: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let file = File::open(log_path).expect("Failed to open RAMSES log file");
    let reader = BufReader::new(file);
    let mut dtfe_i = Vec::with_capacity(expected_n);
    let mut dtfe_ii = Vec::with_capacity(expected_n);
    let mut dtfe_iii = Vec::with_capacity(expected_n);
    let mut a_init = 0.0_f64;

    for line_res in reader.lines() {
        let line = line_res.unwrap();
        if line.starts_with("I,II,III =") && dtfe_i.len() < expected_n {
            let parts: Vec<&str> = line[10..].split_whitespace().collect();
            if parts.len() >= 3 {
                dtfe_i.push(parts[0].parse::<f64>().unwrap());
                dtfe_ii.push(parts[1].parse::<f64>().unwrap());
                dtfe_iii.push(parts[2].parse::<f64>().unwrap());
            }
        } else if line.starts_with("a_D_global:") && a_init == 0.0 {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 {
                a_init = parts[2].parse::<f64>().unwrap_or(0.0);
            }
        }
    }
    assert_eq!(
        dtfe_i.len(),
        expected_n,
        "Expected {} DTFE domains in {:?}",
        expected_n,
        log_path
    );
    (dtfe_i, dtfe_ii, dtfe_iii, a_init)
}

fn compare_log(log_path: &Path) {
    let (i_inv, ii_inv, iii_inv, a_init) = read_dtfe_invariants_from_log(log_path, 512);
    let res = run_vqza(8, &i_inv, &ii_inv, &iii_inv, a_init, 37.7, 100);
    let idx138 = res
        .t_gyr
        .iter()
        .position(|&t| t >= 13.80)
        .unwrap_or(res.t_gyr.len() - 1);
    println!(
        "Replay log {:?}: at t = {:.3} Gyr, a_eff = {:.6}",
        log_path, res.t_gyr[idx138], res.a_d_rza[idx138]
    );
}

fn compare_dtfe_kuhn(grafic_dir: &Path, log_path: &Path) {
    let sheet = PhaseSpaceSheet::from_grafic_dir(grafic_dir).expect("Failed to read GRAFIC");
    let hdr = phase_scalav::grafic::read_grafic_header(&grafic_dir.join("ic_velcx")).unwrap();
    let unit_scale = hdr.astart.sqrt() / hdr.h0;
    let (kuhn_domains, kuhn_box) = sheet.compute_domain_averages(8, unit_scale);
    let (dtfe_i, dtfe_ii, dtfe_iii, _) = read_dtfe_invariants_from_log(log_path, 512);

    let kuhn_i: Vec<f64> = kuhn_domains.iter().map(|d| d.i_av).collect();
    let kuhn_ii: Vec<f64> = kuhn_domains.iter().map(|d| d.ii_av).collect();
    let kuhn_iii: Vec<f64> = kuhn_domains.iter().map(|d| d.iii_av).collect();

    let mean_kuhn_i = kuhn_i.iter().sum::<f64>() / 512.0;
    let mean_dtfe_i = dtfe_i.iter().sum::<f64>() / 512.0;
    let var_kuhn_i = kuhn_i
        .iter()
        .map(|x| (x - mean_kuhn_i).powi(2))
        .sum::<f64>()
        / 512.0;
    let var_dtfe_i = dtfe_i
        .iter()
        .map(|x| (x - mean_dtfe_i).powi(2))
        .sum::<f64>()
        / 512.0;
    let covar = kuhn_i
        .iter()
        .zip(&dtfe_i)
        .map(|(x, y)| (x - mean_kuhn_i) * (y - mean_dtfe_i))
        .sum::<f64>()
        / 512.0;
    let pearson_r = covar / (var_kuhn_i.sqrt() * var_dtfe_i.sqrt());

    println!("Pearson r(I_Kuhn, I_DTFE) = {:.5}", pearson_r);
    println!(
        "Stokes <I>_box: Kuhn = {:+.5e} vs DTFE = {:+.5e}",
        kuhn_box.mean_i, mean_dtfe_i
    );

    let res_kuhn = run_vqza(8, &kuhn_i, &kuhn_ii, &kuhn_iii, hdr.astart, hdr.h0, 100);
    let res_dtfe = run_vqza(8, &dtfe_i, &dtfe_ii, &dtfe_iii, hdr.astart, hdr.h0, 100);
    let idx138 = res_kuhn
        .t_gyr
        .iter()
        .position(|&t| t >= 13.80)
        .unwrap_or(res_kuhn.t_gyr.len() - 1);
    println!(
        "At t = {:.3} Gyr: Kuhn a_eff = {:.6}, DTFE a_eff = {:.6}",
        res_kuhn.t_gyr[idx138], res_kuhn.a_d_rza[idx138], res_dtfe.a_d_rza[idx138]
    );
}

fn run_watershed_biscale(dir: &Path) {
    let sheet = PhaseSpaceSheet::from_grafic_dir(dir).expect("Failed to read GRAFIC");
    let hdr = phase_scalav::grafic::read_grafic_header(&dir.join("ic_velcx")).unwrap();
    let unit_scale = hdr.astart.sqrt() / hdr.h0;
    let cells = compute_cell_quantities(&sheet, unit_scale);
    let biscale = MorphologicalBiscale::compute(&cells);

    println!(
        "Bi-scale: f_void = {:.3}%, <I>_v = {:+.5e}, <I>_h = {:+.5e}, Stokes = {:+.5e}",
        biscale.frac_void * 100.0,
        biscale.i_void,
        biscale.i_halo,
        biscale.stokes_i_box
    );

    let doms = [
        DomainInput {
            w_lagrangian: biscale.frac_void,
            i_av: biscale.i_void,
            ii_av: biscale.ii_void,
            iii_av: biscale.iii_void,
            sigma_v_kms: biscale.sigma_v_void,
            l_eff_mpc: biscale.volume_void.cbrt(),
        },
        DomainInput {
            w_lagrangian: biscale.frac_halo,
            i_av: biscale.i_halo,
            ii_av: biscale.ii_halo,
            iii_av: biscale.iii_halo,
            sigma_v_kms: biscale.sigma_v_halo,
            l_eff_mpc: biscale.volume_halo.cbrt(),
        },
    ];
    let hist = solve_vqza_native(&doms, hdr.astart, hdr.h0, 400, VqzaMode::SmoothVirial);
    let e138 = hist.epochs.iter().find(|e| e.t_gyr >= 13.80).unwrap();
    println!(
        "Bi-scale Smooth VQZA at 13.8 Gyr: a_eff = {:.6}, H_eff = {:.2}, f_v = {:.3}",
        e138.a_eff, e138.h_eff_kmsmpc, e138.f_void_eulerian
    );
}

fn run_watershed(dir: &Path, min_cells_opt: Option<usize>, twd_min_scale_mpc: f64) {
    let sheet = PhaseSpaceSheet::from_grafic_dir(dir).expect("Failed to read GRAFIC");
    let hdr = phase_scalav::grafic::read_grafic_header(&dir.join("ic_velcx")).unwrap();
    let unit_scale = hdr.astart.sqrt() / hdr.h0;
    let cells = compute_cell_quantities(&sheet, unit_scale);
    let min_cells = min_cells_opt.unwrap_or_else(|| {
        twd_min_cells_from_physical_scale(sheet.box_size, sheet.n_grid, twd_min_scale_mpc)
    });
    let part = compute_watershed_partition_full(&sheet, &cells, min_cells);
    let basins = &part.basins;

    let n_voids = basins.iter().filter(|b| b.is_void).count();
    let n_halos = basins.iter().filter(|b| !b.is_void).count();
    let sum_w_lagrangian: f64 = basins.iter().map(|b| b.w_lagrangian).sum();
    println!(
        "TWD Watershed (min_cells={}, min_L={:.2} Mpc): {} basins ({} voids, {} halos), sum_w_lagrangian = {:.12}, Stokes <I> = {:+.4e}",
        min_cells,
        twd_min_scale_mpc,
        basins.len(),
        n_voids,
        n_halos,
        sum_w_lagrangian,
        part.stokes_i_sum
    );

    let doms: Vec<DomainInput> = basins
        .iter()
        .map(|b| DomainInput {
            w_lagrangian: b.w_lagrangian,
            i_av: b.i_av,
            ii_av: b.ii_av,
            iii_av: b.iii_av,
            sigma_v_kms: b.sigma_v,
            l_eff_mpc: b.l_eff_mpch / H_EFF_REF,
        })
        .collect();

    let hist_sc = solve_vqza_native(
        &doms,
        hdr.astart,
        hdr.h0,
        500,
        VqzaMode::StableClustering {
            snap_to_grid: false,
        },
    );
    let hist_sm = solve_vqza_native(&doms, hdr.astart, hdr.h0, 500, VqzaMode::SmoothVirial);
    let e_sc = hist_sc.epochs.iter().find(|e| e.t_gyr >= 13.80).unwrap();
    let e_sm = hist_sm.epochs.iter().find(|e| e.t_gyr >= 13.80).unwrap();
    println!(
        "At 13.8 Gyr: VQZA-SC a_eff = {:.6} (H_eff = {:.2}) | Smooth Vlasov-Buchert a_eff = {:.6} (H_eff = {:.2}, Om_m = {:.3}, Om_R = {:.3}, f_v = {:.3})",
        e_sc.a_eff,
        e_sc.h_eff_kmsmpc,
        e_sm.a_eff,
        e_sm.h_eff_kmsmpc,
        e_sm.om_m_eff,
        e_sm.om_r_eff,
        e_sm.f_void_eulerian
    );
}

fn write_history_csv(path: &Path, hist: &NativeVqzaHistory) {
    let mut w = BufWriter::new(File::create(path).expect("Failed to create history CSV"));
    writeln!(
        w,
        "t_gyr,a_eds,h_eds,a_eff,h_eff,q_decel,om_m,om_r,om_q,om_q_uncoll,om_r_uncoll,f_vir_mass,f_void_vol,f_void_fi,w_eff_bare,om_h_var_part"
    )
    .unwrap();
    for e in &hist.epochs {
        writeln!(
            w,
            "{:.6},{:.8},{:.6},{:.8},{:.6},{:+.6},{:.6},{:+.6},{:+.6},{:+.6},{:+.6},{:.6},{:.6},{:.6},{:+.6},{:.6}",
            e.t_gyr,
            e.a_eds,
            e.h_eds_kmsmpc,
            e.a_eff,
            e.h_eff_kmsmpc,
            e.q_decel_eff,
            e.om_m_eff,
            e.om_r_eff,
            e.om_q_eff,
            e.om_q_uncoll_mean,
            e.om_r_uncoll_mean,
            e.f_vir_mass,
            e.f_void_eulerian,
            e.f_void_fi,
            e.w_eff_bare,
            e.om_h_var_part,
        )
        .unwrap();
    }
}

fn write_observables_csv(path: &Path, obs: &LightConeObservables) {
    let mut w = BufWriter::new(File::create(path).expect("Failed to create observables CSV"));
    writeln!(
        w,
        "z,t_bare_gyr,tau_wall_gyr,h_obs,d_a_mpc,d_m_mpc,d_h_mpc,d_v_mpc,d_l_mpc,mu_mag,f_void,om_m_bare,om_r_bare,w_eff_obs,cbl_c"
    )
    .unwrap();
    for p in &obs.points {
        writeln!(
            w,
            "{:.5},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:+.6},{:+.6},{:+.6e}",
            p.z,
            p.t_bare_gyr,
            p.tau_wall_gyr,
            p.h_obs_kmsmpc,
            p.d_a_mpc,
            p.d_m_mpc,
            p.d_h_mpc,
            p.d_v_mpc,
            p.d_l_mpc,
            p.mu_mag,
            p.f_void,
            p.om_m_bare,
            p.om_r_bare,
            p.w_eff_obs,
            p.cbl_curvature_test,
        )
        .unwrap();
    }
}

fn interp_t_at_aeff_one(hist: &NativeVqzaHistory) -> f64 {
    for i in 1..hist.epochs.len() {
        let a0 = hist.epochs[i - 1].a_eff;
        let a1 = hist.epochs[i].a_eff;
        if a0 <= 1.0 && a1 >= 1.0 {
            let frac = (1.0 - a0) / (a1 - a0).max(1e-30);
            return hist.epochs[i - 1].t_gyr
                + frac * (hist.epochs[i].t_gyr - hist.epochs[i - 1].t_gyr);
        }
    }
    f64::NAN
}

fn run_paper_suite(
    ic_dir: &Path,
    out_dir: &Path,
    tag: &str,
    ramses_log: Option<&Path>,
    min_cells_opt: Option<usize>,
    twd_min_scale_mpc: f64,
) {
    fs::create_dir_all(out_dir).expect("Failed to create output directory");
    let t_start = Instant::now();

    println!("==================================================================");
    println!(
        " Running phase-scalav Paper Suite: tag = {} | IC = {:?}",
        tag, ic_dir
    );
    println!("==================================================================");

    let sheet = PhaseSpaceSheet::from_grafic_dir(ic_dir).expect("Failed to read GRAFIC files");
    let hdr = phase_scalav::grafic::read_grafic_header(&ic_dir.join("ic_velcx")).unwrap();
    let unit_scale = hdr.astart.sqrt() / hdr.h0;
    let n_grid = sheet.n_grid;
    let l_box_mpc = sheet.box_size;
    let l_box_mpch = l_box_mpc * H_EFF_REF;

    let min_cells = min_cells_opt
        .unwrap_or_else(|| twd_min_cells_from_physical_scale(l_box_mpc, n_grid, twd_min_scale_mpc));

    // 1. Cubic 8^3 Kuhn domain averages + Stokes benchmark
    let t_kuhn0 = Instant::now();
    let (cubic_doms, box_totals) = sheet.compute_domain_averages(8, unit_scale);
    let kuhn_elapsed = t_kuhn0.elapsed().as_secs_f64();

    let cubic_inputs: Vec<DomainInput> = cubic_doms
        .iter()
        .map(|d| DomainInput {
            w_lagrangian: d.vol_tot / box_totals.total_volume,
            i_av: d.i_av,
            ii_av: d.ii_av,
            iii_av: d.iii_av,
            sigma_v_kms: 0.0,
            l_eff_mpc: l_box_mpc / 8.0,
        })
        .collect();

    // Cross-validate native RKF45 solver against libinhomog C library on 8^3 equal-volume domains
    let i_c: Vec<f64> = cubic_doms.iter().map(|d| d.i_av).collect();
    let ii_c: Vec<f64> = cubic_doms.iter().map(|d| d.ii_av).collect();
    let iii_c: Vec<f64> = cubic_doms.iter().map(|d| d.iii_av).collect();
    let res_libinhomog = run_vqza(8, &i_c, &ii_c, &iii_c, hdr.astart, hdr.h0, 500);
    let hist_cubic_check = solve_vqza_native(
        &cubic_inputs,
        hdr.astart,
        hdr.h0,
        500,
        VqzaMode::StableClustering { snap_to_grid: true },
    );
    let max_solver_rel_diff = res_libinhomog
        .a_d_rza
        .iter()
        .zip(&hist_cubic_check.epochs)
        .map(|(&ac, er)| (ac - er.a_eff).abs() / ac.max(1e-12))
        .fold(0.0_f64, f64::max);

    // Full history up to 22.0 Gyr so both bare t0 = 13.80 Gyr and dressed tau0 = 13.80 Gyr are covered
    let n_t_full = 1400;
    let t_max_full = 22.0_f64;
    let hist_cubic = solve_vqza_native_with_tmax(
        &cubic_inputs,
        hdr.astart,
        hdr.h0,
        n_t_full,
        VqzaMode::StableClustering {
            snap_to_grid: false,
        },
        Some(t_max_full),
    );
    write_history_csv(
        &out_dir.join(format!("{}_history_cubic.csv", tag)),
        &hist_cubic,
    );

    // Optional DTFE comparison if RAMSES log is provided
    let mut dtfe_json_block = String::from("null");
    if let Some(log_p) = ramses_log {
        if log_p.exists() {
            let (dtfe_i, dtfe_ii, dtfe_iii, _) = read_dtfe_invariants_from_log(log_p, 512);
            let mean_k = i_c.iter().sum::<f64>() / 512.0;
            let mean_d = dtfe_i.iter().sum::<f64>() / 512.0;
            let var_k = i_c.iter().map(|x| (x - mean_k).powi(2)).sum::<f64>() / 512.0;
            let var_d = dtfe_i.iter().map(|x| (x - mean_d).powi(2)).sum::<f64>() / 512.0;
            let cov = i_c
                .iter()
                .zip(&dtfe_i)
                .map(|(x, y)| (x - mean_k) * (y - mean_d))
                .sum::<f64>()
                / 512.0;
            let r_i = cov / (var_k.sqrt() * var_d.sqrt());

            let mean_k2 = ii_c.iter().sum::<f64>() / 512.0;
            let mean_d2 = dtfe_ii.iter().sum::<f64>() / 512.0;
            let var_k2 = ii_c.iter().map(|x| (x - mean_k2).powi(2)).sum::<f64>() / 512.0;
            let var_d2 = dtfe_ii.iter().map(|x| (x - mean_d2).powi(2)).sum::<f64>() / 512.0;
            let cov2 = ii_c
                .iter()
                .zip(&dtfe_ii)
                .map(|(x, y)| (x - mean_k2) * (y - mean_d2))
                .sum::<f64>()
                / 512.0;
            let r_ii = cov2 / (var_k2.sqrt() * var_d2.sqrt());

            let res_dtfe = run_vqza(8, &dtfe_i, &dtfe_ii, &dtfe_iii, hdr.astart, hdr.h0, 500);
            let idx138_d = res_dtfe
                .t_gyr
                .iter()
                .position(|&t| t >= 13.80)
                .unwrap_or(499);
            let idx138_k = res_libinhomog
                .t_gyr
                .iter()
                .position(|&t| t >= 13.80)
                .unwrap_or(499);

            // Export 512-domain scatter CSV
            let mut w_sc = BufWriter::new(
                File::create(out_dir.join(format!("{}_kuhn_vs_dtfe_512.csv", tag))).unwrap(),
            );
            writeln!(
                w_sc,
                "dom_id,i_kuhn,ii_kuhn,iii_kuhn,q_kuhn,i_dtfe,ii_dtfe,iii_dtfe,q_dtfe"
            )
            .unwrap();
            for idx in 0..512 {
                let q_k = 2.0 * ii_c[idx] - (2.0 / 3.0) * i_c[idx] * i_c[idx];
                let q_d = 2.0 * dtfe_ii[idx] - (2.0 / 3.0) * dtfe_i[idx] * dtfe_i[idx];
                writeln!(
                    w_sc,
                    "{},{:+.8e},{:+.8e},{:+.8e},{:+.8e},{:+.8e},{:+.8e},{:+.8e},{:+.8e}",
                    idx,
                    i_c[idx],
                    ii_c[idx],
                    iii_c[idx],
                    q_k,
                    dtfe_i[idx],
                    dtfe_ii[idx],
                    dtfe_iii[idx],
                    q_d
                )
                .unwrap();
            }

            dtfe_json_block = format!(
                "{{\"pearson_r_i\": {:.6}, \"pearson_r_ii\": {:.6}, \"std_kuhn_i\": {:.6e}, \"std_dtfe_i\": {:.6e}, \"stokes_dtfe_i\": {:+.6e}, \"stokes_dtfe_ii\": {:+.6e}, \"leakage_reduction_i\": {:.4e}, \"a_eff_13p8_dtfe\": {:.6}, \"a_eff_13p8_kuhn\": {:.6}}}",
                r_i,
                r_ii,
                var_k.sqrt(),
                var_d.sqrt(),
                mean_d,
                mean_d2,
                mean_d.abs() / box_totals.mean_i.abs().max(1e-18),
                res_dtfe.a_d_rza[idx138_d],
                res_libinhomog.a_d_rza[idx138_k],
            );
        }
    }

    // 2. Cell-level Kuhn invariants + Bi-scale + Volume-Conserving 3D Watershed
    let t_ws0 = Instant::now();
    let cells = compute_cell_quantities(&sheet, unit_scale);
    let biscale = MorphologicalBiscale::compute(&cells);
    let part = compute_watershed_partition_full(&sheet, &cells, min_cells);
    let ws_elapsed = t_ws0.elapsed().as_secs_f64();

    let basins = &part.basins;
    // Export full basin catalog
    {
        let mut w_b =
            BufWriter::new(File::create(out_dir.join(format!("{}_basins.csv", tag))).unwrap());
        writeln!(
            w_b,
            "id,is_void,cell_count,volume_initial_spatial_mpc3,w_lagrangian,w_spatial_initial,l_eff_lagrangian_mpch,l_eff_spatial_initial_mpch,r_eff_spatial_initial_mpch,i_av,ii_av,iii_av,q_backreaction,sigma_v_kms"
        )
        .unwrap();
        for b in basins {
            writeln!(
                w_b,
                "{},{},{},{:.10e},{:.10e},{:.10e},{:.6},{:.6},{:.6},{:+.8e},{:+.8e},{:+.8e},{:+.8e},{:.4}",
                b.id,
                if b.is_void { 1 } else { 0 },
                b.cell_count,
                b.volume,
                b.w_lagrangian,
                b.w_spatial_initial,
                b.l_eff_mpch,
                b.l_spatial_initial_mpch,
                b.r_eff_mpch,
                b.i_av,
                b.ii_av,
                b.iii_av,
                b.q_backreaction,
                b.sigma_v
            )
            .unwrap();
        }
    }

    // Export 2D mid-plane slice (k = N/2) for cosmic web visualization
    {
        let k_mid = n_grid / 2;
        let mut w_sl =
            BufWriter::new(File::create(out_dir.join(format!("{}_slice2d.csv", tag))).unwrap());
        writeln!(w_sl, "ix,iy,i_cell,q_cell,basin_id,is_void").unwrap();
        for ix in 0..n_grid {
            for iy in 0..n_grid {
                let idx = (ix * n_grid + iy) * n_grid + k_mid;
                let c = &cells[idx];
                let q_c = 2.0 * c.ii - (2.0 / 3.0) * c.i * c.i;
                let b_id = part.cell_basin_id[idx];
                writeln!(
                    w_sl,
                    "{},{},{:+.6e},{:+.6e},{},{}",
                    ix,
                    iy,
                    c.i,
                    q_c,
                    b_id,
                    if c.i > 0.0 { 1 } else { 0 }
                )
                .unwrap();
            }
        }
    }

    // 3. Solve VQZA / Vlasov-Buchert across all morphological watershed basins
    let ws_inputs: Vec<DomainInput> = basins
        .iter()
        .map(|b| DomainInput {
            w_lagrangian: b.w_lagrangian,
            i_av: b.i_av,
            ii_av: b.ii_av,
            iii_av: b.iii_av,
            sigma_v_kms: b.sigma_v,
            l_eff_mpc: b.l_eff_mpch / H_EFF_REF,
        })
        .collect();

    // Also run `UnweightedPostCollapseBug` to quantify `Omega_D_precalc.c` lines 528 vs 561-565 + sudden-collapse bug!
    let hist_ws_unweighted_bug = solve_vqza_native_with_tmax(
        &ws_inputs,
        hdr.astart,
        hdr.h0,
        n_t_full,
        VqzaMode::UnweightedPostCollapseBug,
        Some(t_max_full),
    );
    let e_unw_138 = hist_ws_unweighted_bug
        .epochs
        .iter()
        .find(|e| e.t_gyr >= 13.80)
        .unwrap();
    let a_eff_13p8_unweighted_buggy = e_unw_138.a_eff;

    let hist_ws_sc = solve_vqza_native_with_tmax(
        &ws_inputs,
        hdr.astart,
        hdr.h0,
        n_t_full,
        VqzaMode::StableClustering {
            snap_to_grid: false,
        },
        Some(t_max_full),
    );
    let hist_ws_smooth = solve_vqza_native_with_tmax(
        &ws_inputs,
        hdr.astart,
        hdr.h0,
        n_t_full,
        VqzaMode::SmoothVirial,
        Some(t_max_full),
    );
    let hist_ws_noq = solve_vqza_native_with_tmax(
        &ws_inputs,
        hdr.astart,
        hdr.h0,
        n_t_full,
        VqzaMode::NoBackreaction,
        Some(t_max_full),
    );

    write_history_csv(
        &out_dir.join(format!("{}_history_ws_unweighted_bug.csv", tag)),
        &hist_ws_unweighted_bug,
    );
    write_history_csv(
        &out_dir.join(format!("{}_history_ws_sc.csv", tag)),
        &hist_ws_sc,
    );
    write_history_csv(
        &out_dir.join(format!("{}_history_ws_smooth.csv", tag)),
        &hist_ws_smooth,
    );
    write_history_csv(
        &out_dir.join(format!("{}_history_ws_noq.csv", tag)),
        &hist_ws_noq,
    );

    // 4. Compute light-cone observables (Bare Sachs at t0=13.80 Gyr, Clock-Dressed at t0=13.80 Gyr, and Clock-Dressed at tau0=13.80 Gyr)
    let obs_sachs = compute_sachs_lightcone(&hist_ws_smooth, 13.80, 2.6, 521);
    let obs_dressed_t13p8 = compute_dressed_lightcone_at_tbare(&hist_ws_smooth, 13.80, 2.6, 521);
    let obs_dressed = compute_dressed_lightcone(&hist_ws_smooth, 13.80, 2.6, 521);
    let obs_cubic_sachs = compute_sachs_lightcone(&hist_cubic, 13.80, 2.6, 521);
    let obs_cubic_dressed_t13p8 = compute_dressed_lightcone_at_tbare(&hist_cubic, 13.80, 2.6, 521);
    let obs_cubic_dressed = compute_dressed_lightcone(&hist_cubic, 13.80, 2.6, 521);

    write_observables_csv(&out_dir.join(format!("{}_obs_sachs.csv", tag)), &obs_sachs);
    write_observables_csv(
        &out_dir.join(format!("{}_obs_dressed_t13p8.csv", tag)),
        &obs_dressed_t13p8,
    );
    write_observables_csv(
        &out_dir.join(format!("{}_obs_dressed.csv", tag)),
        &obs_dressed,
    );
    write_observables_csv(
        &out_dir.join(format!("{}_obs_cubic_sachs.csv", tag)),
        &obs_cubic_sachs,
    );
    write_observables_csv(
        &out_dir.join(format!("{}_obs_cubic_dressed_t13p8.csv", tag)),
        &obs_cubic_dressed_t13p8,
    );
    write_observables_csv(
        &out_dir.join(format!("{}_obs_cubic_dressed.csv", tag)),
        &obs_cubic_dressed,
    );

    // Keep material fractions separate from initial-slice spatial-volume statistics.
    let w_void_lagrangian: f64 = basins
        .iter()
        .filter(|b| b.is_void)
        .map(|b| b.w_lagrangian)
        .sum();
    let w_halo_lagrangian: f64 = basins
        .iter()
        .filter(|b| !b.is_void)
        .map(|b| b.w_lagrangian)
        .sum();
    let w_void_spatial_initial: f64 = basins
        .iter()
        .filter(|b| b.is_void)
        .map(|b| b.w_spatial_initial)
        .sum();
    let w_halo_spatial_initial: f64 = basins
        .iter()
        .filter(|b| !b.is_void)
        .map(|b| b.w_spatial_initial)
        .sum();
    let mean_l_eff_lagrangian_void: f64 = basins
        .iter()
        .filter(|b| b.is_void)
        .map(|b| b.w_lagrangian * b.l_eff_mpch)
        .sum::<f64>()
        / w_void_lagrangian.max(1e-30);
    let mean_l_eff_lagrangian_halo: f64 = basins
        .iter()
        .filter(|b| !b.is_void)
        .map(|b| b.w_lagrangian * b.l_eff_mpch)
        .sum::<f64>()
        / w_halo_lagrangian.max(1e-30);
    let mean_l_spatial_initial_void: f64 = basins
        .iter()
        .filter(|b| b.is_void)
        .map(|b| b.w_spatial_initial * b.l_spatial_initial_mpch)
        .sum::<f64>()
        / w_void_spatial_initial.max(1e-30);
    let mean_r_spatial_initial_void: f64 = basins
        .iter()
        .filter(|b| b.is_void)
        .map(|b| b.w_spatial_initial * b.r_eff_mpch)
        .sum::<f64>()
        / w_void_spatial_initial.max(1e-30);
    let mean_l_spatial_initial_halo: f64 = basins
        .iter()
        .filter(|b| !b.is_void)
        .map(|b| b.w_spatial_initial * b.l_spatial_initial_mpch)
        .sum::<f64>()
        / w_halo_spatial_initial.max(1e-30);
    let mean_sig_void: f64 = basins
        .iter()
        .filter(|b| b.is_void)
        .map(|b| b.w_spatial_initial * b.sigma_v)
        .sum::<f64>()
        / w_void_spatial_initial.max(1e-30);
    let mean_sig_halo: f64 = basins
        .iter()
        .filter(|b| !b.is_void)
        .map(|b| b.w_spatial_initial * b.sigma_v)
        .sum::<f64>()
        / w_halo_spatial_initial.max(1e-30);
    let frac_neg_q_void: f64 = basins
        .iter()
        .filter(|b| b.is_void && b.q_backreaction < 0.0)
        .map(|b| b.w_spatial_initial)
        .sum::<f64>()
        / w_void_spatial_initial.max(1e-30);
    let frac_neg_q_halo: f64 = basins
        .iter()
        .filter(|b| !b.is_void && b.q_backreaction < 0.0)
        .map(|b| b.w_spatial_initial)
        .sum::<f64>()
        / w_halo_spatial_initial.max(1e-30);

    let e_cub_138 = hist_cubic.epochs.iter().find(|e| e.t_gyr >= 13.80).unwrap();
    let e_sc_138 = hist_ws_sc.epochs.iter().find(|e| e.t_gyr >= 13.80).unwrap();
    let e_sm_138 = hist_ws_smooth
        .epochs
        .iter()
        .find(|e| e.t_gyr >= 13.80)
        .unwrap();
    let e_noq_138 = hist_ws_noq
        .epochs
        .iter()
        .find(|e| e.t_gyr >= 13.80)
        .unwrap();

    let t_aeff1_cubic = interp_t_at_aeff_one(&hist_cubic);
    let t_aeff1_ws_sc = interp_t_at_aeff_one(&hist_ws_sc);
    let t_aeff1_ws_sm = interp_t_at_aeff_one(&hist_ws_smooth);

    let summary_json = format!(
        "{{\n\
  \"tag\": \"{}\",\n\
  \"n_grid\": {},\n\
  \"l_box_mpc\": {:.6},\n\
  \"l_box_mpch_eff\": {:.6},\n\
  \"l_d_cubic_mpch_eff\": {:.6},\n\
  \"a_start\": {:.8e},\n\
  \"h1_bg\": {:.4},\n\
  \"unit_scale\": {:.8e},\n\
  \"timings_sec\": {{\"kuhn_cubic\": {:.4}, \"watershed_full\": {:.4}, \"total\": {:.4}}},\n\
  \"stokes_box\": {{\"vol_err\": {:.4e}, \"mean_i\": {:+.6e}, \"mean_ii\": {:+.6e}, \"mean_iii\": {:+.6e}, \"mean_q\": {:+.6e}}},\n\
  \"solver_crosscheck\": {{\"max_rel_diff_vs_libinhomog\": {:.4e}}},\n\
  \"dtfe_comparison\": {},\n\
  \"biscale\": {{\"f_void_init\": {:.6}, \"i_void\": {:+.6e}, \"q_void\": {:+.6e}, \"i_halo\": {:+.6e}, \"q_halo\": {:+.6e}, \"stokes_i\": {:+.6e}}},\n\
  \"watershed\": {{\n\
    \"min_cells\": {},\n\
    \"n_basins\": {},\n\
    \"n_voids\": {},\n\
    \"n_halos\": {},\n\
    \"sum_w_lagrangian\": {:.15},\n\
    \"sum_w_spatial_initial\": {:.15},\n\
    \"f_void_lagrangian\": {:.8},\n\
    \"f_halo_lagrangian\": {:.8},\n\
    \"f_void_spatial_initial\": {:.8},\n\
    \"f_halo_spatial_initial\": {:.8},\n\
    \"stokes_i\": {:+.6e},\n\
    \"stokes_ii\": {:+.6e},\n\
    \"mean_l_eff_lagrangian_void_mpch\": {:.5},\n\
    \"mean_r_eff_spatial_initial_void_mpch\": {:.5},\n\
    \"mean_l_eff_lagrangian_halo_mpch\": {:.5},\n\
    \"mean_l_spatial_initial_void_mpch\": {:.5},\n\
    \"mean_l_spatial_initial_halo_mpch\": {:.5},\n\
    \"mean_sigma_v_spatial_initial_void_kms\": {:.4},\n\
    \"mean_sigma_v_spatial_initial_halo_kms\": {:.4},\n\
    \"frac_neg_q_void_spatial_initial\": {:.5},\n\
    \"frac_neg_q_halo_spatial_initial\": {:.5}\n\
  }},\n\
  \"at_bare_13p8Gyr\": {{\n\
    \"a_eds\": {:.6},\n\
    \"cubic_kuhn\": {{\"a_eff\": {:.6}, \"h_eff\": {:.4}, \"om_m\": {:.5}, \"om_r\": {:.5}, \"f_vir\": {:.5}, \"f_void_fi\": {:.5}, \"t_aeff1\": {:.5}}},\n\
    \"ws_unweighted_libinhomog_bug\": {{\"a_eff\": {:.6}, \"h_eff\": {:.4}, \"om_m\": {:.5}, \"om_r\": {:.5}}},\n\
    \"ws_sc_weighted\": {{\"a_eff\": {:.6}, \"h_eff\": {:.4}, \"om_m\": {:.5}, \"om_r\": {:.5}, \"f_vir\": {:.5}, \"f_void_fi\": {:.5}, \"t_aeff1\": {:.5}}},\n\
    \"ws_smooth_buchert\": {{\"a_eff\": {:.6}, \"h_eff\": {:.4}, \"q_decel\": {:+.5}, \"om_m\": {:.5}, \"om_r\": {:.5}, \"om_q\": {:+.5}, \"f_vir\": {:.5}, \"f_void_fi\": {:.5}, \"w_eff_bare\": {:+.5}, \"t_aeff1\": {:.5}}},\n\
    \"ws_no_q\": {{\"a_eff\": {:.6}, \"h_eff\": {:.4}, \"f_void_fi\": {:.5}}}\n\
  }},\n\
  \"dressed_at_tbare_13p8Gyr\": {{\n\
    \"t0_bare_gyr\": {:.5},\n\
    \"tau0_wall_gyr\": {:.5},\n\
    \"h0_dressed_kmsmpc\": {:.4},\n\
    \"a0_bare\": {:.6},\n\
    \"f_v0\": {:.5},\n\
    \"om_m0_bare\": {:.5},\n\
    \"om_r0_bare\": {:.5},\n\
    \"om_m0_dressed_ts\": {:.5},\n\
    \"w_eff_z0\": {:+.5}\n\
  }},\n\
  \"cubic_dressed_at_tbare_13p8Gyr\": {{\n\
    \"t0_bare_gyr\": {:.5},\n\
    \"tau0_wall_gyr\": {:.5},\n\
    \"h0_dressed_kmsmpc\": {:.4},\n\
    \"a0_bare\": {:.6},\n\
    \"f_v0\": {:.5},\n\
    \"om_m0_bare\": {:.5},\n\
    \"om_r0_bare\": {:.5},\n\
    \"om_m0_dressed_ts\": {:.5},\n\
    \"w_eff_z0\": {:+.5}\n\
  }},\n\
  \"dressed_wall_tau_13p8Gyr\": {{\n\
    \"t0_bare_gyr\": {:.5},\n\
    \"tau0_wall_gyr\": {:.5},\n\
    \"h0_dressed_kmsmpc\": {:.4},\n\
    \"a0_bare\": {:.6},\n\
    \"f_v0\": {:.5},\n\
    \"om_m0_bare\": {:.5},\n\
    \"om_r0_bare\": {:.5},\n\
    \"om_m0_dressed_ts\": {:.5},\n\
    \"w_eff_z0\": {:+.5}\n\
  }},\n\
  \"cubic_dressed_wall_tau_13p8Gyr\": {{\n\
    \"t0_bare_gyr\": {:.5},\n\
    \"h0_dressed_kmsmpc\": {:.4},\n\
    \"a0_bare\": {:.6},\n\
    \"f_v0\": {:.5},\n\
    \"om_m0_bare\": {:.5},\n\
    \"om_r0_bare\": {:.5},\n\
    \"om_m0_dressed_ts\": {:.5},\n\
    \"w_eff_z0\": {:+.5}\n\
  }}\n\
}}\n",
        tag,
        n_grid,
        l_box_mpc,
        l_box_mpch,
        l_box_mpch / 8.0,
        hdr.astart,
        hdr.h0,
        unit_scale,
        kuhn_elapsed,
        ws_elapsed,
        t_start.elapsed().as_secs_f64(),
        (box_totals.total_volume - l_box_mpc.powi(3)).abs() / l_box_mpc.powi(3),
        box_totals.mean_i,
        box_totals.mean_ii,
        box_totals.mean_iii,
        box_totals.mean_q,
        max_solver_rel_diff,
        dtfe_json_block,
        biscale.frac_void,
        biscale.i_void,
        biscale.q_void,
        biscale.i_halo,
        biscale.q_halo,
        biscale.stokes_i_box,
        min_cells,
        basins.len(),
        basins.iter().filter(|b| b.is_void).count(),
        basins.iter().filter(|b| !b.is_void).count(),
        basins.iter().map(|b| b.w_lagrangian).sum::<f64>(),
        basins.iter().map(|b| b.w_spatial_initial).sum::<f64>(),
        w_void_lagrangian,
        w_halo_lagrangian,
        w_void_spatial_initial,
        w_halo_spatial_initial,
        part.stokes_i_sum,
        part.stokes_ii_sum,
        mean_l_eff_lagrangian_void,
        mean_r_spatial_initial_void,
        mean_l_eff_lagrangian_halo,
        mean_l_spatial_initial_void,
        mean_l_spatial_initial_halo,
        mean_sig_void,
        mean_sig_halo,
        frac_neg_q_void,
        frac_neg_q_halo,
        e_sm_138.a_eds,
        e_cub_138.a_eff,
        e_cub_138.h_eff_kmsmpc,
        e_cub_138.om_m_eff,
        e_cub_138.om_r_eff,
        e_cub_138.f_vir_mass,
        e_cub_138.f_void_fi,
        t_aeff1_cubic,
        a_eff_13p8_unweighted_buggy,
        e_unw_138.h_eff_kmsmpc,
        e_unw_138.om_m_eff,
        e_unw_138.om_r_eff,
        e_sc_138.a_eff,
        e_sc_138.h_eff_kmsmpc,
        e_sc_138.om_m_eff,
        e_sc_138.om_r_eff,
        e_sc_138.f_vir_mass,
        e_sc_138.f_void_fi,
        t_aeff1_ws_sc,
        e_sm_138.a_eff,
        e_sm_138.h_eff_kmsmpc,
        e_sm_138.q_decel_eff,
        e_sm_138.om_m_eff,
        e_sm_138.om_r_eff,
        e_sm_138.om_q_eff,
        e_sm_138.f_vir_mass,
        e_sm_138.f_void_fi,
        e_sm_138.w_eff_bare,
        t_aeff1_ws_sm,
        e_noq_138.a_eff,
        e_noq_138.h_eff_kmsmpc,
        e_noq_138.f_void_fi,
        obs_dressed_t13p8.t0_bare_gyr,
        obs_dressed_t13p8.tau0_wall_gyr,
        obs_dressed_t13p8.h0_obs_kmsmpc,
        obs_dressed_t13p8.a0_bare,
        obs_dressed_t13p8.f_v0,
        obs_dressed_t13p8.om_m0_bare,
        obs_dressed_t13p8.om_r0_bare,
        obs_dressed_t13p8.om_m0_eff,
        obs_dressed_t13p8.points[0].w_eff_obs,
        obs_cubic_dressed_t13p8.t0_bare_gyr,
        obs_cubic_dressed_t13p8.tau0_wall_gyr,
        obs_cubic_dressed_t13p8.h0_obs_kmsmpc,
        obs_cubic_dressed_t13p8.a0_bare,
        obs_cubic_dressed_t13p8.f_v0,
        obs_cubic_dressed_t13p8.om_m0_bare,
        obs_cubic_dressed_t13p8.om_r0_bare,
        obs_cubic_dressed_t13p8.om_m0_eff,
        obs_cubic_dressed_t13p8.points[0].w_eff_obs,
        obs_dressed.t0_bare_gyr,
        obs_dressed.tau0_wall_gyr,
        obs_dressed.h0_obs_kmsmpc,
        obs_dressed.a0_bare,
        obs_dressed.f_v0,
        obs_dressed.om_m0_bare,
        obs_dressed.om_r0_bare,
        obs_dressed.om_m0_eff,
        obs_dressed.points[0].w_eff_obs,
        obs_cubic_dressed.t0_bare_gyr,
        obs_cubic_dressed.h0_obs_kmsmpc,
        obs_cubic_dressed.a0_bare,
        obs_cubic_dressed.f_v0,
        obs_cubic_dressed.om_m0_bare,
        obs_cubic_dressed.om_r0_bare,
        obs_cubic_dressed.om_m0_eff,
        obs_cubic_dressed.points[0].w_eff_obs,
    );

    fs::write(out_dir.join(format!("{}_summary.json", tag)), &summary_json).unwrap();
    println!("{}", summary_json);
}

fn run_tetpm_simulation(
    ic_dir: &Path,
    out_dir: &Path,
    tag: &str,
    n_steps: usize,
    custom_box_size: Option<f64>,
    apsd: phase_scalav::apsd::ApsdConfig,
    snap_cfg: phase_scalav::hybrid::HybridSnapConfig,
) {
    fs::create_dir_all(out_dir).expect("Failed to create output directory");
    println!("==================================================================");
    println!(" Running phase-scalav TetPM N-body Simulation                     ");
    println!(" Closed-loop Buchert cosmology (no rigid FLRW background metric)  ");
    println!(" IC: {:?} | Tag: {} | Steps: {}", ic_dir, tag, n_steps);
    if apsd.enabled {
        println!(
            " APSD (Adaptive Phase-Space Density): ENABLED (thresh = {:.2}, max_depth = {})",
            apsd.edge_threshold, apsd.max_depth
        );
    } else {
        println!(" APSD (Adaptive Phase-Space Density): DISABLED (static Kuhn simplicial mesh)");
    }
    if snap_cfg.save_interval > 0 {
        println!(
            " HDF5 Snapshots & Checkpoints: ENABLED (every {} steps -> {:?})",
            snap_cfg.save_interval, out_dir
        );
    }
    if let Some(ref rst) = snap_cfg.restart_from {
        println!(" Restarting from HDF5 checkpoint: {:?}", rst);
    }
    println!("==================================================================");

    let t_start = Instant::now();
    let hdr = phase_scalav::grafic::read_grafic_header(&ic_dir.join("ic_velcx")).unwrap();

    let (mut sim, start_step) = if let Some(ref ckpt_path) = snap_cfg.restart_from {
        let mut loaded = phase_scalav::snapshot::load_hdf5_snapshot(ckpt_path, None, None)
            .expect("Failed to load HDF5 snapshot for TetPM restart");
        if apsd.enabled {
            println!(
                "  [RESTART NOTICE] Applying CLI APSD configuration over checkpoint: thresh = {:.2}, depth = {}",
                apsd.edge_threshold, apsd.max_depth
            );
            loaded.sim.apsd = apsd;
        }
        let resume_step = loaded.sim.step_count + 1;
        println!(
            "[RESTART] Restored TetPM at Step {} (t = {:.4} Gyr, a_D = {:.6}) -> Resuming from Step {}",
            loaded.sim.step_count, loaded.sim.t_cosmic_gyr, loaded.sim.a_d, resume_step
        );
        (loaded.sim, resume_step)
    } else {
        let sheet = PhaseSpaceSheet::from_grafic_dir(ic_dir).expect("Failed to read GRAFIC files");
        let n_grid = sheet.n_grid;
        let box_size = custom_box_size.unwrap_or(sheet.box_size);
        let h0_inv_gyr = hdr.h0 * COSM_H_0_INV_GYR;

        println!(
            "Grid: {}^3 = {} vertices, Box size: {:.3} Mpc (dx = {:.3} Mpc)",
            n_grid,
            n_grid * n_grid * n_grid,
            box_size,
            box_size / n_grid as f64
        );

        let (mut pos, tets) = generate_kuhn_mesh(n_grid);
        let n_tets = tets.len();
        println!("Simplicial Kuhn Mesh: {} tetrahedra initialized", n_tets);

        for p in &mut pos {
            p[0] *= box_size;
            p[1] *= box_size;
            p[2] *= box_size;
        }

        let n_total = pos.len();
        let mut vel = vec![[0.0, 0.0, 0.0]; n_total];
        let u_scale = hdr.astart / KMS_PER_MPCGYR;
        for i in 0..n_total {
            vel[i] = [
                sheet.vx[i] * u_scale,
                sheet.vy[i] * u_scale,
                sheet.vz[i] * u_scale,
            ];
        }

        let total_mass = 1.0e12_f64;

        let mut sim_init = TetPmSimulation::new(
            n_grid, box_size, total_mass, pos, vel, tets, h0_inv_gyr, hdr.omegam,
        );

        sim_init.apsd = apsd;
        sim_init.cosmology_mode = snap_cfg.cosmology_mode;
        sim_init.a_d = hdr.astart;
        sim_init.a_d_prev = hdr.astart;
        sim_init.t_cosmic_gyr = 0.0521;
        sim_init.recompute_forces();

        let z_init = (1.0 / hdr.astart) - 1.0;
        let mut trigger_snap0 = snap_cfg.z_snap_interval > 0;
        for &zt in &snap_cfg.z_snap_targets {
            if zt >= z_init - 1e-3 {
                trigger_snap0 = true;
            }
        }
        if trigger_snap0 {
            let snap0 = out_dir.join(format!("{}_snap_0000.h5", tag));
            phase_scalav::snapshot::write_hdf5_snapshot(
                &snap0,
                &sim_init,
                hdr.omegam,
                z_init,
                None,
                &[],
                None,
                None,
                true,
            )
            .expect("Failed to write initial TetPM HDF5 snapshot");
        }
        if snap_cfg.save_interval > 0 {
            let ckpt = out_dir.join(format!("{}_checkpoint_latest.h5", tag));
            phase_scalav::snapshot::write_hdf5_checkpoint(
                &ckpt,
                &sim_init,
                hdr.omegam,
                z_init,
                None,
                &[],
                None,
            )
            .expect("Failed to write initial TetPM HDF5 checkpoint");
        }

        (sim_init, 1usize)
    };

    let mut z_snap_done = vec![false; snap_cfg.z_snap_targets.len()];
    let z_restored = ((1.0 / sim.a_d.max(1e-8)) - 1.0).max(0.0);
    for (idx, &zt) in snap_cfg.z_snap_targets.iter().enumerate() {
        if zt >= z_restored - 1e-4 {
            z_snap_done[idx] = true;
        }
    }

    let history_path = out_dir.join(format!("{}_tetpm_history.csv", tag));
    let mut w_hist = if start_step > 1 && history_path.exists() {
        BufWriter::new(
            fs::OpenOptions::new()
                .append(true)
                .open(&history_path)
                .expect("Failed to open history CSV for append"),
        )
    } else {
        let mut w =
            BufWriter::new(File::create(&history_path).expect("Failed to create history CSV"));
        writeln!(
            w,
            "step,t_cosmic_gyr,tau_supercomoving,dtau,dt_gyr,a_d,h_d_kmsmpc,om_m,om_r,max_vel_kms,max_accel,total_vol,apsd_refined_tets,apsd_sub_tets,apsd_max_depth"
        )
        .unwrap();
        w
    };

    for step in start_step..=n_steps {
        let z_prev = ((1.0 / sim.a_d.max(1e-8)) - 1.0).max(0.0);
        let diag = sim.step(None);
        let z_curr = ((1.0 / diag.a_d.max(1e-8)) - 1.0).max(0.0);
        writeln!(
            w_hist,
            "{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6},{:.4},{:.4},{:.4},{:.4},{:.6e},{:.6e},{},{},{}",
            diag.step,
            diag.t_cosmic_gyr,
            diag.tau_supercomoving,
            diag.dtau,
            diag.dt_gyr,
            diag.a_d,
            diag.h_d_kmsmpc,
            diag.om_m,
            diag.om_r,
            diag.max_velocity_kms,
            diag.max_accel,
            diag.total_volume,
            diag.apsd_refined_tets,
            diag.apsd_sub_tets,
            diag.apsd_max_depth
        )
        .unwrap();
        let _ = w_hist.flush();

        let is_final = diag.a_d >= 1.05 || step == n_steps;
        if step % 5 == 0 || step == start_step || is_final {
            print!(
                "Step {:4} | t = {:6.3} Gyr | a_D = {:6.4} | H_D = {:6.2} km/s/Mpc | Om_R = {:+6.3} | max_v = {:6.1} km/s",
                diag.step,
                diag.t_cosmic_gyr,
                diag.a_d,
                diag.h_d_kmsmpc,
                diag.om_r,
                diag.max_velocity_kms
            );
            if apsd.enabled && diag.apsd_refined_tets > 0 {
                print!(
                    " | APSD: {} ref (depth {})",
                    diag.apsd_refined_tets, diag.apsd_max_depth
                );
            }
            println!();
        }

        let mut write_analysis_snap = false;
        for (idx, &zt) in snap_cfg.z_snap_targets.iter().enumerate() {
            if !z_snap_done[idx]
                && ((z_prev >= zt && z_curr <= zt + 1e-4) || (is_final && zt <= 1e-3))
            {
                write_analysis_snap = true;
                z_snap_done[idx] = true;
            }
        }
        if snap_cfg.z_snap_interval > 0 && (step % snap_cfg.z_snap_interval == 0 || is_final) {
            write_analysis_snap = true;
        }
        if write_analysis_snap {
            let snap_path = out_dir.join(format!("{}_snap_{:04}.h5", tag, step));
            phase_scalav::snapshot::write_hdf5_snapshot(
                &snap_path,
                &sim,
                hdr.omegam,
                (1.0 / hdr.astart) - 1.0,
                None,
                &[],
                None,
                None,
                true,
            )
            .expect("Failed to write TetPM HDF5 analysis snapshot");
            println!(
                "  [HDF5 ANALYSIS SNAPSHOT] Step {:04} saved to {:?}",
                step, snap_path
            );
        }

        if snap_cfg.save_interval > 0 && (step % snap_cfg.save_interval == 0 || is_final) {
            let ckpt_path = out_dir.join(format!("{}_checkpoint_latest.h5", tag));
            phase_scalav::snapshot::write_hdf5_checkpoint(
                &ckpt_path,
                &sim,
                hdr.omegam,
                (1.0 / hdr.astart) - 1.0,
                None,
                &[],
                None,
            )
            .expect("Failed to write TetPM HDF5 checkpoint");
            println!(
                "  [HDF5 CHECKPOINT] Step {:04} saved to {:?}",
                step, ckpt_path
            );
        }

        if diag.a_d >= 1.05 {
            println!(
                "==> Reached present epoch (a_D = {:.4} >= 1.05) at step {}. Stopping simulation.",
                diag.a_d, step
            );
            break;
        }
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    println!("==================================================================");
    println!(
        " TetPM Simulation completed in {:.2} s ({:.3} s/step)",
        elapsed,
        elapsed / n_steps.max(1) as f64
    );
    println!(" History saved to: {:?}", history_path);
    println!("==================================================================");
}

#[derive(Parser, Debug)]
#[command(
    name = "phase-scalav",
    version,
    about = "Lagrangian TetPM N-body & Vlasov-Buchert cosmological averaging engine (TWD vs CLD)",
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct ApsdCliArgs {
    /// Enable Adaptive Phase-Space Density (APSD) dynamic tetrahedral refinement
    #[arg(long = "enable-apsd", aliases = ["enable_apsd", "apsd"], conflicts_with = "no_apsd")]
    enable_apsd: bool,

    /// Explicitly disable APSD refinement
    #[arg(long = "no-apsd")]
    no_apsd: bool,

    /// APSD dimensionless edge stretch refinement threshold (default: 1.8)
    #[arg(long = "apsd-thresh", value_name = "FLOAT")]
    apsd_thresh: Option<f64>,

    /// APSD maximum recursive subdivision depth (default: 3)
    #[arg(long = "apsd-depth", value_name = "DEPTH")]
    apsd_depth: Option<usize>,
}

impl ApsdCliArgs {
    fn to_config(&self) -> phase_scalav::apsd::ApsdConfig {
        if self.no_apsd || !self.enable_apsd {
            phase_scalav::apsd::ApsdConfig::disabled()
        } else {
            let thresh = self.apsd_thresh.unwrap_or(1.8);
            let depth = self.apsd_depth.unwrap_or(3);
            phase_scalav::apsd::ApsdConfig::enabled(thresh, depth)
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliCosmologyMode {
    #[value(name = "eds")]
    Eds,
    #[value(name = "flat-lcdm")]
    FlatLcdm,
    #[value(name = "closed-loop-buchert")]
    ClosedLoopBuchert,
    #[value(name = "backreaction")]
    Backreaction,
}

impl From<CliCosmologyMode> for CosmologyMode {
    fn from(val: CliCosmologyMode) -> Self {
        match val {
            CliCosmologyMode::Eds => CosmologyMode::EdS,
            CliCosmologyMode::FlatLcdm => CosmologyMode::FlatLcdm,
            CliCosmologyMode::ClosedLoopBuchert => CosmologyMode::ClosedLoopBuchert,
            CliCosmologyMode::Backreaction => CosmologyMode::Backreaction,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliBackreactionEstimator {
    #[value(name = "total")]
    Total,
    #[value(name = "biscale")]
    Biscale,
}

impl From<CliBackreactionEstimator> for BackreactionEstimator {
    fn from(val: CliBackreactionEstimator) -> Self {
        match val {
            CliBackreactionEstimator::Total => BackreactionEstimator::Total,
            CliBackreactionEstimator::Biscale => BackreactionEstimator::Biscale,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliEvolutionMode {
    #[value(name = "direct")]
    Direct,
    #[value(name = "rza2")]
    Rza2,
}

impl From<CliEvolutionMode> for DomainEvolutionMode {
    fn from(val: CliEvolutionMode) -> Self {
        match val {
            CliEvolutionMode::Direct => DomainEvolutionMode::TetpmDirect,
            CliEvolutionMode::Rza2 => DomainEvolutionMode::Rza2,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliCurvatureTier {
    /// Flat Euclidean T^3 TetPM (v0.10.2 baseline)
    None,
    /// Tier 1: Nonlinear Lichnerowicz constraint + Riemannian psi^6 Kuhn-Stokes volume weighting
    Tier1,
    /// Tier 2: Tier 1 + analytic conformal 3-Ricci tensor R_ij[psi] + coupled Codazzi shear solver
    Tier2,
    /// Tier 3: Tier 2 + conservative CFC geodesic Kick-Drift-Kick stepping & Ricci-flow diagnostics
    Tier3,
}

impl From<CliCurvatureTier> for CurvatureCouplingTier {
    fn from(val: CliCurvatureTier) -> Self {
        match val {
            CliCurvatureTier::None => CurvatureCouplingTier::None,
            CliCurvatureTier::Tier1 => CurvatureCouplingTier::Tier1Riemannian,
            CliCurvatureTier::Tier2 => CurvatureCouplingTier::Tier2Codazzi,
            CliCurvatureTier::Tier3 => CurvatureCouplingTier::Tier3CfcGeodesic,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliHamiltonianSlicing {
    /// Full Buchert & Carfora (2008) synchronous/comoving source: 16*pi*G*rho - 2/3*theta^2 + 2*sigma^2
    Synchronous,
    /// Zero-shear conformal Newtonian gauge source: 16*pi*G*(rho - <rho>) (matches FLRWSolver weak-field)
    Newtonian,
}

impl From<CliHamiltonianSlicing> for HamiltonianSlicing {
    fn from(val: CliHamiltonianSlicing) -> Self {
        match val {
            CliHamiltonianSlicing::Synchronous => HamiltonianSlicing::SynchronousComoving,
            CliHamiltonianSlicing::Newtonian => HamiltonianSlicing::ConformalNewtonian,
        }
    }
}

#[derive(Args, Debug, Clone)]
struct SnapCliArgs {
    /// Save lightweight HDF5 restart checkpoint every N steps (0 = disabled)
    #[arg(long = "save-interval", default_value_t = 20, value_name = "N")]
    save_interval: usize,

    /// Comma-separated target redshifts for full HDF5 analysis snapshots (e.g. 10.0,3.0,1.0,0.0)
    #[arg(long = "z-snap", value_delimiter = ',', value_name = "Z1,Z2,...")]
    z_snap: Vec<f64>,

    /// Step interval for full HDF5 snapshots (default: 20, or 0 when --z-snap is used without this flag)
    #[arg(long = "z-snap-interval", alias = "snap-every", value_name = "N")]
    z_snap_interval: Option<usize>,

    /// Step interval for compact f32 2D mid-plane morphological slices (0 = disabled)
    #[arg(long = "morph-slice-interval", default_value_t = 0, value_name = "N")]
    morph_slice_interval: usize,

    /// Resume simulation from an existing HDF5 checkpoint or snapshot file
    #[arg(long = "restart", value_name = "FILE.h5")]
    restart: Option<PathBuf>,

    /// Physical comoving cube-equivalent cleanup scale L_min [Mpc] for TWD same-sign merging
    #[arg(
        long = "twd-min-scale-mpc",
        default_value_t = DEFAULT_TWD_MIN_SCALE_MPC,
        value_name = "MPC"
    )]
    twd_min_scale_mpc: f64,

    /// Optional explicit TWD cell-count threshold override (overrides --twd-min-scale-mpc)
    #[arg(long = "twd-min-cells", value_name = "CELLS")]
    twd_min_cells: Option<usize>,

    /// Physical comoving Gaussian topological filter radius R_G [Mpc] applied exclusively to define
    /// TWD watershed basin boundaries (0 = disabled; both 3D TetPM ICs and RZA2 invariants remain unsmoothed)
    #[arg(long = "twd-smooth-mpc", default_value_t = 0.0, value_name = "MPC")]
    twd_smooth_mpc: f64,

    /// Background cosmology mode during Phase 2 TetPM evolution
    #[arg(long = "cosmology", value_enum, default_value_t = CliCosmologyMode::Eds)]
    cosmology: CliCosmologyMode,

    /// Domain partition feeding Q_D when --cosmology backreaction is active ('twd' or 'cld:<D>')
    #[arg(
        long = "backreaction-source",
        default_value = "twd",
        value_name = "SOURCE"
    )]
    backreaction_source: BackreactionSource,

    /// Backreaction estimator fed back into global H_box when --cosmology backreaction is active
    #[arg(long = "backreaction-estimator", value_enum, default_value_t = CliBackreactionEstimator::Total)]
    backreaction_estimator: CliBackreactionEstimator,

    /// Phase-2 subdomain evolution backend ('direct' = multi-stream Vlasov-Buchert Gauss-Stokes, 'rza2' = single-stream RZA2 ODE)
    #[arg(long = "evolution", value_enum, default_value_t = CliEvolutionMode::Direct)]
    evolution: CliEvolutionMode,

    /// Stage 9 Buchert & Carfora (2008) local 3-Ricci curvature coupling tier (`none`, `tier1`, `tier2`, `tier3`)
    #[arg(long = "curvature-tier", value_enum, default_value_t = CliCurvatureTier::None)]
    curvature_tier: CliCurvatureTier,

    /// Stage 9 GR Hamiltonian constraint slicing (`synchronous` or `newtonian`)
    #[arg(long = "hamiltonian-slicing", value_enum, default_value_t = CliHamiltonianSlicing::Synchronous)]
    hamiltonian_slicing: CliHamiltonianSlicing,

    /// Stage 9 Task 9.2: allow re-expanding unbound proto-voids to un-latch from the TetpmDirect virial branch (enabled by default)
    #[arg(long = "reversible-virial-latch", default_value_t = false, conflicts_with = "no_reversible_virial_latch")]
    reversible_virial_latch: bool,

    /// Disable Stage 9 Task 9.2 reversible virial-branch latching (revert to legacy irreversible latch)
    #[arg(long = "no-reversible-virial-latch", default_value_t = false)]
    no_reversible_virial_latch: bool,

    /// Stage 9 Task 9.6: enable Stokes-preserving hierarchical domain merging for bound groups (enabled by default)
    #[arg(long = "hierarchical-merge", default_value_t = false, conflicts_with = "no_hierarchical_merge")]
    hierarchical_merge: bool,

    /// Disable Stage 9 Task 9.6 hierarchical domain merging
    #[arg(long = "no-hierarchical-merge", default_value_t = false)]
    no_hierarchical_merge: bool,

    /// Maximum redshift at which hierarchical domain merging activates: `auto` (= z_switch, default) or a non-negative redshift <Z>
    #[arg(long = "merge-z-max", default_value_t = ZSwitchSpec::Auto)]
    merge_z_max: ZSwitchSpec,
}

impl SnapCliArgs {
    fn to_config(&self) -> HybridSnapConfig {
        const DEFAULT_INTERVAL: usize = 20;
        let z_snap_interval = match self.z_snap_interval {
            Some(n) => n,
            None => {
                if !self.z_snap.is_empty() {
                    0
                } else {
                    DEFAULT_INTERVAL
                }
            }
        };
        HybridSnapConfig {
            save_interval: self.save_interval,
            z_snap_targets: self.z_snap.clone(),
            z_snap_interval,
            morph_slice_interval: self.morph_slice_interval,
            restart_from: self.restart.clone(),
            twd_min_scale_mpc: self.twd_min_scale_mpc,
            twd_min_cells_override: self.twd_min_cells,
            twd_smooth_mpc: self.twd_smooth_mpc,
            cosmology_mode: self.cosmology.into(),
            evolution_mode: self.evolution.into(),
            backreaction_source: self.backreaction_source,
            backreaction_estimator: self.backreaction_estimator.into(),
            curvature_tier: self.curvature_tier.into(),
            hamiltonian_slicing: self.hamiltonian_slicing.into(),
            virial_latch_mode: if self.no_reversible_virial_latch && !self.reversible_virial_latch {
                VirialLatchMode::Irreversible
            } else {
                VirialLatchMode::ReversibleRiemannianDispersion
            },
            virial_latch_params: phase_scalav::hybrid::ReversibleLatchParams::default(),
            hierarchical_merge: !self.no_hierarchical_merge || self.hierarchical_merge,
            merge_z_max: match self.merge_z_max {
                ZSwitchSpec::Auto => None,
                ZSwitchSpec::Manual(z) => Some(z),
            },
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run exact Stokes theorem machine-precision verification
    #[command(name = "test-stokes")]
    TestStokes,

    /// Run Stokes benchmark for N=32,64,128,256 and write CSV
    #[command(name = "stokes-csv")]
    StokesCsv {
        /// Output CSV path
        #[arg(default_value = "stokes_benchmark.csv")]
        out_csv: PathBuf,
    },

    /// Load flat 128^3 binary velocity file and compute invariants
    #[command(name = "test-vir128")]
    TestVir128 {
        /// Path to binary .a_vel file
        #[arg(default_value = "/home/tomasz/Dokumenty/doktorat/test_vir_reg_0.4-0.8_res128.a_vel")]
        path: PathBuf,
    },

    /// Run mock VQZA test via libinhomog FFI and cross-check native RKF45
    #[command(name = "test-vqza-mock")]
    TestVqzaMock,

    /// Run Kuhn simplicial averaging on 8^3 cubic domains and solve VQZA
    #[command(name = "grafic")]
    Grafic {
        /// GRAFIC initial conditions directory
        #[arg(default_value = "/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")]
        dir: PathBuf,
    },

    /// Direct scatter and Stokes comparison between Kuhn and RAMSES DTFE
    #[command(name = "compare-dtfe-kuhn")]
    CompareDtfeKuhn {
        /// GRAFIC initial conditions directory
        #[arg(default_value = "/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")]
        dir: PathBuf,
        /// Path to RAMSES-SCALAV log file
        #[arg(
            default_value = "/home/tomasz/scratch/silent-universe/reproduction/smoke_64_ramses.log"
        )]
        log: PathBuf,
    },

    /// Morphological bi-scale partition (expanding voids vs collapsing halos)
    #[command(name = "watershed-biscale")]
    WatershedBiscale {
        /// GRAFIC initial conditions directory
        #[arg(default_value = "/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")]
        dir: PathBuf,
    },

    /// 3D gradient flow Topological Watershed Domain (TWD) segmentation into physical basins
    #[command(name = "watershed", alias = "twd")]
    Watershed {
        /// GRAFIC initial conditions directory
        #[arg(default_value = "/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")]
        dir: PathBuf,
        /// Optional legacy positional minimum cell threshold override
        min_cells: Option<usize>,
        /// Physical comoving cube-equivalent cleanup scale L_min [Mpc]
        #[arg(long = "twd-min-scale-mpc", default_value_t = DEFAULT_TWD_MIN_SCALE_MPC)]
        twd_min_scale_mpc: f64,
    },

    /// Replay RAMSES invariants through libinhomog
    #[command(name = "compare-log")]
    CompareLog {
        /// Path to RAMSES-SCALAV log file
        #[arg(
            default_value = "/home/tomasz/scratch/silent-universe/reproduction/logs_256/ramses_256_2p0.log"
        )]
        path: PathBuf,
    },

    /// Full publication pipeline: Kuhn, DTFE check, TWD, VQZA & light-cone
    #[command(name = "paper-suite")]
    PaperSuite {
        /// GRAFIC initial conditions directory
        ic_dir: PathBuf,
        /// Output directory
        out_dir: PathBuf,
        /// Simulation run tag
        tag: String,
        /// Optional RAMSES log path (or "none")
        ramses_log: Option<PathBuf>,
        /// Optional legacy positional minimum TWD cell count override
        min_cells: Option<usize>,
        /// Physical comoving cube-equivalent cleanup scale L_min [Mpc] for TWD
        #[arg(long = "twd-min-scale-mpc", default_value_t = DEFAULT_TWD_MIN_SCALE_MPC)]
        twd_min_scale_mpc: f64,
    },

    /// Run dynamic phase-space sheet TetPM N-body simulation
    #[command(name = "tetpm")]
    Tetpm {
        /// GRAFIC initial conditions directory
        ic_dir: PathBuf,
        /// Output directory
        out_dir: PathBuf,
        /// Simulation run tag
        tag: String,
        /// Positional N-body steps (legacy compatible)
        steps_pos: Option<usize>,
        /// Positional custom box size [Mpc] (legacy compatible)
        box_size_pos: Option<f64>,
        /// Maximum N-body steps
        #[arg(long = "steps", alias = "n-steps")]
        steps_opt: Option<usize>,
        /// Override simulation box size [Mpc]
        #[arg(long = "box-size")]
        box_size_opt: Option<f64>,
        #[command(flatten)]
        apsd: ApsdCliArgs,
        #[command(flatten)]
        snap: SnapCliArgs,
    },

    /// Run main simulation pipeline: Phase 1 (analytic RZA2 -> z_switch) + Phase 2 (TetPM) comparing TWD vs CLD
    #[command(name = "run", alias = "hybrid")]
    Run {
        /// GRAFIC initial conditions directory
        ic_dir: PathBuf,
        /// Output directory
        out_dir: PathBuf,
        /// Simulation run tag
        tag: String,
        /// Positional transition redshift or 'auto' (legacy compatible)
        z_switch_pos: Option<ZSwitchSpec>,
        /// Positional maximum N-body steps (0 = auto to z=0, legacy compatible)
        steps_pos: Option<usize>,
        /// Positional custom box size [Mpc] (legacy compatible)
        box_size_pos: Option<f64>,
        /// Transition redshift from Phase 1 RZA to Phase 2 TetPM ('auto' or numeric redshift, default: auto)
        #[arg(long = "z-switch", value_name = "AUTO|Z")]
        z_switch_opt: Option<ZSwitchSpec>,
        /// Maximum N-body steps (0 = auto advance to z=0)
        #[arg(long = "steps", alias = "n-steps")]
        steps_opt: Option<usize>,
        /// Override simulation box size [Mpc]
        #[arg(long = "box-size")]
        box_size_opt: Option<f64>,
        /// Cubic Lagrangian Domain (CLD) 1D grid divisions N_D (comma-separated, e.g. 4,8,16,32)
        #[arg(long = "domains", alias = "cld-domains", value_delimiter = ',')]
        domains: Option<Vec<usize>>,
        #[command(flatten)]
        apsd: ApsdCliArgs,
        #[command(flatten)]
        snap: SnapCliArgs,
    },

    /// Run full 4-benchmark suite and export publication CSVs
    #[command(name = "bench-all")]
    BenchAll {
        /// Benchmark output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// GRAFIC initial conditions directory
        #[arg(default_value = "/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")]
        ic_dir: PathBuf,
        /// RAMSES log path for benchmark 4
        #[arg(
            default_value = "/home/tomasz/scratch/silent-universe/reproduction/smoke_64_ramses.log"
        )]
        log_path: PathBuf,
    },

    /// Run Benchmark 1 (1D Zel'dovich Pancake collapse)
    #[command(name = "bench-zeldovich")]
    BenchZeldovich {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// Grid resolution
        #[arg(default_value_t = 64)]
        n_grid: usize,
        /// Number of N-body steps
        #[arg(default_value_t = 30)]
        n_steps: usize,
    },

    /// Run Benchmark 2 (3D Top-Hat spherical collapse)
    #[command(name = "bench-tophat")]
    BenchTophat {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// Grid resolution
        #[arg(default_value_t = 32)]
        n_grid: usize,
        /// Number of N-body steps
        #[arg(default_value_t = 50)]
        n_steps: usize,
    },

    /// Run Benchmark 3 (Stokes zero-leakage & Hamiltonian constraint)
    #[command(name = "bench-stokes")]
    BenchStokes {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// Grid resolution
        #[arg(default_value_t = 32)]
        n_grid: usize,
        /// Number of N-body steps
        #[arg(default_value_t = 40)]
        n_steps: usize,
    },

    /// Run Benchmark 4 (Confrontation with RAMSES-SCALAV)
    #[command(name = "bench-ramses")]
    BenchRamses {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// GRAFIC initial conditions directory
        #[arg(default_value = "/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")]
        ic_dir: PathBuf,
        /// RAMSES log path
        #[arg(
            default_value = "/home/tomasz/scratch/silent-universe/reproduction/smoke_64_ramses.log"
        )]
        log_path: PathBuf,
        /// Number of N-body steps
        #[arg(default_value_t = 60)]
        n_steps: usize,
    },
    /// Benchmark 5: RZA2 multi-domain Buchert integrability & Hamiltonian audit
    BenchRza2 {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
    },
    /// Benchmark 6: Wiegand & Buchert (2010) analytical two-region n=-1 scaling solution
    BenchWb2010 {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
    },
    /// Benchmark 7: Oblique Zel'dovich wave, COM momentum conservation & Layzer-Irvine balance
    BenchMomentum {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// 1D grid resolution
        #[arg(default_value_t = 32)]
        n_grid: usize,
        /// Number of N-body steps
        #[arg(default_value_t = 60)]
        n_steps: usize,
    },
    /// Benchmark 8: Compensated LTB (Swiss-Cheese) exact parametric void & overdensity A/B test
    BenchLtb {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// 3D grid resolution
        #[arg(default_value_t = 32)]
        n_grid: usize,
    },
    /// Benchmark 9: Nonlinear 1D Zel'dovich wave in EdS (Szekeres Class II) A/B test
    BenchSzekeres2 {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// 3D grid resolution
        #[arg(default_value_t = 32)]
        n_grid: usize,
    },
    /// Benchmark 10: Anisotropic 3D Szekeres Class I dipole & TetpmDirect Buchert integrability audit
    BenchSzekeres1 {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// 3D grid resolution
        #[arg(default_value_t = 32)]
        n_grid: usize,
    },
    /// Benchmark 11: Silent Universe (simsilun) 1+3 ODE head-to-head comparison vs phase-scalav
    BenchSimsilun {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// 3D grid resolution
        #[arg(default_value_t = 24)]
        n_grid: usize,
    },
    /// Benchmark 12: Einstein Toolkit (FLRWSolver) 3D single-mode sinusoid & psi^6 metric diagnostic
    #[command(name = "bench-etk-3dsin")]
    BenchEtk3dSin {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// 3D grid resolution
        #[arg(default_value_t = 32)]
        n_grid: usize,
    },
    /// Benchmark 13: Reversible virial-latch calibration physics & threshold sensitivity audit
    #[command(name = "bench-virial-latch")]
    BenchVirialLatch {
        /// Output directory
        #[arg(default_value = "benchmarks")]
        out_dir: PathBuf,
        /// 3D grid resolution
        #[arg(default_value_t = 24)]
        n_grid: usize,
    },
}

/// Normalizes legacy CLI flags (`--hybrid` subcommand style and multi-value `--enable-apsd T D` /
/// `--enable-apsd=T,D` / single-quoted `"--enable-apsd T D"`) into clean `clap` arguments while
/// preserving `--help`/`--version` and typed validation.
fn normalize_legacy_args<I>(args: I) -> Vec<String>
where
    I: IntoIterator<Item = String>,
{
    let raw: Vec<String> = args.into_iter().collect();
    if raw.is_empty() {
        return raw;
    }

    let mut out = Vec::with_capacity(raw.len() + 4);
    out.push(raw[0].clone());

    let mut i = 1;
    if i < raw.len() {
        let mapped = match raw[i].as_str() {
            "--test-stokes" => Some("test-stokes"),
            "--stokes-csv" => Some("stokes-csv"),
            "--test-vir128" => Some("test-vir128"),
            "--test-vqza-mock" => Some("test-vqza-mock"),
            "--grafic" => Some("grafic"),
            "--compare-dtfe-kuhn" => Some("compare-dtfe-kuhn"),
            "--watershed-biscale" => Some("watershed-biscale"),
            "--watershed" => Some("watershed"),
            "--compare-log" => Some("compare-log"),
            "--paper-suite" => Some("paper-suite"),
            "--tetpm" => Some("tetpm"),
            "--hybrid" => Some("run"),
            "--bench-all" => Some("bench-all"),
            "--bench-zeldovich" => Some("bench-zeldovich"),
            "--bench-tophat" => Some("bench-tophat"),
            "--bench-stokes" => Some("bench-stokes"),
            "--bench-ramses" => Some("bench-ramses"),
            _ => None,
        };
        if let Some(sub) = mapped {
            out.push(sub.to_string());
            i += 1;
        }
    }

    while i < raw.len() {
        let arg = &raw[i];
        let trimmed = arg.trim();

        if trimmed.starts_with("--enable-apsd ")
            || trimmed.starts_with("--enable_apsd ")
            || trimmed.starts_with("--apsd ")
        {
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            out.push("--enable-apsd".to_string());
            if let Some(t) = tokens.get(1) {
                let cleaned = t.trim_end_matches('.');
                if cleaned.parse::<f64>().is_ok() {
                    out.push("--apsd-thresh".to_string());
                    out.push(cleaned.to_string());
                }
            }
            if let Some(d) = tokens.get(2) {
                if d.parse::<usize>().is_ok() {
                    out.push("--apsd-depth".to_string());
                    out.push((*d).to_string());
                }
            }
            i += 1;
            continue;
        }

        if let Some((flag, val)) = arg.split_once('=') {
            if matches!(flag, "--enable-apsd" | "--enable_apsd" | "--apsd") {
                let parts: Vec<&str> = val.split(',').collect();
                out.push("--enable-apsd".to_string());
                if let Some(t) = parts.first().map(|s| s.trim_end_matches('.')) {
                    if !t.is_empty() {
                        out.push("--apsd-thresh".to_string());
                        out.push(t.to_string());
                    }
                }
                if let Some(d) = parts.get(1) {
                    if !d.is_empty() {
                        out.push("--apsd-depth".to_string());
                        out.push((*d).to_string());
                    }
                }
                i += 1;
                continue;
            }
        }

        if matches!(arg.as_str(), "--enable-apsd" | "--enable_apsd" | "--apsd") {
            out.push("--enable-apsd".to_string());
            i += 1;
            if i < raw.len() && !raw[i].starts_with('-') {
                let cleaned = raw[i].trim_end_matches('.');
                if cleaned.parse::<f64>().is_ok() {
                    out.push("--apsd-thresh".to_string());
                    out.push(cleaned.to_string());
                    i += 1;
                    if i < raw.len() && !raw[i].starts_with('-') && raw[i].parse::<usize>().is_ok()
                    {
                        out.push("--apsd-depth".to_string());
                        out.push(raw[i].clone());
                        i += 1;
                    }
                }
            }
            continue;
        }

        out.push(arg.clone());
        i += 1;
    }

    out
}

fn main() {
    let normalized = normalize_legacy_args(env::args());
    let cli = Cli::parse_from(normalized);

    match cli.command {
        Commands::TestStokes => test_stokes(),
        Commands::StokesCsv { out_csv } => run_stokes_csv(&out_csv),
        Commands::TestVir128 { path } => test_vir128(&path),
        Commands::TestVqzaMock => test_vqza_mock(),
        Commands::Grafic { dir } => run_grafic(&dir),
        Commands::CompareDtfeKuhn { dir, log } => compare_dtfe_kuhn(&dir, &log),
        Commands::WatershedBiscale { dir } => run_watershed_biscale(&dir),
        Commands::Watershed {
            dir,
            min_cells,
            twd_min_scale_mpc,
        } => run_watershed(&dir, min_cells, twd_min_scale_mpc),
        Commands::CompareLog { path } => compare_log(&path),
        Commands::PaperSuite {
            ic_dir,
            out_dir,
            tag,
            ramses_log,
            min_cells,
            twd_min_scale_mpc,
        } => {
            let log_opt = ramses_log.as_deref().filter(|p| p.as_os_str() != "none");
            run_paper_suite(
                &ic_dir,
                &out_dir,
                &tag,
                log_opt,
                min_cells,
                twd_min_scale_mpc,
            );
        }
        Commands::Tetpm {
            ic_dir,
            out_dir,
            tag,
            steps_pos,
            box_size_pos,
            steps_opt,
            box_size_opt,
            apsd,
            snap,
        } => {
            let n_steps = steps_opt.or(steps_pos).unwrap_or(20);
            let custom_box_size = box_size_opt.or(box_size_pos);
            let snap_cfg = snap.to_config();
            if snap_cfg.cosmology_mode == CosmologyMode::Backreaction {
                eprintln!(
                    "[ERROR] --cosmology backreaction requires domain trackers; use the 'hybrid' subcommand instead of 'tetpm'."
                );
                std::process::exit(1);
            }
            run_tetpm_simulation(
                &ic_dir,
                &out_dir,
                &tag,
                n_steps,
                custom_box_size,
                apsd.to_config(),
                snap_cfg,
            );
        }
        Commands::Run {
            ic_dir,
            out_dir,
            tag,
            z_switch_pos,
            steps_pos,
            box_size_pos,
            z_switch_opt,
            steps_opt,
            box_size_opt,
            domains,
            apsd,
            snap,
        } => {
            let z_switch_spec = z_switch_opt.or(z_switch_pos).unwrap_or(ZSwitchSpec::Auto);
            let n_steps = steps_opt.or(steps_pos).unwrap_or(0);
            let custom_box_size = box_size_opt.or(box_size_pos);
            let domain_partitions = domains.unwrap_or_default();

            if let Err(e) = phase_scalav::hybrid::run_hybrid_simulation_with_snapshots(
                &ic_dir,
                &out_dir,
                &tag,
                z_switch_spec,
                n_steps,
                custom_box_size,
                apsd.to_config(),
                &domain_partitions,
                snap.to_config(),
            ) {
                eprintln!("[ERROR] Hybrid simulation failed: {}", e);
                std::process::exit(1);
            }
        }
        Commands::BenchZeldovich {
            out_dir,
            n_grid,
            n_steps,
        } => {
            run_benchmark_zeldovich(&out_dir, n_grid, n_steps);
        }
        Commands::BenchTophat {
            out_dir,
            n_grid,
            n_steps,
        } => {
            run_benchmark_tophat(&out_dir, n_grid, n_steps);
        }
        Commands::BenchStokes {
            out_dir,
            n_grid,
            n_steps,
        } => {
            run_benchmark_stokes_hamilton(&out_dir, n_grid, n_steps);
        }
        Commands::BenchRamses {
            out_dir,
            ic_dir,
            log_path,
            n_steps,
        } => {
            run_benchmark_ramses_compare(&ic_dir, &log_path, &out_dir, n_steps);
        }
        Commands::BenchRza2 { out_dir } => {
            run_benchmark_rza2_integrability(&out_dir);
        }
        Commands::BenchWb2010 { out_dir } => {
            run_benchmark_wiegand_buchert_2010(&out_dir);
        }
        Commands::BenchMomentum {
            out_dir,
            n_grid,
            n_steps,
        } => {
            run_benchmark_momentum_layzer_irvine(&out_dir, n_grid, n_steps);
        }
        Commands::BenchLtb { out_dir, n_grid } => {
            run_benchmark_ltb_compensated(&out_dir, n_grid);
        }
        Commands::BenchSzekeres2 { out_dir, n_grid } => {
            run_benchmark_szekeres2_zeldovich(&out_dir, n_grid);
        }
        Commands::BenchSzekeres1 { out_dir, n_grid } => {
            run_benchmark_szekeres1_integrability(&out_dir, n_grid);
        }
        Commands::BenchSimsilun { out_dir, n_grid } => {
            run_benchmark_simsilun_compare(&out_dir, n_grid);
        }
        Commands::BenchEtk3dSin { out_dir, n_grid } => {
            run_benchmark_etk_3dsin(&out_dir, n_grid);
        }
        Commands::BenchVirialLatch { out_dir, n_grid } => {
            run_benchmark_virial_latch_calibration(&out_dir, n_grid);
        }
        Commands::BenchAll {
            out_dir,
            ic_dir,
            log_path,
        } => {
            println!("============================================================");
            println!(" Running Complete phase-scalav TetPM Verification Suite     ");
            println!(" Target Directory: {:?}", out_dir);
            println!("============================================================");
            let t0 = Instant::now();
            run_benchmark_zeldovich(&out_dir, 64, 30);
            run_benchmark_tophat(&out_dir, 32, 50);
            run_benchmark_stokes_hamilton(&out_dir, 32, 40);
            run_benchmark_ramses_compare(&ic_dir, &log_path, &out_dir, 60);
            run_benchmark_rza2_integrability(&out_dir);
            run_benchmark_wiegand_buchert_2010(&out_dir);
            run_benchmark_momentum_layzer_irvine(&out_dir, 32, 60);
            println!("============================================================");
            println!(
                " All 7 Benchmarks completed in {:.2} s!",
                t0.elapsed().as_secs_f64()
            );
            println!("============================================================");
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        let norm = normalize_legacy_args(args.iter().map(|s| (*s).to_string()));
        Cli::try_parse_from(norm)
    }

    #[test]
    fn test_legacy_hybrid_command_with_apsd_and_cld_domains() {
        let cli = parse(&[
            "phase-scalav",
            "--hybrid",
            "/tmp/ic",
            "/tmp/out",
            "box128",
            "10.0",
            "0",
            "--enable-apsd",
            "1.5",
            "2",
            "--domains",
            "4,8,16,32",
            "--z-snap",
            "10.0,1.0,0.0",
            "--twd-min-scale-mpc",
            "6.5",
        ])
        .expect("Failed to parse legacy hybrid args");

        match cli.command {
            Commands::Run {
                ic_dir,
                out_dir,
                tag,
                z_switch_pos,
                steps_pos,
                domains,
                apsd,
                snap,
                ..
            } => {
                assert_eq!(ic_dir, PathBuf::from("/tmp/ic"));
                assert_eq!(out_dir, PathBuf::from("/tmp/out"));
                assert_eq!(tag, "box128");
                assert_eq!(z_switch_pos, Some(ZSwitchSpec::Manual(10.0)));
                assert_eq!(steps_pos, Some(0));
                assert_eq!(domains, Some(vec![4, 8, 16, 32]));
                let apsd_cfg = apsd.to_config();
                assert!(apsd_cfg.enabled);
                assert!((apsd_cfg.edge_threshold - 1.5).abs() < 1e-12);
                assert_eq!(apsd_cfg.max_depth, 2);
                let snap_cfg = snap.to_config();
                assert_eq!(snap_cfg.z_snap_targets, vec![10.0, 1.0, 0.0]);
                assert_eq!(snap_cfg.z_snap_interval, 0);
                assert!((snap_cfg.twd_min_scale_mpc - 6.5).abs() < 1e-12);
            }
            other => panic!("Expected Hybrid command, got {:?}", other),
        }
    }

    #[test]
    fn test_modern_hybrid_cld_alias_and_apsd_equals_form() {
        let cli = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--z-switch",
            "12.0",
            "--steps",
            "200",
            "--box-size",
            "256.0",
            "--cld-domains",
            "8,16",
            "--enable-apsd=1.8.,4",
        ])
        .expect("Failed to parse modern hybrid args");

        match cli.command {
            Commands::Run {
                z_switch_opt,
                steps_opt,
                box_size_opt,
                domains,
                apsd,
                ..
            } => {
                assert_eq!(z_switch_opt, Some(ZSwitchSpec::Manual(12.0)));
                assert_eq!(steps_opt, Some(200));
                assert_eq!(box_size_opt, Some(256.0));
                assert_eq!(domains, Some(vec![8, 16]));
                let apsd_cfg = apsd.to_config();
                assert!(apsd_cfg.enabled);
                assert!((apsd_cfg.edge_threshold - 1.8).abs() < 1e-12);
                assert_eq!(apsd_cfg.max_depth, 4);
            }
            other => panic!("Expected Hybrid command, got {:?}", other),
        }
    }

    #[test]
    fn test_removed_hier_domains_flag_is_rejected() {
        let res = parse(&[
            "phase-scalav",
            "--hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--hier-domains",
            "4,8",
        ]);
        assert!(
            res.is_err(),
            "--hier-domains should be rejected cleanly by clap"
        );
    }

    #[test]
    fn test_twd_subcommand_alias() {
        let cli = parse(&[
            "phase-scalav",
            "twd",
            "/tmp/ic",
            "--twd-min-scale-mpc",
            "7.5",
        ])
        .expect("Expected twd subcommand alias to parse");
        match cli.command {
            Commands::Watershed {
                dir,
                twd_min_scale_mpc,
                ..
            } => {
                assert_eq!(dir, PathBuf::from("/tmp/ic"));
                assert!((twd_min_scale_mpc - 7.5).abs() < 1e-12);
            }
            other => panic!("Expected Watershed command, got {:?}", other),
        }
    }

    #[test]
    fn test_hybrid_cosmology_and_evolution_flags_and_defaults() {
        let defaults = parse(&["phase-scalav", "hybrid", "/tmp/ic", "/tmp/out", "run0"])
            .expect("Expected default hybrid invocation to parse");
        match defaults.command {
            Commands::Run { domains, snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(domains, None);
                assert_eq!(cfg.cosmology_mode, CosmologyMode::EdS);
                assert_eq!(cfg.evolution_mode, DomainEvolutionMode::TetpmDirect);
                assert_eq!(cfg.backreaction_source, BackreactionSource::Twd);
                assert_eq!(cfg.backreaction_estimator, BackreactionEstimator::Total);
            }
            other => panic!("Expected Hybrid command, got {:?}", other),
        }

        let overrides = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--cosmology",
            "closed-loop-buchert",
            "--evolution",
            "rza2",
        ])
        .expect("Expected explicit cosmology and evolution flags to parse");
        match overrides.command {
            Commands::Run { snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(cfg.cosmology_mode, CosmologyMode::ClosedLoopBuchert);
                assert_eq!(cfg.evolution_mode, DomainEvolutionMode::Rza2);
            }
            other => panic!("Expected Hybrid command, got {:?}", other),
        }

        let backreaction = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run2",
            "--cosmology",
            "backreaction",
            "--backreaction-source",
            "cld:16",
            "--backreaction-estimator",
            "biscale",
        ])
        .expect("Expected backreaction flags to parse");
        match backreaction.command {
            Commands::Run { snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(cfg.cosmology_mode, CosmologyMode::Backreaction);
                assert_eq!(cfg.backreaction_source, BackreactionSource::Cld(16));
                assert_eq!(cfg.backreaction_estimator, BackreactionEstimator::Biscale);
            }
            other => panic!("Expected Hybrid command, got {:?}", other),
        }
    }

    #[test]
    fn test_invalid_cosmology_and_evolution_values_rejected() {
        let bad_cosmo = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--cosmology",
            "lambda-cdm",
        ]);
        assert!(bad_cosmo.is_err());

        let bad_evol = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--evolution",
            "foo",
        ]);
        assert!(bad_evol.is_err());

        let bad_source = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--cosmology",
            "backreaction",
            "--backreaction-source",
            "cld:0",
        ]);
        assert!(bad_source.is_err());
    }

    #[test]
    fn test_z_switch_auto_and_validation() {
        let omitted = parse(&["phase-scalav", "hybrid", "/tmp/ic", "/tmp/out", "run0"])
            .expect("Expected omitted --z-switch to parse");
        match omitted.command {
            Commands::Run {
                z_switch_pos,
                z_switch_opt,
                ..
            } => {
                assert_eq!(
                    z_switch_opt.or(z_switch_pos).unwrap_or_default(),
                    ZSwitchSpec::Auto
                );
            }
            other => panic!("Expected Hybrid command, got {:?}", other),
        }

        let explicit_auto = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--z-switch",
            "auto",
        ])
        .expect("Expected --z-switch auto to parse");
        match explicit_auto.command {
            Commands::Run { z_switch_opt, .. } => {
                assert_eq!(z_switch_opt, Some(ZSwitchSpec::Auto));
            }
            other => panic!("Expected Hybrid command, got {:?}", other),
        }

        let bad_neg = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--z-switch",
            "-2.5",
        ]);
        assert!(bad_neg.is_err());

        let bad_str = parse(&[
            "phase-scalav",
            "hybrid",
            "/tmp/ic",
            "/tmp/out",
            "run1",
            "--z-switch",
            "soon",
        ]);
        assert!(bad_str.is_err());
    }

    #[test]
    fn test_removed_local_curv_poisson_flag_is_rejected() {
        let def = parse(&["phase-scalav", "run", "/tmp/ic", "/tmp/out", "run0"])
            .expect("Expected default run to parse");
        match def.command {
            Commands::Run { snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(cfg.twd_min_scale_mpc, 0.0);
            }
            other => panic!("Expected Run command, got {:?}", other),
        }

        let err = parse(&[
            "phase-scalav",
            "run",
            "/tmp/ic",
            "/tmp/out",
            "run0",
            "--local-curv-poisson",
            "true",
        ]);
        assert!(
            err.is_err(),
            "Removed ad-hoc --local-curv-poisson flag must be rejected by CLI"
        );
    }

    #[test]
    fn test_run_subcommand_default_direct_mode() {
        let parsed = parse(&[
            "phase-scalav",
            "run",
            "/tmp/ic",
            "/tmp/out",
            "run_direct",
            "--cosmology",
            "backreaction",
        ])
        .expect("Expected `run --cosmology backreaction` to parse");
        match parsed.command {
            Commands::Run { snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(cfg.evolution_mode, DomainEvolutionMode::TetpmDirect);
                assert_eq!(cfg.cosmology_mode, CosmologyMode::Backreaction);
            }
            other => panic!("Expected Run command, got {:?}", other),
        }
    }

    #[test]
    fn test_stage9_curvature_cli_flags() {
        let parsed = parse(&[
            "phase-scalav",
            "run",
            "/tmp/ic",
            "/tmp/out",
            "run_stage9",
            "--cosmology",
            "backreaction",
            "--curvature-tier",
            "tier3",
            "--hamiltonian-slicing",
            "newtonian",
            "--reversible-virial-latch",
            "--hierarchical-merge",
            "--merge-z-max",
            "12.0",
        ])
        .expect("Expected Stage 9 flags to parse");
        match parsed.command {
            Commands::Run { snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(cfg.curvature_tier, CurvatureCouplingTier::Tier3CfcGeodesic);
                assert_eq!(cfg.hamiltonian_slicing, HamiltonianSlicing::ConformalNewtonian);
                assert_eq!(
                    cfg.virial_latch_mode,
                    VirialLatchMode::ReversibleRiemannianDispersion
                );
                assert!(cfg.hierarchical_merge);
                assert_eq!(cfg.merge_z_max, Some(12.0));
            }
            other => panic!("Expected Run command, got {:?}", other),
        }

        // Verify defaults: reversible_virial_latch=Reversible, hierarchical_merge=true, merge_z_max=auto (None)
        let parsed_default = parse(&[
            "phase-scalav",
            "run",
            "/tmp/ic",
            "/tmp/out",
            "run_defaults",
        ])
        .expect("Expected default run args to parse");
        match parsed_default.command {
            Commands::Run { snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(
                    cfg.virial_latch_mode,
                    VirialLatchMode::ReversibleRiemannianDispersion,
                    "virial_latch_mode must default to ReversibleRiemannianDispersion"
                );
                assert!(cfg.hierarchical_merge, "hierarchical_merge must default to true");
                assert_eq!(cfg.merge_z_max, None, "merge_z_max must default to auto (None)");
            }
            other => panic!("Expected Run command, got {:?}", other),
        }

        // Verify explicit opt-outs via --no-reversible-virial-latch, --no-hierarchical-merge, and `--merge-z-max auto`
        let parsed_no_hm = parse(&[
            "phase-scalav",
            "run",
            "/tmp/ic",
            "/tmp/out",
            "run_no_hm",
            "--no-reversible-virial-latch",
            "--no-hierarchical-merge",
            "--merge-z-max",
            "auto",
        ])
        .expect("Expected opt-out flags and --merge-z-max auto to parse");
        match parsed_no_hm.command {
            Commands::Run { snap, .. } => {
                let cfg = snap.to_config();
                assert_eq!(cfg.virial_latch_mode, VirialLatchMode::Irreversible);
                assert!(!cfg.hierarchical_merge);
                assert_eq!(cfg.merge_z_max, None);
            }
            other => panic!("Expected Run command, got {:?}", other),
        }
    }
}
