use phase_scalav::inhomog::{run_vqza, run_vqza_arbitrary};
use phase_scalav::sheet::PhaseSpaceSheet;
use phase_scalav::watershed::{compute_cell_quantities, compute_watershed_partition, MorphologicalBiscale};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

fn print_usage() {
    println!("Usage: phase-scalav <MODE> [OPTIONS]");
    println!("Modes:");
    println!("  --test-stokes                    Run exact Stokes theorem machine-precision verification");
    println!("  --test-vir128 <path>             Load flat 128^3 binary velocity file and compute invariants");
    println!("  --test-vqza-mock                 Run mock VQZA test via libinhomog FFI");
    println!("  --grafic <dir>                   Run Kuhn simplicial averaging on 8^3 cubic domains and solve VQZA");
    println!("  --compare-dtfe-kuhn <dir> <log>  Direct scatter and Stokes comparison between Kuhn and RAMSES DTFE");
    println!("  --watershed-biscale <dir>        Morphological bi-scale partition (expanding voids vs collapsing halos)");
    println!("  --watershed <dir> [min_cells]    3D gradient flow watershed segmentation into physical basins");
    println!("  --compare-log <log>              Replay RAMSES invariants through libinhomog");
}

fn test_stokes() {
    println!("============================================================");
    println!(" Stokes Theorem Zero-Leakage Benchmark on Kuhn Simplexes    ");
    println!(" (Comparing against DTFE random sampling on Roukema Fig. 6) ");
    println!("============================================================");

    for &n_grid in &[32, 64, 128] {
        let box_size = 1.0;
        let mut sheet = PhaseSpaceSheet::new_unperturbed(n_grid, box_size);

        // Sinusoidal wave: v_x = A * sin(2*pi * x / box_size)
        // With wavelength = 1 box (nx = 1 in Roukema 2017 Sect. 4.1)
        let kx = 2.0 * std::f64::consts::PI / box_size;
        let amp = 0.01;
        sheet.apply_sinusoidal_wave(kx, 0.0, 0.0, amp);

        let t0 = Instant::now();
        let (domains, box_totals) = sheet.compute_domain_averages(8, 1.0);
        let elapsed = t0.elapsed();

        println!("\nResolution: N = {}^3 = {} particles (6*N = {} tetrahedra)",
                 n_grid, n_grid * n_grid * n_grid, 6 * n_grid * n_grid * n_grid);
        println!("Domain partition: 8^3 = 512 domains, elapsed time: {:.3} s", elapsed.as_secs_f64());
        println!("  Total Volume V_box      : {:.12} (Exact: 1.000000000000)", box_totals.total_volume);
        println!("  Volume error |V - 1|    : {:.3e}", (box_totals.total_volume - 1.0).abs());
        println!("  <I>_box (Stokes check)  : {:+.5e} (DTFE: ~1e-10 - 1e-8)", box_totals.mean_i);
        println!("  <II>_box (Stokes check) : {:+.5e} (DTFE: ~1e-8 - 1e-6)", box_totals.mean_ii);
        println!("  <III>_box               : {:+.5e}", box_totals.mean_iii);
        println!("  Inverted fraction f_inv : {:.2}%", box_totals.total_inverted_fraction * 100.0);

        // Min/max domain invariants
        let min_i = domains.iter().map(|d| d.i_av).fold(f64::INFINITY, f64::min);
        let max_i = domains.iter().map(|d| d.i_av).fold(f64::NEG_INFINITY, f64::max);
        let min_q = domains.iter().map(|d| d.q_backreaction).fold(f64::INFINITY, f64::min);
        let max_q = domains.iter().map(|d| d.q_backreaction).fold(f64::NEG_INFINITY, f64::max);
        println!("  Domain <I>_D range      : [{:+.5e}, {:+.5e}]", min_i, max_i);
        println!("  Domain Q_D range        : [{:+.5e}, {:+.5e}]", min_q, max_q);

        assert!((box_totals.total_volume - 1.0).abs() < 1e-12, "Volume conservation failed");
        assert!(box_totals.mean_i.abs() < 1e-12, "Stokes theorem for I failed");
        assert!(box_totals.mean_ii.abs() < 1e-12, "Stokes theorem for II failed");
    }

    println!("\n[OK] All Stokes theorem zero-leakage tests passed with machine precision!");
}

fn test_vir128(file_path: &Path) {
    println!("Loading 128^3 binary velocity file: {:?}", file_path);
    let t0 = Instant::now();
    let sheet = PhaseSpaceSheet::from_flat_vel_file(file_path, 128, 1.0)
        .expect("Failed to load binary velocity file");
    println!("Loaded in {:.2} s. Running Kuhn domain averaging for 8^3 domains...", t0.elapsed().as_secs_f64());

    let t1 = Instant::now();
    let (domains, box_totals) = sheet.compute_domain_averages(8, 1.0);
    println!("Averaging completed in {:.2} s.", t1.elapsed().as_secs_f64());

    println!("Box Totals:");
    println!("  Total Volume           : {:.8}", box_totals.total_volume);
    println!("  Global <I>_box         : {:+.5e}", box_totals.mean_i);
    println!("  Global <II>_box        : {:+.5e}", box_totals.mean_ii);
    println!("  Global Q_box           : {:+.5e}", box_totals.mean_q);
    println!("  Inverted fraction f_inv: {:.3}%", box_totals.total_inverted_fraction * 100.0);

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
    println!("Testing libinhomog VQZA FFI call with mock 8^3 domain invariants...");
    let n_domains_1d = 8;
    let n_subdom = n_domains_1d * n_domains_1d * n_domains_1d;

    // Small planar perturbations: I = +/- 0.01
    let mut inv_i = vec![0.0; n_subdom];
    let inv_ii = vec![0.0; n_subdom];
    let inv_iii = vec![0.0; n_subdom];

    for idx in 0..n_subdom {
        inv_i[idx] = if idx % 2 == 0 { 0.01 } else { -0.01 };
    }

    let a_init = 0.001;
    let h1bg = 37.7;
    let n_t = 50;

    let res = run_vqza(n_domains_1d, &inv_i, &inv_ii, &inv_iii, a_init, h1bg, n_t);
    println!("VQZA integration succeeded! n_t = {}", res.t_gyr.len());
    println!("First step: t = {:.4} Gyr, a_D = {:.6}", res.t_gyr[0], res.a_d_rza[0]);
    println!("Last step : t = {:.4} Gyr, a_D = {:.6}", res.t_gyr[n_t - 1], res.a_d_rza[n_t - 1]);
}

fn iii_v() -> Vec<f64> {
    vec![0.0; 512]
}

fn run_grafic(dir: &Path) {
    println!("Loading GRAFIC initial condition directory: {:?}", dir);
    let t0 = Instant::now();
    let sheet = PhaseSpaceSheet::from_grafic_dir(dir).expect("Failed to read GRAFIC files");
    let hdr = phase_scalav::grafic::read_grafic_header(&dir.join("ic_velcx")).unwrap();
    println!("Loaded in {:.2} s. N = {}^3, a_init = {:.5e}, H0 = {:.2}",
             t0.elapsed().as_secs_f64(), sheet.n_grid, hdr.astart, hdr.h0);

    // Physical unit scaling factor to dimensionless deformation invariants:
    // In EdS linear theory: Psi = -v / (a * H * f) where a * H = H0 / sqrt(a_init).
    // unit_scale = sqrt(a_start) / H0 converts physical velocity gradients (km/s/Mpc)
    // into dimensionless RZA invariants expected by libinhomog.
    let unit_scale = (hdr.astart as f64).sqrt() / (hdr.h0 as f64);
    println!("Calibrated unit scale: s = sqrt(a_init)/H0 = {:.6e} (1/s = {:.3})",
             unit_scale, 1.0 / unit_scale);

    // Compute domain averages on Kuhn simplices
    let t1 = Instant::now();
    let (domains, box_totals) = sheet.compute_domain_averages(8, unit_scale);
    println!("Simplicial Kuhn averaging on 8^3 domains completed in {:.2} s.", t1.elapsed().as_secs_f64());

    println!("Global Box Quantities:");
    println!("  Total Volume V_box      : {:.12}", box_totals.total_volume);
    println!("  <I>_box (Stokes check)  : {:+.5e} (vs DTFE: -9.025e-06)", box_totals.mean_i);
    println!("  <II>_box (Stokes check) : {:+.5e} (vs DTFE: +7.913e-07)", box_totals.mean_ii);
    println!("  Q_box                   : {:+.5e}", box_totals.mean_q);
    println!("  Inverted fraction f_inv : {:.3}%", box_totals.total_inverted_fraction * 100.0);

    let mut i_inv = Vec::with_capacity(512);
    let mut ii_inv = Vec::with_capacity(512);
    let mut iii_inv = Vec::with_capacity(512);
    for d in &domains {
        i_inv.push(d.i_av);
        ii_inv.push(d.ii_av);
        iii_inv.push(d.iii_av);
    }

    println!("\nFirst 5 Kuhn Domain Invariants (dimensionless, vs RAMSES DTFE):");
    for k in 0..5 {
        println!("  Domain {:2}: I = {:+.6e}, II = {:+.6e}, III = {:+.6e}",
                 k, i_inv[k], ii_inv[k], iii_inv[k]);
    }

    // Solve VQZA via libinhomog
    println!("\nSolving VQZA via libinhomog for Kuhn invariants...");
    let res = run_vqza(8, &i_inv, &ii_inv, &iii_inv, hdr.astart as f64, hdr.h0 as f64, 100);
    let idx138 = res.t_gyr.iter().position(|&t| t >= 13.80).unwrap_or(res.t_gyr.len() - 1);
    println!("VQZA Results (Kuhn simplicial):");
    println!("  At t = {:.3} Gyr: a_eff = {:.6}", res.t_gyr[idx138], res.a_d_rza[idx138]);
    println!("  Final: t = {:.3} Gyr, a_eff = {:.6}", res.t_gyr.last().unwrap(), res.a_d_rza.last().unwrap());
}

fn compare_log(log_path: &Path) {
    println!("Comparing against RAMSES log: {:?}", log_path);
    let file = File::open(log_path).expect("Failed to open log file");
    let reader = BufReader::new(file);

    let n_subdom = 512;
    let mut i_inv = Vec::with_capacity(n_subdom);
    let mut ii_inv = Vec::with_capacity(n_subdom);
    let mut iii_inv = Vec::with_capacity(n_subdom);
    let mut a_init = 0.0;

    for line_res in reader.lines() {
        let line = line_res.unwrap();
        if line.starts_with("I,II,III =") {
            let parts: Vec<&str> = line[10..].split_whitespace().collect();
            if parts.len() >= 3 && i_inv.len() < n_subdom {
                i_inv.push(parts[0].parse::<f64>().unwrap());
                ii_inv.push(parts[1].parse::<f64>().unwrap());
                iii_inv.push(parts[2].parse::<f64>().unwrap());
            }
        } else if line.starts_with("a_D_global:") && a_init == 0.0 {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 {
                a_init = parts[2].parse::<f64>().unwrap();
            }
        }
    }

    println!("Parsed {} domains from log. a_init = {:.6}", i_inv.len(), a_init);
    assert_eq!(i_inv.len(), n_subdom);

    let res = run_vqza(8, &i_inv, &ii_inv, &iii_inv, a_init, 37.7, 100);
    println!("Integrated VQZA from log invariants:");
    let idx138 = res.t_gyr.iter().position(|&t| t >= 13.80).unwrap_or(res.t_gyr.len() - 1);
    println!("  At t = {:.3} Gyr: a_eff = {:.6}", res.t_gyr[idx138], res.a_d_rza[idx138]);
    println!("  Final: t = {:.3} Gyr, a_eff = {:.6}", res.t_gyr.last().unwrap(), res.a_d_rza.last().unwrap());
}

fn compare_dtfe_kuhn(grafic_dir: &Path, log_path: &Path) {
    println!("Comparing Kuhn Simplicial vs RAMSES DTFE on Initial Conditions:");
    println!("  GRAFIC Dir: {:?}", grafic_dir);
    println!("  Log Path  : {:?}", log_path);

    let sheet = PhaseSpaceSheet::from_grafic_dir(grafic_dir).expect("Failed to read GRAFIC");
    let hdr = phase_scalav::grafic::read_grafic_header(&grafic_dir.join("ic_velcx")).unwrap();
    let unit_scale = (hdr.astart as f64).sqrt() / (hdr.h0 as f64);

    let (kuhn_domains, kuhn_box) = sheet.compute_domain_averages(8, unit_scale);

    // Read DTFE from log
    let file = File::open(log_path).expect("Failed to open log file");
    let reader = BufReader::new(file);
    let mut dtfe_i = Vec::with_capacity(512);
    let mut dtfe_ii = Vec::with_capacity(512);
    let mut dtfe_iii = Vec::with_capacity(512);

    for line_res in reader.lines() {
        let line = line_res.unwrap();
        if line.starts_with("I,II,III =") && dtfe_i.len() < 512 {
            let parts: Vec<&str> = line[10..].split_whitespace().collect();
            if parts.len() >= 3 {
                dtfe_i.push(parts[0].parse::<f64>().unwrap());
                dtfe_ii.push(parts[1].parse::<f64>().unwrap());
                dtfe_iii.push(parts[2].parse::<f64>().unwrap());
            }
        }
    }
    assert_eq!(dtfe_i.len(), 512, "Could not read 512 DTFE domains from log");

    let kuhn_i: Vec<f64> = kuhn_domains.iter().map(|d| d.i_av).collect();
    let kuhn_ii: Vec<f64> = kuhn_domains.iter().map(|d| d.ii_av).collect();
    let kuhn_iii: Vec<f64> = kuhn_domains.iter().map(|d| d.iii_av).collect();

    let mean_kuhn_i = kuhn_i.iter().sum::<f64>() / 512.0;
    let mean_dtfe_i = dtfe_i.iter().sum::<f64>() / 512.0;

    let var_kuhn_i = kuhn_i.iter().map(|x| (x - mean_kuhn_i).powi(2)).sum::<f64>() / 512.0;
    let var_dtfe_i = dtfe_i.iter().map(|x| (x - mean_dtfe_i).powi(2)).sum::<f64>() / 512.0;
    let covar = kuhn_i.iter().zip(&dtfe_i).map(|(x, y)| (x - mean_kuhn_i) * (y - mean_dtfe_i)).sum::<f64>() / 512.0;
    let pearson_r = covar / (var_kuhn_i.sqrt() * var_dtfe_i.sqrt());

    let rms_diff = (kuhn_i.iter().zip(&dtfe_i).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / 512.0).sqrt();

    println!("\nQuantitative Cross-Validation (512 domains):");
    println!("  Pearson correlation r(I_Kuhn, I_DTFE) : {:.5}", pearson_r);
    println!("  RMS scatter sigma(I_Kuhn - I_DTFE)    : {:.5e}", rms_diff);
    println!("  StdDev(I_Kuhn)                        : {:.5e}", var_kuhn_i.sqrt());
    println!("  StdDev(I_DTFE)                        : {:.5e}", var_dtfe_i.sqrt());
    println!("\nStokes Theorem Global Box Conservation (<I>_box = 0):");
    println!("  Kuhn Simplicial Box Mean <I>_box      : {:+.5e} (machine precision 1e-16)", kuhn_box.mean_i);
    println!("  DTFE Random Sampling Box Mean <I>_box : {:+.5e} (sampling noise leak 1e-5)", mean_dtfe_i);
    println!("  Leakage Reduction Ratio               : {:.2e}x cleaner!", mean_dtfe_i.abs() / kuhn_box.mean_i.abs().max(1e-18));

    println!("\nIntegrating VQZA for Kuhn vs DTFE...");
    let res_kuhn = run_vqza(8, &kuhn_i, &kuhn_ii, &kuhn_iii, hdr.astart as f64, hdr.h0 as f64, 100);
    let res_dtfe = run_vqza(8, &dtfe_i, &dtfe_ii, &dtfe_iii, hdr.astart as f64, hdr.h0 as f64, 100);

    let idx138 = res_kuhn.t_gyr.iter().position(|&t| t >= 13.80).unwrap_or(res_kuhn.t_gyr.len() - 1);
    println!("VQZA Comparison at t = {:.3} Gyr:", res_kuhn.t_gyr[idx138]);
    println!("  Kuhn Simplicial a_eff : {:.6}", res_kuhn.a_d_rza[idx138]);
    println!("  RAMSES DTFE     a_eff : {:.6}", res_dtfe.a_d_rza[idx138]);
    println!("  Final t = {:.3} Gyr   : Kuhn = {:.6}, DTFE = {:.6}",
             res_kuhn.t_gyr.last().unwrap(), res_kuhn.a_d_rza.last().unwrap(), res_dtfe.a_d_rza.last().unwrap());
}

fn run_watershed_biscale(dir: &Path) {
    println!("============================================================");
    println!(" Morphological Bi-Scale Partition (Expanding Voids vs Halos)");
    println!(" (Physical realization of Roukema 2017 Fig. 1-3 on real ICs)");
    println!("============================================================");

    let t0 = Instant::now();
    let sheet = PhaseSpaceSheet::from_grafic_dir(dir).expect("Failed to read GRAFIC");
    let hdr = phase_scalav::grafic::read_grafic_header(&dir.join("ic_velcx")).unwrap();
    let unit_scale = (hdr.astart as f64).sqrt() / (hdr.h0 as f64);
    println!("Loaded N = {}^3 in {:.2} s. Unit scale s = {:.6e}",
             sheet.n_grid, t0.elapsed().as_secs_f64(), unit_scale);

    let t1 = Instant::now();
    let cells = compute_cell_quantities(&sheet, unit_scale);
    let biscale = MorphologicalBiscale::compute(&cells);
    println!("Cell quantities and bi-scale partition computed in {:.2} s.", t1.elapsed().as_secs_f64());

    println!("\nMorphological Bi-Scale Properties:");
    println!("  Expanding Void Domain D^- :");
    println!("    Volume fraction f_void  : {:.2}%", biscale.frac_void * 100.0);
    println!("    Mean Invariant <I>      : {:+.6e}", biscale.i_void);
    println!("    Mean Invariant <II>     : {:+.6e}", biscale.ii_void);
    println!("    Mean Invariant <III>    : {:+.6e}", biscale.iii_void);
    println!("    Kinematical Q_D         : {:+.6e}", biscale.q_void);
    println!("    Velocity Dispersion sig : {:.2} km/s", biscale.sigma_v_void);

    println!("\n  Collapsing Halo Domain D^+ :");
    println!("    Volume fraction f_halo  : {:.2}%", biscale.frac_halo * 100.0);
    println!("    Mean Invariant <I>      : {:+.6e}", biscale.i_halo);
    println!("    Mean Invariant <II>     : {:+.6e}", biscale.ii_halo);
    println!("    Mean Invariant <III>    : {:+.6e}", biscale.iii_halo);
    println!("    Kinematical Q_D         : {:+.6e}", biscale.q_halo);
    println!("    Velocity Dispersion sig : {:.2} km/s", biscale.sigma_v_halo);

    println!("\n  Exact Stokes Theorem Cancellation on T^3:");
    println!("    f_v * <I>_v + f_h * <I>_h   : {:+.5e} (exact zero-leakage)", biscale.stokes_i_box);
    println!("    f_v * <II>_v + f_h * <II>_h : {:+.5e}", biscale.stokes_ii_box);

    let i_inv = vec![biscale.i_void, biscale.i_halo];
    let ii_inv = vec![biscale.ii_void, biscale.ii_halo];
    let iii_inv = vec![biscale.iii_void, biscale.iii_halo];

    println!("\nIntegrating VQZA for Morphological Bi-Scale Model via libinhomog...");
    let res = run_vqza_arbitrary(&i_inv, &ii_inv, &iii_inv, hdr.astart as f64, hdr.h0 as f64, 100);

    let idx138 = res.t_gyr.iter().position(|&t| t >= 13.80).unwrap_or(res.t_gyr.len() - 1);
    println!("Morphological Bi-Scale VQZA Results:");
    println!("  At t = {:.3} Gyr: a_eff = {:.6}", res.t_gyr[idx138], res.a_d_rza[idx138]);
    println!("  Final: t = {:.3} Gyr, a_eff = {:.6}", res.t_gyr.last().unwrap(), res.a_d_rza.last().unwrap());
}

fn run_watershed(dir: &Path, min_cells: usize) {
    println!("============================================================");
    println!(" 3D Gradient Flow Watershed Topological Partition (Step 2) ");
    println!(" (Replacing arbitrary L_D cubes with physical void basins)  ");
    println!("============================================================");

    let t0 = Instant::now();
    let sheet = PhaseSpaceSheet::from_grafic_dir(dir).expect("Failed to read GRAFIC");
    let hdr = phase_scalav::grafic::read_grafic_header(&dir.join("ic_velcx")).unwrap();
    let unit_scale = (hdr.astart as f64).sqrt() / (hdr.h0 as f64);
    println!("Loaded N = {}^3 in {:.2} s. Box size = {:.3} Mpc/h",
             sheet.n_grid, t0.elapsed().as_secs_f64(), sheet.box_size);

    let t1 = Instant::now();
    let cells = compute_cell_quantities(&sheet, unit_scale);
    let basins = compute_watershed_partition(&sheet, &cells, min_cells);
    println!("Watershed partition (min_cells = {}) completed in {:.2} s.",
             min_cells, t1.elapsed().as_secs_f64());

    let n_voids = basins.iter().filter(|b| b.is_void).count();
    let n_halos = basins.iter().filter(|b| !b.is_void).count();
    println!("\nTopological Summary:");
    println!("  Total physical basins found : {}", basins.len());
    println!("  Expanding void basins (D^-) : {}", n_voids);
    println!("  Collapsing halo basins(D^+) : {}", n_halos);

    println!("\nTop 5 Largest Expanding Void Basins:");
    let mut void_count = 0;
    for b in &basins {
        if b.is_void && void_count < 5 {
            println!("  Basin {:3}: cells = {:5}, R_eff = {:5.2} Mpc/h, <I> = {:+.4e}, sig_v = {:5.1} km/s, Q_D = {:+.4e}",
                     b.id, b.cell_count, b.r_eff, b.i_av, b.sigma_v, b.q_backreaction);
            void_count += 1;
        }
    }

    println!("\nTop 5 Largest Collapsing Halo Basins:");
    let mut halo_count = 0;
    for b in &basins {
        if !b.is_void && halo_count < 5 {
            println!("  Basin {:3}: cells = {:5}, R_eff = {:5.2} Mpc/h, <I> = {:+.4e}, sig_v = {:5.1} km/s, Q_D = {:+.4e}",
                     b.id, b.cell_count, b.r_eff, b.i_av, b.sigma_v, b.q_backreaction);
            halo_count += 1;
        }
    }

    let mean_sig_void: f64 = basins.iter().filter(|b| b.is_void).map(|b| b.sigma_v).sum::<f64>() / (n_voids.max(1) as f64);
    let mean_sig_halo: f64 = basins.iter().filter(|b| !b.is_void).map(|b| b.sigma_v).sum::<f64>() / (n_halos.max(1) as f64);
    println!("\nMulti-Stream Kinetic Pressure / Velocity Dispersion (Buchert 2001):");
    println!("  Mean sigma_v in void basins : {:.2} km/s", mean_sig_void);
    println!("  Mean sigma_v in halo basins : {:.2} km/s", mean_sig_halo);

    let i_inv: Vec<f64> = basins.iter().map(|b| b.i_av).collect();
    let ii_inv: Vec<f64> = basins.iter().map(|b| b.ii_av).collect();
    let iii_inv: Vec<f64> = basins.iter().map(|b| b.iii_av).collect();

    println!("\nIntegrating VQZA across {} morphological basins via libinhomog...", basins.len());
    let res = run_vqza_arbitrary(&i_inv, &ii_inv, &iii_inv, hdr.astart as f64, hdr.h0 as f64, 100);

    let idx138 = res.t_gyr.iter().position(|&t| t >= 13.80).unwrap_or(res.t_gyr.len() - 1);
    println!("Morphological Watershed VQZA Results:");
    println!("  At t = {:.3} Gyr: a_eff = {:.6}", res.t_gyr[idx138], res.a_d_rza[idx138]);
    println!("  Final: t = {:.3} Gyr, a_eff = {:.6}", res.t_gyr.last().unwrap(), res.a_d_rza.last().unwrap());
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "--test-stokes" => test_stokes(),
        "--test-vir128" => {
            let path = if args.len() >= 3 {
                Path::new(&args[2])
            } else {
                Path::new("/home/tomasz/Dokumenty/doktorat/test_vir_reg_0.4-0.8_res128.a_vel")
            };
            test_vir128(path);
        }
        "--test-vqza-mock" => test_vqza_mock(),
        "--grafic" => {
            let path = if args.len() >= 3 {
                Path::new(&args[2])
            } else {
                Path::new("/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")
            };
            run_grafic(path);
        }
        "--compare-dtfe-kuhn" => {
            let dir = if args.len() >= 3 {
                Path::new(&args[2])
            } else {
                Path::new("/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")
            };
            let log = if args.len() >= 4 {
                Path::new(&args[3])
            } else {
                Path::new("/home/tomasz/scratch/silent-universe/reproduction/smoke_64_ramses.log")
            };
            compare_dtfe_kuhn(dir, log);
        }
        "--watershed-biscale" => {
            let dir = if args.len() >= 3 {
                Path::new(&args[2])
            } else {
                Path::new("/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")
            };
            run_watershed_biscale(dir);
        }
        "--watershed" => {
            let dir = if args.len() >= 3 {
                Path::new(&args[2])
            } else {
                Path::new("/home/tomasz/scratch/silent-universe/reproduction/test_ic_64")
            };
            let min_cells = if args.len() >= 4 {
                args[3].parse::<usize>().unwrap_or(20)
            } else {
                20
            };
            run_watershed(dir, min_cells);
        }
        "--compare-log" => {
            let path = if args.len() >= 3 {
                Path::new(&args[2])
            } else {
                Path::new("/home/tomasz/scratch/silent-universe/reproduction/logs_256/ramses_256_2p0.log")
            };
            compare_log(path);
        }
        _ => {
            eprintln!("Unknown mode: {}", args[1]);
            print_usage();
        }
    }
}
