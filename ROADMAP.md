# Development and Physics Improvement Roadmap (`phase-scalav`)

This document tracks architectural cleanup and physics model improvements for the Lagrangian relativistic cosmological averaging simulation code (`phase-scalav`). Completed items are marked `[x]`.

---

## Stage 0: Architectural Cleanup, TWD vs CLD Comparison, and `clap` CLI

Replace the experimental, physically inconsistent 3-level nested hierarchy with two simultaneously tracked, directly comparable domain-partition methods:
- **TWD (*Topological Watershed Domains*)** — natural topological basins identified from the initial kinematic invariant field ($I$), defining an emergent characteristic scale $L_{\mathrm{TB}}$,
- **CLD (*Cubic Lagrangian Domains*)** — regular cubic Lagrangian domains of fixed comoving scale $L_{\mathcal{D}} = L_{\mathrm{box}} / N_D$.

Tasks:
- [x] **0.1 Remove 3-level hierarchy**: remove `src/hierarchy.rs`, the `hierarchy` export in `src/lib.rs`, `hier_domains` in `HybridSnapConfig`, `hier_trackers` logic in `src/hybrid.rs`, and the `--hier-domains` CLI flag in `src/main.rs`.
- [x] **0.2 Simultaneous TWD vs CLD evolution and comparison**:
  - concurrently evolve **TWD** and all requested **CLD** partitions within a single `--hybrid` simulation run,
  - standardize log messages and CSV outputs: `{tag}_twd_hybrid_history.csv`, `{tag}_cld_d{N}_hybrid_history.csv` (while also emitting legacy `{tag}_watershed_hybrid_history.csv` and `{tag}_dom{N}_hybrid_history.csv` files for backward compatibility with existing plotting scripts),
  - generate a combined comparison table CSV (`{tag}_twd_vs_cld_comparison.csv`) and print a final-epoch **TWD vs CLD Direct Comparison** summary to stdout.
- [x] **0.3 Migrate CLI parsing to `clap` (`derive`)**:
  - add `clap` (with `features = ["derive"]`) to `Cargo.toml`,
  - replace manual `args[]` scanning in `src/main.rs` with declarative `clap` `Parser` / `Subcommand` structs supporting both modern subcommands and backward-compatible legacy flags (`--hybrid`, `--tetpm`, `--paper-suite`, `--watershed`, `--bench-all`, `--enable-apsd ...`),
  - provide automatic `--help`, typed validation, unified APSD/snapshot/CLD/TWD flags, and CLI unit tests (`cli_tests`).

---

## Stage 1 (P4): Resolution- and Box-Invariant Physical Scale Threshold for TWD (`watershed.rs`)

Hardcoded grid-cell thresholds (`1024` for $N=256$, `128` for $N=128$, `16` for $N \le 64$) and the fixed `8`-pass merge limit tie the emergent watershed scale $L_{\mathrm{TB}}$ artificially to grid resolution $N$ and box size $L_{\mathrm{box}}$.

- [x] **1.1 Physical minimum TWD scale parameter**: introduce physical comoving minimum basin scale $L_{\min}$ in $\mathrm{Mpc}$ (`--twd-min-scale-mpc`, default `DEFAULT_TWD_MIN_SCALE_MPC = 5.0`) and `twd_min_cells_from_physical_scale` computing $N_{\min} = \max\left(1, \mathrm{round}\left((L_{\min} / \Delta x)^3\right)\right)$ from $\Delta x = L_{\mathrm{box}} / N$ (wired into `hybrid`, `paper-suite`, and `watershed`/`twd`).
- [x] **1.2 Deterministic topological merge convergence**: replace the arbitrary `8`-pass cutoff in `compute_watershed_partition_full` with fixed-point iteration (up to `n_raw` passes) and add `compute_watershed_partition_physical`.
- [x] **1.3 Resolution-invariance unit tests**: unit tests in `watershed.rs` (`test_twd_min_cells_physical_scale_scaling`, `test_twd_resolution_invariance_32_vs_64`, `test_watershed_merging_converges_past_eight_passes`) verifying stability of basin counts and $L_{\mathrm{TB}}$ across $32^3$ and $64^3$ grids at fixed $L_{\mathrm{box}}$ and $L_{\min}$.
- [ ] **1.4 Evaluate amplitude-persistence merging (parameter-free UV denoising)**: optionally compare geometric volume floor $L_{\min}$ against pure saddle-amplitude persistence merging ($\Delta I < \Delta I_{\min}$) or fixed physical Gaussian smoothing so UV grid noise can be removed without imposing any geometric minimum basin radius.

---

## Stage 2 (P1): Direct TetPM Particle / Surface Evolution for TWD & CLD Domains

In the original hybrid pipeline, after switching from Phase 1 (RZA) to Phase 2 (`TetPM`), domain evolution in `advance_tracker_to_time` integrated the autonomous RZA2+virial ODE instead of measuring nonlinear domain deformations directly from `TetPM` particles.

- [x] **2.1 Correct supercomoving velocity scaling and Hubble flow in `boundary.rs`**: added `evaluate_basins_tetpm` converting `TetPM` canonical supercomoving velocities $u = a_{\mathrm{box}}^2 \dot{x}$ to physical peculiar gradients via `unit_scale = 1 / a_box^2`, tracked `v_raw_signed`, `folded_area_frac`, and `caustic_folded` in `BasinBoundaryState`, guarded singular `flux / vol` blowups at caustic folds, and verified with `boundary.rs` unit tests (`test_evaluate_basins_tetpm_supercomoving_scaling`, `test_boundary_caustic_fold_regularization`).
- [x] **2.2 Direct TetPM measurement mode in `advance_tracker_to_time`**:
  - computed $(a_k, H_k, \ddot{a}_k, Q_k, \langle\mathcal{R}\rangle_k)$ directly from live `TetPM` Gauss–Stokes boundary integrals ($a_k = a_{\mathrm{box}}(V_k/V_{\mathrm{lag}})^{1/3}$, $H_k = H_{\mathrm{box}} + \langle I_{\mathrm{pec}}\rangle_k/3$, $Q_k = Q_k^{\mathrm{kin}}$),
  - transitioned collapsed / caustic-folded halos (`caustic_folded` or high overdensity / folded boundary fraction under compression) smoothly into dispersion-driven damped virial relaxation via shared `evolve_subdomain_ode`,
  - added `DomainEvolutionMode` (`TetpmDirect` default vs `Rza2` reference ODE) and CLI flag `--evolution direct|rza2`, verified with `hybrid::tests::test_tetpm_direct_*`.

---

## Stage 3 (P2): Closed-Loop Buchert Cosmology in `TetPM` (`ClosedLoopBuchert`)

`run_hybrid_simulation_with_snapshots` previously hardcoded `CosmologyMode::EdS`; `--cosmology` now exposes `ClosedLoopBuchert` so the global simulation expansion rate can respond dynamically to nonlinear backreaction pending the Stage 3.2 post-shell-crossing audit.

- [x] **3.1 Configurable background cosmology mode in `hybrid`**: removed hardcoded `CosmologyMode::EdS`, added `cosmology_mode: CosmologyMode` to `HybridSnapConfig` (also wired into `tetpm` and `box_hubble_inv_gyr`), and exposed `--cosmology eds|closed-loop-buchert` (keeping `eds` default until Stage 3.2 audits `vol.abs()` handling; optional direct feedback from global $Q_{\mathcal{D}}^{\mathrm{TWD}}$ can build on top of Stage 3.2).
- [x] **3.2 Audit `q_a2_integral` and Poisson consistency after shell-crossing**:
  - added division-free polynomial cofactor fluxes `eval_tetrahedron_fluxes` (and refactored `eval_tetrahedron`) in `kuhn.rs` to eliminate $O(1/\det^2)$ and $O(1/\det^3)$ catastrophic cancellation near caustic folds (`test_cofactor_invariants_match_linear_velocity_gradient`, `test_caustic_fluxes_remain_accurate_near_and_at_zero_det`),
  - added `TorusStokesAudit` / `audit_torus_stokes` in `integrator.rs`, confirming that signed fluxes obey exact $Q_{T^3}^{\mathrm{signed}} \equiv 0$ and $\sum V_T = L^3$ both before and after shell crossing, whereas `vol.abs()` inflates folded volume and creates an artificial multi-stream residual once `inverted_tets > 0` (`test_torus_stokes_exact_before_and_signed_after_shell_crossing`),
  - synchronized `TetPmSimulation::step` using 2nd-order midpoint $(a_{\mathcal{D}}, t_{\mathrm{cosmic}})$ stepping, wired `omega_m` into `hubble_at`/`hubble_inv_gyr` and `om_m`, fed signed `q_signed_gyr2` after the second half-kick, delegated `box_hubble_inv_gyr` to `hubble_inv_gyr`, and verified synchronized Hamiltonian identities and linear EdS plane-wave growth coupling with `poisson.rs` `source_scale` (`test_hamiltonian_and_poisson_source_scale_consistency`).
- [x] **3.3 Partition-sourced global Buchert backreaction (`--cosmology backreaction`)**:
  - added `CosmologyMode::Backreaction` in `integrator.rs` with trapezoidal `refine_backreaction_step` updating `q_feedback_gyr2` and integrated `q_a2_integral` consistently with `box_omega_params` and `PoissonSolver3D`,
  - added `--backreaction-source <twd|cld:D>` and `--backreaction-estimator <total|biscale>` in `hybrid.rs` and `main.rs`, defaulting to active-source-only partition tracking unless explicit `--domains` are requested (`resolve_active_partitions`), with full HDF5 snapshot persistence (`snapshot.rs`) and unit/end-to-end verification (`box128_n64` & `test_ic_64`).
- [x] **3.4 Automatic shell-crossing handover detection (`--z-switch auto`)**:
  - added `PhaseSpaceSheet::predict_analytic_shell_crossing` (`AnalyticCausticEstimate`) in `sheet.rs` solving the exact normalized cubic Jacobian `det(I + g * dPsi/dq) = 0` across all `6 * N^3` Kuhn tetrahedra to locate the earliest analytic Zel'dovich caustic (`first_caustic_a`, `first_caustic_z`) and select a pre-caustic handover `a_switch = 0.70 * a_caustic` (safely clamped to `(a_start * 1.02, 0.50]`),
  - added `ZSwitchSpec` (`Auto` default | `Manual(f64)`) in `hybrid.rs` and `main.rs` so `--z-switch auto` is the default while manual `--z-switch <Z>` overrides remain supported (`test_predict_analytic_shell_crossing_*`, `test_z_switch_auto_and_validation`, verified end-to-end on `box128_n64` -> `z_switch = 9.54` and `test_ic_64` -> `z_switch = 35.12`).

---

## Stage 4 (P3): Physical Virialisation from 3D Velocity Dispersion Tensor $\Pi_{ij}$ and Potential $\phi$

Heuristic virial boosts (clamped `boost` in `[1.0, 1.15]` and rigid `DELTA_VIRIAL_EDS` gating) have been replaced during Phase 2 `TetpmDirect` runs by live scalar virial energy balance and 3D velocity-dispersion tensor anisotropy measured directly from the evolving `TetPM` N-body state.

- [x] **4.1 Scalar virial energy balance $2K/|W|$ from `TetPM`**: added `PoissonSolver3D::interpolate_scalar_at` (`poisson.rs`), `evaluate_basins_tetpm_with_virial` (`boundary.rs`), and Clausius energy balance ($K_k$, $W_k$, $2K_k/|W_k|$, `phi_well_depth`) per domain using `sim.last_phi_grid` and `sim.forces`, replacing clamped heuristic boosts and `DELTA_VIRIAL_EDS` gating with physical gravitational binding & live virial equilibrium scaling (`test_virial_energy_balance_with_poisson_potential`, `src_virial_domains` / `src_mean_virial_2k_w` audit columns).
- [x] **4.2 Full 3D velocity-dispersion tensor $\Pi_{ij}$**: accumulated the symmetric 3D peculiar velocity covariance tensor `pi_tensor` and normalised deviatoric triaxial anisotropy `pi_aniso` ($\beta_{\mathrm{aniso}} \in [0, 1]$, with tiny-basin face-vertex fallback for 1-cell TWD basins) and coupled $f_{\mathrm{iso}} = 1 - \beta_{\mathrm{aniso}}^2/3$ into post-collapse equilibrium radius $a_{\mathrm{vir}}$ and $Q_k^{\mathrm{eff}}$ (`test_pi_tensor_and_anisotropy_regimes`, `test_stage4_live_virial_and_anisotropic_pi_tensor`).

---

## Stage 5 (P5): Multi-Directional Sachs Optical Ray-Tracing on the `TetPM` Lightcone

`src/observables.rs` currently computes cosmological observables using 1D domain-averaged metrics and Friedmannian-clock (FI) dressing.

- [ ] **5.1 Null geodesic integration over 3D Phase-2 `TetPM` fields**: integrate Sachs focusing equations ($\theta_{\mathrm{opt}}$, Weyl shear $\sigma_{\mathrm{opt}}$ from the 3D gravitational potential Hessian) together with full Sachs–Wolfe, ISW, and peculiar-velocity Doppler redshifts across periodic $T^3$ snapshots (with analytic Phase-1 continuation).
- [ ] **5.2 Directional scatter statistics**: compute mean and angular dispersion ($\pm 1\sigma$ over sky directions $\hat{\mathbf{n}}$) for $d_L(z, \hat{\mathbf{n}})$, $\mu(z, \hat{\mathbf{n}})$, and $H_{\parallel/\perp}(z, \hat{\mathbf{n}})$ for direct comparison against Pantheon+ SNe Ia and DESI DR2 BAO datasets.
