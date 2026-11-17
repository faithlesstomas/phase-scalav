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

## Stage 2 (P1): Direct TetPM Particle / Surface Evolution for TB (TWD) & CLD Domains

In the original hybrid pipeline, after switching from Phase 1 (RZA) to Phase 2 (`TetPM`), domain evolution in `advance_tracker_to_time` integrated the autonomous RZA2+virial ODE instead of measuring nonlinear domain deformations directly from `TetPM` particles.

- [x] **2.1 Correct supercomoving velocity scaling and Hubble flow in `boundary.rs`**: added `evaluate_basins_tetpm` converting `TetPM` canonical supercomoving velocities $u = a_{\mathrm{box}}^2 \dot{x}$ to physical peculiar gradients via `unit_scale = 1 / a_box^2`, tracked `v_raw_signed`, `folded_area_frac`, and `caustic_folded` in `BasinBoundaryState`, preserved algebraically signed cofactor face fluxes `two_da` across triangle inversions (tracking `folded_lag_area` separately so Gauss–Stokes $(I, II, III)$ remain consistent across fold/unfold cycles), raised `caustic_folded` warning threshold to `v_raw <= 1e-3 * v_lag` with `1e-6 * v_lag` volume regularization floor, and verified with `boundary.rs` unit tests (`test_evaluate_basins_tetpm_supercomoving_scaling`, `test_boundary_caustic_fold_regularization`).
- [x] **2.2 Direct TetPM measurement mode in `advance_tracker_to_time`**:
  - computed $(a_k, H_k, \ddot{a}_k, Q_k, \langle\mathcal{R}\rangle_k)$ directly from live `TetPM` Gauss–Stokes boundary integrals ($a_k = a_{\mathrm{box}}(V_k/V_{\mathrm{lag}})^{1/3}$, $H_k = H_{\mathrm{box}} + \langle I_{\mathrm{pec}}\rangle_k/3$, $Q_k = Q_k^{\mathrm{kin}}$),
  - transitioned collapsed / caustic-folded halos smoothly into dispersion-driven damped virial relaxation via shared `evolve_subdomain_ode` with a smooth $C^1$ cubic-Hermite ramp `s_vir` into `DirectPostCollapseVirial` (without discontinuous `a_k` floor teleporting) and live turnaround anchoring across `will_collapse` / `bound_and_collapsing` gates,
  - added `DomainEvolutionMode` (`TetpmDirect` default vs `Rza2` reference ODE) and CLI flag `--evolution direct|rza2`, verified with `hybrid::tests::test_tetpm_direct_*`.
- [x] **2.3 Phase-1 $\to$ Phase-2 (`z_switch`) volume and invariant continuity in `TetpmDirect` mode**:
  - **Issue**: in `Phase1_AnalyticRZA`, `DomainTracker::new` initializes all subdomains at $z_{\mathrm{start}} = 50$ ($a_{\mathrm{init}}$) with uniform `a_sub[k] = a_init` and unperturbed grid weights `w_lag = cell_count / N_total` ($z = \infty$), so the 1D Phase-1 ODE only accumulates differential volume growth $\propto (a - a_{\mathrm{init}})/a_{\mathrm{init}}$. At Step 1 of `Phase2_TetPM_APSD` (`TetpmDirect`), `integrate_subdomain_states` switches to direct Gauss–Stokes boundary integration `LagrangianBoundaryMesh::evaluate_basins`, which measures total displacement $\mathbf{\Psi}(t) = \mathbf{x}(t) - \mathbf{q}_{\mathrm{Lag}}$ from $z = \infty$ (including the initial Zel'dovich displacement $\mathbf{\Psi}(a_{\mathrm{init}})$ already applied to `sheet` at $z_{\mathrm{start}} = 50$). This causes a small step discontinuity at $t_{\mathrm{switch}}$ in $f_{\mathcal{V}}$, $\Omega_m^{\mathcal{D}}$, $\Omega_{\mathcal{R}}^{\mathcal{D}}$, and $q^{\mathcal{D}}$ (e.g. $\Delta f_{\mathcal{V}} \approx +2\text{--}4.6\text{ pp}$, $\Delta \Omega_{\mathcal{R}}^{\mathcal{D}} \approx +0.01\text{--}0.028$).
  - **Fix (`v0.9.2` / `v0.9.3`)**: evaluate Phase-1 analytic samples directly via `boundary_mesh.evaluate_basins_tetpm` on the analytically advanced Zel'dovich sheet so that $a_{\mathcal{D}}(t)$, $f_{\mathcal{V}}(t)$, $\Omega_i^{\mathcal{D}}(t)$, and $q^{\mathcal{D}}(t)$ are $C^1$-continuous across $z_{\mathrm{switch}}$ (`v0.9.2`), and enforce exact uniform Lagrangian cell mass accounting (`a_const_lag`, `gm_const_lag`, and `rho_ratio = V_lag / V_k`) in `TetpmDirect` (`v0.9.3`) so `(1 - I_i)` is not double-counted alongside $V_k(a_{\mathrm{init}})/V_{\mathrm{lag},k}$ and $\Omega_m^{\mathcal{D}} + \Omega_{\mathcal{R}}^{\mathcal{D}} + \Omega_Q^{\mathcal{D}} = 1$ closes to machine precision before re-running the production suites.

---

## Stage 3 (P2): Closed-Loop Buchert Cosmology in `TetPM` (`ClosedLoopBuchert` & `Backreaction`)

`run_hybrid_simulation_with_snapshots` previously hardcoded `CosmologyMode::EdS`; `--cosmology` now exposes `ClosedLoopBuchert` and `Backreaction` with synchronized midpoint stepping, signed flux accounting, and predictor–corrector domain closure.

- [x] **3.1 Configurable background cosmology mode in `hybrid`**: removed hardcoded `CosmologyMode::EdS`, added `cosmology_mode: CosmologyMode` to `HybridSnapConfig` (also wired into `tetpm` and `box_hubble_inv_gyr`), and exposed `--cosmology eds|closed-loop-buchert|backreaction`.
- [x] **3.2 Audit `q_a2_integral` and Poisson consistency after shell-crossing**:
  - added division-free polynomial cofactor fluxes `eval_tetrahedron_fluxes` (and refactored `eval_tetrahedron`) in `kuhn.rs` to eliminate $O(1/\det^2)$ and $O(1/\det^3)$ catastrophic cancellation near caustic folds (`test_cofactor_invariants_match_linear_velocity_gradient`, `test_caustic_fluxes_remain_accurate_near_and_at_zero_det`), and removed residual `vol.abs()` usage from production paths in `sheet.rs` (`compute_domain_quantities`) and `snapshot.rs` (`compute_snapshot_invariant_fields`),
  - added `TorusStokesAudit` / `audit_torus_stokes` in `integrator.rs`, confirming that signed fluxes obey exact $Q_{T^3}^{\mathrm{signed}} \equiv 0$ and $\sum V_T = L^3$ both before and after shell crossing, whereas `vol.abs()` inflates folded volume and creates an artificial multi-stream residual once `inverted_tets > 0` (`test_torus_stokes_exact_before_and_signed_after_shell_crossing`),
  - synchronized `TetPmSimulation::step` using 2nd-order midpoint $(a_{\mathcal{D}}, t_{\mathrm{cosmic}})$ stepping with extrapolated `q_a2_integral` at `a_mid` (`q_feedback_gyr2` / `q_prev`), wired `omega_m` into `hubble_at`/`hubble_inv_gyr` and `om_m`, fed signed `q_signed_gyr2` after the second half-kick, delegated `box_hubble_inv_gyr` to `hubble_inv_gyr`, and verified synchronized Hamiltonian identities and linear EdS plane-wave growth coupling with `poisson.rs` `source_scale` (`test_hamiltonian_and_poisson_source_scale_consistency`).
- [x] **3.3 Partition-sourced global Buchert backreaction (`--cosmology backreaction`)**:
  - added `CosmologyMode::Backreaction` in `integrator.rs` with predictor–corrector domain `preview_backreaction_q_from_prepared`, trapezoidal `refine_backreaction_step` (`q_feedback_gyr2`, `q_a2_integral`), and synchronized `commit_tracker_step` using the converged `h_sync` so $H_{\mathrm{box}}$ and $Q_{\mathrm{fb}}$ remain $C^0$-smooth without half-step lag spikes,
  - added `--backreaction-source <twd|cld:D>` and `--backreaction-estimator <total|biscale>` in `hybrid.rs` and `main.rs`, defaulting to active-source-only partition tracking unless explicit `--domains` are requested (`resolve_active_partitions`), with full HDF5 snapshot persistence (`snapshot.rs`, including all per-subdomain `SubdomainRaychaudhuri` `sub_*` state vectors) and end-to-end tests (`box128_n64`, `test_ic_64`).
- [x] **3.4 Automatic shell-crossing handover detection (`--z-switch auto`)**:
  - added `PhaseSpaceSheet::predict_analytic_shell_crossing` (`AnalyticCausticEstimate`) in `sheet.rs` solving the exact normalized cubic Jacobian `det(I + g * dPsi/dq) = 0` across all `6 * N^3` Kuhn tetrahedra to locate the earliest analytic Zel'dovich caustic (`first_caustic_a`, `first_caustic_z`) and select a pre-caustic handover `a_switch = 0.70 * a_caustic` (safely clamped to `(a_start * 1.02, 0.50]`),
  - added `ZSwitchSpec` (`Auto` default | `Manual(f64)`) in `hybrid.rs` and `main.rs` so `--z-switch auto` is the default while manual `--z-switch <Z>` overrides remain supported (`test_predict_analytic_shell_crossing_*`, `test_z_switch_auto_and_validation`).

---

## Stage 4 (P3): Physical Virialisation from 3D Velocity Dispersion Tensor $\Pi_{ij}$, Potential $\phi$, and Memory Scaling

Heuristic virial boosts (clamped `boost` in `[1.0, 1.15]` and rigid `DELTA_VIRIAL_EDS` gating) have been replaced during Phase 2 `TetpmDirect` runs by live scalar virial energy balance and 3D velocity-dispersion tensor anisotropy measured from the evolving `TetPM` N-body state, alongside low-RAM parallel deposition and snapshot streaming.

- [x] **4.1 Scalar virial energy balance $2K/|W|$ from `TetPM`**: added `PoissonSolver3D::interpolate_scalar_at` (`poisson.rs`), `evaluate_basins_tetpm_with_virial` (`boundary.rs`), and Clausius energy balance ($K_k$, $W_k$, $2K_k/|W_k|$, `phi_well_depth`) per domain using cell-scale PM `sim.last_phi_grid` and `sim.forces` (`bound_and_collapsing` gate combining `virial_ratio_2k_w`, overdensity, and `folded_area_frac`), replacing clamped heuristic boosts and rigid overdensity-only gating (`test_virial_energy_balance_with_poisson_potential`, `src_virial_domains` / `src_mean_virial_2k_w` audit columns). *(Note: PM force/potential fields are resolved at mesh cell scale $\Delta x = L_{\mathrm{box}}/N$; sub-cell force softening and multi-stream inner structure remain subject to Stage 6 refinements.)*
- [x] **4.2 Full 3D velocity-dispersion tensor $\Pi_{ij}$**: accumulated the symmetric 3D peculiar velocity covariance tensor `pi_tensor` and normalised deviatoric triaxial anisotropy `pi_aniso` ($\beta_{\mathrm{aniso}} \in [0, 1]$, with tiny-basin face-vertex fallback for 1-cell TWD basins) and coupled $f_{\mathrm{iso}} = 1 - \beta_{\mathrm{aniso}}^2/3$ into post-collapse equilibrium radius $a_{\mathrm{vir}}$ and $Q_k^{\mathrm{eff}}$ (`test_pi_tensor_and_anisotropy_regimes`, `test_stage4_live_virial_and_anisotropic_pi_tensor`).
- [x] **4.3 Dimensionless phase-space APSD metric & low-RAM $N=256^3$ execution**: normalized velocity edge differences in `apsd.rs` (`find_longest_phase_space_edge`, `refine_tetrahedron_adaptive`) by global RMS velocity variance $\sigma_{v,0}^2$ so phase-space refinement is box-unit and epoch-consistent (`test_phase_space_metric_dimensionless_velocity_invariance`), eliminated per-thread $O(N^3)$ fold-reduce allocations in `deposit.rs` via shared lock-free `AtomicU64` deposition (`atomic_add_f64`), and split HDF5 Eulerian field writes in `snapshot.rs` (`compute_snapshot_invariant_fields` vs `compute_snapshot_eulerian_velocity`) to avoid memory spikes/staircases at $N=256^3$.

---

## Stage 5 (P5): Multi-Directional Sachs Optical Ray-Tracing on the `TetPM` Lightcone

`src/observables.rs` currently computes cosmological observables using 1D domain-averaged metrics and Friedmannian-clock (FI) dressing.

- [ ] **5.1 Null geodesic integration over 3D Phase-2 `TetPM` fields**: integrate Sachs focusing equations ($\theta_{\mathrm{opt}}$, Weyl shear $\sigma_{\mathrm{opt}}$ from the 3D gravitational potential Hessian) together with full Sachs–Wolfe, ISW, and peculiar-velocity Doppler redshifts across periodic $T^3$ snapshots (with analytic Phase-1 continuation).
- [ ] **5.2 Directional scatter statistics**: compute mean and angular dispersion ($\pm 1\sigma$ over sky directions $\hat{\mathbf{n}}$) for $d_L(z, \hat{\mathbf{n}})$, $\mu(z, \hat{\mathbf{n}})$, and $H_{\parallel/\perp}(z, \hat{\mathbf{n}})$ for direct comparison against Pantheon+ SNe Ia and DESI DR2 BAO datasets.

---

## Stage 6 (P6): `TetPM` Adjoint Force Coupling, Persistent 2nd-Order `APSD`, and Multi-Stream Velocity Projection

Architectural upgrades identified during the `v0.9.0` numerical audit against `Hahn, Abel & Kaehler (2013)` (`HAK13`), `Hahn & Angulo (2016)` (`HA16` / `ColDICE`), and `Hahn, Angulo & Abel (2015)` (`arXiv:1404.2280v2`):

- [ ] **6.1 Adjoint PM force interpolation ($\mathcal{I} = \mathcal{D}^T$)**: replace mixed tetrahedral-quadrature mass deposition + vertex CIC/TSC force lookup (`deposit.rs` / `integrator.rs`) with an exact adjoint interpolation operator matching the tetrahedral simplex quadrature weights (`Angulo & Hahn 2022 §5.1.2`), eliminating artificial self-force and securing exact total momentum conservation.
- [ ] **6.2 Persistent 2nd-order `APSD` with advected edge tracers**: replace per-step stateless linear subdivision of Kuhn tetrahedra (`apsd.rs`) with persistent curved 2nd-order tetrahedral elements tracked via advected edge-midpoint tracers (`ColDICE` / `HA16 §2–3`) to capture curved phase-space caustics accurately and eliminate linear-subdivision mass leakage.
- [ ] **6.3 Multi-stream sheet-projected Eulerian velocity moments (`arXiv:1404.2280v2 Eqs. 7–11`)**: add mass-weighted sheet-projected Eulerian velocity/momentum density moments in `snapshot.rs` alongside raw vertex averages, enabling exact Helmholtz decomposition into divergence $\theta = \nabla\cdot\mathbf{v}$ and vorticity $\boldsymbol{\omega} = \nabla\times\mathbf{v}$ inside multi-stream regions.

---

## Stage 7 (P7): Literature Validation Benchmarks & Quantitative Test Suite (`benchmarks.rs`)

Strengthen `src/benchmarks.rs` and regression tests against canonical literature tests (`HAK13`, `HA16` / `ColDICE`, `HAA15` `arXiv:1404.2280v2`):

- [ ] **7.1 Fix `bench_stokes` and add independent global Hamiltonian checks**: replace the current zero-velocity constant-$\dot{a}$ stub in `bench_stokes` with genuine nonzero peculiar shear/expansion fields verifying exact Gauss–Stokes $(I, II, III, Q_{\mathcal{D}})$ convergence with grid refinement, plus an independent $H_{\mathrm{box}}^2$ / $Q_{\mathcal{D}} = 2\,\langle\mathcal{R}\rangle + \dots$ Buchert Hamiltonian residual monitor.
- [ ] **7.2 Oblique & axial EdS Zel'dovich plane-wave test (`HAK13 §3.2–3.3`, `HA16 §4.1`)**: verify pre-shell-crossing linear growth accuracy, first caustic timing, post-collapse phase-space spiral structure, and asymptotic pancake thickness convergence across `CIC-PM`, `TetPM`, and `TetPM+APSD`.
- [ ] **7.3 Total momentum conservation & Layzer–Irvine cosmic energy balance (`ColDICE §5.3`, App. F.4)**: verify center-of-mass peculiar momentum drift $|\sum \mathbf{p}_i| \to 0$ (validating Task 6.1) and cumulative Layzer–Irvine cosmic energy invariant conservation $\frac{d}{dt}(a^2 K_{\mathrm{pec}} + a^2 U_{\mathrm{pec}})$ in deep nonlinear clustering.
- [ ] **7.4 2D / quasi-1D Valinia wave & `CosmoBench` multi-mode comparison (`Valinia97`, `HAK13 §3.4`)**: quantify artificial pancake fragmentation, grid striation in voids, and filament convergence relative to standard $N$-body CIC.
- [ ] **7.5 Velocity divergence & vorticity power spectra (`HAA15`, `arXiv:1404.2280v2`)**: compute $P_{\delta\delta}(k)$, $P_{\theta\theta}(k)$, $P_{\theta\delta}(k)$, $P_{\omega\omega}(k)$, and scale-dependent velocity bias $b_v(k)$ from Stage 6.3 sheet-projected velocity fields and verify published scaling ($\omega \propto k^{5/2}$ at large scales and artifact-free divergence damping).

---

## Stage 8 (P8): Codebase Documentation, Physics Reference Manual, and Reproducibility Guide

Establish maintainable inline and standalone documentation for `phase-scalav` as the codebase scales toward optical ray-tracing and publication workflows:

- [ ] **8.1 Comprehensive `rustdoc` inline & module documentation**: document public and internal structs, functions, physical units (supercomoving `a^2 dx/dt` vs physical $\mathrm{Gyr}^{-1}$ / $\mathrm{km\,s^{-1}}$), and invariants across all modules in `src/` (`lib.rs`, `kuhn.rs`, `sheet.rs`, `deposit.rs`, `apsd.rs`, `poisson.rs`, `integrator.rs`, `boundary.rs`, `watershed.rs`, `rza.rs`, `hybrid.rs`, `snapshot.rs`, `observables.rs`, `benchmarks.rs`, `main.rs`), verified clean with `cargo doc --no-deps --document-private-items`.
- [ ] **8.2 Architecture, equation-to-code map, and CLI/HDF5 reference (`docs/`)**: write structured Markdown guides covering supercomoving equations, Buchert averaging & backreaction loop, RZA->TetPM handover, TWD/CLD boundary integration, virial gating, CLI flags, CSV output columns, and HDF5 snapshot/checkpoint schemas.

