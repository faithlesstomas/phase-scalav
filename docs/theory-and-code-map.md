# Theory and code map

This guide connects `phase-scalav` to *Cosmological Backreaction vs Dark Energy* (the attached
QD_vs_DE manuscript, version identifying `phase-scalav v0.9.8`). It summarizes the scientific
model, the code path for the paper's production mode, and the points where the numerical
implementation is an approximation or a separate mode. The source locations below are relative
to the repository root.

## The model the code represents

The simulation carries a six-dimensional phase-space sheet indexed by material coordinates
`q`: each Lagrangian grid point has a mapped position `x(q,t)` and velocity `v(q,t)`. In the
continuum picture the grid points are labels for matter, not fixed Eulerian locations. The
initial GRAFIC loader maps those labels to `x = q + psi(q)`; therefore the mapped spatial volume
on the input slice can differ slightly from the undeformed reference volume, even before the
later TetPM evolution starts. During evolution the Kuhn connectivity follows the same material
sheet through folds and multiple streams.

That distinction matters for watershed basins. TWD assigns each Lagrangian cell to a topological
basin, so its membership describes a material domain. The code also measures the mapped spatial
volume of that domain on the initial input slice. This quantity is neither the conserved material
mass nor the domain's later Eulerian volume. See [the measure definitions](domain-measures.md).

## Main paper equations and implementation

| Paper | Meaning | Implementation | Assessment |
| --- | --- | --- | --- |
| §§2.1, 3.1; App. B | Buchert volume averaging, Hamiltonian/Raychaudhuri scalars, and exact signed Stokes closure on periodic `T^3` | `src/integrator.rs`, `src/kuhn.rs`, `src/boundary.rs` | Signed cofactor fluxes preserve orientation through shell crossing. The global audit also reports an unsigned `|V_T|` diagnostic to expose folded-volume inflation; that diagnostic is not used as the post-caustic Stokes measure. |
| §2.2 | RZA2 kinematics from the first three deformation invariants and their polynomial invariants `Gamma_1..3` | `src/vqza_native.rs`, `src/hybrid.rs::DomainTracker::new` | Initial domain evolution follows the paper's RZA2 construction. Pure RZA2 is a single-stream approximation; the code filters its caustic singularity and switches collapsing domains to a phenomenological virial closure. |
| §3.2, Eq. (18) | Gaussian filter defines topology only; unsmoothed sheet supplies the dynamics and basin invariants | `src/watershed.rs::smooth_sheet_gaussian`, `compute_watershed_partition_rg_topology_raw_invariants` | The separation is explicit. A temporary smoothed copy creates the topology trace; the original sheet supplies cell invariants, velocity dispersion, TetPM initial conditions, and basin averages. |
| §3.2 | 26-neighbor gradient-flow watersheds, sign-preserving persistence cleanup, `L_min^phys = 2 Mpc`, and mass-conserving partition | `src/watershed.rs::compute_watershed_partition_from_trace_and_cells`, `twd_min_cells_from_physical_scale` | `R_G` filters the topology trace before segmentation; `L_min` is an independent post-segmentation cleanup floor. The code maps it to `N_min = round((L_min/dx)^3)` material cells and merges sub-threshold basins with the strongest adjacent same-sign basin when one is available. It is a cube-equivalent cell-count criterion, not a minimum diameter guarantee. Every material cell remains assigned. The default 2 Mpc threshold matches the manuscript and campaign script. |
| §3.2, Fig. 1 | Material basin spectrum with `L_eff,k = L_box w_k^(1/3)` | `src/watershed.rs`, `src/main.rs` | The reported Lagrangian scale is derived from the equal-mass cell fraction. It is kept separate from the cube root of the mapped initial spatial volume. |
| §3.3, Eq. (19) | Live virial radius from turnaround, measured `q_vir = clip(2K/|W|, 0.25, 2)`, and anisotropy factor `f_iso = clip(1 - beta_aniso^2/3, 2/3, 1)` | `src/hybrid.rs::prepare_virial_and_triggers`, `live_virial_scale_from_eq19` | The live relation is `a_vir = 0.5 a_turn (0.5 + 0.5 q_vir) f_iso`. This audit found that the prior code multiplied the isolated-collapse fallback radius instead of `0.5 a_turn`; that was corrected and covered by a regression test. The additional `a_vir_safe` clamp is a numerical guard around the paper's relation. |
| §3.3, Eq. (20) | Smooth RZA2-to-virial transition with dispersion support and relaxation damping | `src/hybrid.rs::evolve_subdomain_ode` | The code uses the stated cubic Hermite smoothstep and the three terms in the paper's Raychaudhuri equation. The integration method is adaptive RKF45. |
| §3.3, Eq. (21) | Recombine domain volumes, expansion rates, and kinematical backreaction | `src/hybrid.rs::aggregate_bob26_domains` | It forms `a_D^3 = sum w_k a_k^3`, derives the evolving volume weights `lambda_k`, and adds the expansion-rate variance term to `Q_D`. |
| §3.3; App. A | Closed-loop cosmology drives the TetPM step and Poisson coupling | `src/integrator.rs`, `src/hybrid.rs` | `--cosmology backreaction` feeds the selected domain `Q_D` into the background update. `--backreaction-source twd` uses the TWD material partition. |
| §3.4 | Agnostic CMB/CAMB initialization | external campaign scripts and data preparation | This is an upstream input-generation workflow, not a Rust implementation. The Rust code ingests GRAFIC/MUSIC arrays; it does not reproduce CAMB, MUSIC, or the parameter inference described in this section. |
| §3.3 and light-cone analysis | Distances and dressed observables | `src/observables.rs` | The code integrates scalar averaged light-cone ODEs and wall-clock dressing. It is not a ray-by-ray geodesic solver through the simulated 3D potential. |

## The paper's production evolution path

The campaign command selects `hybrid`, `--cosmology backreaction`, `--backreaction-source twd`,
and `--evolution rza2`. Its stages are:

1. Read the GRAFIC/MUSIC phase-space input in `src/grafic.rs` and `src/sheet.rs`; use the input
   displacement to place the initial material sheet.
2. Build the TWD partition from the filtered trace, but compute the basin's initial invariants
   and dispersion from the unsmoothed sheet. `w_lagrangian = cell_count/N^3` is passed to the
   material-domain tracker.
3. Integrate the subdomain RZA2/virial histories to the selected handover scale. The partition
   produces the pre-handover domain history used to initialize the backreaction integral.
4. Hand the six-dimensional sheet to the symplectic Kick-Drift-Kick TetPM solver. The watershed
   tracker continues using its RZA2 domain ODE, while live boundary measurements from TetPM
   supply the 3D Clausius ratio, dispersion tensor, and virial inputs for the active TWD source.
5. Recombine the domain states with the volume weights of Eq. (21), feed `Q_D` into the box
   expansion and Poisson source, and write histories/snapshots.

`--evolution direct` is a second implementation mode: after handover it obtains each subdomain's
kinematics directly from the evolving Lagrangian boundary integrals. It is useful as a numerical
comparison and must not be described as the production `rza2` path. Both modes evolve the same
underlying TetPM phase-space sheet; the option changes how domain-scale histories are obtained.

## Volume and sign conventions

`CellQuantities.volume` and `WatershedBasin.volume` are sums of absolute Kuhn-tetrahedron volumes
on the initial mapped input slice. `WatershedBasin.w_spatial_initial` normalizes this measure and
is used only to recombine the initial-slice spatial averages and Stokes checks. `w_lagrangian` is
the fraction of equal-mass material cells and is used for material mass, basin scales, tracker
weights, and domain-volume recombination. The later time-dependent spatial volume is obtained from
the evolving boundary fluxes (`BasinBoundaryState` in `src/boundary.rs`), not from this initial
`volume` field. Consequently, a `volume / total_volume` fraction in the watershed is an initial
mapped spatial fraction, not an evolved Eulerian basin fraction. In the un-folded initial torus it
should sum to the box volume up to numerical error.

Topology sign and morphology sign are also distinct. The watershed membership follows the sign
of the topology trace (`I_R_G` when filtering is enabled), and the steepest-flow and cleanup steps
preserve that sign. `WatershedBasin.is_void`, however, records whether the *unsmoothed initial
spatially averaged* `<I>_k` is positive. The tracker uses the raw basin invariant to distinguish
expanding and collapsing domains. Documentation and output consumers should not interpret
`is_void` as a stored per-cell `I_R_G` label.

## Numerical scope and caveats

- The manuscript's RZA2 formula is exact only before a caustic. `eval_rza2_q_d_caustic_filtered`
  suppresses the pole at/after a predicted caustic; this is a regularization, not a derivation of
  exact multistream RZA2. Collapsing domains then use the paper's dispersion-supported virial
  closure, with the live 3D observables when available.
- A basin's labels are material labels, but its initial invariants are spatial averages on the
  mapped initial slice, as in the manuscript's unsmoothed Kuhn–Stokes evaluation. The manuscript
  notes that evaluating initial data on the displaced `z = 50` simplices omits quadratic density
  corrections of order `<II>` (about `3e-4` for its inputs); the code uses that same displaced
  simplex convention. Evolution uses the conserved equal-mass material weight. The two measures
  are intentionally not interchangeable.
- `TetpmDirect` measures expansion from the evolving boundary and is an additional code mode.
  Results from that mode and the paper's `rza2` domain route need not coincide at finite resolution.
- The live virial-radius relation now follows Eq. (19), but the solver imposes explicit lower and
  upper safeguards through `a_vir_safe`; when a safeguard activates, the integrated radius is
  numerically bounded rather than equal to the un-clamped formula.
- The paper's CMB likelihood/campaign results depend on external scripts, input products, and
  run settings. Passing Rust unit tests validates code invariants and interfaces; it does not
  reproduce the publication's full 57-run campaign or observational fit.

## Code map

| Responsibility | Files |
| --- | --- |
| CLI, mode selection, campaign orchestration | `src/main.rs`, `src/hybrid.rs` |
| GRAFIC/MUSIC ingestion and material phase-space sheet | `src/grafic.rs`, `src/sheet.rs` |
| Kuhn tetrahedra, invariants, and signed cofactors | `src/kuhn.rs`, `src/watershed.rs`, `src/boundary.rs` |
| TWD topology, cell measures, and basin catalog | `src/watershed.rs` |
| APSD refinement and continuous TetPM deposition | `src/apsd.rs`, `src/deposit.rs` |
| FFT Poisson solve and symplectic dynamics | `src/poisson.rs`, `src/integrator.rs` |
| RZA2, virial closure, and domain averaging | `src/vqza_native.rs`, `src/hybrid.rs` |
| HDF5 output, restart, and snapshots | `src/snapshot.rs` |
| Light-cone quantities | `src/observables.rs` |
| Legacy C library interface | `src/inhomog.rs` |
| Analytic/unit benchmarks | `src/benchmarks.rs`, module-local tests |

## Validation commands

Run the Rust unit and CLI tests (plus any Rust doctests) from the repository root with:

```sh
cargo test
```

Build the API documentation with:

```sh
cargo doc --no-deps
```

The tests cover local mathematical identities, phase-space conservation properties, command-line
parsing, snapshot/restart behavior, boundary/Stokes calculations, and analytic benchmarks. They
do not replace a production-resolution campaign run or an independent reproduction of external
CAMB/MUSIC inputs.

## Source in the publication

The correspondence above follows the manuscript's §§2.1–2.3, 3.1–3.4, Appendix A, and Appendix B.
Equation numbers in the table refer to that manuscript. The manuscript is the scientific source;
this guide records the code's implementation choices and the audit correction separately.
