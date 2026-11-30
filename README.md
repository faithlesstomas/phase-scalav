# phase-scalav

`phase-scalav` is a Rust research code for cosmological averaging and gravitational dynamics on a
Lagrangian phase-space sheet. It combines Kuhn tetrahedral geometry, Topological Watershed Domains
(TWD), RZA2 domain histories, and a symplectic tetrahedral particle-mesh (TetPM) solver. The code is
associated with the manuscript *Cosmological Backreaction vs Dark Energy* and provides analytic and
numerical benchmarks for parts of that model.

The simulation follows material labels through the evolving sheet. A TWD basin is therefore a set
of Lagrangian cells that is tracked through time; it is not a segmentation of a later Eulerian
density field. The implementation and equation mapping are described in
[docs/theory-and-code-map.md](docs/theory-and-code-map.md), with the distinction between material
and initial spatial measures detailed in [docs/domain-measures.md](docs/domain-measures.md).

## Scientific workflow

The manuscript's v0.9.8 campaign generated its cosmological runs with the `hybrid` command,
including Stage A; the `paper-suite` command is a separate analysis and benchmark pipeline. The
campaign script `run_full_agnostic_cmb_v098_campaign.py` generated MUSIC/GRAFIC initial conditions
before calling the Rust binary. Its TWD production runs use
`--cosmology backreaction --backreaction-source twd --evolution rza2`, with
`--twd-smooth-mpc 1.36` and `--twd-min-scale-mpc 2.0`. Reproducing a published trajectory also
requires the campaign's IC cosmology, MUSIC settings, seeds, box size, and resolution.

Before evolution, `hybrid` reads the GRAFIC/MUSIC velocity fields and, when present, displacement
fields to build the initial phase-space sheet and Kuhn mesh. If enabled, the TWD filter is used only
to determine basin topology; basin invariants and TetPM initial conditions come from the unsmoothed
sheet. The evolution then has two stages:

1. **Phase 1: analytic evolution.** RZA domain trackers advance from the initial scale factor to the
   selected handover redshift. `--z-switch auto` estimates the first Zel'dovich caustic and selects
   a pre-caustic handover; a numeric `--z-switch` sets it explicitly.
2. **Phase 2: TetPM evolution.** The material sheet advances with the symplectic TetPM solver.
   Domain histories use either `--evolution rza2` or the direct boundary-integral mode
   `--evolution direct`. With `--cosmology backreaction`, the selected TWD or CLD tracker supplies
   the backreaction to the global expansion update. Histories and Buchert audit data are written as
   CSV; optional HDF5 snapshots and restart checkpoints can also be enabled.

For the manuscript's production evolution route, use `hybrid --cosmology backreaction
--backreaction-source twd --evolution rza2 --twd-smooth-mpc 1.36 --twd-min-scale-mpc 2.0`.
The code defaults `--twd-smooth-mpc` to `0` (filter disabled), so specify the paper's value
explicitly. `--evolution direct` is a separate boundary-based comparison mode. In backreaction
mode, TWD is the default source; CLD trackers are added when requested with `--domains`.

### Volume measures

Watershed labels refer to material domains. The code keeps two weights separate:

- `w_lagrangian` is the fraction of equal-mass material cells and is used for evolutionary tracker
  weights, material mass, and Lagrangian domain scales.
- `w_spatial_initial` is the fraction of mapped spatial volume on the initial input slice and is
  used to recombine initial spatial averages and Stokes checks.

The initial mapped spatial volume is not a later Eulerian volume. During evolution, domain spatial
volumes are measured from the evolving boundary integrals. See
[docs/domain-measures.md](docs/domain-measures.md) for definitions and code data flow.

The two TWD scale options control different operations; neither is calculated from the other:

| Option | Role in the code | Relation to the manuscript |
| --- | --- | --- |
| `--twd-smooth-mpc R_G` | Applies the Gaussian window `exp(-k^2 R_G^2 / 2)` to a temporary initial-sheet copy. The resulting trace sets watershed gradient paths and basin boundaries. The unsmoothed input sheet still supplies the basin invariants and TetPM initial state. | This is the Gaussian topology filter of §3.2, Eq. (18). The paper's canonical value is `R_G = 1.36 Mpc`; it motivates this scale with the BBKS peak and Gunn–Gott virial-volume matching in Eq. (22). The Rust code takes `R_G` as input; it does not calculate the Eq. (22) calibration. The CLI default is `0`, so the filter is off unless requested. |
| `--twd-min-scale-mpc L_min` | Converts the physical scale to a Lagrangian cell-count threshold `N_min = round((L_min / dx)^3)`, where `dx = L_box/N`. After raw watershed labels are built, basins with fewer cells than this threshold are candidates for merging into the strongest adjacent **same-sign** basin across a saddle. | This is the paper's secondary `L_min^phys = 2.0 Mpc` saddle-cleanup floor in §3.2. It is not a Gaussian radius or a diameter test: the code uses the volume of a cube of side `L_min` as a material-cell-count threshold. It is not a guarantee that every final basin has a geometric extent of at least `L_min`; a sub-threshold basin can remain if no eligible same-sign neighbor is available. `--twd-min-cells`, when supplied, overrides this conversion. |

Thus `R_G` changes the trace before watershed segmentation, while `L_min` cleans up the segmentation
afterward. They are independent inputs but both can change the final basin partition and its
cosmological histories. The campaign holds `L_min = 2.0 Mpc` fixed while varying `R_G` in its
sensitivity stage.

## Build requirements

- Rust and Cargo with support for the Rust 2024 edition.
- Native libraries linked by the current build script: static `libinhomog`, GSL, GSL CBLAS,
  OpenMP, and serial HDF5.

The current [`build.rs`](build.rs) contains machine-specific Linux library search paths for
`libinhomog` and HDF5. A build on another machine may require adapting those paths and installing
the corresponding native libraries. The C/Rust interface for the legacy `libinhomog` solver is in
[`src/inhomog.rs`](src/inhomog.rs).

Build and run the test suite from the repository root:

```sh
cargo build --release
cargo test
cargo doc --no-deps
```

If `cargo-llvm-cov` is installed, line and function coverage can be measured with:

```sh
cargo llvm-cov --all-targets --summary-only
```

## Initial conditions

The `hybrid` and related GRAFIC commands take an initial-conditions directory containing cubic,
Fortran-unformatted GRAFIC files:

```text
ic_velcx  ic_velcy  ic_velcz
ic_poscx  ic_poscy  ic_poscz   # optional displacement fields
```

All three velocity files must be present and have matching cubic dimensions and headers. The
three displacement files are used when all are present; otherwise the code reconstructs the
displacement from the velocities using its linear Zel'dovich conversion. The loader and format
handling are implemented in [`src/grafic.rs`](src/grafic.rs) and
[`src/sheet.rs`](src/sheet.rs).

## Run a hybrid simulation

```sh
cargo run --release -- hybrid \
  /path/to/grafic_ic \
  /path/to/output \
  run_tag \
  --z-switch auto \
  --steps 0 \
  --twd-min-scale-mpc 2 \
  --twd-smooth-mpc 1.36 \
  --cosmology backreaction \
  --backreaction-source twd \
  --backreaction-estimator total \
  --evolution rza2
```

`--steps 0` advances toward the present epoch automatically, subject to the solver's maximum-step
limit. Use a positive step count for a bounded run. Optional CLD partitions must divide the input
grid resolution; for example, `--domains 8,16` requests those cubic partitions alongside TWD when
TWD is the backreaction source.

Useful output controls include:

- `--twd-smooth-mpc R`: Gaussian smoothing scale for topology only; zero disables filtering.
- `--twd-min-scale-mpc L`: physical cube-equivalent scale in Mpc used to set the TWD
  same-sign persistence-merging threshold; it does not impose a minimum basin diameter.
- `--save-interval N`: write a restart checkpoint every `N` steps; zero disables checkpoints.
- `--z-snap Z1,Z2,...`: write full analysis snapshots at selected redshifts.
- `--z-snap-interval N`: write snapshots every `N` steps; zero disables interval snapshots.
- `--restart FILE.h5`: resume from a compatible checkpoint or snapshot.
- `--enable-apsd` / `--no-apsd`: enable or disable adaptive phase-space tetrahedron refinement.

Run `cargo run --release -- hybrid --help` for the complete option list and defaults.

The hybrid run writes a primary `{tag}_hybrid_history.csv`, tracker histories such as
`{tag}_twd_hybrid_history.csv` and `{tag}_cld_d{D}_hybrid_history.csv`, and
`{tag}_box_buchert_audit.csv`. When both TWD and CLD histories are available it also writes
`{tag}_twd_vs_cld_comparison.csv`. HDF5 files are created only when snapshot/checkpoint options
request them.

## Other commands

List all commands and their arguments with:

```sh
cargo run --release -- --help
```

The CLI includes:

- `hybrid`: analytic-domain to TetPM simulation with TWD and optional CLD tracking.
- `tetpm`: standalone TetPM evolution.
- `watershed` / `watershed-biscale`: TWD and morphological partition analyses.
- `paper-suite`: publication analysis pipeline for supplied inputs.
- `bench-all` and `bench-zeldovich`, `bench-tophat`, `bench-stokes`, `bench-rza2`,
  `bench-wb2010`, `bench-momentum`: benchmark and verification runs.
- `test-stokes`, `test-vir128`, `test-vqza-mock`, `grafic`, `compare-dtfe-kuhn`, and `compare-log`:
  focused diagnostics and comparisons.

Some commands require external simulation inputs, RAMSES logs, or compiled legacy libraries;
their required arguments are shown by the corresponding `--help` output.

## Tests and scientific validation

The unit tests check selected mathematical identities and numerical properties, including mass
conservation, analytical Poisson and shell-crossing cases, Gauss–Stokes closure, Hamiltonian
consistency, RZA2/Buchert relations, virialization, watershed stability, and snapshot/restart
behavior. They cover controlled cases; passing them does not by itself reproduce the manuscript's
production-resolution campaign, external CAMB/MUSIC initial-condition preparation, or observational
analysis. See the validation scope and known numerical approximations in
[docs/theory-and-code-map.md](docs/theory-and-code-map.md).

The scalar averaged light-cone implementation in `src/observables.rs` is not a ray-by-ray
geodesic solver through the evolving three-dimensional potential. CAMB parameter inference and
MUSIC/GRAFIC initial-condition generation are upstream workflows outside this Rust program.

## Source map

| Area | Main files |
| --- | --- |
| CLI and run orchestration | [`src/main.rs`](src/main.rs), [`src/hybrid.rs`](src/hybrid.rs) |
| GRAFIC input and phase-space sheet | [`src/grafic.rs`](src/grafic.rs), [`src/sheet.rs`](src/sheet.rs) |
| TWD, basin measures, and Kuhn geometry | [`src/watershed.rs`](src/watershed.rs), [`src/kuhn.rs`](src/kuhn.rs) |
| Boundary integrals and domain tracking | [`src/boundary.rs`](src/boundary.rs), [`src/hybrid.rs`](src/hybrid.rs) |
| RZA2/VQZA and observables | [`src/vqza_native.rs`](src/vqza_native.rs), [`src/observables.rs`](src/observables.rs) |
| TetPM deposition, Poisson solve, and integration | [`src/deposit.rs`](src/deposit.rs), [`src/poisson.rs`](src/poisson.rs), [`src/integrator.rs`](src/integrator.rs) |
| Snapshots and restart | [`src/snapshot.rs`](src/snapshot.rs) |
| Analytic and numerical benchmarks | [`src/benchmarks.rs`](src/benchmarks.rs), [`benchmarks/`](benchmarks/) |
| Theory and implementation notes | [`docs/`](docs/) |
