//! Phase-space cosmology tools for the `phase-scalav` command-line application.
//!
//! The library follows material Kuhn simplices through a periodic 3-torus, computes
//! Lagrangian-domain and Buchert scalars, and couples them to TetPM gravity and cosmological
//! expansion. See `docs/theory-and-code-map.md` for the paper-to-code map and measure conventions.

pub mod deposit;
pub mod grafic;
pub mod inhomog;
pub mod integrator;
pub mod kuhn;
pub mod observables;
pub mod poisson;
pub mod sheet;
pub mod vqza_native;
pub mod watershed;
pub mod apsd;
pub mod benchmarks;
pub mod hybrid;
pub mod boundary;
pub mod curvature;
pub mod snapshot;
