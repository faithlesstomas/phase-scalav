# Lagrangian basins and spatial-volume measures

This note documents the meanings and data flow of the watershed basin quantities in
`src/watershed.rs`, `src/boundary.rs`, `src/hybrid.rs`, and `src/vqza_native.rs`.

## What a watershed basin represents

The watershed assigns each index of the regular `N^3` Lagrangian grid to a basin. The labels
therefore identify **material domains**: the same assigned cells are followed as the phase-space
sheet evolves. They are not a segmentation of a later Eulerian density grid.

For TWD, the smoothed trace field is used to determine the topological boundaries. The basin
invariants and cell kinematics are then measured from the unsmoothed sheet. In production the
GRAFIC loader applies the initial displacement to the grid positions (`x = q + psi`), so the
initial spatial mesh can already differ slightly from the undeformed Lagrangian reference grid.
“Initial spatial volume” below means the mapped volume on that input/initial slice, before later
simulation evolution; it does not mean a future Eulerian volume.

## Two weights with different jobs

`WatershedBasin` carries two fractions. They are both normalized over the complete partition,
but they answer different questions.

| Field | Definition | Meaning and use |
| --- | --- | --- |
| `w_lagrangian` | `cell_count / N^3` | Conserved material mass/reference-volume fraction for equal-mass IC cells. Used by the domain boundary tracker and the VQZA/RZA2 evolution. |
| `w_spatial_initial` | `volume / total_initial_spatial_volume` | Fraction of the mapped spatial volume on the input slice. Used to recombine quantities that were averaged using that spatial volume, including the watershed Stokes checks. |

`volume` is the mapped initial spatial volume in comoving `Mpc^3`: the sum of absolute Kuhn-tetrahedron
volumes in the basin. The `I`, `II`, `III`, and velocity-dispersion averages stored in each basin
are weighted by these cell volumes. Consequently, recombining those basin averages into a box
spatial average requires `w_spatial_initial`, not the material mass fraction.

The Stokes totals in `WatershedPartition` use this same spatial measure:

```text
stokes_i_sum  = sum_A w_spatial_initial[A] * i_av[A]
stokes_ii_sum = sum_A w_spatial_initial[A] * ii_av[A]
```

In contrast, the evolutionary solver normalizes and uses `w_lagrangian`. For an equal-mass
Lagrangian grid this is exactly the number of material cells in the basin divided by `N^3`; it
does not depend on the mapped IC volume.

## Basin scales

- `l_eff_mpch` is the effective **Lagrangian** scale used for the basin distribution:
  `L_box * w_lagrangian^(1/3)`, expressed in the project's `Mpc/h_eff` reporting units.
- `l_spatial_initial_mpch` is the cube root of the mapped initial spatial volume, in the same
  reporting units.
- `r_eff_mpch` is the equal-volume sphere radius from that mapped initial spatial volume.

The native solver's `DomainInput.l_eff_mpc` expects physical `Mpc`; callers convert the stored
`l_eff_mpch` reporting value back by dividing by `H_EFF_REF`. The tracker independently derives
the equivalent Lagrangian scale from the normalized material weight and `L_box`.

## Data flow

1. `compute_watershed_partition_from_trace_and_cells` groups Lagrangian grid-cell indices using
   the topology trace and measures each group's mapped initial spatial volume and kinematics.
2. It stores `w_lagrangian = cell_count / N^3` for material evolution and
   `w_spatial_initial = volume / total_initial_spatial_volume` for spatial averages.
3. `LagrangianBoundaryMesh::from_watershed` passes the material weights to the evolving boundary
   tracker. The `hybrid` TWD path and the standalone `watershed` VQZA path use the same material
   weights and Lagrangian scale.
4. The basin CSV and paper-suite JSON report both fractions and label the two scale definitions
   separately, so downstream analysis can select the measure matching the reported quantity.

The standalone `watershed` solver's weights and characteristic scales therefore follow the
material-domain definition. Results from earlier runs that used mapped-volume fractions as
evolution weights are not directly comparable to runs using `w_lagrangian`.
