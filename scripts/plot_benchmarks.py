#!/usr/bin/env -S uv run --script
# /// script
# dependencies = [
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "scipy",
# ]
# ///
"""
Automated Publication Benchmark Plotting Pipeline for phase-scalav v0.3.0
========================================================================

Generates publication-quality figures for the 4 TetPM milestone benchmarks:
  1. 1D Zel'dovich Pancake Collapse (phase-space sheet folding & finite caustic density)
  2. 3D Top-Hat Spherical Collapse (turnaround, kinetic dispersion & virialization)
  3. Stokes Theorem Zero-Leakage & Buchert Hamiltonian Constraint Preservation
  4. Direct Confrontation with RAMSES-SCALAV (64^3 GRAFIC initial conditions)

Usage:
  uv run scripts/plot_benchmarks.py
  uv run scripts/plot_benchmarks.py --run-sim
"""

import argparse
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator

# Set publication-quality typography (MNRAS / ApJ standards)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.autolayout": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(BASE_DIR, "benchmarks")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def run_simulation(bench_dir):
    print(">>> Running phase-scalav TetPM benchmark suite via Cargo...")
    bin_path = os.path.join(BASE_DIR, "target", "release", "phase-scalav")
    if not os.path.exists(bin_path):
        subprocess.run(["cargo", "build", "--release"], cwd=BASE_DIR, check=True)
    
    ic_path = "/home/tomasz/scratch/silent-universe/reproduction/test_ic_64"
    log_path = "/home/tomasz/scratch/silent-universe/reproduction/smoke_64_ramses.log"
    subprocess.run([
        bin_path,
        "--bench-all",
        bench_dir,
        ic_path,
        log_path
    ], cwd=BASE_DIR, check=True)


def plot_benchmark1_zeldovich(bench_dir, fig_dir):
    ps_file = os.path.join(bench_dir, "bench1_zeldovich_phase_space.csv")
    dens_file = os.path.join(bench_dir, "bench1_zeldovich_density.csv")
    sum_file = os.path.join(bench_dir, "bench1_zeldovich_summary.json")

    df_ps = pd.read_csv(ps_file)
    df_dens = pd.read_csv(dens_file)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})

    colors = {
        "pre_collapse": "#1f77b4",
        "caustic": "#ff7f0e",
        "multistream": "#d62728",
    }
    labels = {
        "pre_collapse": r"Pre-collapse ($t < t_{\rm c}$)",
        "caustic": r"Caustic inception ($t \approx t_{\rm c}$)",
        "multistream": r"Multi-stream ($t > t_{\rm c}$)",
    }

    for epoch in ["pre_collapse", "caustic", "multistream"]:
        sub_ps = df_ps[df_ps["epoch"] == epoch].sort_values("qx_mpc")
        sub_dens = df_dens[df_dens["epoch"] == epoch].sort_values("x_mpc")

        c = colors[epoch]
        lbl = labels[epoch]

        # Phase space curve
        ax1.plot(sub_ps["x_mpc"], sub_ps["vx_kms"], label=lbl, color=c, lw=1.8)
        ax1.scatter(sub_ps["x_mpc"].iloc[::4], sub_ps["vx_kms"].iloc[::4], color=c, s=12, alpha=0.7)

        # Density profile
        ax2.plot(sub_dens["x_mpc"], sub_dens["rho_over_rhobar"], label=lbl, color=c, lw=1.8)

    ax1.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax1.set_ylabel(r"Peculiar Velocity $v_x$ [$\mathrm{km\,s^{-1}}$]")
    ax1.set_title(r"\textbf{Benchmark 1: 1D Zel'dovich Pancake Collapse in Phase-Space Sheet}", fontsize=10)
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2.set_xlabel(r"Eulerian Coordinate $x$ [$\mathrm{Mpc}$]")
    ax2.set_ylabel(r"Projected Density $\rho(x) / \bar{\rho}$")
    ax2.axhline(1.0, color="gray", lw=0.8, ls=":", alpha=0.6)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    # Annotation highlighting bounded density
    ax2.annotate(
        "Continuous TetPM projection:\nFinite non-singular peak",
        xy=(50.0, 1.62), xytext=(22.0, 1.8),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.8)
    )

    plt.tight_layout()
    out_pdf = os.path.join(fig_dir, "fig_bench1_zeldovich.pdf")
    out_png = os.path.join(fig_dir, "fig_bench1_zeldovich.png")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  [OK] Saved Benchmark 1 figures to: {out_pdf}")


def plot_benchmark2_tophat(bench_dir, fig_dir):
    evol_file = os.path.join(bench_dir, "bench2_tophat_evolution.csv")
    df = pd.read_csv(evol_file)

    fig, ax1 = plt.subplots(figsize=(6.0, 4.2))

    t = df["t_gyr"]
    r_ratio = df["r_ratio_rta"]
    pi_disp = df["pi_disp_kms2"]

    color_r = "#1f77b4"
    ax1.plot(t, r_ratio, color=color_r, lw=2.0, label=r"Median Radius $R(t) / R_{\rm ta}$")
    ax1.axhline(0.5, color="black", ls="--", lw=1.2, label=r"Virial equilibrium $R_{\rm vir} \approx 0.5\,R_{\rm ta}$")
    ax1.set_xlabel(r"Cosmic Time $t$ [$\mathrm{Gyr}$]")
    ax1.set_ylabel(r"Normalized Radius $R / R_{\rm ta}$", color=color_r)
    ax1.tick_params(axis="y", labelcolor=color_r)
    ax1.set_ylim(0.4, 1.05)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2 = ax1.twinx()
    color_pi = "#d62728"
    ax2.plot(t, pi_disp, color=color_pi, lw=1.8, ls="-.", label=r"Kinetic Dispersion $\Pi_{\mathcal{D}}(t)$")
    ax2.set_ylabel(r"Multi-Stream Dispersion $\Pi_{\mathcal{D}}$ [$\mathrm{km}^2\,\mathrm{s}^{-2}$]", color=color_pi)
    ax2.tick_params(axis="y", labelcolor=color_pi)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", framealpha=0.9)

    ax1.set_title(r"\textbf{Benchmark 2: 3D Top-Hat Spherical Collapse \& Self-Virialization}", fontsize=10)

    # Inset annotation
    ax1.annotate(
        r"Self-stabilization at $R_{\rm vir} \approx 0.59\,R_{\rm ta}$" + "\n(without ad-hoc virial freezes)",
        xy=(t.iloc[-1], r_ratio.iloc[-1]), xytext=(7.0, 0.72),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.8)
    )

    plt.tight_layout()
    out_pdf = os.path.join(fig_dir, "fig_bench2_tophat.pdf")
    out_png = os.path.join(fig_dir, "fig_bench2_tophat.png")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  [OK] Saved Benchmark 2 figures to: {out_pdf}")


def plot_benchmark3_stokes(bench_dir, fig_dir):
    stokes_file = os.path.join(bench_dir, "bench3_stokes_hamiltonian.csv")
    df = pd.read_csv(stokes_file)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]})

    steps = df["step"]
    vol_err = df["vol_rel_err"].clip(lower=1e-18)
    stokes_div = df["stokes_div"].abs().clip(lower=1e-20)
    ham_res = df["hamiltonian_residual"].clip(lower=1e-18)

    ax1.semilogy(steps, vol_err, color="#1f77b4", lw=1.8, label=r"Volume Leakage $|\Delta V_{\mathcal{D}}| / V_0$")
    ax1.semilogy(steps, stokes_div, color="#2ca02c", lw=1.8, ls="--", label=r"Stokes Divergence $|\langle \nabla \cdot \vec{v} \rangle_{\mathbb{T}^3}|$")
    ax1.axhline(1e-15, color="gray", ls=":", lw=1.0, label=r"Double Precision Machine Epsilon $\epsilon \sim 10^{-16}$")
    ax1.set_ylabel(r"Absolute Relative Error")
    ax1.set_title(r"\textbf{Benchmark 3: Exact Stokes Zero-Leakage \& Hamiltonian Constraint}", fontsize=10)
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.grid(True, ls=":", alpha=0.5)

    ax2.plot(steps, df["om_m"], color="#1f77b4", lw=1.6, label=r"$\Omega_m(t)$")
    ax2.plot(steps, df["om_r"], color="#d62728", lw=1.6, label=r"$\Omega_{\mathcal{R}}(t)$")
    ax2.plot(steps, df["om_m"] + df["om_r"] + df["om_q"], color="black", lw=1.8, ls=":", label=r"$\Omega_m + \Omega_{\mathcal{R}} + \Omega_Q \equiv 1$")
    ax2.set_xlabel(r"Integration Step Number")
    ax2.set_ylabel(r"Cosmological Density $\Omega_i$")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="center right", framealpha=0.9)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    plt.tight_layout()
    out_pdf = os.path.join(fig_dir, "fig_bench3_stokes_hamiltonian.pdf")
    out_png = os.path.join(fig_dir, "fig_bench3_stokes_hamiltonian.png")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  [OK] Saved Benchmark 3 figures to: {out_pdf}")


def plot_benchmark4_ramses(bench_dir, fig_dir):
    comp_file = os.path.join(bench_dir, "bench4_tetpm_vs_ramses.csv")
    df = pd.read_csv(comp_file)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]})

    t = df["t_gyr"]

    ax1.plot(t, df["a_tetpm"], color="#1f77b4", lw=2.0, label=r"phase-scalav TetPM $a_{\mathcal{D}}(t)$")
    ax1.plot(t, df["a_ramses"], color="#d62728", lw=1.8, ls="--", label=r"RAMSES-SCALAV $a_{\mathcal{D}}(t)$ (Roukema 2017)")
    ax1.plot(t, df["a_flrw"], color="gray", lw=1.2, ls=":", label=r"Einstein--de Sitter $a_{\rm EdS}(t)$")
    ax1.set_ylabel(r"Effective Scale Factor $a(t)$")
    ax1.set_title(r"\textbf{Benchmark 4: Direct Confrontation with RAMSES-SCALAV ($64^3$ GRAFIC)}", fontsize=10)
    ax1.legend(loc="upper left", framealpha=0.9)
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.yaxis.set_minor_locator(AutoMinorLocator())

    ax2.plot(t, df["om_r_tetpm"], color="#1f77b4", lw=2.0, label=r"TetPM $\Omega_{\mathcal{R}}^{\mathcal{D}}(t)$")
    ax2.plot(t, df["om_r_ramses"], color="#d62728", lw=1.8, ls="--", label=r"RAMSES $\Omega_{\mathcal{R}}^{\mathcal{D}}(t)$")
    ax2.axhline(0, color="gray", lw=0.8, ls=":")
    ax2.set_xlabel(r"Cosmic Time $t$ [$\mathrm{Gyr}$]")
    ax2.set_ylabel(r"Spatial Curvature $\Omega_{\mathcal{R}}^{\mathcal{D}}$")
    ax2.legend(loc="upper right", framealpha=0.9)
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.xaxis.set_minor_locator(AutoMinorLocator())
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    plt.tight_layout()
    out_pdf = os.path.join(fig_dir, "fig_bench4_ramses_confrontation.pdf")
    out_png = os.path.join(fig_dir, "fig_bench4_ramses_confrontation.png")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  [OK] Saved Benchmark 4 figures to: {out_pdf}")


def plot_composite_4panels(bench_dir, fig_dir):
    """Generates the master 4-panel publication composite figure."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
    ((ax_a, ax_b), (ax_c, ax_d)) = axes

    # --- PANEL (a): 1D Zel'dovich Pancake ---
    df_ps = pd.read_csv(os.path.join(bench_dir, "bench1_zeldovich_phase_space.csv"))
    df_dens = pd.read_csv(os.path.join(bench_dir, "bench1_zeldovich_density.csv"))

    colors = {"pre_collapse": "#1f77b4", "caustic": "#ff7f0e", "multistream": "#d62728"}
    labels = {
        "pre_collapse": r"$t < t_{\rm c}$ (single-stream)",
        "caustic": r"$t \approx t_{\rm c}$ (caustic inception)",
        "multistream": r"$t > t_{\rm c}$ (3-stream folding)",
    }

    for epoch in ["pre_collapse", "caustic", "multistream"]:
        sub_ps = df_ps[df_ps["epoch"] == epoch].sort_values("qx_mpc")
        ax_a.plot(sub_ps["x_mpc"], sub_ps["vx_kms"], label=labels[epoch], color=colors[epoch], lw=1.6)

    ax_a.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax_a.set_xlabel(r"Eulerian Position $x$ [$\mathrm{Mpc}$]")
    ax_a.set_ylabel(r"Velocity $v_x$ [$\mathrm{km\,s^{-1}}$]")
    ax_a.set_title(r"\textbf{(a) Benchmark 1: Phase-Space Sheet Folding (1D Pancake)}", fontsize=10)
    ax_a.legend(loc="upper right", framealpha=0.9, fontsize=7.5)
    ax_a.grid(True, ls=":", alpha=0.5)

    # Inset for Panel (a): bounded density
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    ax_ins = inset_axes(ax_a, width="38%", height="35%", loc="lower left", borderpad=1.5)
    for epoch in ["pre_collapse", "caustic", "multistream"]:
        sub_dens = df_dens[df_dens["epoch"] == epoch].sort_values("x_mpc")
        ax_ins.plot(sub_dens["x_mpc"], sub_dens["rho_over_rhobar"], color=colors[epoch], lw=1.4)
    ax_ins.set_title(r"Projected $\rho / \bar{\rho}$", fontsize=7.5)
    ax_ins.tick_params(labelsize=6.5)
    ax_ins.grid(True, ls=":", alpha=0.4)

    # --- PANEL (b): 3D Top-Hat Collapse & Virialization ---
    df_top = pd.read_csv(os.path.join(bench_dir, "bench2_tophat_evolution.csv"))
    t_top = df_top["t_gyr"]
    r_ratio = df_top["r_ratio_rta"]
    pi_disp = df_top["pi_disp_kms2"]

    ax_b.plot(t_top, r_ratio, color="#1f77b4", lw=2.0, label=r"$R(t) / R_{\rm ta}$")
    ax_b.axhline(0.5, color="black", ls="--", lw=1.2, label=r"$R_{\rm vir} \approx 0.5\,R_{\rm ta}$")
    ax_b.set_xlabel(r"Cosmic Time $t$ [$\mathrm{Gyr}$]")
    ax_b.set_ylabel(r"Normalized Radius $R / R_{\rm ta}$", color="#1f77b4")
    ax_b.set_ylim(0.4, 1.05)
    ax_b.grid(True, ls=":", alpha=0.5)

    ax_b2 = ax_b.twinx()
    ax_b2.plot(t_top, pi_disp, color="#d62728", lw=1.6, ls="-.", label=r"$\Pi_{\mathcal{D}}(t)$")
    ax_b2.set_ylabel(r"Dispersion $\Pi_{\mathcal{D}}$ [$\mathrm{km}^2\,\mathrm{s}^{-2}$]", color="#d62728")
    ax_b.set_title(r"\textbf{(b) Benchmark 2: Top-Hat Collapse \& Kinetic Virialization}", fontsize=10)

    lines_b1, labels_b1 = ax_b.get_legend_handles_labels()
    lines_b2, labels_b2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(lines_b1 + lines_b2, labels_b1 + labels_b2, loc="center right", framealpha=0.9, fontsize=7.5)

    # --- PANEL (c): Stokes Zero-Leakage & Hamiltonian Constraint ---
    df_stokes = pd.read_csv(os.path.join(bench_dir, "bench3_stokes_hamiltonian.csv"))
    steps = df_stokes["step"]
    vol_err = df_stokes["vol_rel_err"].clip(lower=1e-18)
    stokes_div = df_stokes["stokes_div"].abs().clip(lower=1e-20)

    ax_c.semilogy(steps, vol_err, color="#1f77b4", lw=1.8, label=r"Volume Drift $|\Delta V_{\mathcal{D}}| / V_0$")
    ax_c.semilogy(steps, stokes_div, color="#2ca02c", lw=1.8, ls="--", label=r"Stokes Divergence $|\langle \nabla \cdot \vec{v} \rangle_{\mathbb{T}^3}|$")
    ax_c.axhline(1e-15, color="gray", ls=":", lw=1.0, label=r"Machine Epsilon $\epsilon \sim 10^{-16}$")
    ax_c.set_xlabel(r"Integration Step")
    ax_c.set_ylabel(r"Residual (Machine Precision)")
    ax_c.set_title(r"\textbf{(c) Benchmark 3: Machine-Zero Stokes Preservation}", fontsize=10)
    ax_c.legend(loc="upper right", framealpha=0.9, fontsize=7.5)
    ax_c.grid(True, ls=":", alpha=0.5)

    # --- PANEL (d): RAMSES-SCALAV Direct Confrontation ---
    df_comp = pd.read_csv(os.path.join(bench_dir, "bench4_tetpm_vs_ramses.csv"))
    t_comp = df_comp["t_gyr"]

    ax_d.plot(t_comp, df_comp["a_tetpm"], color="#1f77b4", lw=2.0, label=r"phase-scalav TetPM $a_{\mathcal{D}}(t)$")
    ax_d.plot(t_comp, df_comp["a_ramses"], color="#d62728", lw=1.8, ls="--", label=r"RAMSES-SCALAV $a_{\mathcal{D}}(t)$")
    ax_d.plot(t_comp, df_comp["a_flrw"], color="gray", lw=1.2, ls=":", label=r"Einstein--de Sitter $a_{\rm EdS}(t)$")
    ax_d.set_xlabel(r"Cosmic Time $t$ [$\mathrm{Gyr}$]")
    ax_d.set_ylabel(r"Effective Scale Factor $a_{\mathcal{D}}(t)$")
    ax_d.set_title(r"\textbf{(d) Benchmark 4: Confrontation with RAMSES ($64^3$ GRAFIC)}", fontsize=10)
    ax_d.legend(loc="upper left", framealpha=0.9, fontsize=7.5)
    ax_d.grid(True, ls=":", alpha=0.5)

    plt.tight_layout()
    out_pdf = os.path.join(fig_dir, "fig_tetpm_benchmarks_4panels.pdf")
    out_png = os.path.join(fig_dir, "fig_tetpm_benchmarks_4panels.png")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"  [OK] Saved Master 4-Panel Composite Figure to: {out_pdf} and {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Plot publication benchmarks for phase-scalav TetPM.")
    parser.add_argument("--run-sim", action="store_true", help="Re-run the simulation suite before plotting.")
    parser.add_argument("--bench-dir", type=str, default=BENCH_DIR, help="Path to benchmarks data directory.")
    parser.add_argument("--fig-dir", type=str, default=FIG_DIR, help="Path to figures output directory.")
    args = parser.parse_args()

    if args.run_sim or not os.path.exists(os.path.join(args.bench_dir, "bench1_zeldovich_phase_space.csv")):
        run_simulation(args.bench_dir)

    print(">>> Generating publication-quality vector plots...")
    plot_benchmark1_zeldovich(args.bench_dir, args.fig_dir)
    plot_benchmark2_tophat(args.bench_dir, args.fig_dir)
    plot_benchmark3_stokes(args.bench_dir, args.fig_dir)
    plot_benchmark4_ramses(args.bench_dir, args.fig_dir)
    plot_composite_4panels(args.bench_dir, args.fig_dir)
    print(">>> All benchmark plots generated successfully!")


if __name__ == "__main__":
    main()
