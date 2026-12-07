#!/usr/bin/env python3
"""
Compare phase-scalav (Benchmarks 11 & 12) against Silent Universe (simsilun)
and Einstein Toolkit (FLRWSolver / mescaline) outputs.

Usage:
    python3 scripts/compare_simsilun_etk.py \
        --bench11 benchmarks/bench11_simsilun_compare.csv \
        --bench12 benchmarks/bench12_etk_3dsin.csv \
        [--etk-csv path/to/mescaline_averages.csv] \
        [--simsilun-csv path/to/simsilun_output.csv] \
        [--plot out_compare.png]
"""

import argparse
import csv
from pathlib import Path


def read_csv_rows(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="Compare phase-scalav vs simsilun & Einstein Toolkit")
    parser.add_argument("--bench11", type=Path, help="Path to bench11_simsilun_compare.csv")
    parser.add_argument("--bench12", type=Path, help="Path to bench12_etk_3dsin.csv")
    parser.add_argument("--etk-csv", type=Path, default=None, help="Optional external ETK/mescaline CSV (cols: a_eff,om_m,om_r,om_q)")
    parser.add_argument("--simsilun-csv", type=Path, default=None, help="Optional external simsilun C-code CSV")
    parser.add_argument("--plot", type=Path, default=None, help="Optional output figure path (.png/.pdf)")
    args = parser.parse_args()

    if args.bench11 and args.bench11.exists():
        rows = read_csv_rows(args.bench11)
        print("=== Benchmark 11: Silent Universe (simsilun) vs phase-scalav ===")
        print(f"{'Model':22s} {'a_final':>10s} {'Om_m':>10s} {'Om_R':>10s} {'Om_Q':>10s}")
        for r in rows:
            print(
                f"{r['model']:22s} {float(r['a_final']):10.5f} "
                f"{float(r['om_m']):10.5f} {float(r['om_r']):+10.5f} {float(r['om_q']):+10.5f}"
            )
        print()

    b12_rows = []
    if args.bench12 and args.bench12.exists():
        b12_rows = read_csv_rows(args.bench12)
        last = b12_rows[-1]
        print("=== Benchmark 12: Einstein Toolkit 3D Sinusoid (phase-scalav RaychaudhuriDirect) ===")
        print(
            f"Final: a_eds={float(last['a_eds']):.5f}, a_eff={float(last['a_eff']):.5f}, "
            f"Om_m={float(last['om_m']):.5f}, Om_R={float(last['om_r']):+.5f}, Om_Q={float(last['om_q']):+.5f}"
        )
        print(
            f"Density contrast: delta in [{float(last['delta_min']):+.3f}, {float(last['delta_max']):+.3f}]"
        )
        print(
            f"Weak-field GR metric diagnostic: max|psi^6 - 1| = {float(last['max_abs_psi6_m1']):.3e}, "
            f"rms(Phi/c^2) = {float(last['rms_phi_c2']):.3e}"
        )
        print()

    etk_rows = []
    if args.etk_csv and args.etk_csv.exists():
        etk_rows = read_csv_rows(args.etk_csv)
        last_etk = etk_rows[-1]
        print("=== External Einstein Toolkit (mescaline) Summary ===")
        print(last_etk)
        print()

    if args.plot and b12_rows:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available; skipping plot.")
            return

        a_eff = [float(r["a_eff"]) for r in b12_rows]
        om_r = [float(r["om_r"]) for r in b12_rows]
        om_q = [float(r["om_q"]) for r in b12_rows]
        psi6 = [float(r["max_abs_psi6_m1"]) for r in b12_rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(a_eff, om_r, label=r"$\Omega_{\mathcal{R}}$ (phase-scalav RaychaudhuriDirect)")
        ax1.plot(a_eff, om_q, label=r"$\Omega_{\mathcal{Q}}$ (phase-scalav RaychaudhuriDirect)")
        if etk_rows and "a_eff" in etk_rows[0] and "om_r" in etk_rows[0]:
            ax1.plot(
                [float(r["a_eff"]) for r in etk_rows],
                [float(r["om_r"]) for r in etk_rows],
                "--",
                label=r"$\Omega_{\mathcal{R}}$ (Einstein Toolkit)",
            )
        ax1.set_xlabel(r"$a_{\mathcal{D}}$")
        ax1.set_ylabel(r"$\Omega_{\mathcal{R}}, \Omega_{\mathcal{Q}}$")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.semilogy(a_eff, psi6, label=r"$\max|\psi^6 - 1|$ (conformal volume correction)")
        ax2.set_xlabel(r"$a_{\mathcal{D}}$")
        ax2.set_ylabel(r"$\max|\psi^6 - 1|$")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Saved comparison plot to {args.plot}")


if __name__ == "__main__":
    main()
