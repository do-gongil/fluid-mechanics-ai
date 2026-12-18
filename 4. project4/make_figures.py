"""One-shot figure generator for the project report.

Usage:
    python make_figures.py
Reads results/poiseuille/, results/couette/, results/ablation_lambda_c_*/.
Writes png files into results/<run>/figures/ and a top-level results/figures/.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import visualize as viz


def main() -> int:
    results = ROOT / "results"
    out_top = results / "figures"
    out_top.mkdir(parents=True, exist_ok=True)

    # Fig 1 — schematic (independent of any run)
    viz.fig_schematic(out_top / "fig01_schematic.png")
    print("wrote", out_top / "fig01_schematic.png")

    # Poiseuille run
    pois = results / "poiseuille"
    if (pois / "training_log.csv").exists():
        viz.fig_loss_curves   (pois / "training_log.csv",   out_top / "fig02_loss_curves_poiseuille.png")
        viz.fig_velocity_profile(pois / "prediction.npz",   out_top / "fig03_velocity_poiseuille.png", "poiseuille")
        viz.fig_u_contour     (pois / "prediction.npz",     out_top / "fig04_u_contour_poiseuille.png")
        viz.fig_error_heatmap (pois / "prediction.npz",     out_top / "fig05_error_poiseuille.png")
        viz.fig_pressure_field(pois / "prediction.npz",     out_top / "fig06_pressure_poiseuille.png")
        viz.fig_divergence_trend(pois / "training_log.csv", out_top / "fig07_divergence_poiseuille.png")
        print("wrote poiseuille figures")

    # Couette run
    cou = results / "couette"
    if (cou / "training_log.csv").exists():
        viz.fig_velocity_profile(cou / "prediction.npz", out_top / "fig03b_velocity_couette.png", "couette")
        viz.fig_u_contour       (cou / "prediction.npz", out_top / "fig04b_u_contour_couette.png")
        print("wrote couette figures")

    # Lambda_c ablation
    ablation = {}
    for run_dir in sorted(results.glob("ablation_lambda_c_*")):
        label = run_dir.name.replace("ablation_lambda_c_", "lambda_c=")
        ablation[label] = run_dir
    if ablation:
        viz.fig_lambda_c_ablation(ablation, out_top / "fig08_ablation_lambda_c.png")
        print("wrote lambda_c ablation figure")

    # Compact combined figures used by report/make_docx.py (5-page edition)
    if (pois / "prediction.npz").exists() and (cou / "prediction.npz").exists():
        viz.fig_velocity_profile_combined(
            pois / "prediction.npz", cou / "prediction.npz",
            out_top / "figC3_velocity_combined.png",
        )
        print("wrote figC3 (velocity combined)")
    if (pois / "prediction.npz").exists():
        viz.fig_field_comparison_3panel(
            pois / "prediction.npz", out_top / "figC4_field_3panel.png",
        )
        print("wrote figC4 (3-panel field)")
    if ablation and (pois / "training_log.csv").exists():
        viz.fig_divergence_and_ablation(
            pois / "training_log.csv", ablation,
            out_top / "figC5_divergence_ablation.png",
        )
        print("wrote figC5 (divergence + ablation)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
