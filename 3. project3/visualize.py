"""
visualize.py
============
Plots for verification, dataset, model performance, and BO results.
All output text is in English to avoid font/encoding issues.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from nozzle_geometry import NozzleGeometry
from nozzle_solver import solve_nozzle, FlowConditions


def plot_nozzle_flow(geom: NozzleGeometry, flow: FlowConditions, save_path: str) -> None:
    res = solve_nozzle(geom, flow, n_grid=120)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    r = np.sqrt(res.A / np.pi)
    axes[0, 0].fill_between(res.x, r, -r, alpha=0.3, color="steelblue")
    axes[0, 0].plot(res.x, r, "k-")
    axes[0, 0].plot(res.x, -r, "k-")
    axes[0, 0].axvline(geom.L * geom.x_throat_frac, color="r", ls="--", label="Throat")
    axes[0, 0].set_title("Nozzle Shape (radius)")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("r [m]")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].set_aspect("equal", adjustable="box")

    axes[0, 1].plot(res.x, res.M, "b-")
    axes[0, 1].axhline(1, color="r", ls="--", alpha=0.5)
    axes[0, 1].set_title("Mach Number")
    axes[0, 1].set_xlabel("x [m]")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(res.x, res.P / 1e6, "g-")
    axes[1, 0].set_title("Static Pressure [MPa]")
    axes[1, 0].set_xlabel("x [m]")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(res.x, res.T, "m-")
    axes[1, 1].set_title("Static Temperature [K]")
    axes[1, 1].set_xlabel("x [m]")
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle(f"Thrust F = {res.F/1000:.2f} kN | M_exit = {res.M_exit:.2f}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_dataset_distribution(df: pd.DataFrame, save_path: str) -> None:
    cols = ["A_throat", "AR_exit", "P0", "T0", "F"]
    fig, axes = plt.subplots(1, len(cols), figsize=(16, 3.2))
    for ax, c in zip(axes, cols):
        ax.hist(df[c], bins=40, color="steelblue", edgecolor="k", alpha=0.8)
        ax.set_title(c)
        ax.grid(alpha=0.3)
    fig.suptitle(f"LHS Dataset Distribution (n={len(df)})")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_model_performance(tm, save_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (name, y_pred) in zip(axes, [("GPR", tm.y_pred_gpr), ("XGB", tm.y_pred_xgb)]):
        ax.scatter(tm.y_test / 1000, y_pred / 1000, s=8, alpha=0.5)
        lo, hi = tm.y_test.min() / 1000, tm.y_test.max() / 1000
        ax.plot([lo, hi], [lo, hi], "r--")
        m = tm.metrics[name]
        ax.set_title(f"{name}: R^2={m['R2']:.4f}, MAPE={m['MAPE']:.2f}%")
        ax.set_xlabel("True Thrust [kN]")
        ax.set_ylabel("Predicted Thrust [kN]")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_speed_comparison(timing: dict, save_path: str) -> None:
    names = ["Solver", "GPR", "XGB"]
    times = [timing["solver_per_sample_s"] * 1000,
             timing["gpr_per_sample_s"] * 1000,
             timing["xgb_per_sample_s"] * 1000]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, times, color=["#444", "#4a90d9", "#d97a4a"])
    ax.set_yscale("log")
    ax.set_ylabel("Inference time per sample [ms]")
    ax.set_title(
        f"Speed Comparison (GPR x{timing['speedup_gpr']:.0f}, "
        f"XGB x{timing['speedup_xgb']:.0f})"
    )
    for b, t in zip(bars, times):
        ax.text(b.get_x() + b.get_width() / 2, t, f"{t:.3f} ms",
                ha="center", va="bottom")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_bo_convergence(bo_result: dict, baseline: float, save_path: str) -> None:
    conv = bo_result["convergence"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(conv) + 1), conv / 1000, "b-o", ms=4, label="BO best")
    ax.axhline(baseline / 1000, color="r", ls="--",
               label=f"Random Search (LHS 100) = {baseline/1000:.2f} kN")
    ax.set_xlabel("Evaluation")
    ax.set_ylabel("Best Thrust [kN]")
    ax.set_title(f"Bayesian Optimization Convergence: final {bo_result['best_thrust']/1000:.2f} kN")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_parameter_sweep(sweep_data: dict, save_path: str) -> None:
    """노즐 변수별 추력 변화 + 솔버 vs GPR vs XGB overlay.

    sweep_data: {
        var_name: {
            "x": np.ndarray,         # 변수 sweep 값
            "F_solver": np.ndarray,  # 솔버 추력 [N]
            "F_gpr": np.ndarray,
            "F_xgb": np.ndarray,
            "label": str,            # x축 라벨 (단위 포함)
            "r2_gpr": float,
            "r2_xgb": float,
            "baseline_x": float,
            "baseline_F": float,
        }
    }
    """
    n = len(sweep_data)
    cols = 3
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.6 * cols, 3.4 * rows_n),
                             squeeze=False)
    flat = axes.flatten()

    for ax, (vname, d) in zip(flat, sweep_data.items()):
        ax.plot(d["x"], d["F_solver"] / 1000, "k-", lw=2.2,
                label="Solver (1D)", zorder=3)
        ax.plot(d["x"], d["F_gpr"] / 1000, "o", ms=4,
                color="#4a90d9", alpha=0.75,
                label=f"GPR (R²={d['r2_gpr']:.3f})", zorder=2)
        ax.plot(d["x"], d["F_xgb"] / 1000, "s", ms=4,
                color="#d97a4a", alpha=0.75,
                label=f"XGB (R²={d['r2_xgb']:.3f})", zorder=2)
        ax.axvline(d["baseline_x"], color="gray", ls=":", alpha=0.6)
        ax.scatter([d["baseline_x"]], [d["baseline_F"] / 1000],
                   marker="*", s=140, c="red", zorder=4, label="Baseline")
        ax.set_xlabel(d["label"])
        ax.set_ylabel("Thrust F [kN]")
        ax.set_title(vname)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")

    for ax in flat[n:]:
        ax.axis("off")

    fig.suptitle("Parameter Sensitivity: Thrust vs Nozzle Variables "
                 "(Solver vs Surrogates)", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_pareto_speed_accuracy(rows: list[dict], save_path: str) -> None:
    """Pareto-style scatter: log10(time per sample) vs MAPE.

    rows: list of dicts with keys {"name", "time_ms", "mape", "r2"}.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"Solver": "#444", "GPR": "#4a90d9", "XGB": "#d97a4a"}
    for r in rows:
        ax.scatter(r["time_ms"], r["mape"], s=140,
                   c=colors.get(r["name"], "gray"),
                   edgecolor="k", zorder=3, label=r["name"])
        ax.annotate(f"{r['name']}\nR^2={r['r2']:.4f}",
                    (r["time_ms"], r["mape"]),
                    xytext=(8, 8), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Inference time per sample [ms, log scale]")
    ax.set_ylabel("MAPE [%]")
    ax.set_title("Speed-Accuracy Pareto (lower-left is better)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_error_distribution(y_true, preds: dict, save_path: str) -> None:
    """Histogram of relative error per model + Q-Q-style cumulative."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {"GPR": "#4a90d9", "XGB": "#d97a4a"}
    for name, y_pred in preds.items():
        rel = (y_pred - y_true) / y_true * 100
        axes[0].hist(rel, bins=50, alpha=0.55, label=name,
                     color=colors.get(name, "gray"), edgecolor="k")
        sorted_abs = np.sort(np.abs(rel))
        cdf = np.linspace(0, 1, len(sorted_abs))
        axes[1].plot(sorted_abs, cdf, label=name,
                     color=colors.get(name, "gray"), lw=2)
    axes[0].axvline(0, color="k", ls="--", alpha=0.5)
    axes[0].set_xlabel("Relative error [%]")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Relative Error Distribution")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("|Relative error| [%]")
    axes[1].set_ylabel("Cumulative fraction")
    axes[1].set_title("Empirical CDF of |error|")
    axes[1].axhline(0.95, color="r", ls="--", alpha=0.5, label="p95")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_residual_vs_features(X_test_raw, y_true, preds: dict,
                              feature_names: list[str], save_path: str) -> None:
    """Per-feature residual scatter for each model."""
    n = len(feature_names)
    fig, axes = plt.subplots(len(preds), n, figsize=(2.4 * n, 2.6 * len(preds)),
                             squeeze=False)
    colors = {"GPR": "#4a90d9", "XGB": "#d97a4a"}
    for i, (name, y_pred) in enumerate(preds.items()):
        rel = (y_pred - y_true) / y_true * 100
        for j, fname in enumerate(feature_names):
            ax = axes[i, j]
            ax.scatter(X_test_raw[:, j], rel, s=6, alpha=0.45,
                       color=colors.get(name, "gray"))
            ax.axhline(0, color="k", ls="--", alpha=0.5)
            if i == 0:
                ax.set_title(fname, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{name}\nrel err [%]", fontsize=9)
            ax.grid(alpha=0.3)
    fig.suptitle("Residual vs Input Features")
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def animate_optimization(bo_result: dict, op: dict, save_path: str, fps: int = 8) -> None:
    """Animate the evolution of the running-best nozzle shape during BO."""
    history = bo_result["history"]
    xs = np.array(bo_result["result"].x_iters)

    best_so_far_idx: list[int] = []
    cur_max = -np.inf
    cur_idx = 0
    for i, h in enumerate(history):
        if h > cur_max:
            cur_max = h
            cur_idx = i
        best_so_far_idx.append(cur_idx)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    def draw(frame: int) -> None:
        ax1.clear()
        ax2.clear()
        i = best_so_far_idx[frame]
        At, AR_in, AR_e, L = xs[i]
        geom = NozzleGeometry(
            A_in=AR_in * At, A_throat=At, A_exit=AR_e * At, L=L
        )
        x, A = geom.grid(120)
        r = np.sqrt(A / np.pi)
        ax1.fill_between(x, r, -r, alpha=0.4, color="steelblue")
        ax1.plot(x, r, "k-")
        ax1.plot(x, -r, "k-")
        ax1.set_title(
            f"Iter {frame+1}: current best (F = {history[i]/1000:.2f} kN)"
        )
        ax1.set_xlabel("x [m]")
        ax1.set_ylabel("r [m]")
        ax1.set_aspect("equal", adjustable="box")
        ax1.grid(alpha=0.3)

        ax2.plot(
            np.arange(1, frame + 2),
            np.maximum.accumulate(history[: frame + 1]) / 1000,
            "b-o",
            ms=3,
        )
        ax2.set_xlim(0, len(history) + 1)
        ax2.set_xlabel("Evaluation")
        ax2.set_ylabel("Best Thrust [kN]")
        ax2.set_title("BO Convergence Curve")
        ax2.grid(alpha=0.3)

    ani = animation.FuncAnimation(
        fig, draw, frames=len(history), interval=1000 // fps
    )
    ani.save(save_path, writer="pillow", fps=fps)
    plt.close(fig)
