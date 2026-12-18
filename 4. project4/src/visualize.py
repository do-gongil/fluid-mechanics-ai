"""Figure generation for the project report.

Produces Fig 1 (schematic), 2 (loss curves), 3 (velocity profile),
4 (u contour), 5 (error heatmap), 6 (pressure field), 7 (divergence trend),
8 (lambda_c ablation).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    # inward ticks, major only, on bottom/left only
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
})


# ---------------------------------------------------------------------------
# Fig 1 — schematic
# ---------------------------------------------------------------------------

def fig_schematic(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    # channel walls
    ax.plot([0, 1], [1, 1], "k-", lw=2)
    ax.plot([0, 1], [-1, -1], "k-", lw=2)
    # parabolic profile arrows at x=0.2 and x=0.7
    for x0 in (0.2, 0.7):
        ys = np.linspace(-1, 1, 11)
        us = (1 - ys ** 2) * 0.25
        for y0, u0 in zip(ys, us):
            ax.annotate("", xy=(x0 + u0, y0), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="C0"))
        ax.text(x0, 1.1, f"x={x0}", ha="center", fontsize=8)
    # arrow for pressure gradient
    ax.annotate("", xy=(0.95, -1.25), xytext=(0.05, -1.25),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="C3"))
    ax.text(0.5, -1.4, r"$\partial p/\partial x = -2/\mathrm{Re}$", ha="center", color="C3")
    ax.text(-0.02, 0, "y=-1\nno-slip", ha="right", va="center", fontsize=8)
    ax.text(1.02, 0, "y=+1\nno-slip", ha="left", va="center", fontsize=8)
    ax.set(xlim=(-0.5, 1.5), ylim=(-1.6, 1.4),
           xlabel="x", ylabel="y", title="Fig 1 - 2D Plane Poiseuille channel and boundary conditions")
    ax.tick_params(axis="both", direction="in", top=False, right=False)
    ax.set_aspect("auto")
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 2 — training curves
# ---------------------------------------------------------------------------

def fig_loss_curves(log_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(log_csv)
    df = df[df.phase == "adam"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.semilogy(df.epoch, df.L_total, label="L_total")
    ax.semilogy(df.epoch, df.L_c,     label="L_continuity")
    ax.semilogy(df.epoch, df.L_m,     label="L_momentum")
    ax.semilogy(df.epoch, df.L_bc,    label="L_boundary")
    ax.semilogy(df.epoch, df.L_p,     label="L_p_anchor")
    ax.set(xlabel="epoch", ylabel="loss (log)", title="Fig 2a - loss components")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(df.epoch, df.L2_u_pct, label="L2_u (%)", color="C0")
    ax.plot(df.epoch, df.L2_p_pct, label="L2_p (%)", color="C3")
    ax.set(xlabel="epoch", ylabel="L2 relative error (%)", title="Fig 2b - validation L2 error")
    ax.set_yscale("log")
    ax.legend(); ax.grid(alpha=0.3)

    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 3 — velocity profile u(y) at mid-channel
# ---------------------------------------------------------------------------

def fig_velocity_profile(prediction_npz: Path, out_path: Path, case: str) -> None:
    d = np.load(prediction_npz)
    X, Y, U, U_ex = d["X"], d["Y"], d["U"], d["U_exact"]
    j = X.shape[1] // 2  # x ~ L/2
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(U_ex[:, j], Y[:, j], "k-",  lw=2, label="exact")
    ax.plot(U[:, j],    Y[:, j], "C0--", lw=1.8, label="PINN")
    title_map = {"poiseuille": "u(y) = 1 - y^2", "couette": "u(y) = y"}
    ax.set(xlabel="u", ylabel="y",
           title=f"Fig 3 - {case} velocity profile at x = L/2  ({title_map[case]})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 4 — u contour (PINN vs exact)
# ---------------------------------------------------------------------------

def fig_u_contour(prediction_npz: Path, out_path: Path) -> None:
    d = np.load(prediction_npz)
    X, Y, U, U_ex = d["X"], d["Y"], d["U"], d["U_exact"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    vmin, vmax = float(U_ex.min()), float(U_ex.max())
    im0 = axes[0].contourf(X, Y, U_ex, levels=20, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set(title="Fig 4a - exact u(x,y)", xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im0, ax=axes[0])
    im1 = axes[1].contourf(X, Y, U,    levels=20, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set(title="Fig 4b - PINN u(x,y)",  xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im1, ax=axes[1])
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 5 — error heatmap
# ---------------------------------------------------------------------------

def fig_error_heatmap(prediction_npz: Path, out_path: Path) -> None:
    d = np.load(prediction_npz)
    X, Y = d["X"], d["Y"]
    err = np.abs(d["U"] - d["U_exact"])
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.contourf(X, Y, err, levels=20, cmap="magma")
    ax.set(title=f"Fig 5 - |u_PINN - u_exact|   max = {err.max():.3e}",
           xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im, ax=ax)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 6 — pressure field
# ---------------------------------------------------------------------------

def fig_pressure_field(prediction_npz: Path, out_path: Path) -> None:
    d = np.load(prediction_npz)
    X, Y, P, P_ex = d["X"], d["Y"], d["P"], d["P_exact"]
    P_demean    = P    - P.mean()
    P_ex_demean = P_ex - P_ex.mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    vmin = min(P_demean.min(), P_ex_demean.min())
    vmax = max(P_demean.max(), P_ex_demean.max())
    im0 = axes[0].contourf(X, Y, P_ex_demean, levels=20, cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[0].set(title="Fig 6a - exact p - p_mean", xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im0, ax=axes[0])
    im1 = axes[1].contourf(X, Y, P_demean,    levels=20, cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[1].set(title="Fig 6b - PINN p - p_mean",  xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im1, ax=axes[1])
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 7 — divergence trend
# ---------------------------------------------------------------------------

def fig_divergence_trend(log_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(log_csv)
    df = df[df.phase == "adam"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(df.epoch, df.mean_div, "C2-")
    ax.set(xlabel="epoch", ylabel="mean |div(V)|",
           title="Fig 7 - continuity violation during training")
    ax.grid(alpha=0.3)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 8 — lambda_c ablation
# ---------------------------------------------------------------------------

def fig_lambda_c_ablation(runs: dict[str, Path], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, run_dir in runs.items():
        df = pd.read_csv(run_dir / "training_log.csv")
        df = df[df.phase == "adam"]
        axes[0].semilogy(df.epoch, df.mean_div, label=label)
        axes[1].plot(df.epoch, df.L2_u_pct, label=label)
    axes[0].set(xlabel="epoch", ylabel="mean |div(V)|",
                title="Fig 8a - divergence vs lambda_c")
    axes[1].set(xlabel="epoch", ylabel="L2_u (%)",
                title="Fig 8b - L2(u) vs lambda_c", yscale="log")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Combined figures for compact 5-page report (Fig C1, C2, C3)
# ---------------------------------------------------------------------------

def fig_velocity_profile_combined(
    poi_pred_npz: Path, cou_pred_npz: Path, out_path: Path
) -> None:
    """Combined Fig 3: Poiseuille (left) + Couette (right) velocity profiles."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, npz, case, formula in (
        (axes[0], poi_pred_npz, "poiseuille", "u(y) = 1 - y^2"),
        (axes[1], cou_pred_npz, "couette",    "u(y) = y"),
    ):
        d = np.load(npz)
        X, Y, U, U_ex = d["X"], d["Y"], d["U"], d["U_exact"]
        j = X.shape[1] // 2
        ax.plot(U_ex[:, j], Y[:, j], "k-",  lw=2,   label="exact")
        ax.plot(U[:, j],    Y[:, j], "C0--", lw=1.8, label="PINN")
        ax.set(xlabel="u", ylabel="y", title=f"{case}: {formula}")
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.suptitle("Fig 3 - Velocity profiles at x = L/2", y=1.02, fontsize=11)
    fig.savefig(out_path)
    plt.close(fig)


def fig_field_comparison_3panel(prediction_npz: Path, out_path: Path) -> None:
    """Combined Fig 4: u contour (PINN) + |u_err| heatmap + p (PINN, demean) in one row."""
    d = np.load(prediction_npz)
    X, Y, U, U_ex = d["X"], d["Y"], d["U"], d["U_exact"]
    P, P_ex = d["P"], d["P_exact"]
    err = np.abs(U - U_ex)
    P_demean = P - P.mean()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].contourf(X, Y, U, levels=20, cmap="viridis",
                           vmin=float(U_ex.min()), vmax=float(U_ex.max()))
    axes[0].set(title="(a) PINN u(x,y)", xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].contourf(X, Y, err, levels=20, cmap="magma")
    axes[1].set(title=f"(b) |u_PINN - u_exact|  max={err.max():.2e}",
                xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im1, ax=axes[1])

    im2 = axes[2].contourf(X, Y, P_demean, levels=20, cmap="coolwarm")
    axes[2].set(title="(c) PINN p - p_mean", xlabel="x", ylabel="y", aspect="auto")
    plt.colorbar(im2, ax=axes[2])

    fig.suptitle("Fig 4 - Poiseuille field comparison (PINN vs exact)",
                 y=1.02, fontsize=11)
    fig.savefig(out_path)
    plt.close(fig)


def fig_divergence_and_ablation(
    poi_log_csv: Path, ablation_runs: dict[str, Path], out_path: Path
) -> None:
    """Combined Fig 5: divergence trend (main run) + lambda_c ablation in one row."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # left — divergence trend of main poiseuille run
    df = pd.read_csv(poi_log_csv)
    df = df[df.phase == "adam"]
    axes[0].semilogy(df.epoch, df.mean_div, "C2-", lw=1.5)
    axes[0].set(xlabel="epoch", ylabel="mean |div(V)|",
                title="(a) continuity violation during training")
    axes[0].grid(alpha=0.3)

    # right — ablation overlay
    for label, run_dir in ablation_runs.items():
        df = pd.read_csv(run_dir / "training_log.csv")
        df = df[df.phase == "adam"]
        axes[1].semilogy(df.epoch, df.mean_div, label=label)
    axes[1].set(xlabel="epoch", ylabel="mean |div(V)|",
                title="(b) divergence vs lambda_c (ablation)")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=9)

    fig.suptitle("Fig 5 - Continuity violation and lambda_c ablation",
                 y=1.02, fontsize=11)
    fig.savefig(out_path)
    plt.close(fig)
