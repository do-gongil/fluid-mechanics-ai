"""시각화 — 차원행렬·Π 그룹·검증요약·상사 스케일링 figure 생성.

Project 4 관례 계승: 전역 rcParams (inward ticks, top/right spine off).
모든 figure는 results/figures/figNN_*.png 로 저장된다. 한글 라벨은 Malgun Gothic,
수식은 mathtext($...$)로 렌더링한다.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dimensions import Variable, active_basis, dimension_matrix  # noqa: E402


def setup_rcparams() -> None:
    # 음수 부호(U+2212) 글리프 경고 억제. matplotlib은 warnings가 아니라 logger로
    # 경고를 내므로 logger 레벨도 함께 올린다 (figure 품질에는 영향 없음).
    import logging

    warnings.filterwarnings("ignore", message=r".*glyph.*", category=UserWarning)
    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.family": ["Malgun Gothic", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "dejavusans",
        }
    )


def fig_dimension_matrix(variables: list[Variable], out: Path, title: str = "") -> Path:
    """차원 행렬 D 히트맵 (행=기본차원, 열=변수)."""
    basis = active_basis(variables)
    D = np.array(dimension_matrix(variables, basis).tolist(), dtype=float)
    fig, ax = plt.subplots(figsize=(0.9 * len(variables) + 2, 0.7 * len(basis) + 1.8))
    vmax = max(3.0, float(np.abs(D).max()))
    im = ax.imshow(D, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(variables)))
    ax.set_xticklabels([v.symbol for v in variables])
    ax.set_yticks(range(len(basis)))
    ax.set_yticklabels(basis)
    for i in range(len(basis)):
        for j in range(len(variables)):
            ax.text(j, i, f"{int(D[i, j])}", ha="center", va="center", fontsize=10)
    ax.set_title(title or "차원 행렬 D  (rank = Buckingham j)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="차원 지수")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_validation_summary(results: dict, out: Path) -> Path:
    """6예제 검증 요약 표 figure."""
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(results) + 1.4))
    ax.axis("off")
    headers = ["예제", "n", "j", "Π 수", "식별 무차원수", "검증"]
    rows = [
        [
            r["title"],
            r["n_vars"],
            r["rank"],
            r["n_pi"],
            ", ".join(r["identified_symbols"]),
            "PASS" if r["passed"] else "FAIL",
        ]
        for r in results.values()
    ]
    table = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        colWidths=[0.30, 0.07, 0.07, 0.08, 0.30, 0.10],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    for j in range(len(headers)):
        table[0, j].set_facecolor("#2b6cb0")
        table[0, j].set_text_props(color="white", fontweight="bold")
    for i, r in enumerate(results.values(), start=1):
        color = "#e6fffa" if r["passed"] else "#fff5f5"
        for j in range(len(headers)):
            table[i, j].set_facecolor(color)
    ax.set_title("교재 6예제 검증 요약 (수기 도출 vs 엔진)", fontweight="bold", pad=14)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_pi_groups(results: dict, out: Path) -> Path:
    """예제별 Π 그룹(LaTeX) + 식별 결과 오버뷰."""
    n_lines = sum(1 + len(r["pi_groups_latex"]) for r in results.values())
    fig, ax = plt.subplots(figsize=(10, 0.42 * n_lines + 1.0))
    ax.axis("off")
    y = 1.0
    dy = 1.0 / (n_lines + 2)
    for r in results.values():
        ax.text(0.01, y, f"● {r['title']}", fontsize=11, fontweight="bold",
                transform=ax.transAxes, va="top")
        y -= dy
        for k, (pi_latex, label) in enumerate(zip(r["pi_groups_latex"], r["identified"]), start=1):
            ax.text(0.06, y, rf"$\Pi_{{{k}}} = {pi_latex}$", fontsize=11, transform=ax.transAxes, va="top")
            ax.text(0.52, y, f"→ {label}", fontsize=8.5, transform=ax.transAxes, va="top")
            y -= dy
    ax.set_title("도출된 무차원군과 식별 결과", fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_similarity_scaling(out: Path) -> Path:
    """Re vs Fr 상사의 속도·힘 스케일링 (동시 만족 불가 시각화)."""
    lam = np.linspace(0.05, 1.0, 100)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # 눈금 라벨을 명시적 ASCII로 지정해 log축 mathtext 음수(10^{-1}) 글리프 문제 회피.
    def _ascii_log_axes(ax, xt, xl, yt, yl) -> None:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xt)
        ax.set_xticklabels(xl)
        ax.set_yticks(yt)
        ax.set_yticklabels(yl)
        ax.minorticks_off()

    ax1.plot(lam, 1 / lam, label=r"Re 상사: $V_r=1/\lambda$", lw=2)
    ax1.plot(lam, np.sqrt(lam), label=r"Fr 상사: $V_r=\sqrt{\lambda}$", lw=2)
    _ascii_log_axes(
        ax1,
        [0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1.0"],
        [0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"],
    )
    ax1.set_xlabel(r"길이비 $\lambda = L_m/L_p$")
    ax1.set_ylabel(r"속도비 $V_m/V_p$")
    ax1.set_title("속도 스케일링: Re와 Fr는 상충")
    ax1.legend()

    ax2.plot(lam, np.ones_like(lam), label=r"Re 상사: $F_r=1$", lw=2)
    ax2.plot(lam, lam ** 3, label=r"Fr 상사: $F_r=\lambda^{3}$", lw=2)
    _ascii_log_axes(
        ax2,
        [0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1.0"],
        [0.001, 0.01, 0.1, 1.0], ["0.001", "0.01", "0.1", "1.0"],
    )
    ax2.set_xlabel(r"길이비 $\lambda = L_m/L_p$")
    ax2.set_ylabel(r"힘비 $F_m/F_p$")
    ax2.set_title("힘 스케일링 (같은 유체 가정)")
    ax2.legend()

    fig.suptitle("모형-실물 상사 스케일링 법칙 (White §5.5)", fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    return out


def make_all_figures(results: dict, out_dir: Path) -> list[Path]:
    """보고서용 figure 4종 일괄 생성."""
    setup_rcparams()
    out_dir.mkdir(parents=True, exist_ok=True)
    from examples import EXAMPLES

    paths = [
        fig_validation_summary(results, out_dir / "fig01_validation_summary.png"),
        fig_dimension_matrix(
            list(EXAMPLES["pipe_pressure_drop"].variables),
            out_dir / "fig02_dimension_matrix_pipe.png",
            title="파이프 압력강하 차원 행렬 (7변수, rank 3)",
        ),
        fig_pi_groups(results, out_dir / "fig03_pi_groups.png"),
        fig_similarity_scaling(out_dir / "fig04_similarity_scaling.png"),
    ]
    return paths
