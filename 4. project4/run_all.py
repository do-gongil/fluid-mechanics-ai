"""End-to-end local runner for Project 4-1 PINN.

Equivalent to running colab_runner.ipynb cells 4 through 10 in one command.

Usage (from project root):
    python run_all.py                       # 전체 파이프라인 실행
    python run_all.py --skip-ablation       # ablation 생략 (메인 2 케이스만)
    python run_all.py --skip-trained        # 이미 학습된 결과 활용해 figure만 갱신
    python run_all.py --quick               # 빠른 검증용 (epoch 짧게)
    python run_all.py --make-docx           # 마지막에 report.docx도 갱신
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def banner(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def step_analytic() -> None:
    banner("Step 1/5 — 해석해 grid 생성")
    from analytic import generate_dataset
    out = ROOT / "data"
    for case in ("poiseuille", "couette"):
        report = generate_dataset(case, nx=50, ny=50, Re=100.0,
                                  out_path=out / f"{case}_exact.npz")
        print(report)
        assert report.passes(1e-3), f"sanity check failed for {case}"


def step_train(case: str, out_dir: Path, adam_epochs: int, lbfgs_iters: int,
               lam_c: float = 1.0) -> dict:
    from train import train
    return train(
        case=case,
        out_dir=out_dir,
        Re=100.0,
        n_coll=3000,
        n_bc=80,
        adam_epochs=adam_epochs,
        lbfgs_iters=lbfgs_iters,
        lam_c=lam_c,
        seed=42,
        device="auto",
    )


def step_main_runs(adam_epochs: int, lbfgs_iters: int) -> None:
    banner(f"Step 2/5 — 메인 학습 (Poiseuille, Adam {adam_epochs} + L-BFGS {lbfgs_iters})")
    step_train("poiseuille", ROOT / "results" / "poiseuille", adam_epochs, lbfgs_iters)

    banner(f"Step 3/5 — 메인 학습 (Couette, Adam {adam_epochs} + L-BFGS {lbfgs_iters})")
    step_train("couette", ROOT / "results" / "couette", adam_epochs, lbfgs_iters)


def step_ablation(adam_epochs: int) -> None:
    banner(f"Step 4/5 — λ_c ablation (3 runs, Adam {adam_epochs} only)")
    for lc in (0.1, 1.0, 10.0):
        # 디렉토리 이름은 기존 결과와 일치하도록 1.0 → '1.0', 10.0 → '10' 형식 유지
        suffix = "10" if lc == 10.0 else f"{lc}"
        out_dir = ROOT / "results" / f"ablation_lambda_c_{suffix}"
        print(f"\n--- λ_c = {lc} → {out_dir.name} ---")
        step_train("poiseuille", out_dir, adam_epochs=adam_epochs,
                   lbfgs_iters=0, lam_c=lc)


def step_figures() -> None:
    banner("Step 5/5 — 모든 figure 생성")
    import visualize as viz
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pois = ROOT / "results" / "poiseuille"
    cou  = ROOT / "results" / "couette"

    viz.fig_schematic(fig_dir / "fig01_schematic.png")
    print("Fig 1 saved")

    if (pois / "training_log.csv").exists():
        viz.fig_loss_curves(pois / "training_log.csv",
                            fig_dir / "fig02_loss_curves_poiseuille.png")
        viz.fig_velocity_profile(pois / "prediction.npz",
                                 fig_dir / "fig03_velocity_poiseuille.png",
                                 case="poiseuille")
        viz.fig_u_contour(pois / "prediction.npz",
                          fig_dir / "fig04_u_contour_poiseuille.png")
        viz.fig_error_heatmap(pois / "prediction.npz",
                              fig_dir / "fig05_error_poiseuille.png")
        viz.fig_pressure_field(pois / "prediction.npz",
                               fig_dir / "fig06_pressure_poiseuille.png")
        viz.fig_divergence_trend(pois / "training_log.csv",
                                 fig_dir / "fig07_divergence_poiseuille.png")
        print("Figs 2-7 saved (Poiseuille)")

    if (cou / "training_log.csv").exists():
        viz.fig_velocity_profile(cou / "prediction.npz",
                                 fig_dir / "fig03b_velocity_couette.png",
                                 case="couette")
        viz.fig_u_contour(cou / "prediction.npz",
                          fig_dir / "fig04b_u_contour_couette.png")
        print("Couette figures saved")

    ablation = {}
    for run_dir in sorted((ROOT / "results").glob("ablation_lambda_c_*")):
        label = run_dir.name.replace("ablation_lambda_c_", "lambda_c=")
        ablation[label] = run_dir
    if ablation:
        viz.fig_lambda_c_ablation(ablation, fig_dir / "fig08_ablation_lambda_c.png")
        print(f"Fig 8 saved ({len(ablation)} ablation runs)")


def summarize() -> None:
    banner("최종 지표 요약")
    import yaml
    runs = ["poiseuille", "couette",
            "ablation_lambda_c_0.1", "ablation_lambda_c_1.0", "ablation_lambda_c_10"]
    print(f"{'run':30s} | {'L2_u(%)':>10s} | {'L2_v(abs)':>10s} | {'L2_p(%)':>10s} | {'mean_div':>10s}")
    print("-" * 82)
    for r in runs:
        p = ROOT / "results" / r / "final_metrics.yaml"
        if not p.exists():
            print(f"{r:30s}   (missing)")
            continue
        m = yaml.safe_load(open(p))
        print(f"{r:30s} | {m['L2_u']:10.4f} | {m['L2_v']:10.2e} | {m['L2_p']:10.4f} | {m['mean_div']:10.2e}")


def make_docx() -> None:
    banner("(선택) Word 보고서 생성")
    try:
        import docx  # noqa: F401
    except ImportError:
        print("python-docx 미설치. 건너뜀. 설치하려면:  pip install python-docx")
        return
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "report" / "make_docx.py")], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Project 4-1 PINN end-to-end runner.")
    parser.add_argument("--skip-analytic", action="store_true", help="해석해 .npz 재생성 생략")
    parser.add_argument("--skip-trained", action="store_true",
                        help="학습 단계 모두 생략 (이미 results/*가 있을 때 figure만 갱신)")
    parser.add_argument("--skip-ablation", action="store_true", help="ablation 3종 생략")
    parser.add_argument("--quick", action="store_true",
                        help="빠른 검증용: Adam 1000 + L-BFGS 100, ablation 1000")
    parser.add_argument("--make-docx", action="store_true",
                        help="마지막에 report/report.docx 갱신")
    args = parser.parse_args()

    if args.quick:
        main_adam, main_lbfgs, abl_adam = 1000, 100, 1000
    else:
        main_adam, main_lbfgs, abl_adam = 5000, 500, 3000

    t0 = time.time()

    if not args.skip_trained:
        if not args.skip_analytic:
            step_analytic()
        step_main_runs(main_adam, main_lbfgs)
        if not args.skip_ablation:
            step_ablation(abl_adam)
    else:
        print("[--skip-trained] 학습 단계 생략, figure만 생성합니다.")

    step_figures()
    summarize()

    if args.make_docx:
        make_docx()

    elapsed = time.time() - t0
    banner(f"DONE  (총 {elapsed/60:.1f}분)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
