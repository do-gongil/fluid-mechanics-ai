"""
main.py - Project 3-2 full pipeline
====================================
Momentum-equation-based AI for rocket nozzle thrust prediction.

Run: python main.py

Stages:
  1. Solver verification (isentropic A-M table + ideal C_F)
  2. LHS dataset generation (>= 2,000 valid samples)
  3. Surrogate training (GPR + XGBoost)
  4. Solver vs surrogate speed comparison
  5. Bayesian Optimization + solver re-validation
  6. Visualization + animation
  7. Speed-accuracy comparison report (Markdown + tables/plots)
"""
from __future__ import annotations
import os
import sys
import io
import time
import warnings
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

warnings.filterwarnings("ignore")

from nozzle_geometry import NozzleGeometry
from nozzle_solver import (
    FlowConditions, solve_nozzle, choked_mass_flow,
    area_ratio, mach_from_area_ratio,
    isentropic_P_ratio, ideal_thrust_coefficient,
    check_mass_conservation, check_energy_conservation, check_throat_mach,
)
from data_generator import build_dataset
import surrogate_model as sm
import bayes_opt as bo
import visualize as viz
import report_generator as rg


HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)


def banner(t: str) -> None:
    print("\n" + "=" * 72 + f"\n  {t}\n" + "=" * 72)


def step1_verify() -> None:
    banner("STEP 1: Solver Verification")

    # (a) Area-Mach table comparison (isentropic, Anderson Compressible Flow Table A.1)
    table = [
        (0.5, 1.3398),
        (1.0, 1.0000),
        (2.0, 1.6875),
        (3.0, 4.2346),
        (4.0, 10.7188),
    ]
    print("\n[1-a] Area-Mach relation check (gamma=1.4)")
    print(f"  {'M':>6} {'A/A* (calc)':>14} {'A/A* (table)':>14} {'err[%]':>10}")
    max_err = 0.0
    for M, AR_table in table:
        AR_calc = area_ratio(M)
        err = abs(AR_calc - AR_table) / AR_table * 100
        max_err = max(max_err, err)
        print(f"  {M:>6.2f} {AR_calc:>14.4f} {AR_table:>14.4f} {err:>10.4f}")
    status = "PASS" if max_err < 1 else "FAIL"
    print(f"  -> max error {max_err:.4f}% ({status})")

    # (b) Ideal thrust coefficient comparison (design point, P_e = P_atm)
    print("\n[1-b] Ideal thrust coefficient C_F check (design point, P_e = P_atm)")
    print("  (Sutton ideal form assumes V_in=0; solver subtracts m_dot*V_in)")
    geom = NozzleGeometry(A_in=0.20, A_throat=0.01, A_exit=0.06, L=0.5)
    AR_exit = geom.A_exit / geom.A_throat
    M_e = mach_from_area_ratio(AR_exit, supersonic=True)
    P_atm = 101325.0
    P0 = P_atm / isentropic_P_ratio(M_e)
    T0 = 3000.0
    m_dot = choked_mass_flow(P0, T0, geom.A_throat)
    flow = FlowConditions(P0=P0, T0=T0, m_dot=m_dot, P_atm=P_atm)
    # 검증용 솔버는 발산 손실 미적용 (이상 C_F와 직접 비교)
    res = solve_nozzle(geom, flow, n_grid=200, use_div_loss=False)

    F_check = m_dot * res.V_exit + (res.P_exit - P_atm) * geom.A_exit
    CF_solver = F_check / (P0 * geom.A_throat)
    CF_ideal = ideal_thrust_coefficient(P0, res.P_exit, P_atm,
                                        geom.A_exit, geom.A_throat)
    err = abs(CF_solver - CF_ideal) / CF_ideal * 100
    status = "PASS" if err < 1 else "FAIL"
    print(f"  C_F (solver, V_in-corrected) = {CF_solver:.4f}")
    print(f"  C_F (Sutton ideal)           = {CF_ideal:.4f}")
    print(f"  error = {err:.4f}%  -> {status}")
    print(f"  note: raw momentum thrust F = {res.F/1000:.3f} kN, "
          f"V_in/V_e = {res.V_in/res.V_exit*100:.2f}%")

    # (c) 질량 보존: 모든 단면에서 ṁ = ρVA 일정
    print("\n[1-c] Mass conservation: m_dot = rho V A across sections")
    mass_err = check_mass_conservation(res)
    status = "PASS" if mass_err < 1 else "FAIL"
    print(f"  relative std of (rho V A) = {mass_err:.4f}%  -> {status}")

    # (d) 에너지 보존: 정체엔탈피 cp T + V^2/2 = cp T0
    print("\n[1-d] Energy conservation: stagnation enthalpy h0 = cp T + V^2/2")
    en_err = check_energy_conservation(res, T0, flow.gamma, flow.R)
    status = "PASS" if en_err < 1 else "FAIL"
    print(f"  max |h0_local - cp*T0| / (cp*T0) = {en_err:.4f}%  -> {status}")

    # (e) 목 초킹: x = x_throat_frac * L 위치에서 M = 1
    print("\n[1-e] Throat choking: M(x_throat) = 1")
    th_err = check_throat_mach(res, geom)
    status = "PASS" if th_err < 1 else "FAIL"
    print(f"  |M_throat - 1| = {th_err:.4f}%  -> {status}")

    viz.plot_nozzle_flow(geom, flow, os.path.join(OUT, "01_validation_flow.png"))
    print("\n  [saved] outputs/01_validation_flow.png")


def step2_data() -> pd.DataFrame:
    banner("STEP 2: LHS Dataset Generation (target >= 2,000)")
    csv = os.path.join(OUT, "lhs_dataset.csv")
    if os.path.exists(csv):
        df = pd.read_csv(csv)
        print(f"  loaded existing dataset: {len(df)} samples")
    else:
        df = build_dataset(n=2400, seed=42, min_valid=2000)
        df.to_csv(csv, index=False)
        print(f"  wrote {len(df)} valid samples -> {csv}")

    print(f"  Thrust range : {df['F'].min()/1000:.1f} ~ {df['F'].max()/1000:.1f} kN")
    print(f"  M_exit range : {df['M_exit'].min():.2f} ~ {df['M_exit'].max():.2f}")
    viz.plot_dataset_distribution(df, os.path.join(OUT, "02_dataset_distribution.png"))
    return df


def step3_train(df: pd.DataFrame):
    banner("STEP 3: Surrogate Training (GPR + XGBoost)")
    tm = sm.train_all(df, seed=42)
    sm.save(tm, os.path.join(OUT, "models.pkl"))
    viz.plot_model_performance(tm, os.path.join(OUT, "03_model_performance.png"))
    return tm


def step4_speed(tm, df: pd.DataFrame) -> dict:
    banner("STEP 4: Solver vs Surrogate Speed Comparison")

    def solver_call(x_raw):
        At, AR_in, AR_e, L, P0, T0, mf = x_raw
        geom = NozzleGeometry(A_in=AR_in * At, A_throat=At,
                              A_exit=AR_e * At, L=L)
        m_dot = mf * choked_mass_flow(P0, T0, At)
        flow = FlowConditions(P0=P0, T0=T0, m_dot=m_dot)
        # 정밀 솔버 (n_grid=200, 실제 엔지니어링 정확도)
        return solve_nozzle(geom, flow, n_grid=200).F

    timing = sm.benchmark_speed(tm, solver_call, n=200)
    print(f"  Solver : {timing['solver_per_sample_s']*1000:.3f} ms/sample")
    print(f"  GPR    : {timing['gpr_per_sample_s']*1000:.4f} ms/sample"
          f"  -> x{timing['speedup_gpr']:.1f}")
    print(f"  XGB    : {timing['xgb_per_sample_s']*1000:.4f} ms/sample"
          f"  -> x{timing['speedup_xgb']:.1f}")
    viz.plot_speed_comparison(timing, os.path.join(OUT, "04_speed_comparison.png"))
    return timing


def step5_optimize(tm):
    banner("STEP 5: Bayesian Optimization (GPR surrogate)")

    # 해수면 분사 가정: P_atm=101 kPa, P0/P_atm ≈ 100 (M_e_design ≈ 3.7, AR_design ≈ 8)
    op = {"P0": 10.0e6, "T0": 3500.0, "m_dot_frac": 1.0}
    print(f"  Operating point: P0={op['P0']/1e6} MPa, T0={op['T0']} K, "
          f"m_dot_frac={op['m_dot_frac']}")

    res = bo.run_bo(tm.gpr, tm.scaler_X, tm.scaler_y, op, n_calls=60, seed=42)
    base = bo.random_search_baseline(tm.gpr, tm.scaler_X, tm.scaler_y, op, n=100)

    print(f"\n  [best geometry] {res['best_geometry']}")
    print(f"  surrogate-predicted thrust    : {res['best_thrust']/1000:.3f} kN")
    print(f"  random search (LHS 100) best  : {base/1000:.3f} kN")

    g = res["best_geometry"]
    geom = NozzleGeometry(
        A_in=g["AR_in"] * g["A_throat"], A_throat=g["A_throat"],
        A_exit=g["AR_exit"] * g["A_throat"], L=g["L"],
    )
    m_dot = op["m_dot_frac"] * choked_mass_flow(op["P0"], op["T0"], g["A_throat"])
    flow = FlowConditions(P0=op["P0"], T0=op["T0"], m_dot=m_dot)
    sres = solve_nozzle(geom, flow, n_grid=120)
    err = abs(sres.F - res["best_thrust"]) / sres.F * 100
    print(f"  solver re-validated thrust    : {sres.F/1000:.3f} kN "
          f"(surrogate error {err:.2f}%)")

    viz.plot_bo_convergence(res, base, os.path.join(OUT, "05_bo_convergence.png"))
    viz.plot_nozzle_flow(geom, flow, os.path.join(OUT, "05_optimal_nozzle.png"))
    return res, op


def step7_report(tm, df: pd.DataFrame, timing: dict) -> None:
    banner("STEP 7: Speed-Accuracy Comparison Report")
    out = rg.generate(tm, df, timing)
    print(f"  [saved] {out}")


def step6_animation(bo_result, op) -> None:
    banner("STEP 6: Optimization Animation")
    viz.animate_optimization(bo_result, op,
                             os.path.join(OUT, "06_optimization.gif"))
    print("  [saved] outputs/06_optimization.gif")


if __name__ == "__main__":
    t0 = time.time()
    step1_verify()
    df = step2_data()
    tm = step3_train(df)
    timing = step4_speed(tm, df)
    bo_res, op = step5_optimize(tm)
    step6_animation(bo_res, op)
    step7_report(tm, df, timing)

    banner(f"DONE (total {time.time()-t0:.1f}s) - check outputs/")
    for f in sorted(os.listdir(OUT)):
        sz = os.path.getsize(os.path.join(OUT, f)) / 1024
        print(f"  - {f}  ({sz:.1f} KB)")
