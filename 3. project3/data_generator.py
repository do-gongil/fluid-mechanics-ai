"""
data_generator.py
=================
Latin Hypercube Sampling으로 노즐 운영점 + 기하 조합 생성 후
물리 솔버로 추력 데이터셋 구축.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats.qmc import LatinHypercube
from typing import Tuple

from nozzle_geometry import NozzleGeometry
from nozzle_solver import FlowConditions, solve_nozzle, choked_mass_flow


# 변수 범위 (물리적으로 의미있는 로켓 노즐 영역)
RANGES = {
    "A_throat":   (0.005, 0.05),    # m^2
    "AR_in":      (2.0, 8.0),       # A_in / A_throat
    "AR_exit":    (2.0, 25.0),      # A_exit / A_throat
    "L":          (0.1, 1.0),       # m
    "P0":         (1.0e6, 1.0e7),   # Pa
    "T0":         (1500.0, 3500.0), # K
    "m_dot_frac": (0.5, 1.0),       # 초킹 한계 대비 비율 (실제 m_dot = frac * m_dot_choked)
}

FEATURES = list(RANGES.keys())


def lhs_samples(n: int, seed: int = 42) -> pd.DataFrame:
    """[0,1] LHS → 변수 범위로 매핑."""
    sampler = LatinHypercube(d=len(FEATURES), seed=seed)
    u = sampler.random(n=n)
    df = pd.DataFrame(u, columns=FEATURES)
    for k, (lo, hi) in RANGES.items():
        df[k] = lo + df[k] * (hi - lo)
    return df


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    """각 샘플에 솔버 적용 → F, M_exit, P_exit 추가."""
    rows = []
    for _, r in df.iterrows():
        A_t = r["A_throat"]
        A_in = r["AR_in"] * A_t
        A_e = r["AR_exit"] * A_t
        L = r["L"]
        P0 = r["P0"]
        T0 = r["T0"]
        # 운영 m_dot은 초킹값에 frac 곱
        m_dot_max = choked_mass_flow(P0, T0, A_t)
        m_dot = r["m_dot_frac"] * m_dot_max

        try:
            geom = NozzleGeometry(A_in=A_in, A_throat=A_t, A_exit=A_e, L=L)
            flow = FlowConditions(P0=P0, T0=T0, m_dot=m_dot)
            res = solve_nozzle(geom, flow, n_grid=60)
            if not res.valid:
                continue
            rows.append({
                **r.to_dict(),
                "A_in": A_in,
                "A_exit": A_e,
                "m_dot": m_dot,
                "F": res.F,
                "M_exit": res.M_exit,
                "P_exit": res.P_exit,
                "V_exit": res.V_exit,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def build_dataset(n: int = 2400, seed: int = 42,
                  min_valid: int = 2000) -> pd.DataFrame:
    """LHS → 솔버 평가 → 유효 샘플 ≥ min_valid 보장."""
    df = lhs_samples(n, seed=seed)
    out = evaluate(df)
    # 비물리적/극단 케이스 제외: 음수 추력 또는 너무 작은 추력은 과팽창 실패 가정
    out = out[np.isfinite(out["F"]) & (out["F"] > 1000.0)].reset_index(drop=True)
    if len(out) < min_valid:
        # 추가 샘플링
        extra = lhs_samples(n, seed=seed + 1)
        out2 = evaluate(extra)
        out = pd.concat([out, out2], ignore_index=True)
    return out


if __name__ == "__main__":
    df = build_dataset(n=2400, seed=42)
    print(f"유효 샘플: {len(df)}")
    print(df.describe())
    df.to_csv("outputs/lhs_dataset.csv", index=False)
