"""
bayes_opt.py
============
서로게이트 모델 기반 베이지안 최적화로 추력 최대화 노즐 형상 탐색.
고정 운영점(P0, T0, m_dot_frac) 하에서 4개 기하 파라미터를 최적화.
"""
from __future__ import annotations
import numpy as np
from typing import Dict, Any, Tuple
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args

from data_generator import RANGES
from surrogate_model import predict, INPUT_COLS


# 최적화 대상: 기하 4개
SEARCH_SPACE = [
    Real(*RANGES["A_throat"], name="A_throat"),
    Real(*RANGES["AR_in"],    name="AR_in"),
    Real(*RANGES["AR_exit"],  name="AR_exit"),
    Real(*RANGES["L"],        name="L"),
]


def run_bo(model_obj, scaler_X, scaler_y,
           operating_point: Dict[str, float],
           n_calls: int = 60, seed: int = 42) -> Dict[str, Any]:
    """
    operating_point: {"P0": ..., "T0": ..., "m_dot_frac": ...} 고정값
    """
    P0 = operating_point["P0"]
    T0 = operating_point["T0"]
    mf = operating_point["m_dot_frac"]

    @use_named_args(SEARCH_SPACE)
    def objective(**g):
        x = np.array([[g["A_throat"], g["AR_in"], g["AR_exit"], g["L"],
                       P0, T0, mf]])
        F = predict(model_obj, scaler_X, scaler_y, x)[0]
        # 최소화 → -F (추력 최대화)
        return -float(F)

    result = gp_minimize(
        objective, SEARCH_SPACE,
        n_calls=n_calls, n_initial_points=15,
        acq_func="EI", random_state=seed,
    )

    best = dict(zip(["A_throat", "AR_in", "AR_exit", "L"], result.x))
    best_F = -result.fun
    # 수렴 곡선: cumulative best
    history = -np.array(result.func_vals)
    convergence = np.maximum.accumulate(history)

    return {
        "best_geometry": best,
        "best_thrust": best_F,
        "history": history,
        "convergence": convergence,
        "result": result,
    }


def random_search_baseline(model_obj, scaler_X, scaler_y,
                           operating_point: Dict[str, float],
                           n: int = 100, seed: int = 0) -> float:
    """LHS 임의 탐색 best (BO 비교용)."""
    from scipy.stats.qmc import LatinHypercube
    rng = LatinHypercube(d=4, seed=seed)
    u = rng.random(n)
    bounds = [RANGES["A_throat"], RANGES["AR_in"], RANGES["AR_exit"], RANGES["L"]]
    samples = np.array([lo + u[:, i] * (hi - lo) for i, (lo, hi) in enumerate(bounds)]).T
    P0, T0, mf = operating_point["P0"], operating_point["T0"], operating_point["m_dot_frac"]
    X = np.column_stack([samples, np.full(n, P0), np.full(n, T0), np.full(n, mf)])
    F = predict(model_obj, scaler_X, scaler_y, X)
    return float(np.max(F))
