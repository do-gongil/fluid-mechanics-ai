"""
surrogate_model.py
==================
GPR + XGBoost 서로게이트 모델 학습 및 평가.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import joblib
from dataclasses import dataclass
from typing import Dict, Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_percentage_error

import xgboost as xgb


# 입력 피처 (7차원)
INPUT_COLS = ["A_throat", "AR_in", "AR_exit", "L", "P0", "T0", "m_dot_frac"]
TARGET_COL = "F"


@dataclass
class TrainedModels:
    gpr: GaussianProcessRegressor
    xgb: xgb.XGBRegressor
    scaler_X: StandardScaler
    scaler_y: StandardScaler
    metrics: Dict[str, Dict[str, float]]
    timing: Dict[str, float]
    X_test: np.ndarray
    y_test: np.ndarray
    y_pred_gpr: np.ndarray
    y_pred_xgb: np.ndarray


def prepare(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    X = df[INPUT_COLS].values
    y = df[TARGET_COL].values.reshape(-1, 1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(y_tr)
    return (sx.transform(X_tr), sx.transform(X_te),
            sy.transform(y_tr).ravel(), sy.transform(y_te).ravel(),
            sx, sy, y_te.ravel())


def fit_gpr(X_tr, y_tr, n_max: int = 1000, seed: int = 42):
    """GPR은 O(n^3)이라 1000개로 서브샘플."""
    rng = np.random.default_rng(seed)
    if len(X_tr) > n_max:
        idx = rng.choice(len(X_tr), n_max, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    kernel = C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5,
                                          length_scale_bounds=(1e-2, 1e2)) \
             + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1.0))
    gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2,
                                   normalize_y=False, random_state=seed)
    gpr.fit(X_tr, y_tr)
    return gpr


def fit_xgb(X_tr, y_tr, seed: int = 42):
    model = xgb.XGBRegressor(
        n_estimators=2000, max_depth=7, learning_rate=0.02,
        subsample=0.9, colsample_bytree=0.9, min_child_weight=2,
        reg_lambda=1.0, random_state=seed, n_jobs=-1, tree_method="hist",
    )
    model.fit(X_tr, y_tr)
    return model


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2 = r2_score(y_true, y_pred)
    print(f"  [{name}] R^2={r2:.4f}  RMSE={rmse:.2f} N  MAPE={mape:.2f}%")
    return {"R2": r2, "RMSE": rmse, "MAPE": mape}


def train_all(df: pd.DataFrame, seed: int = 42) -> TrainedModels:
    X_tr, X_te, y_tr, y_te, sx, sy, y_te_orig = prepare(df, seed=seed)

    print("\n[GPR 학습]")
    t0 = time.perf_counter()
    gpr = fit_gpr(X_tr, y_tr, seed=seed)
    t_gpr_train = time.perf_counter() - t0

    print("[XGBoost 학습]")
    t0 = time.perf_counter()
    xgbm = fit_xgb(X_tr, y_tr, seed=seed)
    t_xgb_train = time.perf_counter() - t0

    # 예측 (역변환)
    y_pred_gpr = sy.inverse_transform(gpr.predict(X_te).reshape(-1, 1)).ravel()
    y_pred_xgb = sy.inverse_transform(xgbm.predict(X_te).reshape(-1, 1)).ravel()

    print("\n[테스트셋 성능]")
    m_gpr = evaluate("GPR", y_te_orig, y_pred_gpr)
    m_xgb = evaluate("XGB", y_te_orig, y_pred_xgb)

    return TrainedModels(
        gpr=gpr, xgb=xgbm, scaler_X=sx, scaler_y=sy,
        metrics={"GPR": m_gpr, "XGB": m_xgb},
        timing={"GPR_train": t_gpr_train, "XGB_train": t_xgb_train},
        X_test=X_te, y_test=y_te_orig,
        y_pred_gpr=y_pred_gpr, y_pred_xgb=y_pred_xgb,
    )


def predict(model_obj, scaler_X, scaler_y, x_raw: np.ndarray) -> np.ndarray:
    """단일/배치 예측, 원 단위(N) 반환."""
    x_raw = np.atleast_2d(x_raw)
    xs = scaler_X.transform(x_raw)
    ys = model_obj.predict(xs).reshape(-1, 1)
    return scaler_y.inverse_transform(ys).ravel()


def benchmark_speed(tm: TrainedModels, solver_fn, n: int = 200) -> Dict[str, float]:
    """솔버 vs 서로게이트 추론 속도(샘플당 평균 시간)."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(tm.X_test), min(n, len(tm.X_test)), replace=False)
    Xs = tm.X_test[idx]
    X_raw = tm.scaler_X.inverse_transform(Xs)

    # 솔버
    t0 = time.perf_counter()
    for x in X_raw:
        solver_fn(x)
    t_solver = (time.perf_counter() - t0) / len(X_raw)

    # GPR
    t0 = time.perf_counter()
    tm.gpr.predict(Xs)
    t_gpr = (time.perf_counter() - t0) / len(Xs)

    # XGB
    t0 = time.perf_counter()
    tm.xgb.predict(Xs)
    t_xgb = (time.perf_counter() - t0) / len(Xs)

    return {
        "solver_per_sample_s": t_solver,
        "gpr_per_sample_s": t_gpr,
        "xgb_per_sample_s": t_xgb,
        "speedup_gpr": t_solver / t_gpr,
        "speedup_xgb": t_solver / t_xgb,
    }


def save(tm: TrainedModels, path: str):
    joblib.dump({
        "gpr": tm.gpr, "xgb": tm.xgb,
        "scaler_X": tm.scaler_X, "scaler_y": tm.scaler_y,
        "metrics": tm.metrics,
    }, path)
