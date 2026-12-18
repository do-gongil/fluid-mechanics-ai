# fluid_web_backend.py  ─ data/*.csv 자동 로드 · SI 단독 출력
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

from nist_loader import load_nist_file, validate_nist_dataframe

# 공통 플롯 스타일
PLOT_STYLE = {
    "title_size":        13,
    "label_size":        11,
    "tick_label_size":   10,
    "legend_font_size":  9,
    "data_marker_size":  15,   # 테이블 데이터 점
    "curve_line_width":  1.5,  # 모델 곡선 두께
    "input_marker_size": 200,   # 입력 온도 점
}

ROOT         = Path(__file__).resolve().parent
DATA_DIR     = ROOT / "data"
MODEL_DIR    = ROOT / "models_best"
METRICS_PATH = ROOT / "metrics_best_models.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── 실제 파일명 매핑 (data/ 폴더 기준) ─────────────────────────────────────────
FLUID_CSV: Dict[str, Path] = {
    "water":    DATA_DIR / "Water_nist.csv",
    "nitrogen": DATA_DIR / "N_nist.csv",
    "oxygen":   DATA_DIR / "O_nist.csv",       
}

# ── 메타데이터 ──────────────────────────────────────────────────────────────────
TARGET_SPECS: Dict[Tuple[str, str], Dict[str, bool]] = {
    ("water",    "density_kg_m3"):          {"log_target": False},
    ("water",    "dynamic_viscosity_Pa_s"): {"log_target": True},
    ("water",    "surface_tension_N_m"):    {"log_target": False},
    ("water",    "vapor_pressure_kPa"):     {"log_target": True},
    ("nitrogen", "density_kg_m3"):          {"log_target": True},
    ("nitrogen", "dynamic_viscosity_Pa_s"): {"log_target": True},
    ("nitrogen", "surface_tension_N_m"):    {"log_target": False},
    ("nitrogen", "vapor_pressure_kPa"):     {"log_target": True},
    ("oxygen",   "density_kg_m3"):          {"log_target": True},
    ("oxygen",   "dynamic_viscosity_Pa_s"): {"log_target": True},
    ("oxygen",   "surface_tension_N_m"):    {"log_target": False},
    ("oxygen",   "vapor_pressure_kPa"):     {"log_target": True},
}

PROPERTY_ORDER = [
    "density_kg_m3",
    "dynamic_viscosity_Pa_s",
    "surface_tension_N_m",
    "vapor_pressure_kPa",
]

PROPERTY_META = {
    "density_kg_m3": {
        "label": "Density", "label_kr": "밀도",
        "applicable": {"water", "nitrogen", "oxygen"},
        "si_unit": "kg/m³",
    },
    "dynamic_viscosity_Pa_s": {
        "label": "Dynamic viscosity", "label_kr": "동적 점성계수",
        "applicable": {"water", "nitrogen", "oxygen"},
        "si_unit": "Pa·s",
    },
    "surface_tension_N_m": {
        "label": "Surface tension", "label_kr": "표면장력",
        "applicable": {"water", "nitrogen", "oxygen"},
        "si_unit": "N/m",
    },
    "vapor_pressure_kPa": {
        "label": "Vapor pressure", "label_kr": "증기압",
        "applicable": {"water", "nitrogen", "oxygen"},
        "si_unit": "kPa",
    },
}

FLUID_META = {
    "water": {
        "label":    "Water (saturated liquid)",
        "label_kr": "물 (포화 액상)",
        "condition_note_kr": "NIST 포화 액상 데이터. 밀도·점성·표면장력·증기압 포함.",
    },
    "nitrogen": {
        "label":    "Nitrogen N₂ (saturated liquid)",
        "label_kr": "질소 N₂ (포화 액상)",
        "condition_note_kr": "NIST 질소 포화 액상 데이터. 밀도·점성·표면장력·증기압 포함",
    },
    "oxygen": {
        "label":    "Oxygen O₂ (saturated liquid)",
        "label_kr": "산소 O₂ (포화 액상)",
        "condition_note_kr": "NIST 산소 포화 액상 데이터. 밀도·점성·표면장력·증기압 포함",
    },
}

# ── ML 모델 정의 (기존 pipeline 틀 유지) ────────────────────────────────────────
def log10_func(y): return np.log10(y)
def pow10_func(y): return np.power(10.0, y)
def transform_logT(X): return np.log10(X)
def transform_invT(X): return 1.0 / X

def make_models(log_target: bool) -> Dict[str, object]:
    poly_ridge = Pipeline([
        ("poly",   PolynomialFeatures(degree=4, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge",  Ridge(alpha=1.0)),
    ])
    rf = RandomForestRegressor(
        n_estimators=500, random_state=42, min_samples_leaf=1, max_depth=None,
    )
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp",    MLPRegressor(
            hidden_layer_sizes=(64, 64), solver="lbfgs",
            activation="relu", max_iter=10000, random_state=42,
        )),
    ])
    poly_logT = Pipeline([
        ("logT",   FunctionTransformer(transform_logT, validate=True)),
        ("poly",   PolynomialFeatures(degree=3, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge",  Ridge(alpha=1e-3)),
    ])
    poly_invT = Pipeline([
        ("invT",   FunctionTransformer(transform_invT, validate=True)),
        ("poly",   PolynomialFeatures(degree=3, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge",  Ridge(alpha=1e-3)),
    ])
    base = {
        "poly_ridge":    poly_ridge,
        "random_forest": rf,
        "mlp":           mlp,
        "poly_logT":     poly_logT,
        "poly_invT":     poly_invT,
    }
    if log_target:
        return {
            n: TransformedTargetRegressor(
                regressor=m, func=log10_func, inverse_func=pow10_func
            )
            for n, m in base.items()
        }
    return base


# ── 데이터 로드 ──────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def load_dataset(fluid: str) -> pd.DataFrame:
    """data/ 폴더의 CSV 파일을 읽어 표준 DataFrame 반환."""
    path = FLUID_CSV.get(fluid)
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"'{fluid}' 데이터 파일이 없습니다.\n"
            f"  예상 경로: {path}\n"
            f"  data/ 폴더에 파일을 위치시키고 FLUID_CSV 경로를 확인하세요."
        )
    return load_nist_file(path, fluid)


# ── 모델 학습 / 로드 ─────────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def load_best_metrics() -> pd.DataFrame:
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH).copy()
    return pd.DataFrame(
        columns=["fluid", "property", "model", "r2", "rmse", "n_samples", "n_train", "n_test"]
    )


@lru_cache(maxsize=1)
def load_or_train_best_models() -> Dict[str, Dict[str, object]]:
    """
    저장된 모델(.joblib)이 있으면 로드, 없으면 기존 pipeline 틀로 학습 후 저장.
    학습 완료 후 metrics_best_models.csv 갱신.
    """
    models: Dict[str, Dict[str, object]] = {f: {} for f in FLUID_META}
    new_rows = []
    all_models_rows = []
    ALL_METRICS_PATH = MODEL_DIR / "metrics_all_models.csv"

    for (fluid, target), spec in TARGET_SPECS.items():
        log_target = spec["log_target"]
        model_path = MODEL_DIR / f"{fluid}_{target}_best_full.joblib"

        # 저장된 모델 로드 시도
        if model_path.exists():
            try:
                models[fluid][target] = joblib.load(model_path)
                continue
            except Exception:
                pass  # 손상 → 재학습

        # 데이터 로드
        try:
            subset = load_dataset(fluid).dropna(subset=[target]).copy()
        except FileNotFoundError:
            continue
        if len(subset) < 5:
            continue

        X = subset[["temperature_K"]].values
        y = subset[target].values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

        # 5개 모델 경쟁 → 최적 선택 (기존 pipeline 틀 유지)
        best_rmse, best_model, best_name, best_r2 = np.inf, None, "", np.nan
        for name, m in make_models(log_target).items():
            m2 = clone(m)
            m2.fit(X_tr, y_tr)
            pred = m2.predict(X_te)
            rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
            r2   = float(r2_score(y_te, pred))
            all_models_rows.append({
                "fluid": fluid, "property": target, "model": name,
                "r2": r2, "rmse": rmse,
                "n_samples": len(subset), "n_train": len(X_tr), "n_test": len(X_te),
            })

            if rmse < best_rmse:
                best_rmse, best_model, best_name, best_r2 = rmse, m2, name, r2

        # 전체 데이터로 재학습 후 저장
        best_model.fit(X, y)
        joblib.dump(best_model, model_path)
        models[fluid][target] = best_model
        new_rows.append({
            "fluid": fluid, "property": target, "model": best_name,
            "r2": best_r2, "rmse": best_rmse,
            "n_samples": len(subset), "n_train": len(X_tr), "n_test": len(X_te),
        })

    # metrics 파일 갱신
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        if METRICS_PATH.exists():
            old = pd.read_csv(METRICS_PATH)
            new_df = (pd.concat([old, new_df])
                      .drop_duplicates(["fluid", "property"])
                      .reset_index(drop=True))
        new_df.to_csv(METRICS_PATH, index=False)
        
    if all_models_rows:
        all_df = pd.DataFrame(all_models_rows)
        if ALL_METRICS_PATH.exists():
            old_all = pd.read_csv(ALL_METRICS_PATH)
            # 유체, 물성, 모델 이름이 겹치면 최신 데이터로 업데이트
            all_df = (pd.concat([old_all, all_df])
                      .drop_duplicates(["fluid", "property", "model"], keep="last")
                      .reset_index(drop=True))
        all_df.to_csv(ALL_METRICS_PATH, index=False)
    return models


# ── 유틸리티 ────────────────────────────────────────────────────────────────────
def temp_to_celsius(v: float, unit: str) -> float:
    if unit == "°C": return float(v)
    if unit == "K":  return float(v) - 273.15
    if unit == "°F": return (float(v) - 32.0) * 5.0 / 9.0
    raise ValueError(f"지원하지 않는 온도 단위: {unit}")

def celsius_to_unit(v_c: float, unit: str) -> float:
    if unit == "°C": return float(v_c)
    if unit == "K":  return float(v_c) + 273.15
    if unit == "°F": return float(v_c) * 9.0 / 5.0 + 32.0
    raise ValueError(f"지원하지 않는 온도 단위: {unit}")

def convert_property_value(prop: str, value: float) -> tuple[float, str]:
    """SI 단독 출력 — 단위 변환 없이 반환."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, "—"
    return float(value), PROPERTY_META[prop]["si_unit"]

def format_number(value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    v = float(value)
    m = abs(v)
    if m == 0:    return "0"
    if m >= 1000: return f"{v:,.2f}"
    if m >= 100:  return f"{v:.3f}"
    if m >= 1:    return f"{v:.5f}"
    if m >= 0.01: return f"{v:.6f}"
    return f"{v:.3e}"

def get_valid_range(fluid: str, unit: str = "°C") -> tuple[float, float]:
    df = load_dataset(fluid)
    return (celsius_to_unit(df["temperature_C"].min(), unit),
            celsius_to_unit(df["temperature_C"].max(), unit))

def get_range_message(fluid: str, input_unit: str) -> str:
    try:
        lo, hi = get_valid_range(fluid, input_unit)
        range_str = f"{format_number(lo)} {input_unit} ~ {format_number(hi)} {input_unit}"
    except FileNotFoundError:
        range_str = "⚠️ 데이터 파일 없음 — data/ 폴더를 확인하세요"
    meta = FLUID_META[fluid]
    return (
        f"**유효 입력 범위:** {range_str}\n"
        f"**조건:** {meta['condition_note_kr']}\n"
        f"**출처:** [NIST Webbook](https://webbook.nist.gov/chemistry/fluid/)"
    )


# ── 예측 결과 빌더 ───────────────────────────────────────────────────────────────
def build_summary_markdown(fluid, input_temp, input_unit, temp_c, extrapolation):
    df    = load_dataset(fluid)
    min_c = float(df["temperature_C"].min())
    max_c = float(df["temperature_C"].max())
    src   = str(df["source_file"].dropna().iloc[0]) if "source_file" in df.columns else "N/A"
    mode  = "⚠️ 외삽 경고" if extrapolation else "✅ 학습 범위 내"
    return (
        f"### 예측 요약\n"
        f"- 유체: **{FLUID_META[fluid]['label_kr']}**\n"
        f"- 입력 온도: **{format_number(input_temp)} {input_unit}**"
        f"  → **{format_number(temp_c)} °C / {format_number(temp_c+273.15)} K**\n"
        f"- 데이터 범위: **{format_number(min_c)} °C ~ {format_number(max_c)} °C**\n"
        f"- 상태: **{mode}**\n"
        f"- 데이터 파일: `{src}`\n"
        f"- 출처: [NIST Webbook](https://webbook.nist.gov/chemistry/fluid/)\n"
        f"- 출력 단위계: **SI 단독**"
    )


def build_prediction_table(fluid: str, temp_c: float) -> pd.DataFrame:
    temp_k  = temp_c + 273.15
    models  = load_or_train_best_models()
    metrics = load_best_metrics()
    df      = load_dataset(fluid)

    nearest_idx  = (df["temperature_C"] - temp_c).abs().idxmin()
    nearest_row  = df.loc[nearest_idx]
    nearest_temp = float(nearest_row["temperature_C"])

    rows = []
    for prop in PROPERTY_ORDER:
        meta       = PROPERTY_META[prop]
        applicable = fluid in meta["applicable"]
        mrow       = metrics[(metrics["fluid"] == fluid) & (metrics["property"] == prop)]

        if not applicable or prop not in models.get(fluid, {}):
            rows.append({
                "물성": meta["label_kr"], "예측값": "N/A", "단위(SI)": meta["si_unit"],
                f"근접값(@{format_number(nearest_temp)}°C)": "N/A",
                "오차(%)": "N/A", "모델": "N/A", "R²": "N/A", "RMSE": "N/A",
            })
            continue

        model     = models[fluid][prop]
        pred_raw  = float(model.predict(np.array([[temp_k]]))[0])
        table_raw = float(nearest_row[prop]) if not pd.isna(nearest_row[prop]) else np.nan
        pred_v, u = convert_property_value(prop, pred_raw)
        table_v,_ = convert_property_value(prop, table_raw)
        rel_diff  = (np.nan if (np.isnan(table_raw) or table_raw == 0)
                     else (pred_raw - table_raw) / table_raw * 100.0)

        r2       = float(mrow.iloc[0]["r2"])   if not mrow.empty else np.nan
        rmse_v,_ = convert_property_value(prop, float(mrow.iloc[0]["rmse"]) if not mrow.empty else np.nan)
        mname    = str(mrow.iloc[0]["model"]) if not mrow.empty else "N/A"

        rows.append({
            "물성": meta["label_kr"], "예측값": format_number(pred_v), "단위(SI)": u,
            f"근접값(@{format_number(nearest_temp)}°C)": format_number(table_v),
            "오차(%)": format_number(rel_diff), "모델": mname,
            "R²": format_number(r2), "RMSE": format_number(rmse_v),
        })
    return pd.DataFrame(rows)


def build_metrics_table(fluid: str) -> pd.DataFrame:
    metrics = load_best_metrics()
    rows = []
    for row in metrics[metrics["fluid"] == fluid].to_dict(orient="records"):
        prop   = row["property"]
        rv, ru = convert_property_value(prop, float(row["rmse"]))
        rows.append({
            "물성": PROPERTY_META[prop]["label_kr"],
            "최적 모델": row["model"],
            "R²": format_number(float(row["r2"])),
            "RMSE": f"{format_number(rv)}",
            "샘플수": int(row["n_samples"]),
        })
    return pd.DataFrame(rows)


def build_property_figure(fluid: str, temp_c: float, input_unit: str):
    df     = load_dataset(fluid)
    models = load_or_train_best_models()
    props  = [
        p for p in PROPERTY_ORDER
        if fluid in PROPERTY_META[p]["applicable"] and p in models.get(fluid, {})
    ]
    ncols = 2
    nrows = math.ceil(len(props) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 4.8 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, prop in zip(axes, props):
        subset = df.dropna(subset=[prop]).copy()
        model  = models[fluid][prop]
        tgc    = np.linspace(float(subset["temperature_C"].min()),
                             float(subset["temperature_C"].max()), 400)
        tgk    = (tgc + 273.15).reshape(-1, 1)
        pg     = model.predict(tgk)
        pp     = float(model.predict(np.array([[temp_c + 273.15]]))[0])

        xd = np.array([celsius_to_unit(v, input_unit) for v in subset["temperature_C"].values])
        xg = np.array([celsius_to_unit(v, input_unit) for v in tgc])
        xp = celsius_to_unit(temp_c, input_unit)
        yd = [convert_property_value(prop, v)[0] for v in subset[prop].values]
        yg = [convert_property_value(prop, v)[0] for v in pg]
        yp, u = convert_property_value(prop, pp)

        ax.scatter(xd, yd, s=PLOT_STYLE["data_marker_size"], color="green", label="NIST data")
        ax.plot(xg, yg, lw=PLOT_STYLE["curve_line_width"], label="Best model")
        ax.scatter([xp], [yp], s=PLOT_STYLE["input_marker_size"], marker="x", color="red", label="Prediction")
        ax.set_title(PROPERTY_META[prop]["label"], fontsize=PLOT_STYLE["label_size"])
        ax.set_xlabel(f"Temperature ({input_unit})", fontsize=PLOT_STYLE["label_size"])
        ax.set_ylabel(f"{PROPERTY_META[prop]['label']} [{u}]", fontsize=PLOT_STYLE["label_size"])
        ax.grid(True, alpha=0.25)
        ax.legend()

    for ax in axes[len(props):]:
        fig.delaxes(ax)
    fig.suptitle(
        f"{FLUID_META[fluid]['label']} — NIST CSV 기반 (SI)",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    return fig


def run_prediction(fluid: str, input_temp: float, input_unit: str):
    temp_c = temp_to_celsius(input_temp, input_unit)
    lo, hi = get_valid_range(fluid, "°C")
    extrap = temp_c < lo or temp_c > hi

    summary  = build_summary_markdown(fluid, input_temp, input_unit, temp_c, extrap)
    pred_t   = build_prediction_table(fluid, temp_c)
    met_t    = build_metrics_table(fluid)
    fig      = build_property_figure(fluid, temp_c, input_unit)
    status   = (
        "**⚠️ 주의:** 학습 범위 외 입력. 외삽 예측이므로 신뢰도 낮음."
        if extrap else "✅ 학습 데이터 범위 내 입력."
    )
    return summary, pred_t, fig, met_t, status
