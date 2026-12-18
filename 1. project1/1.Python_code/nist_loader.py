# nist_loader.py  ─ NIST Webbook 포화 테이블 CSV 파서
"""
NIST Webbook에서 다운로드한 포화 테이블 CSV 파일을 파싱합니다.

파일 컬럼 형식 (실제 다운로드 기준):
  Temperature (C), Pressure (MPa),
  Density (l, kg/m3), ..., Viscosity (l, cP), ..., Surf. Tension (l, N/m),
  Density (v, kg/m3), ..., Viscosity (v, cP), ...

※ (l, ...) = 액상(liquid),  (v, ...) = 기상(vapor)
※ Viscosity 단위: cP  →  Pa·s 로 변환 (÷ 1000)
※ Pressure 단위: MPa  →  kPa 로 변환 (× 1000)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


# ── 실제 CSV 컬럼명 → 내부 표준명 매핑 ─────────────────────────────────────────
# (l, ...) = 액상 기준 사용
_COL_MAP = {
    "Temperature (C)":          "temperature_C",
    "Pressure (MPa)":           "_pressure_MPa",        # → vapor_pressure_kPa
    "Density (l, kg/m3)":       "density_kg_m3",
    "Viscosity (l, cP)":        "_viscosity_cP",         # → dynamic_viscosity_Pa_s
    "Surf. Tension (l, N/m)":   "surface_tension_N_m",
}


def load_nist_file(
    path: str | Path,
    fluid: str,
    source_url: str = "https://webbook.nist.gov/chemistry/fluid/",
) -> pd.DataFrame:
    """
    NIST 포화 테이블 CSV → 표준 DataFrame 변환.

    Parameters
    ----------
    path      : CSV 파일 경로
    fluid     : 'water' | 'nitrogen' | 'oxygen'
    source_url: 메타데이터용 출처 URL

    Returns
    -------
    pd.DataFrame with columns:
      fluid, temperature_C, temperature_K,
      density_kg_m3, dynamic_viscosity_Pa_s,
      surface_tension_N_m, vapor_pressure_kPa,
      source_file, source_url
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NIST 데이터 파일을 찾을 수 없습니다: {path}")

    # ── 1. CSV 읽기 ─────────────────────────────────────────────────────────
    raw = pd.read_csv(path, encoding="utf-8-sig")   # BOM 처리 포함

    # ── 2. 필요한 컬럼만 선택 & 이름 변경 ────────────────────────────────────
    available = {k: v for k, v in _COL_MAP.items() if k in raw.columns}

    if "temperature_C" not in available.values():
        raise ValueError(
            f"온도 컬럼 'Temperature (C)'를 찾을 수 없습니다.\n"
            f"  파일: {path}\n"
            f"  감지된 컬럼: {list(raw.columns)}"
        )
    if "density_kg_m3" not in available.values():
        raise ValueError(
            f"밀도 컬럼 'Density (l, kg/m3)'를 찾을 수 없습니다.\n"
            f"  파일: {path}\n"
            f"  감지된 컬럼: {list(raw.columns)}"
        )

    df = raw[list(available.keys())].copy()
    df = df.rename(columns=available)

    # ── 3. 숫자 변환 (문자열 방어) ──────────────────────────────────────────
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── 4. 단위 변환 ────────────────────────────────────────────────────────
    # cP → Pa·s  (1 cP = 1e-3 Pa·s)
    if "_viscosity_cP" in df.columns:
        df["dynamic_viscosity_Pa_s"] = df["_viscosity_cP"] * 1e-3
        df = df.drop(columns=["_viscosity_cP"])
    else:
        df["dynamic_viscosity_Pa_s"] = np.nan

    # MPa → kPa  (포화압력)
    if "_pressure_MPa" in df.columns:
        df["vapor_pressure_kPa"] = df["_pressure_MPa"] * 1000.0
        df = df.drop(columns=["_pressure_MPa"])
    else:
        df["vapor_pressure_kPa"] = np.nan

    # surface_tension이 없는 경우 (N₂, O₂)
    if "surface_tension_N_m" not in df.columns:
        df["surface_tension_N_m"] = np.nan

    # ── 5. 파생 컬럼 ────────────────────────────────────────────────────────
    df["temperature_K"] = df["temperature_C"] + 273.15
    df["fluid"]         = fluid
    df["source_file"]   = path.name
    df["source_url"]    = source_url

    # ── 6. 유효 행 필터 & 정렬 ──────────────────────────────────────────────
    df = (df
          .dropna(subset=["temperature_C", "density_kg_m3"])
          .sort_values("temperature_C")
          .reset_index(drop=True))

    # ── 7. 최종 컬럼 순서 ───────────────────────────────────────────────────
    keep = [
        "fluid", "temperature_C", "temperature_K",
        "density_kg_m3", "dynamic_viscosity_Pa_s",
        "surface_tension_N_m", "vapor_pressure_kPa",
        "source_file", "source_url",
    ]
    for c in keep:
        if c not in df.columns:
            df[c] = np.nan

    return df[keep].copy()


def validate_nist_dataframe(df: pd.DataFrame, fluid: str) -> list[str]:
    """로드된 DataFrame 품질 검사. 경고 메시지 리스트 반환."""
    warnings: list[str] = []

    if len(df) < 5:
        warnings.append(f"⚠️ 데이터 행 수가 너무 적습니다 ({len(df)}행). 최소 5행 권장.")

    t_range = df["temperature_K"].max() - df["temperature_K"].min()
    if t_range < 10:
        warnings.append(f"⚠️ 온도 범위가 너무 좁습니다 ({t_range:.1f} K).")

    if df["density_kg_m3"].isna().all():
        warnings.append("❌ 밀도 데이터가 모두 NaN입니다. 컬럼명을 확인하세요.")

    if fluid == "water":
        if df["surface_tension_N_m"].isna().all():
            warnings.append("ℹ️ Water 파일에 표면장력(Surf. Tension) 데이터가 없습니다.")
        if df["vapor_pressure_kPa"].isna().all():
            warnings.append("ℹ️ Water 파일에 증기압(Pressure) 데이터가 없습니다.")

    return warnings
