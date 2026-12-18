"""
data_generator.py — 신경망 학습용 데이터 생성 (1,050+ 샘플)
============================================================
3종 단면 × 다양한 파라미터 조합으로 GM 값과 안정성 라벨을 생성한다.

파라미터 범위:
  - 사각형: b/h = 0.5~5.0, s = 0.1~0.95
  - 삼각형: α = 15°~75°, h = 1~5m, s = 0.1~0.95
  - 반원형: R = 0.5~5.0m, s = 0.1~0.95
  - KG 오프셋: -0.2 ~ +0.2
"""

import numpy as np
import pandas as pd
from geometry import RectSection, TriSection, SemiCircSection
from hydrostatics import compute_gm_numerical


def generate_dataset(n_per_shape: int = 400, seed: int = 42) -> pd.DataFrame:
    """
    학습 데이터셋 생성.

    Parameters
    ----------
    n_per_shape : int
        단면 형상당 생성할 샘플 수 (총 = 3 × n_per_shape)
    seed : int
        재현성을 위한 난수 시드

    Returns
    -------
    pd.DataFrame
        columns: shape_rect, shape_tri, shape_semi (one-hot),
                 density_ratio, aspect_ratio, kg_offset,
                 GM, stable
    """
    rng = np.random.default_rng(seed)
    records = []

    # ── 사각형 ──
    for _ in range(n_per_shape):
        s = rng.uniform(0.1, 0.95)
        bh_ratio = rng.uniform(0.5, 5.0)    # b/h 비
        kg_off = rng.uniform(-0.2, 0.2)
        h = rng.uniform(1.0, 5.0)
        b = bh_ratio * h

        sec = RectSection(b, h)
        try:
            gm = sec.analytical_GM(s, kg_off)
        except Exception:
            continue

        records.append({
            'shape_rect': 1, 'shape_tri': 0, 'shape_semi': 0,
            'density_ratio': s,
            'aspect_ratio': bh_ratio,
            'kg_offset': kg_off,
            'GM': gm,
            'stable': int(gm > 0),
        })

    # ── 삼각형 ──
    for _ in range(n_per_shape):
        s = rng.uniform(0.1, 0.95)
        alpha_deg = rng.uniform(15, 75)
        alpha = np.radians(alpha_deg)
        kg_off = rng.uniform(-0.2, 0.2)
        h = rng.uniform(1.0, 5.0)

        # aspect_ratio 정의: 상단 폭 / 높이
        w_top = h * np.tan(alpha)
        aspect = 2 * w_top / h  # 전체 상단 폭 / 높이

        sec = TriSection(alpha, h)
        try:
            gm = sec.analytical_GM(s, kg_off)
        except Exception:
            continue

        records.append({
            'shape_rect': 0, 'shape_tri': 1, 'shape_semi': 0,
            'density_ratio': s,
            'aspect_ratio': aspect,
            'kg_offset': kg_off,
            'GM': gm,
            'stable': int(gm > 0),
        })

    # ── 반원형 ──
    for _ in range(n_per_shape):
        s = rng.uniform(0.1, 0.95)
        kg_off = rng.uniform(-0.2, 0.2)
        R = rng.uniform(0.5, 5.0)

        # aspect_ratio 정의: 지름 / 높이 = 2R / R = 2 (고정이지만 R 값으로 변환)
        aspect = 2.0  # 반원은 고정, 대신 R을 정규화하여 사용

        sec = SemiCircSection(R)
        try:
            gm = compute_gm_numerical(sec, s, kg_off)
        except Exception:
            continue

        # R을 aspect_ratio에 반영 (정규화: R/R_max)
        aspect = 2 * R / 5.0  # 0.2 ~ 2.0 범위

        records.append({
            'shape_rect': 0, 'shape_tri': 0, 'shape_semi': 1,
            'density_ratio': s,
            'aspect_ratio': aspect,
            'kg_offset': kg_off,
            'GM': gm,
            'stable': int(gm > 0),
        })

    df = pd.DataFrame(records)

    print(f"[데이터 생성 완료] 총 {len(df)}개 샘플")
    print(f"  사각형: {(df['shape_rect']==1).sum()}")
    print(f"  삼각형: {(df['shape_tri']==1).sum()}")
    print(f"  반원형: {(df['shape_semi']==1).sum()}")
    print(f"  안정: {(df['stable']==1).sum()} / 불안정: {(df['stable']==0).sum()}")
    print(f"  GM 범위: [{df['GM'].min():.4f}, {df['GM'].max():.4f}]")

    return df


if __name__ == "__main__":
    df = generate_dataset(n_per_shape=400)
    df.to_csv("training_data.csv", index=False)
    print("\n[저장] training_data.csv")
