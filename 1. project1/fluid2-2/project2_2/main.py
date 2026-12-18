#!/usr/bin/env python3
"""
main.py — 프로젝트 2-2 전체 파이프라인
=======================================
부력과 안정성의 실시간 시뮬레이션 및 신경망 기반 전복 예측

실행: python main.py

단계:
  1. 교재 예제 검증 (예제 2.12)
  2. 데이터 생성 (1,200 샘플)
  3. 신경망 학습 (회귀 + 분류)
  4. 교차 검증
  5. 시각화 (GZ 곡선, 히트맵, 모델 성능)
  6. 애니메이션 생성 (3종 단면)
"""

import sys
import os
import warnings
import numpy as np

warnings.filterwarnings('ignore')

# 프로젝트 루트를 path에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geometry import RectSection, TriSection, SemiCircSection
from hydrostatics import compute_gm_numerical, compute_gz, compute_gz_curve
from data_generator import generate_dataset
from model import prepare_data, train_regressor, train_classifier, cross_validate, save_models
from visualize import (
    plot_gz_curves, plot_gm_heatmap,
    plot_model_performance, create_combined_animation,
)


def banner(text):
    print("\n" + "█" * 70)
    print(f"  {text}")
    print("█" * 70)


# ═══════════════════════════════════════════
# STEP 0: 출력 디렉토리
# ═══════════════════════════════════════════
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════
# STEP 1: 교재 예제 검증
# ═══════════════════════════════════════════
def step1_verify():
    banner("STEP 1: 교재 예제 2.12 검증 (사각형 바지선)")

    # 예제 2.12: 바지선 폭 2L, 흘수선 깊이 H, G가 흘수선에 위치
    # GM = L²/(3H) - H/2
    # 안정 조건: L² > 3H²/2

    print("\n[검증 1] 예제 2.12 — 사각형 바지선")
    print("  공식: GM = L²/(3H) − H/2")
    print("  안정 조건: 2L > 2.45H\n")

    test_cases = [
        # (2L, H, 설명)
        (4.0, 1.0, "안정 (2L/H=4.0 > 2.45)"),
        (2.45, 1.0, "경계 (2L/H=2.45 ≈ 2.45)"),
        (2.0, 1.0, "불안정 (2L/H=2.0 < 2.45)"),
        (6.0, 2.0, "안정 (2L/H=3.0 > 2.45)"),
    ]

    all_pass = True
    for width, H, desc in test_cases:
        L = width / 2
        # 예제 2.12에서 G가 흘수선에 있으므로 KG = H
        # 이를 우리 모델에서: h를 적절히 설정하고 s를 조정
        # width=2L, 물체 높이를 H*2로 잡고 s=0.5 → draft=H, KG=H
        h_body = 2 * H
        s = 0.5  # draft = s*h = H
        sec = RectSection(b=width, h=h_body)

        gm_analytical = L**2 / (3 * H) - H / 2
        gm_numerical = compute_gm_numerical(sec, s, kg_offset=0.0)
        gm_formula = sec.analytical_GM(s, kg_offset=0.0)

        error = abs(gm_analytical - gm_numerical)
        error_pct = error / abs(gm_analytical) * 100 if abs(gm_analytical) > 1e-10 else 0

        ok = "✓" if error_pct < 1 else "✗"
        if error_pct >= 1:
            all_pass = False

        print(f"  {ok} 2L={width}m, H={H}m: {desc}")
        print(f"    해석해 GM = {gm_analytical:.6f} m")
        print(f"    수치해 GM = {gm_numerical:.6f} m")
        print(f"    공식  GM  = {gm_formula:.6f} m")
        print(f"    오차 = {error_pct:.4f}%\n")

    # 삼각형, 반원형 기본 검증
    print("[검증 2] 삼각형/반원형 기본 검증")

    sec_t = TriSection(alpha=np.radians(45), h=3.0)
    gm_t = sec_t.analytical_GM(0.5)
    gm_t_num = compute_gm_numerical(sec_t, 0.5)
    print(f"  삼각형 (α=45°, h=3m, s=0.5): GM_해석={gm_t:.4f}, GM_수치={gm_t_num:.4f}, "
          f"오차={abs(gm_t-gm_t_num):.6f}m")

    sec_s = SemiCircSection(R=2.0)
    gm_s = compute_gm_numerical(sec_s, 0.5)
    print(f"  반원형 (R=2m, s=0.5): GM_수치={gm_s:.4f}m")

    return all_pass


# ═══════════════════════════════════════════
# STEP 2: GZ 곡선 생성
# ═══════════════════════════════════════════
def step2_gz_curves():
    banner("STEP 2: GZ 곡선 생성 (3종 단면 비교)")

    sections = {
        'Rectangle (b=3, h=2, s=0.5)': (RectSection(3, 2), 0.5),
        'Triangle (α=45°, h=3, s=0.5)': (TriSection(np.radians(45), 3), 0.5),
        'Semicircle (R=2, s=0.5)': (SemiCircSection(2), 0.5),
    }

    curves = {}
    for label, (sec, s) in sections.items():
        print(f"  [{sec.name}] GZ 곡선 계산 중...")
        curve = compute_gz_curve(sec, s, kg_offset=0.0,
                                 theta_max=60, n_points=61)
        curves[label] = curve
        print(f"    GM(θ=0) = {curve['GM_eq'][0]:.4f}m, "
              f"GZ_max = {max(curve['GZ']):.4f}m")

    plot_gz_curves(curves, save_path=os.path.join(OUTPUT_DIR, "gz_curves.png"))
    return curves


# ═══════════════════════════════════════════
# STEP 3: 데이터 생성
# ═══════════════════════════════════════════
def step3_generate_data():
    banner("STEP 3: 학습 데이터 생성 (1,200 샘플)")

    df = generate_dataset(n_per_shape=400, seed=42)
    csv_path = os.path.join(OUTPUT_DIR, "training_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"  [저장] {csv_path}")
    return df


# ═══════════════════════════════════════════
# STEP 4: 모델 학습
# ═══════════════════════════════════════════
def step4_train(df):
    banner("STEP 4: 신경망 학습 (MLPRegressor + MLPClassifier)")

    data = prepare_data(df, test_size=0.2, seed=42)
    reg_result = train_regressor(data)
    clf_result = train_classifier(data)

    # 교차 검증
    cross_validate(df)

    # 모델 저장
    save_models(reg_result, clf_result, data, path=OUTPUT_DIR)

    return reg_result, clf_result, data


# ═══════════════════════════════════════════
# STEP 5: 시각화
# ═══════════════════════════════════════════
def step5_visualize(reg_result, clf_result, data):
    banner("STEP 5: 시각화 생성")

    print("  [1/2] 모델 성능 그래프...")
    plot_model_performance(
        reg_result, clf_result, data,
        save_path=os.path.join(OUTPUT_DIR, "model_performance.png")
    )

    print("  [2/2] GM 히트맵...")
    plot_gm_heatmap(
        RectSection, "b/h",
        save_path=os.path.join(OUTPUT_DIR, "gm_heatmap.png")
    )


# ═══════════════════════════════════════════
# STEP 6: 애니메이션
# ═══════════════════════════════════════════
def step6_animation():
    banner("STEP 6: 경사각 애니메이션 생성 (3종 통합, 3×2 레이아웃)")

    section_configs = [
        (RectSection(3, 2), 0.5, 0.0),
        (TriSection(np.radians(45), 3), 0.5, 0.0),
        (SemiCircSection(2), 0.5, 0.0),
    ]

    print("\n  [통합 GIF] 3행×2열 애니메이션 생성 중...")
    create_combined_animation(
        section_configs,
        theta_max=45, n_frames=91,
        save_path=os.path.join(OUTPUT_DIR, "animation_combined.gif")
    )


# ═══════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════
if __name__ == "__main__":
    banner("프로젝트 2-2: 부력과 안정성 시뮬레이션 + 신경망 전복 예측")
    print(f"  출력 디렉토리: {OUTPUT_DIR}")

    # 1) 교재 검증
    step1_verify()

    # 2) GZ 곡선
    step2_gz_curves()

    # 3) 데이터 생성
    df = step3_generate_data()

    # 4) 모델 학습
    reg_result, clf_result, data = step4_train(df)

    # 5) 시각화
    step5_visualize(reg_result, clf_result, data)

    # 6) 애니메이션
    step6_animation()

    banner("완료! 생성된 파일 목록")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith(('.png', '.gif', '.csv', '.pkl')):
            fpath = os.path.join(OUTPUT_DIR, f)
            size_kb = os.path.getsize(fpath) / 1024
            print(f"  📄 {f}  ({size_kb:.1f} KB)")
