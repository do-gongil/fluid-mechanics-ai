# Project 2-2 수행 결과: 부력과 안정성 시뮬레이션 + 신경망 기반 전복 예측

## 1. 구현 범위
- 단면 3종: rectangle, triangle, semicircle
- 경사각(heel angle)에 따른 잠긴 형상 재계산
- 부심(Center of Buoyancy) 추적
- 초기 메타센터 높이 GM 계산
- 3,000개 시뮬레이션 데이터 생성
- MLPRegressor / MLPClassifier 학습
- 복원모멘트 곡선 GIF 애니메이션 생성

## 2. 물리 모델
- 아르키메데스 원리: 잠긴 면적(단위 길이당)이 전체 단면적 x density_ratio와 같도록 물선을 조정
- 초기 GM:
  - KB = upright submerged centroid height
  - BM = I_waterplane / displaced_area
  - GM = KB + BM - KG
- 복원팔:
  - GZ = -x_B
- 복원모멘트:
  - M = rho_f * g * displaced_area * GZ

## 3. 모델 성능
- 샘플 수: 3000
- 안정 비율: 0.539
- GM 회귀 RMSE: 0.034960
- 정규화 RMSE (test GM range 기준): 0.531%
- 정규화 RMSE (mean |GM| 기준): 4.608%
- GM 회귀 R^2: 0.998800
- 안정/불안정 분류 정확도: 96.833%
- Confusion matrix: [[265, 11], [8, 316]]

## 4. 물리 검증
- small-angle 수치 GM 과 공식 GM 의 평균 상대오차:
  - 0.023%

## 5. 생성 파일
- gm_dataset.csv
- gm_regressor.joblib
- stability_classifier.joblib
- physics_validation.csv
- metrics.json
- summary_metrics.png
- righting_moment_animation.gif

## 6. 실행 방법
```bash
python buoyancy_stability_project.py
```

## 7. 해석
- GM > 0이면 초기 복원성이 존재하므로 안정으로 분류
- KG가 커질수록 GM이 감소하여 불안정 확률이 증가
- waterline beam 이 커질수록 BM = I/V 항이 증가하여 안정성이 증가하는 경향이 나타남
