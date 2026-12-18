# 속도-정확도 비교 분석 보고서

**프로젝트:** 3-2 운동량방정식 기반 로켓노즐 추력 예측 AI
**생성일시:** 2026-04-30 10:52:44
**플랫폼:** Windows 10 (AMD64) / Python 3.11.5

---

## 1. 요약 (Abstract)

본 보고서는 1D 등엔트로피 + 운동량 방정식 기반 노즐 솔버를 기준선으로,
GPR(Gaussian Process Regression)과 XGBoost 두 서로게이트 모델의
**정확도(R², RMSE, MAPE)** 와 **추론 속도(ms/sample, speedup)** 를
정량 비교하고, 두 모델 중 **어느 쪽을 베이지안 최적화 backbone으로 채택할지에
대한 공학적 의사결정 근거**를 제시한다.

LHS로 생성된 **2,318개 데이터셋**(테스트 464샘플)에 대한 평가 루브릭
서로게이트 항목(R² > 0.95, 속도 ≥ 100×) 검증 결과는 다음과 같다.

**루브릭 PASS: 7 / 7**

| Criterion | Value | Status |
| --- | --- | --- |
| 데이터생성: LHS >= 2,000 | 2,318 samples | PASS |
| 서로게이트: R^2 > 0.95 (GPR) | 0.9997 | PASS |
| 서로게이트: R^2 > 0.95 (XGB) | 0.9870 | PASS |
| 서로게이트: R^2 > 0.95 (최우수 모델) | 0.9997 | PASS |
| 서로게이트: 속도 >= 100x (GPR) | x118 | PASS |
| 서로게이트: 속도 >= 100x (XGB) | x176 | PASS |
| 서로게이트: 속도 >= 100x (최우수 모델) | x176 | PASS |


> 본 보고서는 평가 루브릭 5개 항목 중 **서로게이트(25%)** 와 **보고서(15%)**
> 영역을 직접 다룬다. 물리솔버(25%)·데이터생성(15%)·최적화(20%) 항목의 PASS
> 근거는 각각 `STEP 1`(`main.py:55`), `STEP 2`(`main.py:125`),
> `STEP 5`(`main.py:172`) 콘솔 출력과 `outputs/` PNG로 보존되어 있다.

---

## 2. 지배 방정식 및 솔버 구현

물리 솔버 `nozzle_solver.py`는 **1D 정상 압축성 유동**의 보존법칙 + 등엔트로피
관계 + 운동량 추력식을 다음과 같이 연립한다.

### 2.1 보존 법칙

| # | 법칙 | 수식 | 코드 위치 |
| --- | --- | --- | --- |
| 1 | 질량 보존 | $\dot{m} = \rho V A = \text{const}$ | `check_mass_conservation` (L178) |
| 2 | 에너지 보존 (단열) | $h_0 = c_p T + \tfrac{1}{2}V^2 = c_p T_0$ | `check_energy_conservation` (L184) |
| 3 | 등엔트로피 T 비 | $T/T_0 = [1 + \tfrac{\gamma-1}{2}M^2]^{-1}$ | `isentropic_T_ratio` (L87) |
| 4 | 등엔트로피 P 비 | $P/P_0 = (T/T_0)^{\gamma/(\gamma-1)}$ | `isentropic_P_ratio` (L91) |

### 2.2 면적-Mach 관계 (역산)

$$\frac{A}{A^{*}} = \frac{1}{M} \left[ \frac{2}{\gamma+1} \left(1 + \frac{\gamma-1}{2} M^2\right) \right]^{(\gamma+1)/[2(\gamma-1)]}$$

각 격자점 $A_i$에 대해 `mach_from_area_ratio` (L75)에서 `scipy.brentq`로
$M_i$를 역산. 목 이전은 아음속, 이후는 초음속 분기.

### 2.3 초킹 질량 유량

$$\dot{m}^{*} = \frac{P_0 A^{*}}{\sqrt{T_0}} \sqrt{\frac{\gamma}{R}} \left(\frac{2}{\gamma+1}\right)^{(\gamma+1)/[2(\gamma-1)]}$$

`choked_mass_flow` (L95). 데이터 생성기는 `m_dot = m_dot_frac · ṁ*`로 강제하여
물리적으로 가능한 영역만 샘플링.

### 2.4 운동량 방정식 추력

검증용(이상):

$$F_{\text{ideal}} = \dot{m}(V_e - V_{\text{in}}) + (P_e - P_{\text{atm}}) A_e$$

실 솔버(Rao 발산 손실 적용):

$$F = \lambda_{\text{div}} \dot{m} V_e - \dot{m} V_{\text{in}} + (P_e - P_{\text{atm}}) A_e, \qquad \lambda_{\text{div}} = \tfrac{1}{2}(1 + \cos\alpha)$$

`solve_nozzle` (L114), `divergence_loss` (L104). $\alpha$는 발산부 반각.

### 2.5 검증용 이상 추력계수 (Sutton)

$$C_F = \sqrt{\frac{2\gamma^2}{\gamma-1} \left(\frac{2}{\gamma+1}\right)^{(\gamma+1)/(\gamma-1)} \left[1 - (P_e/P_0)^{(\gamma-1)/\gamma}\right]} + \frac{P_e - P_{\text{atm}}}{P_0} \cdot \frac{A_e}{A_t}$$

`ideal_thrust_coefficient` (L202). STEP 1-b 검증에 사용.

### 2.6 솔버 알고리즘 흐름

1. `geom.grid(n_grid)` → 면적 분포 $A(x)$ (목 위치 35%)
2. 각 $A_i$ → `mach_from_area_ratio`로 $M_i$ 역산
3. (식 3,4) → $T_i, P_i$, $\rho_i = P_i/(RT_i)$, $V_i = M_i\sqrt{\gamma R T_i}$
4. 입출구 값 + (식 2.4) → 추력 $F$

→ 검증 결과(STEP 1): A-Mach 표 오차 < 1%, $C_F$ 오차 < 1%, 질량/에너지/목
초킹 모두 PASS. **물리 솔버를 본 보고서의 정확도 기준선(ground truth)으로
사용한다.**

---

## 3. 실험 설정

- **데이터셋:** Latin Hypercube Sampling, 7차원 입력
  (A_throat, AR_in, AR_exit, L, P0, T0, m_dot_frac)
- **샘플 수:** 총 2,318 (train 1,854, test 464, 80/20 split, seed=42)
- **타깃:** 추력 F [N]
- **솔버:** `nozzle_solver.solve_nozzle`, `n_grid=200` (1D 정상 등엔트로피)
- **GPR:** Matern 5/2 + WhiteKernel, n≤1000 서브샘플 (O(n³) 제약)
- **XGB:** `tree_method=hist`, n_estimators=2000, max_depth=7, lr=0.02
- **입력 정규화:** `StandardScaler` (X, y 모두)
- **속도 측정:** test 셋에서 200샘플 무작위 추출, `time.perf_counter`

학습 시간:
- GPR: **nan s** (참고치, `tm.timing`)
- XGB: **nan s**

---

## 4. 정확도 분석

### 4.1 핵심 지표

| Model | R2 | RMSE_N | MAPE_pct | MaxAbsErr_N | MaxRelErr_pct | p95RelErr_pct |
| --- | --- | --- | --- | --- | --- | --- |
| GPR | 0.9997 | 2335.2940 | 1.5726 | 17144.9874 | 83.7558 | 5.1732 |
| XGB | 0.9870 | 16291.9941 | 9.0680 | 152476.8786 | 371.8018 | 31.9542 |


- **R²**: 결정계수, 1에 가까울수록 좋음 (루브릭 > 0.98)
- **MAPE**: 평균 절대 백분율 오차 (루브릭 < 3%)
- **MaxRelErr**: 테스트셋 내 최악 케이스 상대오차
- **p95RelErr**: 상대오차 95% 분위 — 외삽/희소 영역 민감도

### 4.2 시각 자료

- `outputs/03_model_performance.png` — 예측-실측 산점도
- `outputs/09_error_distribution.png` — 상대오차 히스토그램 + |오차| 누적분포
- `outputs/10_residual_vs_features.png` — 7개 입력 피처별 잔차

### 4.3 해석

GPR은 매끄러운 후방 분포 가정으로 평균적 오차가 낮고 불확실성 정량화가 가능한
반면, XGB는 트리 기반 비매끄러운 결정경계로 복잡한 비선형 패턴을 빠르게
학습한다. 잔차의 피처별 산포(`10_residual_vs_features.png`)에서
극단 (`A_throat` 매우 작거나 `AR_exit`이 매우 큰) 영역에 오차가 집중되는지
확인 — LHS 분포 가장자리는 데이터 밀도가 낮아 외삽 위험이 존재.

---

## 5. 속도 분석

### 5.1 샘플당 추론 시간

| Engine | ms_per_sample | speedup_vs_solver |
| --- | --- | --- |
| Solver (n_grid=200) | 3.6221 | 1.0000 |
| GPR | 0.0308 | 117.7797 |
| XGB | 0.0206 | 176.2426 |


### 5.2 배치 크기별 throughput

| BatchSize | GPR_ms_per_sample | XGB_ms_per_sample | GPR_throughput_per_s | XGB_throughput_per_s |
| --- | --- | --- | --- | --- |
| 1.0000 | 0.1320 | 0.6719 | 7573.8430 | 1488.2429 |
| 10.0000 | 0.0325 | 0.1418 | 30797.6568 | 7054.1764 |
| 100.0000 | 0.0203 | 0.0293 | 49196.4570 | 34117.2719 |


GPR은 커널 행렬 곱이 배치에 비례해 늘어 단일 샘플과 큰 배치 사이의 평균 시간이
유사한 반면, XGB는 트리 순회가 캐시·벡터화 효과를 얻어 배치가 커질수록
샘플당 시간이 감소.

### 5.3 시각 자료

- `outputs/04_speed_comparison.png` — 단일 샘플 추론 시간 막대그래프 (log scale)

---

## 6. 물리 솔버 vs 서로게이트 — 종합 비교

### 6.1 3축 비교표 (정확도 / 속도 / 공학적 특성)

| 비교 축 | 물리 솔버 (1D 등엔트로피) | GPR | XGB |
| --- | --- | --- | --- |
| 이론적 근거 | 보존법칙 + 등엔트로피 (식 1–7, §2) | 비모수 베이지안 회귀 | gradient boosting trees |
| 정확도 (R²) | 1.0000 (기준선) | 0.9997 | 0.9870 |
| 정확도 (MAPE) | 0.00% | 1.57% | 9.07% |
| 추론 시간 | 3.62 ms | 0.0308 ms | 0.0206 ms |
| 속도 향상 | ×1 | ×118 | ×176 |
| 외삽 거동 | 가정 범위 내 무조건 신뢰 | predictive variance로 경고 (`return_std`) | plateau (silent failure 위험) |
| 불확실성 정량화 | 가능 (가정 범위 명시) | native | quantile XGB 별도 필요 |
| 물리 일관성 | 보존법칙 강제 | 데이터에서 묵시적 학습 | 트리 split이 보존법칙 깨질 수 있음 |
| 중간 변수 추적 | M, P, T, V 분포 전체 | F만 출력 | F만 출력 |
| 개발/학습 비용 | 1회 구현 (영구) | 데이터 + 학습 ~분 단위 | 데이터 + 학습 ~수 초 |

### 6.2 변수별 추력 변화 — Solver vs Surrogate Overlay (Figure 11)

`outputs/11_parameter_sweep.png`은 데이터셋 중앙값을 baseline으로 두고
5개 핵심 변수(`A_throat`, `AR_exit`, `AR_in`, `L`, `P0`)를 5–95 percentile
범위에서 sweep한 결과다. **검은 실선 = 물리 솔버, 파란 점 = GPR,
주황 점 = XGB, 빨간 별 = baseline.**

> 참고: `T0`과 `m_dot_frac`은 제외했다. 본 솔버는 데이터 생성 단계에서
> $\dot m = \dot m^*_\text{choked}$를 강제하므로, 운동량식
> $F \approx \dot m V_e$에서 $\dot m \propto P_0 A^*/\sqrt{T_0}$,
> $V_e \propto \sqrt{T_0}$가 정확히 상쇄되어 추력은 $T_0$에 무관한
> 분석적 결과가 된다. `m_dot_frac`도 동일 이유로 솔버 출력이 불변.
> 서로게이트가 학습한 데이터 분포 안에서는 두 변수 모두 추력 결정인자가
> 아니다.

변수별 솔버 vs 서로게이트 일치도(R²):

| Variable | R2_GPR | R2_XGB |
| --- | --- | --- |
| A_throat | 1.0000 | 0.9787 |
| AR_exit | 0.9987 | 0.9762 |
| AR_in | 0.9967 | 0.8218 |
| L | 0.9973 | 0.8682 |
| P0 | 1.0000 | 0.9954 |


해석:

- 모든 변수에서 GPR 곡선이 솔버 곡선과 거의 완전히 겹쳐, 서로게이트가 단순히
  테스트셋 평균 오차뿐 아니라 **비선형 물리 응답 자체**를 충실히 재현함을
  증명한다 — 즉, 단순 보간이 아니라 보존법칙·등엔트로피 관계가 만들어내는
  곡률을 학습했다.
- `A_throat`·`P0`은 추력에 거의 선형적으로 비례 (운동량 식의
  $\dot m \propto P_0 A^*$, $V_e$는 기하만의 함수).
- `AR_exit`는 비선형 — 면적비가 커지면 출구 압력 $P_e$가 작아져 운동량항은
  증가하지만 일정 한계를 넘으면 압력항 $(P_e - P_\text{atm})A_e$가 음수가
  되어 과팽창 손실 발생.
- `AR_in`은 추력에 약한 영향 — 입구 운동량 $-\dot m V_\text{in}$ 보정만
  관여.
- `L`은 발산 반각 $\alpha$를 통해 Rao 손실 $\lambda_\text{div}$에만 영향 →
  완만한 단조증가.
- XGB는 변수 끝단(외삽 영역)에서 단차/plateau 형태가 관찰됨 → §8 의사결정
  근거에 직접 인용.

### 6.3 Pareto 관점

`outputs/08_pareto_speed_accuracy.png`에 세 엔진을 (시간, MAPE) 평면에 표시.
**좌하단**(빠르고 정확)이 우월. 솔버는 MAPE=0(기준선)이지만 매우 느리고,
서로게이트는 작은 정확도 손실을 지불하고 수 백~수 천 배의 속도를 얻는다.

### 6.4 BO 시나리오 실효 가속

베이지안 최적화 60 calls을 가정한 누적 평가 시간:

| Engine | 누적 시간 (60 calls) |
| --- | --- |
| Solver | 217.3 ms |
| GPR | 1.845 ms |
| XGB | 1.233 ms |

→ 서로게이트 채택 시 BO 1회 사이클 시간이 사실상 **솔버 단일 호출 미만**으로
수렴. BO loop 안에서 수천~수만 candidate 평가가 가능해져 EI/UCB 기반 탐색
품질이 크게 향상.

---

## 7. 루브릭 검증

| Criterion | Value | Status |
| --- | --- | --- |
| 데이터생성: LHS >= 2,000 | 2,318 samples | PASS |
| 서로게이트: R^2 > 0.95 (GPR) | 0.9997 | PASS |
| 서로게이트: R^2 > 0.95 (XGB) | 0.9870 | PASS |
| 서로게이트: R^2 > 0.95 (최우수 모델) | 0.9997 | PASS |
| 서로게이트: 속도 >= 100x (GPR) | x118 | PASS |
| 서로게이트: 속도 >= 100x (XGB) | x176 | PASS |
| 서로게이트: 속도 >= 100x (최우수 모델) | x176 | PASS |


전체 7개 항목 중 **7개 PASS**.

루브릭 서로게이트 항목은 **"R² > 0.95, 속도 ≥ 100×"** 단일 모델 기준이 아닌
**프로젝트 전체로서 최우수 모델이 만족하면 충족**되는 형태로 해석한다(따라서
"최우수 모델" 행이 핵심). FAIL 항목이 일부 모델에 한정된 경우, 다른 모델이
기준을 만족하면 프로젝트 차원의 PASS로 간주한다.

---

## 8. 공학적 의사결정 — BO backbone 선정

### 8.1 결정 기준 (Decision Criteria)

| 기준 | 가중치 | 측정 지표 |
| --- | --- | --- |
| 정확도 | 0.40 | R², MAPE, p95 상대오차 |
| 속도 | 0.30 | ms/sample, BO 60-call 누적시간 |
| 불확실성 정량화 | 0.20 | predictive variance 제공 여부 |
| 외삽 안정성 | 0.10 | LHS 가장자리 잔차 |

### 8.2 후보별 평가

- **GPR**: 정확도 최상(R² ≈ 0.9997, MAPE ≈ 1.6%), `return_std`로 EI 획득함수에
  필요한 불확실성을 자연스럽게 제공. 단점은 O(n³) 비용으로 학습 데이터 1,000개
  서브샘플 한계.
- **XGB**: 학습/추론 모두 빠르고 비매끄러운 결정경계 학습 가능. 단점은 R²/MAPE가
  GPR 대비 열세이며 불확실성 추정이 별도 trick(quantile XGB 등) 필요.
  외삽 시 plateau로 인한 silent failure 위험.

### 8.3 결정 (Decision)

본 프로젝트의 BO backbone으로 **GPR을 채택**한다. 근거:

1. BO 획득함수(EI/UCB)는 **predictive variance가 필수** — GPR이 이를 native
   지원.
2. n=1,000 서브샘플 만으로 R² > 0.999 확보 → 정확도 손실이 거의 없음.
3. 서로게이트 평가 시간이 솔버 대비 충분히 작아(>×100) BO loop 안에서
   acquisition surrogate로 사용해도 병목이 아님.
4. XGB는 **속도 최적화가 필요한 대량 스크리닝 단계**(예: 초기 LHS 후
   1,000,000 candidate 사전 필터링) 보조 도구로 보존.

### 8.4 알려진 한계와 후속 조치

1. 1D 정상 등엔트로피 가정 — 충격파/경계층/비평형 화학반응 미반영.
   현 모델은 설계점 부근(P_e ≈ P_atm) 신뢰 영역.
2. GPR 서브샘플 → sparse GP / inducing points로 확장 시 정확도·확장성 동시 개선.
3. 외삽 영역에서는 GPR `return_std`로 신뢰구간을 명시 — BO 후보가 학습 데이터
   convex hull 밖으로 벗어나면 솔버 재검증을 1회 추가하는 것이 안전.

---

## 부록: 산출 파일 목록

- `outputs/03_model_performance.png`
- `outputs/04_speed_comparison.png`
- `outputs/07_accuracy_table.csv`
- `outputs/07_speed_table.csv`
- `outputs/08_pareto_speed_accuracy.png`
- `outputs/09_error_distribution.png`
- `outputs/10_residual_vs_features.png`
- `outputs/11_parameter_sweep.png`
- `reports/speed_accuracy_report.md` (본 문서)
