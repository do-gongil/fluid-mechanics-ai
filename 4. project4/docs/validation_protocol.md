# Validation Protocol — Rubric A 합격 기준

> 본 문서는 **정확도 검증 (25%)** 과 **물리적 분석 (20%)** 의 A 등급 판정 기준을 사전에 못박는다.
> 모든 결과 표/그림은 본 프로토콜대로 산출되어야 한다.

---

## 1. 검증 grid 정의

| 케이스 | x grid | y grid | 점 개수 |
|---|---|---|---|
| Poiseuille | linspace(0, 1, 50) | linspace(-1, 1, 50) | 2,500 |
| Couette    | linspace(0, 1, 50) | linspace(0, 1, 50)  | 2,500 |

해석해는 `src/analytic.py`에서 동일 grid로 평가.

---

## 2. 정량 메트릭

### 2.1 L2 상대 오차 (요구: < 5%, 목표: < 1%)

$$
\varepsilon_\phi = \frac{\sqrt{\frac{1}{N}\sum_{i}(\phi^{\text{pred}}_i - \phi^{\text{exact}}_i)^2}}{\sqrt{\frac{1}{N}\sum_i (\phi^{\text{exact}}_i)^2}} \times 100\,\%
$$

| 필드 | Poiseuille | Couette |
|---|---|---|
| u | 상대 L2 | 상대 L2 |
| v | 절대 RMSE (분모 0) | 절대 RMSE |
| p | 상대 L2 (anchor 보정 후) | 절대 RMSE (상수) |

### 2.2 평균 발산 (Mean divergence)
$$
D_{\text{mean}} = \frac{1}{N}\sum_i |u_x + v_y|_i
$$
- 합격: $D_{\text{mean}} < 10^{-3}$ (무차원).
- A 등급 분석은 epoch별 trend가 monotone-decreasing임을 보일 것.

### 2.3 PDE 잔차
$$
R_{m1} = \overline{r_{m1}^2}^{1/2},\quad R_{m2} = \overline{r_{m2}^2}^{1/2},\quad R_c = \overline{r_c^2}^{1/2}
$$
모든 잔차의 최종 값이 $< 10^{-3}$이면 학습 수렴.

---

## 3. 필수 산출 그림 (보고서 figure list)

| Fig# | 제목 | 내용 |
|---|---|---|
| 1 | Problem schematic | Poiseuille 채널 + 경계조건 표기 |
| 2 | Loss curves | total / L_c / L_m / L_bc vs epoch (log-log) |
| 3 | Velocity profile u(y) | 임의 x에서 PINN vs exact 오버레이 |
| 4 | u contour & quiver | PINN 예측 vs exact 2D 비교 |
| 5 | Absolute error \|u_pred − u_exact\| | heatmap |
| 6 | Pressure field | PINN vs exact |
| 7 | Divergence trend | mean \|∇·V\| vs epoch |
| 8 | Ablation: λ_c | 3개 λ 값에서 div trend 비교 |

---

## 4. 보고서 체크리스트 (10%, A 기준)

- [ ] 1쪽: 문제 정의, 지배방정식, 경계조건, 해석해 (수기 유도식 포함)
- [ ] 2쪽: PINN 구조도, 손실함수, 하이퍼파라미터 표
- [ ] 3쪽: 학습 곡선 (Fig 2) + 수렴 분석
- [ ] 4쪽: 정확도 검증 (표 + Fig 3,4,5,6) + L2 오차 표
- [ ] 5쪽: 물리적 분석 (Fig 7,8) + 결론 + AI 도구 사용 로그 부록 참조

각 페이지 좌상단에 본인 학번/이름/제출일 헤더.

---

## 5. 재현성 검증 체크리스트

- [ ] `requirements.txt` 또는 `pyproject.toml` 존재
- [ ] `python src/train.py --case poiseuille --seed 42` 단일 명령으로 동일 결과 산출
- [ ] `results/poiseuille/config.yaml` 학습 설정 자동 저장
- [ ] `results/poiseuille/training_log.csv` 모든 epoch 기록
- [ ] `make_figures.py` 한 번 실행으로 보고서 figure 전부 생성
- [ ] 새 환경 (가상환경)에서 클린 install + 실행 검증 1회

---

## 6. 합격/불합격 기준 (Self-Grading Rubric)

| 항목 | A 합격 기준 | 본 프로젝트 측정값 (학습 후 기입) |
|---|---|---|
| PDE 정의 (15%) | 수식 정확, 경계조건 명시, 무차원화 유도 포함 | (작성) |
| PINN 구현 (30%) | PDE+BC 손실 둘 다 구현, total loss 5 decade 감소, 학습 안정 | (작성) |
| 정확도 검증 (25%) | L2(u) < 5%, L2(v) < 5%, L2(p) < 5% | (작성) |
| 물리적 분석 (20%) | divergence trend plot + λ ablation 1종 + 해석 본문 1단락 | (작성) |
| 코드/보고서 (10%) | seed 고정, single-command 재현, 5p 이내 보고서 | (작성) |

마지막 컬럼은 학습 완료 시 자기점검표로 채운다. 한 항목이라도 미달이면 보고서 제출 전 보완 필수.
