# PLAN.md — Project 4-1 PINN, Rubric A 달성 실행 계획

> **목표**: AI_유체역학_프로젝트_설명서 프로젝트 4-1 평가 루브릭 **5개 항목 전부 A 등급(우수)** = 100/100 점.
> **제출 마감**: 2026-05-22 (금) 12주차 말 → 가용기간 ~3주.
> **단일 진실 소스**: 본 문서. 체크박스를 따라 단계별로 진행한다.

---

## 1. 요구사항 재진술 (Requirements Restatement)

설명서가 요구하는 4개 수행 과제와 5개 루브릭 항목을 다음과 같이 분해한다.

### 1.1 수행 과제 (Deliverable Tasks)
1. **수식 정리**: 2D 정상 비압축성 유동의 지배방정식(연속 + N-S) + 경계조건 → `docs/physics_spec.md`.
2. **PINN 구현**: PyTorch FCN + PDE residual loss + BC loss → `src/`.
3. **정량 검증**: 학습된 PINN의 (u, v, p) vs 교재 해석해 → L2 오차 표.
4. **물리적 분석**: 학습 epoch별 ∇·V = 0 위반도 감소 추이 → 해석 + ablation.

### 1.2 루브릭 매핑 (각 항목을 A로 만드는 산출물)
| 루브릭 | 가중 | A 기준 | 본 계획에서 충족하는 산출물 |
|---|---|---|---|
| PDE 정의 | 15% | 수식 + BC 정확 | `docs/physics_spec.md` §1–3 (이미 작성 완료) |
| PINN 구현 | 30% | PDE+BC 모두 구현, 학습 수렴 | `src/losses.py` + `src/train.py` + `results/loss_curves.png` |
| 정확도 검증 | 25% | L2 < 5% (목표 < 1%) | `notebooks/04_results_analysis.ipynb` + L2 표 |
| 물리적 분석 | 20% | divergence trend 분석 우수 | `results/divergence_trend.png` + λ_c ablation + 보고서 §물리분석 |
| 코드/보고서 | 10% | 재현 가능, 체계적 보고 | `requirements.txt` + seed 고정 + 5p 보고서 |

---

## 2. 리스크 및 대응 (Risks)

| 위험 | 발생 확률 | 영향 | 대응책 |
|---|---|---|---|
| PINN이 학습 발산 (NaN loss) | 중 | 치명 | float32→float64 전환, lr=1e-4로 시작, gradient clip 1.0, λ 가중치 warm-up 적용 |
| 압력장 학습 실패 (상수 자유도) | 높음 | 치명 | 압력 anchor 1점 + 입출구 mean-zero 정규화 |
| Couette/Poiseuille 자체 너무 쉬워 차별성 부족 | 중 | 보고서 약함 | Poiseuille 본 결과 + Couette 짧은 비교 + λ_c ablation으로 분석 깊이 확보 |
| L-BFGS 수렴 안 됨 (full-batch 메모리) | 낮 | 학습 시간 ↑ | history_size=50, max_iter_per_call=20, OOM 시 stochastic L-BFGS 또는 Adam만 사용 |
| Colab 세션 만료 | 중 | 학습 손실 | 5,000 epoch마다 checkpoint, Google Drive mount |
| 보고서 5p 초과 | 중 | 감점 | 표·그림 압축, 부록(prompt log, code listing) 분리 |
| AI 사용 로그 미제출 | 낮 | 감점 | `report/prompt_log.md` 실시간 갱신 |
| 재현성 깨짐 (다른 환경) | 중 | 코드/보고서 감점 | seed 고정 + requirements.txt 핀 버전 + clean install 1회 검증 |

---

## 3. 단계별 실행 계획 (Phased Plan)

### Phase 0 — 환경 및 골격 (반나절, **선행**)
- [x] 디렉토리 구조 생성 (docs/, src/, notebooks/, results/, report/)
- [x] CLAUDE.md, README.md 작성
- [x] 물리/네트워크/검증 명세 (`docs/*.md`) 작성
- [ ] `requirements.txt` 작성 (torch>=2.0, numpy, scipy, matplotlib, pyyaml, jupyter)
- [ ] `.gitignore` 작성 (data/, results/, __pycache__/, *.pt)
- [ ] Google Colab 노트북 부트스트랩 셀 작성 (drive mount + repo sync)

### Phase 1 — 해석해 베이스라인 (1일) ✅ **완료**
- [x] `src/analytic.py` 구현
  - [x] `poiseuille_exact(x, y, Re=100)` → (u, v, p) numpy 배열
  - [x] `couette_exact(x, y, Uw=1.0)` → (u, v, p)
  - [x] CLI: `python src/analytic.py --case poiseuille --out data/`
- [x] `notebooks/01_analytic_solutions.ipynb`: 해석해 시각화 sanity-check (Fig 1, 3, 4 프로토타입)
- [x] 단위 검증: 무차원화 식에 대입했을 때 PDE 잔차 ≈ 0인지 sanity-check
  - 결과: 모든 잔차 max < 1e-15 (머신 엡실론), `data/poiseuille_exact.npz`, `data/couette_exact.npz` 생성
  - 물리 검증: dp/dx = -0.020000 vs 이론 -0.020000 (Re=100) — 일치
  - u(y_nearest_to_0) = 0.999584 vs 이론 0.999584 — 일치

### Phase 2 — PINN 코어 구현 (2~3일, **핵심**)
- [ ] `src/pinn_model.py`: PINN FCN 클래스 (5×64, tanh, Xavier init)
- [ ] `src/sampling.py`: LHS collocation + boundary points + anchor
- [ ] `src/losses.py`
  - [ ] `pde_residuals(model, x, y, Re)` — autograd로 1차/2차 미분
  - [ ] `bc_residuals(model, bc_pts, case)`
  - [ ] `total_loss(...)` — 가중치 적용
- [ ] `src/train.py`
  - [ ] Adam 30k epoch + ReduceLROnPlateau
  - [ ] L-BFGS 20k epoch finetune
  - [ ] 100 epoch마다 (loss, L2_u, L2_v, L2_p, mean_div) CSV 로그
  - [ ] 5,000 epoch마다 checkpoint
  - [ ] config.yaml 저장
- [ ] **단위 테스트**: LHS 샘플 형상, autograd 미분이 수치 미분과 일치하는지 검증

### Phase 3 — 학습 실행 (1일 + 학습 시간)
- [ ] **Run A**: Poiseuille, λ_c=1, λ_bc=10, 50k epoch
  - [ ] 합격 기준: L2_u < 1%, mean_div < 1e-3
- [ ] **Run B**: Couette, 동일 하이퍼파라미터
- [ ] **Run C–E (ablation)**: Poiseuille에서 λ_c ∈ {0.1, 1.0, 10}
- [ ] 모든 run의 `training_log.csv`를 `results/{case_id}/`에 저장
- [ ] 학습 실패 시 디버깅 절차: ① loss NaN → lr ↓, gradient clip ② div trend 미감소 → λ_c ↑ ③ 압력 발산 → anchor 추가

### Phase 4 — 검증 및 시각화 (1일)
- [ ] `src/metrics.py`: L2 상대 오차 함수 + mean divergence 함수
- [ ] `src/visualize.py`: Fig 1–8 자동 생성 함수
- [ ] `notebooks/04_results_analysis.ipynb`
  - [ ] 학습 곡선 (Fig 2)
  - [ ] 속도 프로파일 (Fig 3)
  - [ ] 2D contour (Fig 4)
  - [ ] 오차 heatmap (Fig 5)
  - [ ] 압력장 (Fig 6)
  - [ ] divergence trend (Fig 7)
  - [ ] λ ablation (Fig 8)
  - [ ] **L2 오차 표** 출력
- [ ] `make_figures.py`: 보고서 figure 일괄 생성 진입점

### Phase 5 — 보고서 작성 (2일)
- [ ] `report/report.md` 5p 초안
  - [ ] p1 — 문제 정의 + 지배방정식 + 해석해
  - [ ] p2 — PINN 구조 + 손실 + 하이퍼파라미터
  - [ ] p3 — 학습 곡선 + 수렴 분석
  - [ ] p4 — 정확도 검증 표 + 비교 그림
  - [ ] p5 — 물리적 분석 + 결론
- [ ] `report/prompt_log.md` 최종 정리
- [ ] Markdown → PDF 변환 (pandoc 또는 VSCode 확장)
- [ ] 헤더(학번/이름/일자) 모든 페이지 삽입
- [ ] **자기점검표** (`docs/validation_protocol.md` §6) 채우기

### Phase 6 — 재현성 검증 및 제출 (반나절)
- [ ] 새 가상환경에서 `pip install -r requirements.txt && python make_figures.py` 클린 실행
- [ ] Jupyter 노트북 "Restart & Run All" 검증
- [ ] 제출 패키지 구성: 코드 zip + 보고서 PDF + 모델 checkpoint
- [ ] 제출 (5/22 금 23:59 이전)

---

## 4. 일정 (3주 기준, 2026-05 가정)

| 주차 | 기간 | 작업 | Phase |
|---|---|---|---|
| W10 | 5/4 ~ 5/10 | 환경 + 해석해 + PINN 골격 | 0, 1, 2 (전반) |
| W11 | 5/11 ~ 5/17 | PINN 구현 완료 + 학습 + 1차 검증 | 2 (후반), 3, 4 |
| W12 | 5/18 ~ 5/22 | 보고서 작성 + 재현성 검증 + 제출 | 5, 6 |

병행 작업이 가능한 항목: Phase 1과 Phase 2 골격은 동시 진행 가능, Phase 3 학습은 background로 두고 Phase 4 시각화 코드 작성.

---

## 5. 의존성 (Dependencies)

```
Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6
                          ↘ (병렬: src/visualize.py 작성 가능)
```

크리티컬 패스: Phase 2 (PINN 구현) → Phase 3 (학습 수렴) → Phase 5 (보고서).
Phase 3가 지연되면 Phase 5의 figure 확정이 지연 → 보고서 완성 위협.

---

## 6. 복잡도 평가

- **PDE 정의 / 해석해**: LOW (교재 §4.10 직접 활용)
- **PINN 코어**: MEDIUM (PyTorch autograd 익숙도 + 학습 안정화 노하우)
- **학습 수렴 보장**: MEDIUM-HIGH (PINN 특유의 손실 균형 문제)
- **보고서 / 시각화**: LOW-MEDIUM
- **재현성 정리**: LOW
- **종합**: **MEDIUM** (3주 충분, 단 1주차 안에 Phase 2 골격 확보 필수)

---

## 7. 도구 / 참고 자료

- 교재: White, *Fluid Mechanics*, 9th Ed. §4.2, §4.3, §4.6, §4.10
- 원논문: Raissi et al., "Physics-informed neural networks…", *JCP* 2019
- 라이브러리: PyTorch 2.x, NumPy, SciPy.qmc (LHS), matplotlib
- 환경: Google Colab (T4 GPU) 또는 로컬 CUDA
- 코드 레퍼런스: `https://github.com/maziarraissi/PINNs` (구조 참고만, 코드 복붙 금지)

---

## 8. 산출물 트리 (제출 시 최종)

```
4. project4/
├── README.md
├── CLAUDE.md
├── PLAN.md                      ← 본 문서
├── requirements.txt
├── .gitignore
├── make_figures.py
├── docs/
│   ├── physics_spec.md          ✓
│   ├── pinn_architecture.md     ✓
│   └── validation_protocol.md   ✓
├── src/
│   ├── analytic.py
│   ├── pinn_model.py
│   ├── losses.py
│   ├── sampling.py
│   ├── train.py
│   ├── metrics.py
│   └── visualize.py
├── notebooks/
│   ├── 01_analytic_solutions.ipynb
│   ├── 02_pinn_poiseuille.ipynb
│   ├── 03_pinn_couette.ipynb
│   └── 04_results_analysis.ipynb
├── data/
│   ├── poiseuille_exact.npz
│   └── couette_exact.npz
├── results/
│   ├── poiseuille/
│   │   ├── config.yaml
│   │   ├── model_best.pt
│   │   ├── training_log.csv
│   │   └── figures/ (Fig 1–8)
│   ├── couette/
│   └── ablation_lambda_c/
└── report/
    ├── report.md
    ├── report.pdf
    └── prompt_log.md
```

---

## 9. 진행 추적 — 체크리스트 요약

- [x] Phase 0: 디렉토리/문서 골격
- [x] Phase 1: 해석해 베이스라인  ← 완료 (2026-05-19)
- [x] Phase 2: PINN 코어 (model/sampling/losses/train/metrics/visualize)
- [x] Phase 3: 학습 실행 (Poiseuille + Couette + λ_c ablation 3종)
- [x] Phase 4: 검증/시각화 (Fig 1~8 + 결과 분석 노트북)
- [x] Phase 5: 보고서 + prompt log
- [x] Phase 6: 재현성 검증 (동일 seed → bit-for-bit 동일)

각 Phase 완료 시 위 체크박스를 갱신한다. 막힘이 발생하면 §2 리스크 표의 대응책을 우선 시도하고, 그래도 안 풀리면 PLAN을 수정한다.

---

## 10. ⚠ 계획 승인 대기

본 PLAN은 **/plan** 명령의 산출물이며, 실제 코딩(Phase 1 이후)은 사용자 승인 후 진행한다.

**다음에 진행할 작업 후보** (사용자 선택):
1. **승인 → Phase 1 시작**: `src/analytic.py` 부터 코딩 진행
2. **수정 요청**: 케이스 선정 변경(Poiseuille → 다른 N-S 유동), 하이퍼파라미터 조정, 보고서 범위 변경 등
3. **다른 접근**: 예) PINN 대신 Fourier Neural Operator, 다른 검증 케이스 (lid-driven cavity, Kovasznay flow) 등

승인 응답 (`yes` / `proceed` / `modify: …`)을 주시면 다음 단계로 진행합니다.
