# Project 4-1: PINN으로 Navier-Stokes 풀기

> White 9판 Chapter 4 — 2D 정상 비압축성 Navier-Stokes 방정식을 Physics-Informed Neural Network(PINN)로 푸는 개인 프로젝트.
> AI_유체역학_프로젝트_설명서 **프로젝트 4-1** 평가 루브릭 **A 등급** 달성이 목표.

---

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| 대상 유동 | (Primary) **2D Plane Poiseuille 유동** + (Secondary) **2D Couette 유동** |
| 지배방정식 | 연속방정식 ∇·V = 0, 2D 정상 N-S |
| 모델 | PyTorch FCN (입력 (x, y) → 출력 (u, v, p)) |
| 손실 | PDE residual + Boundary residual (+ optional data) |
| 검증 | 해석해 대비 L2 상대 오차 |
| 마감 | 2026-05-22 (12주차 말) |

---

## 빠른 실행

**로컬에서 단일 명령으로 전체 파이프라인 실행**:
```bash
pip install -r requirements.txt
python run_all.py
```

옵션:
- `--quick` : Adam 1000 + L-BFGS 100 (빠른 검증, ~2분)
- `--skip-trained` : 학습 결과 그대로 두고 figure만 재생성
- `--skip-ablation` : ablation 3종 생략
- `--make-docx` : 마지막에 `report/report.docx` 갱신

**Colab T4 GPU에서 실행**: `notebooks/colab_runner.ipynb` 열기 → 셀 순차 실행. [COLAB.md](COLAB.md) 참조.

## 디렉토리 안내

- `CLAUDE.md` — 세션 컨텍스트 (Claude Code용)
- `PLAN.md` — Rubric A 달성 단계별 작업 계획 (단일 진실 소스)
- `COLAB.md` — Google Colab 사용 가이드
- `run_all.py` — **로컬 단일-명령 실행기**
- `docs/` — 물리/네트워크/검증 명세
- `src/` — 재현 가능한 파이썬 모듈
- `notebooks/` — 보고서용 분석 노트북
- `results/` — 학습 산출물 (모델, loss log, 그림)
- `report/` — 최종 보고서 + LLM 프롬프트 로그

---

## 평가 루브릭 (목표치)

| 항목 (가중치) | A 기준 | 본 프로젝트 목표 |
|---|---|---|
| PDE 정의 (15%) | 지배방정식+경계조건 수식 정확 | docs/physics_spec.md에 1:1 대응 정리 |
| PINN 구현 (30%) | PDE+BC 손실 모두 구현, 학습 수렴 | Adam→L-BFGS, ReduceLROnPlateau |
| 정확도 검증 (25%) | 해석해 대비 L2 < 5% | L2(u,v,p) 각 < 1% (안전 마진) |
| 물리적 분석 (20%) | divergence 위반도 수렴 추이 분석 | epoch별 ‖∇·V‖ trend + λ 가중치 ablation |
| 코드/보고서 (10%) | 재현 가능, 체계적 보고 | seed 고정, requirements.txt, 자동 figure 생성 |

자세한 단계별 작업은 [PLAN.md](PLAN.md) 참조.
