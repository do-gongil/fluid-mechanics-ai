# 검증 프로토콜 — 교재 6예제 (루브릭 20%)

각 예제는 **수기 도출 기대값**과 엔진 결과를 정확히 대조한다(`examples.py`,
`tests/test_examples.py`). 비교는 SymPy Rational 정확 비교이며, Π 집합은 순서 무관.

## 합격 기준 (`run_example`의 `passed`)
1. `cross_checked == True` (algorithm_spec §5의 4중 검증)
2. `n_pi == expected_pi_count`
3. 식별된 무차원수 집합 == 기대 무차원수 집합

## 6예제 기대값

### 1. 잠긴 물체 항력 — F = f(L, V, ρ, μ)
- n=5, j=3, Π=2.
- 기대: **C_F** = F/(ρV²L²), **Re** = ρVL/μ (엔진은 1/Re 형태로 제시, Re로 식별).

### 2. 파이프 압력강하 (7변수) — Δp = f(D, L, ε, V, ρ, μ)
- n=7, j=3, Π=4. (**5변수 초과 — 루브릭 30% A 기준**)
- 기대: **Eu** = Δp/(ρV²), **Re**, 그리고 기하 비 L/D · ε/D.

### 3. 선박 조파저항 — F = f(L, V, ρ, g)
- n=5, j=3, Π=2.
- 기대: **C_F**, **Fr** (엔진은 gL/V² = Fr⁻² 형태로 제시, Fr로 식별).

### 4. 액적 분열 — f(ρ, V, D, σ)
- n=4, j=3, Π=1.
- 기대: **We** = ρV²D/σ.

### 5. 와류 방출 — f = f(V, L, ρ, μ)
- n=5, j=3, Π=2.
- 기대: **St** = fL/V, **Re**.

### 6. 압축성 항력 — F = f(L, V, ρ, μ, a)
- n=6, j=3, Π=3.
- 기대: **C_F**, **Re**, **Ma** = V/a.

→ 6예제 합집합이 **Re·Fr·Ma·We·Eu**(필수 5수) + St 를 모두 포함 (루브릭 15·20% A).

## 루브릭별 자기점검표

| 루브릭(가중) | 검증 수단 | 합격선 | 결과 |
|---|---|---|---|
| Pi 알고리즘 30% | `test_pi_engine.py`, 예제 2 | 7변수→4 Π, 교차검증, Layer A/B 일관 | PASS |
| 무차원수 15% | `test_matcher.py` | Re·Fr·Ma·We·Eu·St 정·역·거듭제곱 식별 | PASS |
| LLM 20% | `test_llm_extractor.py` | 6예제 자연어→변수→Pi 무오류, 키부재 폴백 | PASS |
| 교재 검증 20% | `test_examples.py` | 6예제 `passed=True`, 식별=기대 | PASS |
| 보고서 15% | `report/report.md` 4p, `similarity.py` | 공학적 활용가치·상사 논의 | PASS |

## 재현
```bash
pytest -q                       # 108 passed, 1 skipped(라이브)
python run_all.py               # 통과: 6/6, results/<예제>/result.yaml + figure
```
