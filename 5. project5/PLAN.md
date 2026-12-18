# PLAN.md — Rubric A 달성 계획 (단일 진실 소스)

> Project 5-1: AI 기반 자동 차원해석 엔진 및 상사법칙 도출기.
> White 『유체역학』 9판 Chapter 5. 목표: 5개 루브릭 전부 A = 100/100. 마감 2026-06-12.

## 요구사항 ↔ 루브릭 매핑

| 루브릭 | 가중 | A 기준 | 충족 산출물 | 상태 |
|---|---|---|---|---|
| Pi 정리 알고리즘 | 30% | null space 정확 + 5변수↑ | `pi_engine.py`; 7변수 파이프 4-Pi 테스트 | ✅ |
| 무차원수 식별 | 15% | Re·Fr·Ma·We·Eu 식별 | `dimensionless_db.py`+`matcher.py` | ✅ |
| LLM 연동 | 20% | 자연어→변수→Pi 자동 | `llm_extractor.py`+`app.py`+`prompt_log.md` | ✅ |
| 교재 검증 | 20% | 3개↑ 완벽 일치 | `examples.py`(6개)+`test_examples.py` | ✅ |
| 보고서/발표 | 15% | 공학적 활용가치 우수 | `report/report.md`+`similarity.py` | ✅ |

## 합격선 (정량)
- `pytest -q` → 108 passed, 1 skipped(라이브 API). 커버리지 핵심 모듈 ≥85% (전체 92%).
- `python run_all.py` → "통과: 6/6 교재 검증 예제".
- 7변수 파이프 → rank 3, Π 4개(Eu, L/D, ε/D, Re), `cross_checked=True`.
- 6예제 식별 합집합이 Re·Fr·Ma·We·Eu 포함.

## 단계별 작업 (Phases) — 전부 완료

- [x] **P0 골격**: 디렉토리, requirements/.gitignore/.env.example, CLAUDE/README/PLAN.md, docs/.
- [x] **P1 차원 핵** `dimensions.py` + 테스트 (30 tests).
- [x] **P2 Pi 엔진** `pi_engine.py` (영공간+반복변수+정규화+교차검증) + 테스트 (17 tests).
- [x] **P3 DB+매칭** `dimensionless_db.py`+`matcher.py` + 테스트 (13 tests).
- [x] **P4 검증 6예제** `examples.py` + 테스트 (11 tests).
- [x] **P5 LLM** `llm_extractor.py` (tool use+캐싱+Fixture) + 테스트 (12 tests, 1 live skip).
- [x] **P6 상사법칙** `similarity.py` + 테스트 (8 tests).
- [x] **P7 인터페이스+시각화** `visualize.py`, `cli.py`, `run_all.py`, `make_figures.py`, `app.py`.
- [x] **P8 보고서** `report/report.md`, `make_docx.py`, `prompt_log.md`.
- [x] **P9 재현성+제출** 클린 install → pytest → run_all → 패키징.

## 리스크 & 대응 (적용 완료)
- 반복변수 형태 차이 → quantity_type 서명 매칭으로 형태 무관 식별. ✅
- 영공간 기저 비결정성 → canonical tuple `frozenset` 비교. ✅
- Windows cp949 출력 깨짐 → 진입점 `stdout.reconfigure("utf-8")`, 콘솔 ASCII 라벨. ✅
- matplotlib 음수 글리프 → ASCII 눈금 + logger 억제. ✅
- API 키/비용 → FixtureProvider 폴백, temperature 0, 캐싱, 모델 ID config 집약. ✅
- 보고서 4p 초과 → `make_docx.py` 여백·줄간격·figure 4개 이내로 압축. ✅
