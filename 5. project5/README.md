# Project 5-1 — AI 기반 자동 차원해석 엔진 및 상사법칙 도출기

변수와 차원을 입력하면 *Buckingham Pi 정리*로 무차원군 Π를 자동 도출하고, 알려진
*무차원수(Re·Fr·Ma·We·Eu·St)* 를 식별하며, 적합한 *상사법칙*을 제안한다. 자연어
문제 설명으로부터 *Claude(API 또는 Claude Code 구독)* 가 변수를 추출하는 대화형
인터페이스도 제공한다.

- *과목*: 유체역학 (White, *Fluid Mechanics*, 9th Ed., *Chapter 5: 차원해석과 상사*)
- *마감*: 2026-06-12
- *목표*: 평가 루브릭 5개 항목 전부 A (합계 100/100)

---

## 빠른 시작

```bash
# 1) 의존성 설치
pip install -r requirements.txt

# (선택) LLM 라이브 추출용 .env — 생략해도 claude CLI 자동 감지 또는 Fixture로 동작
cp .env.example .env             # PowerShell: Copy-Item .env.example .env

# 2) 전체 파이프라인 (6예제 검증 + 결과 yaml + figure 4종)
python run_all.py
python run_all.py --with-llm     # 자연어→변수→Pi 데모 (API/Claude Code/Fixture 자동 선택)
python run_all.py --make-docx    # report/report.docx 생성

# 3) 단일 분석 (CLI)
python src/cli.py --list-examples
python src/cli.py --example pipe_pressure_drop --similarity
python src/cli.py --vars "F:M L T^-2:force:dep, L:L:length, V:L T^-1:velocity, rho:M L^-3:density, mu:M L^-1 T^-1:dynamic_viscosity"
python src/cli.py --text "선박 조파저항 F는 선체 길이 L, 선속 V, 물 밀도 rho, 중력 g에 의존" --similarity

# 4) 대화형 데모 (Streamlit)
streamlit run app.py

# 5) 테스트 (검증) — 108 passed, 1 skipped(라이브 API), 커버리지 92%
pytest -q                        # 전체
pytest -m unit -q                # 단위/검증만 (API 키 불필요)
```

### LLM(수행 과제 3) 사용 — 3가지 경로

`get_provider()`가 자동 선택한다(`PI_ENGINE_PROVIDER`로 강제 지정 가능):

1. *Claude API* — `.env`에 `ANTHROPIC_API_KEY` 설정 (선불 크레딧 결제 필요).
2. *Claude Code CLI* — `claude` 명령이 PATH에 있고 로그인되어 있으면 *Pro/Max 구독
   인증*으로 동작 (별도 API 키·결제 불필요). 강제: `PI_ENGINE_PROVIDER=claude_code`.
3. *Fixture 폴백* — 위 둘이 없으면 `data/llm_fixtures/`의 사전 추출 결과로 *오프라인*
   동작 (pytest·데모 모두 키 없이 통과).

세 경로 모두 동일한 `자연어 → 변수 → Π → 무차원수` 파이프라인을 거친다.

---

## Streamlit 사용 가이드 (`streamlit run app.py`)

```bash
streamlit run app.py     # 브라우저가 http://localhost:8501 로 열림. 종료: Ctrl+C
```

*사이드바 — LLM 상태*: API 키 감지 여부를 표시한다. 키가 없어도 `claude` CLI가 있으면
Claude Code(구독)로, 둘 다 없으면 Fixture로 동작한다. 자연어 탭의 추출 경로를 여기서 확인.

본문은 3개 탭으로 나뉜다.

### 📝 자연어 (LLM) 탭 — 문제를 문장으로
1. 텍스트 영역에 문제를 한국어로 입력 (예: `원기둥 뒤 와류 방출 주파수 f는 유속 V, 지름 L, 밀도 rho, 점성 mu에 의존한다.`).
2. *[분석]* 클릭 → LLM이 변수를 추출해 Pi까지 자동 도출.
3. 결과 상단에 *추출 출처*(`claude_code`/`anthropic`/`fixture`)와 요약이 표시된다.
- 팁: 음속·표면장력·거칠기처럼 역할이 특수한 변수를 분명히 서술하면 추출이 정확하다.
  Fixture 모드(키·CLI 없음)에서는 교재 6예제 문장과 (부분) 일치할 때만 동작한다.

### ✍️ 수동 입력 탭 — 변수·차원 직접 입력
표의 4개 열을 채우고 *[분석]*. 행은 동적으로 추가/삭제된다.

| 열 | 입력 | 예 |
|---|---|---|
| 기호 | 자유 텍스트 | `F`, `rho`, `dp` |
| 차원 | `기본차원^지수` 공백 구분 | `M L T^-2`(힘), `M L^-1 T^-2`(압력), `L T^-1`(속도), `1`(무차원) |
| 물리량 종류 | 드롭다운 | `force`, `density`, `velocity`, `sound_speed` … |
| 종속변수 | 체크박스 | 결과량 1개만 체크 |

- *중요*: 무차원수 식별은 물리량 종류 태그에 의존한다. 차원이 같아 헷갈리는 항목은 구분할 것
  — 속도 `velocity` vs 음속 `sound_speed`(둘 다 `L T^-1`, Mach 식별에 필요), 길이 `length` vs 거칠기 `roughness`.

### 📚 교재 예제 탭 — 검증된 6예제
드롭다운에서 예제 선택 시 버튼 없이 즉시 결과 표시. 자연어/수동 결과를 대조하거나 시연할 기준으로 사용.

### 결과 화면 (세 탭 공통)
① 입력 변수 표 → 지표(n · rank j · Π 수 · 교차검증) → ② 무차원군 Π(LaTeX 수식 + 식별:
🟢 알려진 수 / 🔵 기하 비 / 🟡 기타) → ③ 유도 단계(반복변수·과정) → ④ 상사법칙(지배 무차원수 ·
λ 스케일링 표 · Re-Fr 상충 경고).

> 추천 흐름: *교재 예제 탭*으로 결과 구조를 익힌 뒤 → *자연어 탭*으로 직접 시도 → 필요 시 *수동 입력*으로 정밀 조정.

---

## 수행 과제 ↔ 구현 매핑

| 수행 과제 | 구현 | 루브릭 |
|---|---|---|
| ① 변수·차원 입력 → Buckingham Pi 자동 적용 (NumPy rank·null space) | `src/pi_engine.py` (`numpy_pi_groups`=np.linalg, `buckingham_pi`) | Pi 알고리즘 30% |
| ② 기존 무차원수 자동 식별 (Re·Fr·Ma·We·Eu …) | `src/dimensionless_db.py` + `src/matcher.py` | 무차원수 식별 15% |
| ③ LLM 자연어 → 변수 추출 → Pi (대화형) | `src/llm_extractor.py` + `app.py` | LLM 연동 20% |
| ④ 교재 5장 예제 3개+ 비교 검증 | `src/examples.py` (*6개*) + `tests/test_examples.py` | 교재 검증 20% |
| (확장) 상사법칙 도출 | `src/similarity.py` | 보고서 15% |

## 디렉토리 구조

```
5. project5/
├── run_all.py / make_figures.py / app.py    # 진입점
├── requirements.txt / .env.example / pytest.ini
├── src/        dimensions · pi_engine · dimensionless_db · matcher
│               llm_extractor · similarity · examples · visualize · cli
├── data/llm_fixtures/extractions.json        # 오프라인 LLM 폴백
├── tests/      test_{dimensions,pi_engine,matcher,examples,llm_extractor,similarity,cli,visualize}.py
├── results/<example>/{config,result}.yaml + results/figures/fig0[1-4]*.png
├── docs/       dimensional_analysis_spec · algorithm_spec · validation_protocol (.md)
└── report/     report.md · report.docx · make_docx.py · prompt_log.md
```

## 핵심 설계 (요약)

- *Pi 엔진 (NumPy 선형대수 핵심)*: `np.linalg.matrix_rank`로 rank 계산 + `np.linalg.lstsq`로
  영벡터(Π 지수) 도출(수행 과제 1). SymPy 유리수 영공간·반복변수로 삼중 교차검증해 교재형
  Π(예: Re=ρVL/μ)를 보장(`cross_checked`).
- *quantity_type 서명 매칭*: 변수명과 무관하게 물리량 종류 지수로 무차원수를 식별.
  거듭제곱·역수 차이 무시(`μ/ρVL` → Re 역수로 식별).
- *LLM 연동 3경로*: Claude API(강제 tool use + 프롬프트 캐싱, temp 0) · Claude Code CLI
  (구독 인증, API 키 불필요) · Fixture 오프라인 폴백. 진입점이 `.env`를 자동 로드.

## 검증 결과 (6예제 · `pytest` 108 passed, 커버리지 92%)

| 예제 | n | j | Π | 식별 무차원수 |
|---|---|---|---|---|
| 잠긴 물체 항력 | 5 | 3 | 2 | C_F, *Re* |
| 파이프 압력강하 (7변수) | 7 | 3 | 4 | *Eu*, *Re* (+ L/D, ε/D) |
| 선박 조파저항 | 5 | 3 | 2 | C_F, *Fr* |
| 액적 분열 | 4 | 3 | 1 | *We* |
| 와류 방출 | 5 | 3 | 2 | *St*, *Re* |
| 압축성 항력 | 6 | 3 | 3 | C_F, *Re*, *Ma* |

→ 필수 5수(Re·Fr·Ma·We·Eu) 전부 교재 예제로 검증.

## AI 도구 사용 정책 (학칙 준수)

LLM은 코드 보일러플레이트·디버깅 보조에 사용했으며, 모든 코드는 본인이 이해·설명
가능하다. *핵심 수식 유도와 물리적 해석은 본인이 작성*했다. 사용 프롬프트는
[`report/prompt_log.md`](report/prompt_log.md)에 기록한다.
