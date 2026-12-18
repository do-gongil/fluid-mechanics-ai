"""LLM 변수 추출 — 자연어 문제 → 구조화된 변수 목록 → Pi 도출 (루브릭 20%).

Reference: 수행 과제 3 (Claude API 연동, 프롬프트 엔지니어링).

설계:
  - Claude API의 **강제 tool use**(tool_choice)로 자연어에서 변수·차원·quantity_type을
    JSON으로 추출한다. system 프롬프트(차원 규칙 + quantity_type 정의 + few-shot)에
    **prompt caching**(cache_control)을 걸어 대화형 반복 호출의 비용을 줄인다.
    재현성을 위해 temperature=0.
  - 키 부재/오프라인/pytest 환경에서는 ExtractionProvider 추상화로 FixtureProvider
    (data/llm_fixtures/extractions.json)에 자동 폴백한다. 두 경로 모두 동일한
    '자연어→변수→Pi' 파이프라인을 거친다.

모델 ID는 DEFAULT_MODEL 한 곳에 집약 (env PI_ENGINE_MODEL로 재정의 가능).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Protocol

from dimensions import Dimension, QuantityType, Variable
from matcher import IdentifiedPi, identify_all
from pi_engine import PiResult, buckingham_pi

# 추출 태스크 기본 모델 (env로 재정의). 추출은 가벼우므로 Sonnet/Haiku로 충분.
DEFAULT_MODEL = os.environ.get("PI_ENGINE_MODEL", "claude-sonnet-4-6")
DEFAULT_MAX_TOKENS = 1024

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "data" / "llm_fixtures" / "extractions.json"

_QTYPE_VALUES = [q.value for q in QuantityType]

# --- 강제 호출할 추출 도구 스키마 -------------------------------------------
EXTRACT_TOOL: dict = {
    "name": "extract_variables",
    "description": (
        "유체역학 문제 설명에서 차원해석(Buckingham Pi)에 필요한 물리 변수들을 추출한다. "
        "물리적으로 관련된 변수만 포함하고, 각 변수의 MLTΘ 차원 지수와 물리량 종류, "
        "종속변수 여부를 판단한다."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "problem_summary": {"type": "string", "description": "문제의 한 줄 요약"},
            "variables": {
                "type": "array",
                "description": "차원해석에 참여하는 변수 목록",
                "items": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "description": "변수 기호 (예: V, rho, mu, dp, sigma)"},
                        "name": {"type": "string", "description": "변수 이름 (한글 가능)"},
                        "dimensions": {
                            "type": "object",
                            "description": "기본 차원 지수 (없는 차원은 0). 예: 압력 = {M:1, L:-1, T:-2}",
                            "properties": {
                                "M": {"type": "number", "description": "질량 지수"},
                                "L": {"type": "number", "description": "길이 지수"},
                                "T": {"type": "number", "description": "시간 지수"},
                                "Theta": {"type": "number", "description": "온도 지수 (기본 0)"},
                            },
                            "required": ["M", "L", "T"],
                        },
                        "quantity_type": {
                            "type": "string",
                            "enum": _QTYPE_VALUES,
                            "description": "물리량 종류. 속도와 음속(sound_speed), 길이와 거칠기(roughness)를 구분할 것.",
                        },
                        "is_dependent": {"type": "boolean", "description": "종속변수 여부 (보통 1개)"},
                    },
                    "required": ["symbol", "dimensions", "quantity_type", "is_dependent"],
                },
            },
        },
        "required": ["problem_summary", "variables"],
    },
}

# --- 캐시 대상 system 프롬프트 ----------------------------------------------
SYSTEM_PROMPT = """당신은 유체역학 차원해석 보조 엔진입니다. 사용자의 자연어 문제 설명을 읽고,
Buckingham Pi 정리에 투입할 물리 변수들을 extract_variables 도구로 추출하세요.

규칙:
1. 물리적으로 관련된 변수만 포함합니다 (불필요한 상수·무차원수는 제외).
2. 각 변수의 차원을 기본 차원 MLTΘ(질량·길이·시간·온도) 지수로 정확히 표기합니다.
   - 속도 V: {L:1, T:-1}      밀도 ρ: {M:1, L:-3}      점성계수 μ: {M:1, L:-1, T:-1}
   - 힘 F: {M:1, L:1, T:-2}   압력/응력 Δp: {M:1, L:-1, T:-2}
   - 중력가속도 g: {L:1, T:-2}  표면장력 σ: {M:1, T:-2}   주파수 f: {T:-1}
   - 음속 a: {L:1, T:-1}       동점성 ν: {L:2, T:-1}      길이/지름/거칠기: {L:1}
3. quantity_type을 신중히 선택합니다. 특히:
   - 유속은 velocity, 음속은 sound_speed (둘 다 차원은 같음)
   - 특성 길이/지름은 length, 표면 거칠기는 roughness
   - 회전수/각속도는 angular_velocity, 진동 주파수는 frequency
4. 종속변수(구하려는 결과량, 예: 항력·압력강하·주파수)를 is_dependent=true로 1개 표시합니다.
5. 변수 기호는 ASCII로 (rho, mu, sigma, eps, dp 등) 표기해도 됩니다."""


@dataclass(frozen=True)
class Extraction:
    """추출 결과 — 변수 목록 + 요약 + 원본 + 출처."""

    variables: tuple[Variable, ...]
    problem_summary: str
    raw: dict
    source: str  # "anthropic" | "fixture"


# ---------------------------------------------------------------------------
# (역)직렬화
# ---------------------------------------------------------------------------

def _frac_to_num(f: Fraction) -> int | float:
    return f.numerator if f.denominator == 1 else float(f)


def _dims_to_json(dim: Dimension) -> dict[str, int | float]:
    return {k: _frac_to_num(v) for k, v in dim.as_dict().items() if v != 0}


def _variable_to_json(v: Variable) -> dict:
    return {
        "symbol": v.symbol,
        "name": v.name,
        "dimensions": _dims_to_json(v.dimension),
        "quantity_type": v.quantity_type.value,
        "is_dependent": v.is_dependent,
    }


def _safe_quantity_type(value: str) -> QuantityType:
    try:
        return QuantityType(value)
    except ValueError:
        return QuantityType.UNKNOWN


def _variable_from_json(d: dict) -> Variable:
    return Variable(
        symbol=d["symbol"],
        dimension=Dimension.from_mapping(d.get("dimensions", {})),
        quantity_type=_safe_quantity_type(d.get("quantity_type", "unknown")),
        is_dependent=bool(d.get("is_dependent", False)),
        name=d.get("name", ""),
    )


def _extraction_from_tool_input(tool_input: dict, source: str) -> Extraction:
    variables = tuple(_variable_from_json(x) for x in tool_input.get("variables", []))
    return Extraction(
        variables=variables,
        problem_summary=tool_input.get("problem_summary", ""),
        raw=tool_input,
        source=source,
    )


def _normalize(text: str) -> str:
    return " ".join(text.split()).strip().lower()


# ---------------------------------------------------------------------------
# Provider 추상화
# ---------------------------------------------------------------------------

class ExtractionProvider(Protocol):
    def extract(self, prompt: str) -> Extraction: ...


class AnthropicProvider:
    """실제 Claude API 호출 — 강제 tool use + 프롬프트 캐싱 + temperature 0."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        import anthropic  # 지연 import (미설치 환경 보호)

        self.model = model
        self._client = anthropic.Anthropic()

    def extract(self, prompt: str) -> Extraction:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=DEFAULT_MAX_TOKENS,
            temperature=0,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    # system 앞의 tools까지 포함해 prefix 캐싱 (반복 호출 비용 절감)
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=[EXTRACT_TOOL],
            tool_choice={"type": "tool", "name": "extract_variables"},
            messages=[{"role": "user", "content": prompt}],
        )
        for block in msg.content:
            if block.type == "tool_use" and block.name == "extract_variables":
                return _extraction_from_tool_input(dict(block.input), source="anthropic")
        raise RuntimeError("Claude 응답에서 extract_variables tool_use 블록을 찾지 못했습니다.")


def _extract_json_object(text: str) -> dict:
    """모델 응답 텍스트에서 JSON 객체 하나를 추출 (코드펜스/설명 섞여도 처리)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        i, j = text.find("{"), text.rfind("}")
        if i != -1 and j != -1:
            text = text[i : j + 1]
    return json.loads(text)


def claude_code_available() -> bool:
    return shutil.which("claude") is not None


class ClaudeCodeProvider:
    """Claude Code CLI(헤드리스) 호출 — Pro/Max 구독 인증 사용, 별도 API 키 불필요.

    `claude -p <prompt> --output-format json` 으로 단발 호출하고, 응답 텍스트에서
    JSON 변수 목록을 파싱한다. API의 강제 tool use 대신 프롬프트로 JSON 출력을 요구한다.
    """

    def __init__(self, cli: str | None = None) -> None:
        self.cli = cli or shutil.which("claude") or "claude"

    def _build_prompt(self, user_prompt: str) -> str:
        schema = (
            '{"problem_summary": "...", "variables": [{"symbol": "...", "name": "...", '
            '"dimensions": {"M": 0, "L": 0, "T": 0, "Theta": 0}, '
            f'"quantity_type": <{"|".join(_QTYPE_VALUES)} 중 하나>, "is_dependent": false}}]}}'
        )
        return (
            SYSTEM_PROMPT
            + "\n\n아래 문제에서 변수를 추출해 다음 스키마의 JSON 객체 하나만 출력하세요"
            " (설명·코드펜스 없이 JSON만):\n"
            + schema
            + "\n\n문제: "
            + user_prompt
        )

    def extract(self, prompt: str) -> Extraction:
        cmd = [self.cli, "-p", self._build_prompt(prompt), "--output-format", "json"]
        proc = subprocess.run(  # noqa: S603
            cmd, capture_output=True, text=True, encoding="utf-8", timeout=180
        )
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI 호출 실패 (code {proc.returncode}): {(proc.stderr or '')[:200]}")
        out = (proc.stdout or "").strip()
        try:
            envelope = json.loads(out)
            result_text = envelope["result"] if isinstance(envelope, dict) and "result" in envelope else out
        except json.JSONDecodeError:
            result_text = out
        data = _extract_json_object(result_text)
        return _extraction_from_tool_input(data, source="claude_code")


class FixtureProvider:
    """오프라인 폴백 — 사전 저장된 추출 결과(자연어 → 변수)에서 조회."""

    def __init__(self, records: Sequence[dict]) -> None:
        self._index = {_normalize(r["natural_language"]): r for r in records}
        self._records = list(records)

    @classmethod
    def from_default(cls) -> FixtureProvider:
        if FIXTURE_PATH.exists():
            records = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        else:
            records = build_fixture_records_from_examples()
        return cls(records)

    def extract(self, prompt: str) -> Extraction:
        key = _normalize(prompt)
        record = self._index.get(key)
        if record is None:  # 부분 일치 폴백 (앞부분이 같은 경우 등)
            for norm, rec in self._index.items():
                if key and (key in norm or norm in key):
                    record = rec
                    break
        if record is None:
            raise KeyError(
                "Fixture에 해당 자연어 문제가 없습니다. ANTHROPIC_API_KEY를 설정해 라이브 "
                "추출을 쓰거나, examples.py의 자연어 설명 중 하나를 입력하세요."
            )
        return _extraction_from_tool_input(record, source="fixture")


def active_provider_name(prefer_live: bool = True) -> str:
    """현재 환경에서 선택될 provider 이름을 반환 (부작용 없음, UI 표시용).

    get_provider()의 선택 로직을 그대로 따른다: 'api' | 'claude_code' | 'fixture'.
    """
    choice = os.environ.get("PI_ENGINE_PROVIDER", "auto").lower()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if choice in {"api", "claude_code", "fixture"}:
        return choice
    if prefer_live and key:
        return "api"
    if prefer_live and claude_code_available():
        return "claude_code"
    return "fixture"


def get_provider(prefer_live: bool = True) -> ExtractionProvider:
    """추출 provider 자동 선택.

    PI_ENGINE_PROVIDER 환경변수로 강제 지정 가능: auto(기본)/api/claude_code/fixture.
    auto 순서: ANTHROPIC_API_KEY 있으면 API → claude CLI 있으면 Claude Code → Fixture.
    """
    choice = os.environ.get("PI_ENGINE_PROVIDER", "auto").lower()
    key = os.environ.get("ANTHROPIC_API_KEY")

    if choice == "fixture":
        return FixtureProvider.from_default()
    if choice == "api" or (choice == "auto" and prefer_live and key):
        try:
            return AnthropicProvider()
        except ImportError:
            warnings.warn("anthropic 패키지 미설치 → 다음 provider 시도", stacklevel=2)
    if choice == "claude_code" or (choice == "auto" and prefer_live and claude_code_available()):
        try:
            return ClaudeCodeProvider()
        except Exception:  # pragma: no cover
            warnings.warn("Claude Code CLI 사용 불가 → Fixture 폴백", stacklevel=2)

    if not key and not claude_code_available():
        warnings.warn("API 키·claude CLI 모두 없음 → Fixture 오프라인 폴백 사용", stacklevel=2)
    return FixtureProvider.from_default()


# ---------------------------------------------------------------------------
# 공개 파이프라인
# ---------------------------------------------------------------------------

def extract_variables(prompt: str, provider: ExtractionProvider | None = None) -> Extraction:
    return (provider or get_provider()).extract(prompt)


def analyze_from_text(
    prompt: str,
    provider: ExtractionProvider | None = None,
) -> tuple[Extraction, PiResult, list[IdentifiedPi]]:
    """자연어 → 변수 추출 → Buckingham Pi → 무차원수 식별 (전 과정 자동)."""
    extraction = extract_variables(prompt, provider)
    result = buckingham_pi(extraction.variables)
    identified = identify_all(result)
    return extraction, result, identified


# ---------------------------------------------------------------------------
# Fixture 생성 (오프라인 데모/테스트 시드)
# ---------------------------------------------------------------------------

def build_fixture_records_from_examples() -> list[dict]:
    """교재 6예제로부터 fixture 레코드 생성 (LLM이 추출했을 ground-truth)."""
    from examples import EXAMPLES  # 지연 import (순환 방지)

    records = []
    for ex in EXAMPLES.values():
        records.append(
            {
                "key": ex.key,
                "natural_language": ex.natural_language,
                "problem_summary": ex.title,
                "source": "examples",
                "variables": [_variable_to_json(v) for v in ex.variables],
            }
        )
    return records


def seed_fixtures_from_examples(path: Path = FIXTURE_PATH) -> Path:
    """예제 기반 fixture를 JSON으로 저장."""
    records = build_fixture_records_from_examples()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def seed_fixtures_from_api(path: Path = FIXTURE_PATH, log_path: Path | None = None) -> Path:
    """실제 Claude API로 6예제 자연어를 추출해 fixture를 시드하고 프롬프트 로그 기록.

    ANTHROPIC_API_KEY가 있을 때 한 번 실행한다. 결과/원본은 report/prompt_log.md에 남긴다.
    """
    from examples import EXAMPLES

    provider = AnthropicProvider()
    records, log_lines = [], []
    for ex in EXAMPLES.values():
        extraction = provider.extract(ex.natural_language)
        records.append(
            {
                "key": ex.key,
                "natural_language": ex.natural_language,
                "problem_summary": extraction.problem_summary,
                "source": "anthropic",
                "variables": [_variable_to_json(v) for v in extraction.variables],
            }
        )
        log_lines.append(
            f"### {ex.key}\n- model: {provider.model}\n- prompt: {ex.natural_language}\n"
            f"- extracted: {json.dumps(extraction.raw, ensure_ascii=False)}\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(log_lines), encoding="utf-8")
    return path
