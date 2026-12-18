"""test_llm_extractor.py — LLM 변수 추출 (루브릭 20%).

Fixture 폴백으로 키 없이 '자연어→변수→Pi→식별' 전 과정을 검증한다.
실제 API 테스트는 @pytest.mark.llm 으로 분리하고 키 없으면 skip.
"""

from __future__ import annotations

import os

import pytest

from dimensions import QuantityType
from examples import EXAMPLES
from llm_extractor import (
    FixtureProvider,
    analyze_from_text,
    build_fixture_records_from_examples,
    extract_variables,
    get_provider,
)


@pytest.fixture
def fixture_provider() -> FixtureProvider:
    return FixtureProvider(build_fixture_records_from_examples())


# ---------------------------------------------------------------------------
# Fixture 추출
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fixture_extracts_known_example(fixture_provider: FixtureProvider) -> None:
    ex = EXAMPLES["drag_immersed_body"]
    extraction = fixture_provider.extract(ex.natural_language)
    assert extraction.source == "fixture"
    symbols = {v.symbol for v in extraction.variables}
    assert symbols == {"F", "L", "V", "rho", "mu"}


@pytest.mark.unit
def test_fixture_preserves_quantity_type(fixture_provider: FixtureProvider) -> None:
    # 음속 a 는 sound_speed로 보존되어야 Mach 식별이 가능
    extraction = fixture_provider.extract(EXAMPLES["compressible_drag"].natural_language)
    by = {v.symbol: v for v in extraction.variables}
    assert by["a"].quantity_type == QuantityType.SOUND_SPEED
    assert by["V"].quantity_type == QuantityType.VELOCITY


@pytest.mark.unit
def test_fixture_partial_match(fixture_provider: FixtureProvider) -> None:
    # 앞부분만 입력해도 부분 일치로 찾는다
    prompt = EXAMPLES["ship_wave_resistance"].natural_language[:30]
    extraction = fixture_provider.extract(prompt)
    assert "g" in {v.symbol for v in extraction.variables}


@pytest.mark.unit
def test_fixture_unknown_prompt_raises(fixture_provider: FixtureProvider) -> None:
    with pytest.raises(KeyError):
        fixture_provider.extract("전혀 관련 없는 문장 zzz qqq")


# ---------------------------------------------------------------------------
# 전 과정 파이프라인 (자연어 → 변수 → Pi → 식별)
# ---------------------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("key", list(EXAMPLES))
def test_analyze_from_text_offline_all_examples(key: str, fixture_provider: FixtureProvider) -> None:
    ex = EXAMPLES[key]
    extraction, result, ids = analyze_from_text(ex.natural_language, provider=fixture_provider)
    assert result.cross_checked
    assert result.n_pi == ex.expected_pi_count
    identified = {i.match.number.symbol for i in ids if i.match is not None}
    assert identified == set(ex.expected_numbers)


# ---------------------------------------------------------------------------
# Provider 폴백
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_get_provider_falls_back_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("PI_ENGINE_PROVIDER", raising=False)
    monkeypatch.setattr("llm_extractor.claude_code_available", lambda: False)
    with pytest.warns(UserWarning):
        provider = get_provider()
    assert isinstance(provider, FixtureProvider)


@pytest.mark.unit
def test_get_provider_prefers_claude_code_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_extractor import ClaudeCodeProvider

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("PI_ENGINE_PROVIDER", raising=False)
    monkeypatch.setattr("llm_extractor.claude_code_available", lambda: True)
    assert isinstance(get_provider(), ClaudeCodeProvider)


@pytest.mark.unit
def test_provider_env_forces_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PI_ENGINE_PROVIDER", "fixture")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-dummy")
    assert isinstance(get_provider(), FixtureProvider)


@pytest.mark.unit
def test_extract_variables_uses_given_provider(fixture_provider: FixtureProvider) -> None:
    extraction = extract_variables(EXAMPLES["vortex_shedding"].natural_language, provider=fixture_provider)
    assert {v.symbol for v in extraction.variables} == {"f", "V", "L", "rho", "mu"}


# ---------------------------------------------------------------------------
# 실제 Claude API (키 있을 때만)
# ---------------------------------------------------------------------------

@pytest.mark.llm
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY 없음")
def test_live_extraction_drag() -> None:
    from llm_extractor import AnthropicProvider

    extraction, result, ids = analyze_from_text(
        EXAMPLES["drag_immersed_body"].natural_language, provider=AnthropicProvider()
    )
    assert result.cross_checked
    identified = {i.match.number.symbol for i in ids if i.match is not None}
    assert "Re" in identified
