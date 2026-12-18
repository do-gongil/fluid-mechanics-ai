"""test_cli.py — CLI 진입점 통합 스모크 (반환 0 + 핵심 출력)."""

from __future__ import annotations

import pytest

import cli
from examples import EXAMPLES


@pytest.mark.integration
def test_cli_list_examples(capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["--list-examples"]) == 0
    out = capsys.readouterr().out
    assert "pipe_pressure_drop" in out


@pytest.mark.integration
def test_cli_example_with_similarity(capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["--example", "pipe_pressure_drop", "--similarity"]) == 0
    out = capsys.readouterr().out
    assert "Eu" in out and "Re" in out
    assert "상사법칙" in out


@pytest.mark.integration
def test_cli_unknown_example_returns_1() -> None:
    assert cli.main(["--example", "nonexistent"]) == 1


@pytest.mark.integration
def test_cli_manual_vars(capsys: pytest.CaptureFixture) -> None:
    spec = (
        "F:M L T^-2:force:dep, L:L:length, V:L T^-1:velocity, "
        "rho:M L^-3:density, mu:M L^-1 T^-1:dynamic_viscosity"
    )
    assert cli.main(["--vars", spec]) == 0
    out = capsys.readouterr().out
    assert "Re" in out


@pytest.mark.integration
def test_cli_text_fixture(capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("PI_ENGINE_PROVIDER", "fixture")  # 테스트 중 실제 claude 호출 방지
    prompt = EXAMPLES["ship_wave_resistance"].natural_language
    assert cli.main(["--text", prompt]) == 0
    out = capsys.readouterr().out
    assert "Fr" in out


@pytest.mark.unit
def test_parse_var_spec() -> None:
    v = cli.parse_var_spec("rho:M L^-3:density")
    assert v.symbol == "rho"
    assert not v.is_dependent
    dep = cli.parse_var_spec("F:M L T^-2:force:dep")
    assert dep.is_dependent
