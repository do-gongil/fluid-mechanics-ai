"""test_examples.py — 교재 6예제 검증 (루브릭 20%).

엔진 결과가 수기 도출 기대값과 정확히 일치하는지 (Π 개수·식별 무차원수·교차검증).
"""

from __future__ import annotations

import pytest

from examples import EXAMPLES, run_all_examples, run_example


@pytest.mark.unit
@pytest.mark.parametrize("key", list(EXAMPLES))
def test_each_example_passes(key: str) -> None:
    r = run_example(key)
    assert r["cross_checked"], f"{key}: 교차검증 실패"
    assert r["n_pi"] == r["expected_pi_count"], f"{key}: Π 개수 불일치"
    assert r["identified_symbols"] == r["expected_symbols"], (
        f"{key}: 식별 무차원수 불일치 — got {r['identified_symbols']}, "
        f"expected {r['expected_symbols']}"
    )
    assert r["passed"]


@pytest.mark.unit
def test_pipe_example_has_seven_variables() -> None:
    """루브릭 30% A: 5변수 초과 문제 처리 (7변수 파이프)."""
    r = run_example("pipe_pressure_drop")
    assert r["n_vars"] == 7
    assert r["rank"] == 3
    assert r["n_pi"] == 4


@pytest.mark.unit
def test_compressible_identifies_mach() -> None:
    r = run_example("compressible_drag")
    assert "Ma" in r["identified_symbols"]
    assert {"Re", "Ma", "C_F"} == set(r["identified_symbols"])


@pytest.mark.unit
def test_required_five_numbers_covered_across_examples() -> None:
    """루브릭 A: 6예제 전체가 Re·Fr·Ma·We·Eu 를 모두 교재 검증한다."""
    all_results = run_all_examples()
    covered: set[str] = set()
    for r in all_results.values():
        covered.update(r["identified_symbols"])
    assert {"Re", "Fr", "Ma", "We", "Eu"}.issubset(covered)


@pytest.mark.unit
def test_all_examples_pass() -> None:
    results = run_all_examples()
    failed = [k for k, r in results.items() if not r["passed"]]
    assert not failed, f"실패한 예제: {failed}"


@pytest.mark.unit
def test_export_result_writes_yaml(tmp_path) -> None:
    from examples import export_result

    out = export_result("drag_immersed_body", tmp_path)
    assert (out / "config.yaml").exists()
    assert (out / "result.yaml").exists()
