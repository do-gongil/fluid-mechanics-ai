"""교재 Chapter 5 검증 예제 6개 — 수작업 결과 vs 엔진 결과 비교 (루브릭 20%).

Reference: White, *Fluid Mechanics*, 9th Ed., Chapter 5 (§5.3 Pi 정리 예제 류).

각 예제는 (변수 목록 + 자연어 설명 + 기대 무차원수)를 담는다. 기대값은 교재의
표준 결과를 수기로 도출한 것이며(보고서에 유도 과정 첨부), run_example()이 엔진
결과와 정확히 일치하는지 검사한다. 6개 예제가 Re·Fr·Ma·We·Eu(필수 5수) + St 를
모두 교재 예제로 검증한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from dimensions import QuantityType as Q
from dimensions import Variable
from matcher import identify_all
from pi_engine import buckingham_pi


def _v(symbol: str, dim: str, qt: Q, *, dep: bool = False, name: str = "") -> Variable:
    return Variable.make(symbol, dim, qt, is_dependent=dep, name=name)


@dataclass(frozen=True)
class TextbookExample:
    key: str
    title: str
    reference: str
    variables: tuple[Variable, ...]
    natural_language: str
    expected_numbers: frozenset[str]
    expected_pi_count: int
    description: str = ""


EXAMPLES: dict[str, TextbookExample] = {
    # 1) 잠긴 물체의 항력 — White §5.3 대표 예제. → C_F = f(Re)
    "drag_immersed_body": TextbookExample(
        key="drag_immersed_body",
        title="잠긴 물체의 항력",
        reference="White §5.3 (항력 차원해석)",
        variables=(
            _v("F", "M L T^-2", Q.FORCE, dep=True, name="항력"),
            _v("L", "L", Q.LENGTH, name="특성 길이"),
            _v("V", "L T^-1", Q.VELOCITY, name="유속"),
            _v("rho", "M L^-3", Q.DENSITY, name="밀도"),
            _v("mu", "M L^-1 T^-1", Q.DYNAMIC_VISCOSITY, name="점성계수"),
        ),
        natural_language=(
            "잠긴 물체에 작용하는 항력 F는 물체의 특성 길이 L, 유속 V, "
            "유체 밀도 rho, 점성계수 mu에 의존한다. 관련 무차원군을 도출해줘."
        ),
        expected_numbers=frozenset({"C_F", "Re"}),
        expected_pi_count=2,
        description="C_F = F/(ρV²L²) = f(Re). 5변수·3차원 → 2개 Π.",
    ),
    # 2) 파이프 압력강하 (7변수, 5변수 초과) → Eu, L/D, ε/D, Re
    "pipe_pressure_drop": TextbookExample(
        key="pipe_pressure_drop",
        title="파이프 내 압력강하",
        reference="White §5.4 (관유동 무차원화)",
        variables=(
            _v("dp", "M L^-1 T^-2", Q.PRESSURE, dep=True, name="압력강하"),
            _v("D", "L", Q.LENGTH, name="관 지름"),
            _v("Lp", "L", Q.LENGTH, name="관 길이"),
            _v("eps", "L", Q.ROUGHNESS, name="표면 거칠기"),
            _v("V", "L T^-1", Q.VELOCITY, name="평균 유속"),
            _v("rho", "M L^-3", Q.DENSITY, name="밀도"),
            _v("mu", "M L^-1 T^-1", Q.DYNAMIC_VISCOSITY, name="점성계수"),
        ),
        natural_language=(
            "파이프 내 유동에서 압력강하 dp에 영향을 주는 변수를 분석해줘. "
            "관 지름 D, 관 길이 Lp, 표면 거칠기 eps, 평균 유속 V, 밀도 rho, "
            "점성 mu를 고려한다."
        ),
        expected_numbers=frozenset({"Eu", "Re"}),
        expected_pi_count=4,
        description="Δp/(ρV²)=Eu = f(Re, L/D, ε/D). 7변수·3차원 → 4개 Π (2개는 기하 비).",
    ),
    # 3) 선박 조파저항(자유표면) → C_F, Fr
    "ship_wave_resistance": TextbookExample(
        key="ship_wave_resistance",
        title="선박의 조파저항 (자유표면)",
        reference="White §5.5 (자유표면 상사)",
        variables=(
            _v("F", "M L T^-2", Q.FORCE, dep=True, name="조파저항"),
            _v("L", "L", Q.LENGTH, name="선체 길이"),
            _v("V", "L T^-1", Q.VELOCITY, name="선속"),
            _v("rho", "M L^-3", Q.DENSITY, name="물 밀도"),
            _v("g", "L T^-2", Q.GRAVITY, name="중력가속도"),
        ),
        natural_language=(
            "선박의 조파저항 F는 선체 길이 L, 선속 V, 물의 밀도 rho, "
            "중력가속도 g에 의존한다. 무차원군을 도출해줘."
        ),
        expected_numbers=frozenset({"C_F", "Fr"}),
        expected_pi_count=2,
        description="C_F = f(Fr). 자유표면 유동의 지배 무차원수는 Froude 수.",
    ),
    # 4) 기체 흐름 속 액적 분열 → We
    "droplet_breakup_weber": TextbookExample(
        key="droplet_breakup_weber",
        title="액적 분열 (표면장력)",
        reference="White §5.4 (Weber 수)",
        variables=(
            _v("rho", "M L^-3", Q.DENSITY, name="기체 밀도"),
            _v("V", "L T^-1", Q.VELOCITY, name="상대속도"),
            _v("D", "L", Q.LENGTH, name="액적 지름"),
            _v("sigma", "M T^-2", Q.SURFACE_TENSION, name="표면장력"),
        ),
        natural_language=(
            "기체 흐름 속 액적의 분열은 기체 밀도 rho, 상대속도 V, 액적 지름 D, "
            "표면장력 sigma에 지배된다. 무차원군을 구해줘."
        ),
        expected_numbers=frozenset({"We"}),
        expected_pi_count=1,
        description="We = ρV²D/σ. 4변수·3차원 → 1개 Π (관성/표면장력).",
    ),
    # 5) 원기둥 와류 방출 주파수 → St, Re
    "vortex_shedding": TextbookExample(
        key="vortex_shedding",
        title="원기둥 뒤 와류 방출",
        reference="White §5.4 (Strouhal 수)",
        variables=(
            _v("f", "T^-1", Q.FREQUENCY, dep=True, name="방출 주파수"),
            _v("V", "L T^-1", Q.VELOCITY, name="유속"),
            _v("L", "L", Q.LENGTH, name="원기둥 지름"),
            _v("rho", "M L^-3", Q.DENSITY, name="밀도"),
            _v("mu", "M L^-1 T^-1", Q.DYNAMIC_VISCOSITY, name="점성계수"),
        ),
        natural_language=(
            "원기둥 뒤 와류 방출 주파수 f는 유속 V, 원기둥 지름 L, 밀도 rho, "
            "점성 mu에 의존한다. 무차원군을 도출해줘."
        ),
        expected_numbers=frozenset({"St", "Re"}),
        expected_pi_count=2,
        description="St = fL/V = f(Re). 와류 방출 주파수의 무차원화.",
    ),
    # 6) 압축성(고속) 항력 → C_F, Re, Ma
    "compressible_drag": TextbookExample(
        key="compressible_drag",
        title="압축성 고속 유동의 항력",
        reference="White §5.4 (Mach 수)",
        variables=(
            _v("F", "M L T^-2", Q.FORCE, dep=True, name="항력"),
            _v("L", "L", Q.LENGTH, name="특성 길이"),
            _v("V", "L T^-1", Q.VELOCITY, name="유속"),
            _v("rho", "M L^-3", Q.DENSITY, name="밀도"),
            _v("mu", "M L^-1 T^-1", Q.DYNAMIC_VISCOSITY, name="점성계수"),
            _v("a", "L T^-1", Q.SOUND_SPEED, name="음속"),
        ),
        natural_language=(
            "고속(압축성) 유동에서 물체의 항력 F는 특성 길이 L, 유속 V, 밀도 rho, "
            "점성 mu, 그리고 음속 a에 의존한다. 무차원군을 도출해줘."
        ),
        expected_numbers=frozenset({"C_F", "Re", "Ma"}),
        expected_pi_count=3,
        description="C_F = f(Re, Ma). 6변수·3차원 → 3개 Π. 음속 도입으로 Mach 수 등장.",
    ),
}


def run_example(key: str) -> dict:
    """예제를 엔진으로 풀고 기대값과 대조한 결과 딕셔너리 반환."""
    ex = EXAMPLES[key]
    result = buckingham_pi(ex.variables)
    order = result.order()
    ids = identify_all(result)
    identified = {idp.match.number.symbol for idp in ids if idp.match is not None}

    passed = (
        result.cross_checked
        and result.n_pi == ex.expected_pi_count
        and identified == set(ex.expected_numbers)
    )
    return {
        "key": ex.key,
        "title": ex.title,
        "reference": ex.reference,
        "n_vars": result.n_vars,
        "rank": result.rank,
        "n_pi": result.n_pi,
        "pi_groups_ascii": [pi.as_ascii(order) for pi in result.pi_groups],
        "pi_groups_latex": [pi.as_latex(order) for pi in result.pi_groups],
        "identified": [idp.label() for idp in ids],
        "identified_symbols": sorted(identified),
        "expected_symbols": sorted(ex.expected_numbers),
        "expected_pi_count": ex.expected_pi_count,
        "cross_checked": result.cross_checked,
        "passed": passed,
        "steps": list(result.steps),
        "repeating": list(result.repeating),
    }


def run_all_examples() -> dict[str, dict]:
    return {key: run_example(key) for key in EXAMPLES}


def export_result(key: str, base_dir: str | Path) -> Path:
    """results/<key>/{config.yaml, result.yaml} 저장. 저장 디렉토리 경로 반환."""
    ex = EXAMPLES[key]
    out = Path(base_dir) / key
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "key": ex.key,
        "title": ex.title,
        "reference": ex.reference,
        "variables": [
            {
                "symbol": v.symbol,
                "name": v.name,
                "dimension": str(v.dimension),
                "quantity_type": v.quantity_type.value,
                "is_dependent": v.is_dependent,
            }
            for v in ex.variables
        ],
        "natural_language": ex.natural_language,
        "expected_numbers": sorted(ex.expected_numbers),
        "expected_pi_count": ex.expected_pi_count,
    }
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

    result = run_example(key)
    with open(out / "result.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(result, f, allow_unicode=True, sort_keys=False)
    return out
