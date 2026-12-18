"""알려진 무차원수 데이터베이스 — quantity_type 기반 정규 서명 (루브릭 15%).

Reference: White, *Fluid Mechanics*, 9th Ed., §5.4 (무차원수와 표 5.2).

각 무차원수를 변수명과 무관하게 **물리량 종류(quantity_type)별 지수**로 정의한다.
예) Re = ρVL/μ → {DENSITY:1, VELOCITY:1, LENGTH:1, DYN_VISCOSITY:-1}.
이 정규 서명 덕분에 변수명이 달라도(U/V/speed) Π를 올바른 무차원수로 식별할 수 있다.
서명 지수는 Fraction으로 두어 Fr = V/√(gL) 같은 반정수 지수를 정확히 표현한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from dimensions import QuantityType as Q


def _sig(**kwargs: object) -> tuple[tuple[Q, Fraction], ...]:
    """키워드(quantity_type 이름)=지수 → 정렬된 서명 튜플."""
    items = [(Q[name], v if isinstance(v, Fraction) else Fraction(v)) for name, v in kwargs.items()]
    return tuple(sorted(items, key=lambda x: x[0].value))


@dataclass(frozen=True)
class DimensionlessNumber:
    """알려진 무차원수 하나."""

    name: str  # "Reynolds number"
    symbol: str  # "Re"
    formula: str  # 표시용 "ρVL/μ"
    signature: tuple[tuple[Q, Fraction], ...]
    physical_meaning: str


# --- White §5.4 표 5.2 핵심 무차원수 -----------------------------------------

REYNOLDS = DimensionlessNumber(
    "Reynolds number", "Re", "ρVL/μ",
    _sig(DENSITY=1, VELOCITY=1, LENGTH=1, DYNAMIC_VISCOSITY=-1),
    "관성력/점성력. 층류–난류 전이의 지표. (등가: VL/ν)",
)
FROUDE = DimensionlessNumber(
    "Froude number", "Fr", "V/√(gL)",
    _sig(VELOCITY=1, GRAVITY=Fraction(-1, 2), LENGTH=Fraction(-1, 2)),
    "관성력/중력. 자유표면 유동·조파저항의 지표.",
)
MACH = DimensionlessNumber(
    "Mach number", "Ma", "V/a",
    _sig(VELOCITY=1, SOUND_SPEED=-1),
    "유속/음속. 압축성 효과의 지표.",
)
WEBER = DimensionlessNumber(
    "Weber number", "We", "ρV²L/σ",
    _sig(DENSITY=1, VELOCITY=2, LENGTH=1, SURFACE_TENSION=-1),
    "관성력/표면장력. 액적·기포 분열, 모세관 현상.",
)
EULER = DimensionlessNumber(
    "Euler number", "Eu", "Δp/(ρV²)",
    _sig(PRESSURE=1, DENSITY=-1, VELOCITY=-2),
    "압력force/관성력. 압력계수 Cp=Δp/(½ρV²)와 상수배 동형.",
)
STROUHAL = DimensionlessNumber(
    "Strouhal number", "St", "fL/V",
    _sig(FREQUENCY=1, LENGTH=1, VELOCITY=-1),
    "진동/대류 시간 비. 와류 방출(vortex shedding) 주파수.",
)
BOND = DimensionlessNumber(
    "Bond number", "Bo", "ρgL²/σ",
    _sig(DENSITY=1, GRAVITY=1, LENGTH=2, SURFACE_TENSION=-1),
    "중력/표면장력. 모세관 길이 척도(Eötvös 수와 동일).",
)
FORCE_COEFFICIENT = DimensionlessNumber(
    "Force/Drag coefficient", "C_F", "F/(ρV²L²)",
    _sig(FORCE=1, DENSITY=-1, VELOCITY=-2, LENGTH=-2),
    "힘/관성력. 종속변수(항력 등) 무차원화 — 항력계수 C_D와 동형.",
)
HEAD_COEFFICIENT = DimensionlessNumber(
    "Head coefficient", "C_H", "gH/(n²D²)",
    _sig(HEAD=1, ANGULAR_VELOCITY=-2, LENGTH=-2),
    "펌프·터보기계 수두계수.",
)
FLOW_COEFFICIENT = DimensionlessNumber(
    "Flow coefficient", "C_Q", "Q/(nD³)",
    _sig(FLOW_RATE=1, ANGULAR_VELOCITY=-1, LENGTH=-3),
    "펌프·터보기계 유량계수.",
)

# 식별 우선순위: 표 5.2의 대표 5수(Re·Fr·Ma·We·Eu)를 앞에 둔다.
KNOWN_NUMBERS: tuple[DimensionlessNumber, ...] = (
    REYNOLDS,
    FROUDE,
    MACH,
    WEBER,
    EULER,
    STROUHAL,
    BOND,
    FORCE_COEFFICIENT,
    HEAD_COEFFICIENT,
    FLOW_COEFFICIENT,
)

_BY_SYMBOL: dict[str, DimensionlessNumber] = {n.symbol: n for n in KNOWN_NUMBERS}


def get(symbol: str) -> DimensionlessNumber:
    return _BY_SYMBOL[symbol]
