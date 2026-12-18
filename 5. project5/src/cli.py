"""차원해석 엔진 CLI — 재현 가능한 명령행 진입점.

사용 예:
    python src/cli.py --list-examples
    python src/cli.py --example pipe_pressure_drop --similarity
    python src/cli.py --vars "F:M L T^-2:force:dep, L:L:length, V:L T^-1:velocity, rho:M L^-3:density, mu:M L^-1 T^-1:dynamic_viscosity"
    python src/cli.py --text "선박의 조파저항 F는 선체 길이 L, 선속 V, 물 밀도 rho, 중력 g에 의존한다." --similarity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # .env 로드 (프로젝트 루트 = src의 상위)
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # pragma: no cover
    pass

# Windows cp949 콘솔에서도 ρ/μ/Θ 등 유니코드 출력이 깨지지 않도록 UTF-8 강제.
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # pragma: no cover
    pass

from dimensions import Variable  # noqa: E402
from examples import EXAMPLES  # noqa: E402
from matcher import identify_all  # noqa: E402
from pi_engine import PiResult, buckingham_pi  # noqa: E402
from similarity import analyze_similarity  # noqa: E402


def parse_var_spec(spec: str) -> Variable:
    """'symbol:dim:qtype[:dep]' 한 변수 파싱. 차원에는 콜론이 없으므로 안전."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) < 2:
        raise ValueError(f"변수 형식 오류 (symbol:dim[:qtype[:dep]]): {spec!r}")
    symbol, dim = parts[0], parts[1]
    qtype = parts[2] if len(parts) > 2 and parts[2] else "unknown"
    dep = len(parts) > 3 and parts[3].lower() in {"dep", "dependent", "true", "1"}
    return Variable.make(symbol, dim, qtype, is_dependent=dep)


def parse_vars_arg(arg: str) -> list[Variable]:
    return [parse_var_spec(s) for s in arg.split(",") if s.strip()]


def print_result(result: PiResult, *, show_similarity: bool = False) -> None:
    order = result.order()
    print("=" * 64)
    print("변수 목록:")
    for v in result.variables:
        dep = " [종속]" if v.is_dependent else ""
        print(f"  {v.symbol:<6} dim={str(v.dimension):<14} type={v.quantity_type.value}{dep}")
    print(f"\n변수 수 n = {result.n_vars},  차원행렬 rank j = {result.rank},  "
          f"무차원군 수 = n - j = {result.n_pi}")
    print(f"반복변수(repeating): {', '.join(result.repeating)}")
    print(f"교차검증(NumPy lstsq ↔ SymPy 영공간 ↔ 반복변수): {'통과' if result.cross_checked else '실패'}")

    print("\n무차원군 Π:")
    ids = identify_all(result)
    for i, (pi, idp) in enumerate(zip(result.pi_groups, ids), start=1):
        conf = f"  (확신도 {idp.match.confidence:.2f})" if idp.match else ""
        print(f"  Π{i} = {pi.as_ascii(order):<24} → {idp.label()}{conf}")

    if result.steps:
        print("\n유도 단계:")
        for s in result.steps:
            print(f"  {s}")

    if show_similarity:
        report = analyze_similarity(result, ids)
        print("\n" + "-" * 64)
        print("상사법칙 (White §5.5):")
        print(f"  지배 무차원수: {report.governing or '(스케일링 정의된 수 없음)'}")
        for law in report.scaling_laws:
            print(f"    {law.as_text():<22} [{law.driven_by}] {law.note}")
        if report.conflicts:
            print("  상충 경고:")
            for c in report.conflicts:
                print(f"    - {c}")
    print("=" * 64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI 기반 자동 차원해석 엔진 (Buckingham Pi)")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--example", help="교재 검증 예제 키")
    g.add_argument("--vars", help="변수 목록 'sym:dim:qtype[:dep], ...'")
    g.add_argument("--text", help="자연어 문제 (LLM/Fixture로 변수 추출)")
    g.add_argument("--list-examples", action="store_true", help="예제 키 목록 출력")
    parser.add_argument("--similarity", action="store_true", help="상사법칙도 함께 출력")
    args = parser.parse_args(argv)

    if args.list_examples:
        print("사용 가능한 교재 예제:")
        for key, ex in EXAMPLES.items():
            print(f"  {key:<24} {ex.title}  ({ex.reference})")
        return 0

    if args.example:
        if args.example not in EXAMPLES:
            print(f"알 수 없는 예제: {args.example}. --list-examples 참조.")
            return 1
        ex = EXAMPLES[args.example]
        print(f"[예제] {ex.title} — {ex.reference}")
        result = buckingham_pi(ex.variables)
        print_result(result, show_similarity=args.similarity)
        return 0

    if args.vars:
        variables = parse_vars_arg(args.vars)
        result = buckingham_pi(variables)
        print_result(result, show_similarity=args.similarity)
        return 0

    if args.text:
        from llm_extractor import analyze_from_text

        extraction, result, _ids = analyze_from_text(args.text)
        print(f"[자연어 추출: {extraction.source}] {extraction.problem_summary}")
        print_result(result, show_similarity=args.similarity)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
