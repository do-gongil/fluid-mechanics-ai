"""전체 파이프라인 실행기 — 6예제 검증 → 식별 → 상사 → 결과/그림 생성.

사용:
    python run_all.py                  # 6예제 검증 + 결과 yaml + figure 4종
    python run_all.py --quick          # figure 생략 (검증만)
    python run_all.py --with-llm       # 자연어→변수→Pi 라이브(또는 Fixture) 데모 추가
    python run_all.py --make-docx      # 마지막에 report/report.docx 생성
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

try:  # .env 로드 (ANTHROPIC_API_KEY / PI_ENGINE_PROVIDER 등)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
except Exception:  # pragma: no cover
    pass

from examples import EXAMPLES, export_result, run_all_examples  # noqa: E402
from llm_extractor import seed_fixtures_from_examples  # noqa: E402


def _print_summary(results: dict) -> int:
    print("\n" + "=" * 72)
    print(f"{'예제':<26}{'n':>3}{'j':>3}{'Π':>3}  {'식별 무차원수':<22}{'검증':>6}")
    print("-" * 72)
    n_pass = 0
    for r in results.values():
        ok = r["passed"]
        n_pass += ok
        print(
            f"{r['title']:<26}{r['n_vars']:>3}{r['rank']:>3}{r['n_pi']:>3}  "
            f"{', '.join(r['identified_symbols']):<22}{'PASS' if ok else 'FAIL':>6}"
        )
    print("-" * 72)
    print(f"통과: {n_pass}/{len(results)}  교재 검증 예제")
    print("=" * 72)
    return n_pass


def _llm_demo() -> None:
    from llm_extractor import analyze_from_text, get_provider
    from matcher import identify_all  # noqa: F401

    provider = get_provider(prefer_live=True)
    prompt = EXAMPLES["pipe_pressure_drop"].natural_language
    print("\n[LLM 데모] 자연어 → 변수 추출 → Pi 도출")
    print(f"  입력: {prompt}")
    extraction, result, ids = analyze_from_text(prompt, provider=provider)
    print(f"  추출 출처: {extraction.source}")
    print(f"  추출 변수: {', '.join(v.symbol for v in extraction.variables)}")
    print(f"  n={result.n_vars}, rank={result.rank}, Π={result.n_pi}, 교차검증={result.cross_checked}")
    order = result.order()
    for i, (pi, idp) in enumerate(zip(result.pi_groups, ids), start=1):
        print(f"    Π{i} = {pi.as_ascii(order):<22} → {idp.label()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="차원해석 엔진 전체 파이프라인")
    parser.add_argument("--quick", action="store_true", help="figure 생성 생략")
    parser.add_argument("--with-llm", action="store_true", help="LLM 자연어 추출 데모 추가")
    parser.add_argument("--make-docx", action="store_true", help="report/report.docx 생성")
    args = parser.parse_args(argv)

    # 1) 오프라인 fixture 시드 (키 없이도 LLM 데모 동작)
    seed_fixtures_from_examples()

    # 2) 6예제 검증 + 결과 저장
    results = run_all_examples()
    for key in EXAMPLES:
        export_result(key, ROOT / "results")
    n_pass = _print_summary(results)

    # 3) figure
    if not args.quick:
        from visualize import make_all_figures

        paths = make_all_figures(results, ROOT / "results" / "figures")
        print(f"\nfigure {len(paths)}종 생성:")
        for p in paths:
            print(f"  {p.relative_to(ROOT)}")

    # 4) LLM 데모
    if args.with_llm:
        _llm_demo()

    # 5) 보고서
    if args.make_docx:
        try:
            sys.path.insert(0, str(ROOT / "report"))
            import make_docx  # type: ignore

            make_docx.build()
        except Exception as exc:  # pragma: no cover
            print(f"[경고] report.docx 생성 실패: {exc}")

    all_pass = n_pass == len(results)
    print(("\n전체 검증 PASS" if all_pass else "\n일부 검증 FAIL") + " — 차원해석 엔진")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
