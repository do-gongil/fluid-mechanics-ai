"""학습/검증 결과로 figure만 재생성 (그림이 이미 있거나 보고서 갱신 시).

    python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from examples import run_all_examples  # noqa: E402
from visualize import make_all_figures  # noqa: E402


def main() -> int:
    results = run_all_examples()
    paths = make_all_figures(results, ROOT / "results" / "figures")
    for p in paths:
        print(f"saved {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
