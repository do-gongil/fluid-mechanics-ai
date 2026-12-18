"""pytest 루트 설정 — src/ 를 import 경로에 추가.

Project 4 관례(sys.path.insert로 src 모듈을 모듈명으로 직접 import)를 그대로 따른다.
이 파일이 프로젝트 루트(5. project5/)에 있으므로 pytest가 rootdir를 여기로 잡고
모든 테스트에서 `from dimensions import ...` 형태의 import가 동작한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
