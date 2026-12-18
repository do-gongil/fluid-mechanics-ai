"""Streamlit 대화형 데모 — 자연어/수동/예제 입력 → Pi 도출 → 무차원수·상사법칙.

실행:
    streamlit run app.py

비즈니스 로직은 모두 src/ 에 있고, 이 파일은 표시(presentation) 전용이다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

try:  # .env 로드
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.dimensions import QuantityType, Variable  # noqa: E402
from examples import EXAMPLES  # noqa: E402
from src.matcher import identify_all  # noqa: E402
from src.pi_engine import PiResult, buckingham_pi  # noqa: E402
from src.similarity import analyze_similarity  # noqa: E402

st.set_page_config(page_title="차원해석 엔진", page_icon="🌀", layout="wide")

QTYPE_VALUES = [q.value for q in QuantityType]


def render_result(result: PiResult) -> None:
    ids = identify_all(result)
    order = result.order()

    st.subheader("① 입력 변수")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "기호": v.symbol,
                    "이름": v.name,
                    "차원": str(v.dimension),
                    "물리량 종류": v.quantity_type.value,
                    "종속변수": v.is_dependent,
                }
                for v in result.variables
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("변수 수 n", result.n_vars)
    c2.metric("차원행렬 rank j", result.rank)
    c3.metric("무차원군 수 (n−j)", result.n_pi)
    c4.metric("교차검증", "통과" if result.cross_checked else "실패")

    st.subheader("② 무차원군 Π 및 식별 결과")
    for i, (pi, idp) in enumerate(zip(result.pi_groups, ids), start=1):
        col1, col2 = st.columns([3, 4])
        col1.latex(rf"\Pi_{{{i}}} = {pi.as_latex(order)}")
        if idp.match is not None:
            col2.success(f"**{idp.label()}**  ·  {idp.match.number.formula}  ·  {idp.match.number.physical_meaning}")
        elif idp.category == "geometric":
            col2.info(idp.label())
        else:
            col2.warning(idp.label())

    with st.expander("③ 유도 단계 (반복변수 방법)"):
        st.write(f"반복변수: **{', '.join(result.repeating)}**")
        for s in result.steps:
            st.text(s)

    st.subheader("④ 상사법칙 (White §5.5)")
    report = analyze_similarity(result, ids)
    st.write(f"**지배 무차원수:** {report.governing or '— (스케일링 정의된 수 없음)'}")
    if report.scaling_laws:
        st.dataframe(
            pd.DataFrame(
                [{"물리량": law.quantity, "모형/실물 비": law.as_text(), "근거": law.note} for law in report.scaling_laws]
            ),
            hide_index=True,
            use_container_width=True,
        )
    for conflict in report.conflicts:
        st.warning(conflict)


def main() -> None:
    st.title("🌀 AI 기반 자동 차원해석 엔진 및 상사법칙 도출기")
    st.caption("Buckingham Pi 정리 · 무차원수 자동 식별 · 상사법칙 — White 『유체역학』 9판 Chapter 5")

    with st.sidebar:
        st.header("상태")
        from src.llm_extractor import active_provider_name, analyze_from_text

        provider = active_provider_name()
        if provider == "api":
            st.success("🟢 Claude API 사용 중 (라이브 추출)")
        elif provider == "claude_code":
            st.success("🟢 Claude Code 구독 사용 중 (라이브 추출)")
        else:
            st.info("⚪ Fixture 오프라인 모드\n(API 키·claude CLI 없음 → 사전 추출 결과 사용)")
        st.caption(f"provider = `{provider}`  ·  `.env`의 PI_ENGINE_PROVIDER로 강제 지정 가능")
        st.markdown("---")
        st.markdown(
            "**입력 방법**\n\n"
            "1. 자연어: 문제를 한국어로 서술 → LLM이 변수 추출\n"
            "2. 수동: 변수·차원·종류 직접 입력\n"
            "3. 교재 예제: 6개 검증 예제 선택"
        )

    tab_nl, tab_manual, tab_example = st.tabs(["📝 자연어 (LLM)", "✍️ 수동 입력", "📚 교재 예제"])

    with tab_nl:
        prompt = st.text_area(
            "문제를 자연어로 설명하세요",
            value=EXAMPLES["pipe_pressure_drop"].natural_language,
            height=120,
        )
        if st.button("분석", key="nl_btn", type="primary"):
            with st.spinner("변수 추출 → Pi 도출 중..."):
                try:
                    extraction, result, _ids = analyze_from_text(prompt)
                    st.caption(f"추출 출처: **{extraction.source}** · 요약: {extraction.problem_summary}")
                    render_result(result)
                except Exception as exc:
                    st.error(f"분석 실패: {exc}")

    with tab_manual:
        st.write("변수를 입력하세요. 차원은 `M L^-1 T^-2` 형식, 종류는 드롭다운에서 선택.")
        default = pd.DataFrame(
            [
                {"기호": "F", "차원": "M L T^-2", "물리량 종류": "force", "종속변수": True},
                {"기호": "L", "차원": "L", "물리량 종류": "length", "종속변수": False},
                {"기호": "V", "차원": "L T^-1", "물리량 종류": "velocity", "종속변수": False},
                {"기호": "rho", "차원": "M L^-3", "물리량 종류": "density", "종속변수": False},
                {"기호": "mu", "차원": "M L^-1 T^-1", "물리량 종류": "dynamic_viscosity", "종속변수": False},
            ]
        )
        edited = st.data_editor(
            default,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "물리량 종류": st.column_config.SelectboxColumn(options=QTYPE_VALUES),
                "종속변수": st.column_config.CheckboxColumn(),
            },
            key="manual_editor",
        )
        if st.button("분석", key="manual_btn", type="primary"):
            try:
                variables = [
                    Variable.make(
                        str(row["기호"]).strip(),
                        str(row["차원"]).strip(),
                        str(row["물리량 종류"]).strip() or "unknown",
                        is_dependent=bool(row["종속변수"]),
                    )
                    for _, row in edited.iterrows()
                    if str(row["기호"]).strip()
                ]
                render_result(buckingham_pi(variables))
            except Exception as exc:
                st.error(f"분석 실패: {exc}")

    with tab_example:
        key = st.selectbox("교재 예제 선택", list(EXAMPLES), format_func=lambda k: EXAMPLES[k].title)
        ex = EXAMPLES[key]
        st.caption(f"{ex.reference} · {ex.description}")
        render_result(buckingham_pi(ex.variables))


if __name__ == "__main__":
    main()
else:
    main()
