# gradio_app.py  ─ data/ CSV 자동 로드 · Water/Nitrogen/Oxygen · SI 단독
from __future__ import annotations
import gradio as gr
import pandas as pd
from fluid_web_backend import get_range_message, run_prediction

def _safe_range_message(fluid: str, input_unit: str) -> str:
    try:
        return get_range_message(fluid, input_unit)
    except Exception:
        return "ℹ️ 데이터 파일 준비 중이거나 data/ 폴더를 확인하세요."

def predict_wrapper(fluid: str, input_temp: float | None, input_unit: str):
    if input_temp is None:
        input_temp = 25.0
    try:
        return run_prediction(fluid, float(input_temp), input_unit)
    except FileNotFoundError as e:
        empty = pd.DataFrame()
        return (f"### ❌ 데이터 파일 없음\n{e}", empty, None, empty, str(e))
    except Exception as e:
        empty = pd.DataFrame()
        return (f"### ❌ 오류\n{e}", empty, None, empty, str(e))

DESCRIPTION = """
# AI 기반 유체 물성 예측 (NIST Dataset)

NIST CSV 파일을 자동으로 읽어 **Water / Nitrogen(N₂) / Oxygen(O₂)** 물성을 예측합니다.

| 파일명 | 유체 |
|--------|------|
| `Water_nist.csv` | Water (포화 액상) |
| `N_nist.csv`     | Nitrogen N₂ (포화 액상) |
| `O_nist.csv`     | Oxygen O₂ (포화 액상) |
"""

with gr.Blocks(title="Fluid Property Predictor") as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        fluid      = gr.Dropdown(
            choices=["water", "nitrogen", "oxygen"],
            value="water", label="유체 선택",
        )
        input_temp = gr.Number(value=25.0, label="온도 입력")
        input_unit = gr.Radio(
            choices=["°C", "K", "°F"], value="°C",
            label="입력 온도 단위",
        )

    range_msg   = gr.Markdown(_safe_range_message("water", "°C"))
    predict_btn = gr.Button("물성 예측 (SI)", variant="primary")

    with gr.Row():
        summary = gr.Markdown(label="예측 요약")
        status  = gr.Markdown(label="상태")

    result_tbl  = gr.Dataframe(
        headers=None, datatype="str", wrap=True,
        label="예측 결과 [SI]", interactive=False,
    )
    curve_plot  = gr.Plot(label="예측 곡선")
    metrics_tbl = gr.Dataframe(
        headers=None, datatype="str", wrap=True,
        label="모델 성능 요약", interactive=False,
    )

    with gr.Accordion("사용 예시", open=False):
        gr.Examples(
            examples=[
                ["water",    25.0,  "°C"],
                ["water",    100.0, "°C"],
                ["nitrogen", -150.0,"°C"],
                ["oxygen",   -150.0,"°C"],
            ],
            inputs=[fluid, input_temp, input_unit],
            outputs=[summary, result_tbl, curve_plot, metrics_tbl, status],
            fn=predict_wrapper, cache_examples=False,
        )

    fluid.change(fn=_safe_range_message, inputs=[fluid, input_unit], outputs=range_msg)
    input_unit.change(fn=_safe_range_message, inputs=[fluid, input_unit], outputs=range_msg)
    predict_btn.click(
        fn=predict_wrapper,
        inputs=[fluid, input_temp, input_unit],
        outputs=[summary, result_tbl, curve_plot, metrics_tbl, status],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
