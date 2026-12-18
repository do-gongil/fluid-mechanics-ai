"""test_visualize.py — figure 생성 통합 스모크."""

from __future__ import annotations

import pytest

from examples import run_all_examples
from visualize import (
    fig_dimension_matrix,
    fig_similarity_scaling,
    make_all_figures,
    setup_rcparams,
)


@pytest.mark.integration
def test_make_all_figures(tmp_path) -> None:
    results = run_all_examples()
    paths = make_all_figures(results, tmp_path)
    assert len(paths) == 4
    for p in paths:
        assert p.exists() and p.stat().st_size > 0


@pytest.mark.integration
def test_fig_dimension_matrix(tmp_path) -> None:
    from examples import EXAMPLES

    setup_rcparams()
    out = fig_dimension_matrix(
        list(EXAMPLES["drag_immersed_body"].variables), tmp_path / "dm.png", title="test"
    )
    assert out.exists() and out.stat().st_size > 0


@pytest.mark.integration
def test_fig_similarity_scaling(tmp_path) -> None:
    setup_rcparams()
    out = fig_similarity_scaling(tmp_path / "sim.png")
    assert out.exists() and out.stat().st_size > 0
