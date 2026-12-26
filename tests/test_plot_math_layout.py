"""Rendering regression coverage for compact and mathematically formatted plots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from plotting.math_labels import apply_figure_math_labels, format_math_label
from plotting.plot_utils import create_polar_contour_plot, create_surface_plot


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("v_x", r"$v_{x}$"),
        ("I_COM", r"$I_{\mathrm{COM}}$"),
        ("f′₀", r"$f_{0}^{\prime}$"),
        ("|ψ|²", r"$|\psi|^2$"),
        ("f(x, y)", "$f(x,y)$"),
        ("Linear momentum", "Linear momentum"),
        ("$x$", "$x$"),
    ],
)
def test_math_label_formats_only_known_symbols(label: str, expected: str) -> None:
    assert format_math_label(label) == expected
    assert format_math_label(expected) == expected


def test_math_labels_render_in_axes_and_legend() -> None:
    figure, axis = plt.subplots()
    try:
        axis.set_xlabel("x")
        axis.set_ylabel("f′₀")
        axis.plot([0, 1], [1, 2], label="v_x")
        axis.legend()
        apply_figure_math_labels(figure)
        FigureCanvasAgg(figure).draw()
        assert axis.get_xlabel() == "$x$"
        assert axis.get_ylabel() == r"$f_{0}^{\prime}$"
        assert axis.get_legend().get_texts()[0].get_text() == r"$v_{x}$"
    finally:
        plt.close(figure)


@pytest.mark.parametrize("size", [(12, 5.2), (8.5, 4.2), (6.5, 4)])
@pytest.mark.parametrize("polar", [False, True])
def test_laplace_projection_keeps_colorbar_and_labels_inside_canvas(size, polar) -> None:
    x = np.linspace(0, 1, 40)
    field = np.tile(x, (len(x), 1))
    figure = (
        create_polar_contour_plot(
            x, x, field, title="Laplace Equation (2D)\nPolar view · origin: (0, 0)"
        )
        if polar
        else create_surface_plot(x, x, field, title="Laplace Equation (2D)")
    )
    try:
        figure.set_size_inches(*size)
        figure.set_dpi(100)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        axis = figure.axes[0]
        colorbar = axis.child_axes[0]
        axis_bounds = axis.get_tightbbox(renderer)
        assert axis_bounds.x0 >= 0 and axis_bounds.x1 <= figure.bbox.width
        assert axis_bounds.y0 >= 0 and axis_bounds.y1 <= figure.bbox.height
        assert 0 < colorbar.bbox.x0 - axis.bbox.x1 < 0.3 * axis.bbox.width
        if not polar:
            assert not axis.zaxis.label.get_window_extent(renderer).overlaps(colorbar.bbox)
        else:
            assert "degrees" in figure._supxlabel.get_text()
            assert figure._suptitle.get_window_extent(renderer).x1 <= figure.bbox.width
    finally:
        plt.close(figure)
