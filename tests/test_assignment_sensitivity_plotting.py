"""Attainable placebo p-values and their annotated thresholds."""

import numpy as np
import pytest

from pysynth import Panel, placebo_test, plot_assignment_sensitivity, save_figure
from pysynth.results import make_estimate

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt


def fixed_placebos(n=39, *, tied=False):
    y = np.ones((4, n))
    if not tied:
        y[2:, -1] = 2

    class ZeroForecast:
        def fit(self, sample):
            return make_estimate(
                sample, "Zero forecast", np.zeros(sample.n_control), counterfactual=np.zeros(4)
            )

    return placebo_test(ZeroForecast(), Panel(y, n - 1, 2), donor_pool="reassign")


@pytest.mark.parametrize("figsize", [(7.2, 3.4), (3.5, 2.5)])
def test_assignment_plot_uses_attainable_bounds_and_exact_crossing(figsize):
    result = fixed_placebos()
    fig, ax = plot_assignment_sensitivity(result, figsize=figsize)
    try:
        lines = {line.get_label(): line for line in ax.lines}
        x = lines["Upper bound"].get_xdata()
        expected = result.assignment_sensitivity(x)
        np.testing.assert_array_equal(lines["Upper bound"].get_ydata(), expected.p_upper)
        np.testing.assert_array_equal(lines["Lower bound"].get_ydata(), expected.p_lower)
        diamond = next(line for line in ax.lines if line.get_marker() == "D")
        np.testing.assert_allclose(diamond.get_xydata(), [[2, 0.05]])
        assert [text.get_text() for text in ax.texts] == [
            "Upper · 0.0732",
            "Lower · 0.0087",
            "Equal assignment · 1/39",
            "α = 0.05 at R = 2",
        ]
        fig.canvas.draw()
        boxes = [text.get_window_extent() for text in ax.texts]
        for i, box in enumerate(boxes):
            assert ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max)
            assert all(not box.overlaps(other) for other in boxes[:i])
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "maximum, tied, alpha, expected",
    [
        (1, False, 0.05, "Equal assignment · 1/4"),
        (1e3, True, 0.05, "Lower = upper · 1"),
        (3, False, 0.25, "Equal assignment · 1/4 = α = 0.25"),
        (3, False, 0.6, "Upper · 0.5"),
    ],
)
def test_assignment_plot_handles_coincident_bounds_and_unreached_thresholds(
    maximum, tied, alpha, expected
):
    fig, ax = plot_assignment_sensitivity(
        fixed_placebos(4, tied=tied), max_probability_ratio=maximum, alpha=alpha
    )
    try:
        assert expected in [text.get_text() for text in ax.texts]
        assert all(line.get_marker() != "D" for line in ax.lines)
        if tied:
            assert len(ax.collections) == 0
            assert ax.get_xscale() == "log"
        if maximum == 1:
            assert ax.get_xticks().tolist() == [1]
    finally:
        plt.close(fig)


def test_assignment_plot_rejects_screened_result_and_invalid_parameters():
    result = fixed_placebos(3)
    with pytest.raises(ValueError, match="unscreened"):
        plot_assignment_sensitivity(result.with_pre_mspe_cutoff(5))
    for option, value in [
        ("alpha", True),
        ("alpha", 1),
        ("max_probability_ratio", np.inf),
        ("max_probability_ratio", 0.4),
    ]:
        with pytest.raises(ValueError, match=option):
            plot_assignment_sensitivity(result, **{option: value})


def test_assignment_plot_crossing_near_equal_assignment_clears_the_curve():
    fig, ax = plot_assignment_sensitivity(fixed_placebos(), alpha=0.026)
    try:
        fig.canvas.draw()
        text = next(t for t in ax.texts if t.get_text().startswith("α ="))
        line = next(line for line in ax.lines if line.get_label() == "Upper bound")
        path = line.get_transform().transform_path(line.get_path())
        assert not path.intersects_bbox(text.get_window_extent(), filled=False)
    finally:
        plt.close(fig)


def test_resized_export_makes_room_for_rendered_endpoint_labels(tmp_path):
    fig, ax = plot_assignment_sensitivity(fixed_placebos())
    try:
        original_limits = ax.get_ylim()
        fig.set_size_inches(3.5, 2.5)
        endpoints = ax.texts[:2]
        for text in endpoints:
            text.set_fontsize(13)
        ax.text(0.5, 0.9, "Custom note", transform=ax.transAxes)
        save_figure(fig, tmp_path / "assignment.png")
        fig.canvas.draw()
        assert ax.get_ylim()[0] < original_limits[0]
        assert ax.get_ylim()[1] > original_limits[1]
        for text in endpoints:
            box = text.get_window_extent()
            assert ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max)
    finally:
        plt.close(fig)
