"""Publication figures for in-space placebo inference."""

from numbers import Real

import numpy as np

from .inference import PlaceboResult
from .plotting import (
    BLUE,
    INK,
    LITERATURE,
    MUTED,
    _axes_style,
    _figure_grid,
    _finish_figure,
    _intervention,
    _time,
    _time_axis,
    publication_style,
)


def plot_placebo_gaps(
    result: PlaceboResult,
    *,
    title: str = "In-space placebo gaps",
    ylabel: str = "Observed − counterfactual",
    xlabel: str | None = None,
    treated_label: str | None = None,
    note: str | None = None,
    figsize: tuple[float, float] = (7.2, 4.4),
):
    """Plot the treated gap and eligible placebo paths. Return a figure and one axis.

    The rank and denominator refer to the displayed units. Select another
    pre-fit screen with `result.with_pre_mspe_cutoff(multiplier)` before
    plotting. Shading starts at the first treated observation. The calendar,
    gaps and assignment fits come directly from the supplied result.
    """
    from matplotlib.lines import Line2D

    if not isinstance(result, PlaceboResult):
        raise TypeError("result must be a PlaceboResult")
    selected = result.table.loc[result.table.eligible]
    actual = result.table.index[result.table.treated][0]
    treated_name = str(actual) if treated_label is None else treated_label
    count = len(selected) - 1
    count_label = f"{count} of {len(result.placebos)} placebo paths"
    if result.max_pre_mspe_ratio is not None:
        count_label += f" · pre-MSPE ≤ {result.max_pre_mspe_ratio:g}× treated"
    if result.max_pre_rmse_ratio is not None:
        count_label += f" · pre-RMSE ≤ {result.max_pre_rmse_ratio:g}× treated"
    rank_label = f"{treated_name} · post/pre MSPE rank {result.rank}/{len(selected)}"
    times = result.treated.effects.index
    x, kind = _time(times)
    with publication_style():
        fig, body = _figure_grid(figsize, title, None, note)
        ax = fig.add_subplot(body)
        _axes_style(ax)
        _time_axis(ax, times, x, kind)
        _intervention(ax, x, result.treated.n_pre)
        ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
        for unit in selected.index[~selected.treated]:
            ax.plot(
                x,
                result.placebos[unit].effects,
                color=MUTED,
                linewidth=0.7,
                alpha=0.48,
                zorder=2,
                label=str(unit),
            )
        (line,) = ax.plot(x, result.treated.effects, color=BLUE, linewidth=2, zorder=3)
        ax.legend(
            [line, Line2D([], [], color=MUTED, linewidth=1)],
            [rank_label, count_label],
            loc="best",
            fontsize=8,
            frameon=True,
            framealpha=0.94,
            facecolor="white",
            edgecolor="none",
        )
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel or times.name or ("Time (days)" if kind == "duration" else "Time"))
        _finish_figure(fig)
        return fig, ax


def plot_assignment_sensitivity(
    result: PlaceboResult,
    *,
    max_probability_ratio: float = 3,
    alpha: float = 0.05,
    title: str = "Sensitivity to unequal assignment probabilities",
    figsize: tuple[float, float] = (7.2, 3.4),
):
    """Plot sharp bounds on the assignment p-value. Return a figure and one axis.

    Use unscreened ``donor_pool="reassign"`` fits. The horizontal axis gives
    the maximum ratio R between any two units' assignment probabilities.
    At R=1 the probability is the equal-assignment rank divided by the number
    of assignments. The filled region shows the p-values attainable under
    the selected R. A diamond marks the first R where the upper bound reaches
    ``alpha``, when it lies within the displayed range. See
    :meth:`pysynth.PlaceboResult.assignment_sensitivity`.
    """
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator

    if not isinstance(result, PlaceboResult):
        raise TypeError("result must be a PlaceboResult")
    if (
        isinstance(max_probability_ratio, (bool, np.bool_))
        or not isinstance(max_probability_ratio, Real)
        or not np.isfinite(max_probability_ratio)
        or max_probability_ratio < 1
    ):
        raise ValueError("max_probability_ratio must be a finite number >= 1")
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")

    maximum = float(max_probability_ratio)
    log_scale = maximum > 10
    if log_scale:
        # Geometric sampling gives each displayed decade the same resolution.
        ratios = np.r_[np.geomspace(1, maximum, 256, endpoint=False), maximum]
    else:
        ratios = np.unique(np.linspace(1, maximum, 257))
    bounds = result.assignment_sensitivity(ratios)
    lower, upper = bounds.p_lower.to_numpy(), bounds.p_upper.to_numpy()
    uniform = upper[0]
    k, n = result.rank, len(result.table)

    def probability(value):
        text = f"{value:.3g}"
        return f"1 − {1 - value:.2g}" if value < 1 and text == "1" else text

    with publication_style():
        fig, body = _figure_grid(figsize, title, None, None)
        ax = fig.add_subplot(body)
        _axes_style(ax)
        if log_scale:
            ax.set_xscale("log")
            # Limiting the locator's decades also avoids out-of-range ticks.
            exponents = np.arange(
                0, np.log10(maximum) + 1e-12, max(1, int(np.ceil(np.log10(maximum) / 5)))
            )
            ticks = np.power(10.0, exponents)
            ax.set_xticks(ticks, [f"{tick:.3g}" for tick in ticks])
            ax.xaxis.set_minor_locator(NullLocator())
        elif maximum - 1 > 0.01:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        if maximum == 1:
            ax.set_xlim(0.9, 1.1)
            ax.set_xticks([1], ["1"])
        else:
            ax.set_xlim(1, maximum)
        if maximum == 1 or k == n:
            padding = min(0.10, max(0.03, uniform / 4))
            ax.set_ylim(max(0, uniform - padding), min(1, uniform + padding) + padding / 4)
        else:
            # Endpoint labels have a fixed font size. Short, single-column
            # figures require a larger fraction of the axis height for them.
            edge_fraction = max(0.17, 0.33 / max(0.4, figsize[1] - 1.4))
            padding = max(
                edge_fraction * (upper[-1] - lower[-1]), 0.015 * min(uniform, 1 - uniform)
            )
            ax.set_ylim(lower[-1] - padding, upper[-1] + padding)
        # Limits leave room around the extreme curves for direct labels.
        ymin, ymax = ax.get_ylim()
        ticks = MaxNLocator(nbins=5).tick_values(max(0, ymin), min(1, ymax))
        ax.set_yticks(ticks[(ticks >= max(0, ymin)) & (ticks <= min(1, ymax))])
        ax.set_ylabel("Attainable p-value")
        ax.set_xlabel("Maximum ratio of assignment probabilities (R)")

        def label(x, y, text, dx, dy, align, color):
            ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                va="bottom" if dy > 0 else "top",
                color=color,
                fontsize=8.5,
                fontweight="semibold",
            )

        ax.plot(1, uniform, "o", color=INK, markersize=4.5, clip_on=False, zorder=5)
        equal_text = f"Equal assignment · {k}/{n}"
        if uniform == alpha:
            equal_text += f" = α = {probability(alpha)}"
        if maximum == 1:
            label(1, uniform, equal_text, 0, -8, "center", INK)
        elif k == n:
            ax.plot(ratios, upper, color=BLUE, linewidth=1.6)
            label(1, uniform, equal_text, 6, -8, "left", INK)
            label(maximum, 1, "Lower = upper · 1", -4, -8, "right", BLUE)
        else:
            ax.fill_between(ratios, lower, upper, color=BLUE, alpha=0.10, linewidth=0)
            ax.plot(ratios, upper, color=BLUE, linewidth=1.7, label="Upper bound")
            ax.plot(ratios, lower, color=BLUE, linewidth=1.4, linestyle="--", label="Lower bound")
            label(maximum, upper[-1], f"Upper · {probability(upper[-1])}", -4, 4, "right", BLUE)
            label(maximum, lower[-1], f"Lower · {probability(lower[-1])}", -4, -4, "right", BLUE)
            # Place the equal-assignment label under the early part of the
            # declining curve so the text stays clear of that curve.
            early = int(len(ratios) * min(0.70, 1.8 / figsize[0]))
            label(1, lower[early], equal_text, 6, -3, "left", INK)
            if uniform < alpha <= upper[-1]:
                crossing = np.clip((n - k) / k * (alpha / (1 - alpha)), 1, maximum)
                ax.plot(
                    [1, crossing], [alpha, alpha], color=LITERATURE, linewidth=0.8, linestyle=":"
                )
                ax.plot(crossing, alpha, "D", color=LITERATURE, markersize=4.3, clip_on=False)
                # A crossing close to R=1 leaves little horizontal space before
                # the upper curve. Raise the label clear of the early curve.
                label_y = max(alpha, upper[early])
                if label_y > alpha:
                    ax.plot(
                        [crossing, crossing], [alpha, label_y], ":", color=LITERATURE, linewidth=0.8
                    )
                ratio_text = f"{crossing:.3g}"
                if crossing > 1 and ratio_text == "1":
                    ratio_text = f"1 + {crossing - 1:.2g}"
                approximate = not np.isclose(crossing, float(f"{crossing:.3g}"), rtol=1e-14, atol=0)
                sign = "≈" if approximate else "="
                label(
                    1,
                    label_y,
                    f"α = {probability(alpha)} at R {sign} {ratio_text}",
                    6,
                    4,
                    "left",
                    LITERATURE,
                )

        fig._pysynth_inset_labels = [(ax, tuple(ax.texts))]
        _finish_figure(fig)
        return fig, ax
