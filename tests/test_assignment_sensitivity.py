from itertools import product

import numpy as np
import pandas as pd
import pytest

from pysynth import Panel, placebo_test
from pysynth.results import make_estimate


def assignment_result(post=(4, 1, 3, 4), donor_pool="reassign"):
    units = ("IL", "TX", "WA", "CA")
    panel = Panel(np.zeros((4, 4)), 3, 2, units=units)

    class Fit:
        def fit(self, sample):
            value = post[units.index(sample.units[-1])]
            return make_estimate(
                sample,
                "fixed gaps",
                np.zeros(sample.n_control),
                counterfactual=[1, 1, value, value],
            )

    return placebo_test(Fit(), panel, donor_pool=donor_pool)


def test_probability_bounds_attained_with_ties_and_nonuniform_assignment():
    result = assignment_result()
    ratios = [1, 1.5, 2.75]
    bounds = result.assignment_sensitivity(ratios)
    assert list(bounds.index) == ratios
    assert bounds.loc[1].tolist() == [result.p_value, result.p_value]
    for ratio in ratios:
        tails = []
        for masses in product([1, ratio], repeat=4):
            probabilities = pd.Series(masses, index=["TX", "CA", "IL", "WA"])
            probabilities = probabilities / probabilities.sum()
            p_value = result.weighted_p_value(probabilities)
            assert p_value == pytest.approx(probabilities[["CA", "IL"]].sum())
            tails.append(p_value)
        np.testing.assert_allclose(bounds.loc[ratio], [min(tails), max(tails)])
    assert result.weighted_p_value(pd.Series({"IL": 0, "TX": 0.75, "CA": 0.25, "WA": 0})) == 0.25


def test_bounds_at_extreme_ratios_and_all_tied():
    ratio = np.finfo(float).max
    bounds = assignment_result().assignment_sensitivity(ratio).iloc[0]
    assert bounds.p_lower * ratio == pytest.approx(1)
    assert bounds.p_upper == 1
    assert assignment_result((1, 1, 1, 1)).assignment_sensitivity(ratio).iloc[0].tolist() == [1, 1]


def test_assignment_design_and_screen_must_be_symmetric():
    states = assignment_result()
    for invalid in (assignment_result(donor_pool="untreated"), states.with_pre_mspe_cutoff(1)):
        with pytest.raises(ValueError, match="unscreened"):
            invalid.assignment_sensitivity(2)
        with pytest.raises(ValueError, match="unscreened"):
            invalid.weighted_p_value(pd.Series(0.25, index=states.table.index))
    restored = states.with_pre_mspe_cutoff(1).with_pre_mspe_cutoff(None)
    pd.testing.assert_frame_equal(
        restored.assignment_sensitivity(2), states.assignment_sensitivity(2)
    )


@pytest.mark.parametrize("values", [[], [[2]], -1, 0.5, np.nan, np.inf, True, "2"])
def test_invalid_probability_ratio(values):
    with pytest.raises(ValueError, match="ratio"):
        assignment_result().assignment_sensitivity(values)


@pytest.mark.parametrize(
    "values, labels",
    [
        ([0.1, 0.2, 0.3, 0.4], ["TX", "TX", "CA", "IL"]),
        ([0.1, 0.2, 0.3, 0.4], ["TX", "WA", "CA", "NY"]),
        ([0.5, 0, 0, 0.5], ["TX", "CA", "IL", "WA"]),
        ([0.3, -0.1, 0.5, 0.3], ["TX", "CA", "IL", "WA"]),
        ([1, np.nan, 0, 0], ["TX", "CA", "IL", "WA"]),
        ([1, 1, 0, 0], ["TX", "CA", "IL", "WA"]),
        (["0", "1", "0", "0"], ["TX", "CA", "IL", "WA"]),
    ],
)
def test_invalid_assignment_probabilities(values, labels):
    with pytest.raises(ValueError):
        assignment_result().weighted_p_value(pd.Series(values, index=labels))
    with pytest.raises(TypeError, match="Series"):
        assignment_result().weighted_p_value(values)


def test_weighted_assignment_with_compound_unit_identifiers():
    from pysynth import DifferenceInDifferences

    units = (("US", "IA"), ("US", "KS"), ("US", "TX"))
    panel = Panel([[1, 1, 1], [1, 1, 2], [1, 2, 3], [2, 2, 6]], 2, 2, units=units)
    result = placebo_test(DifferenceInDifferences(), panel, donor_pool="reassign")
    probs = pd.Series([0.2, 0.3, 0.5], index=units)
    assert result.weighted_p_value(probs) == pytest.approx(0.7)
