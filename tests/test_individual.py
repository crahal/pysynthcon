"""Analytic checks of vanilla ISC and the two-stage donor restriction."""

import numpy as np
import pandas as pd
import pytest

from pysynth import IndividualSC, Panel, TwoStageIndividualSC


@pytest.fixture
def individual_panel():
    # A and B bracket the treated pre-path exactly. C is farther away.
    return Panel(
        [[0, 2, 1, 1], [0, 0, 2, 0], [0, 2, 100, 4]],
        n_control=3,
        n_pre=2,
        units=["A", "B", "C", "treated"],
    )


def test_isc_and_2sisc_have_distinct_donor_pools(individual_panel):
    vanilla = IndividualSC(
        backend="fixed_metric",
        n_bootstrap=0,
    ).fit(individual_panel)
    two_stage = TwoStageIndividualSC(backend="fixed_metric", n_bootstrap=0, n_neighbors=1).fit(
        individual_panel
    )
    assert vanilla.method == "ISC"
    assert two_stage.method == "2SISC"
    np.testing.assert_allclose(vanilla.weights, [0.5, 0.5, 0], atol=1e-6)
    np.testing.assert_array_equal(two_stage.weights, [1, 0, 0])
    assert vanilla.att == pytest.approx(3, abs=1e-5)
    assert two_stage.att == 4
    assert vanilla.metadata["selected_donors"] == ["A", "B", "C"]
    assert two_stage.metadata["selected_donors"] == ["A"]
    assert two_stage.metadata["n_eligible_donors"] == 3
    assert two_stage.metadata["n_selected_donors"] == 1
    assert two_stage.metadata["squared_distances"] == [1, 1, 4]


def test_2sisc_fits_convex_weights_inside_screened_pool(individual_panel):
    result = TwoStageIndividualSC(backend="fixed_metric", n_bootstrap=0, n_neighbors=2).fit(
        individual_panel
    )
    assert result.metadata["selected_donors"] == ["A", "B"]
    np.testing.assert_allclose(result.weights, [0.5, 0.5, 0], atol=1e-6)
    assert result.att == pytest.approx(3, abs=1e-5)


@pytest.mark.parametrize("n_neighbors", [3, 10])
@pytest.mark.parametrize("n_bootstrap", [0, 12])
def test_full_pool_2sisc_equals_isc(individual_panel, n_neighbors, n_bootstrap):
    options = {"n_bootstrap": n_bootstrap, "random_state": 17}
    vanilla = IndividualSC(backend="fixed_metric", **options).fit(individual_panel)
    two_stage = TwoStageIndividualSC(
        backend="fixed_metric", n_neighbors=n_neighbors, **options
    ).fit(individual_panel)
    np.testing.assert_array_equal(vanilla.weights, two_stage.weights)
    np.testing.assert_array_equal(vanilla.counterfactual, two_stage.counterfactual)
    assert vanilla.metadata["bootstrap_atts"] == two_stage.metadata["bootstrap_atts"]
    assert two_stage.metadata["n_selected_donors"] == 3


def test_2sisc_features_control_both_stages(individual_panel):
    # C is the sole exact match on supplied features, despite poor pre-outcome fit.
    features = np.array([[0, 10, 5, 5]])
    result = TwoStageIndividualSC(backend="fixed_metric", n_bootstrap=0, n_neighbors=1).fit(
        individual_panel, features=features
    )
    assert result.metadata["selected_donors"] == ["C"]
    assert result.metadata["matching_features"] == "supplied_features"
    np.testing.assert_array_equal(result.weights, [0, 0, 1])
    assert result.att == -96


def test_2sisc_ties_follow_panel_order(individual_panel):
    permutation = [1, 0, 2, 3]
    reordered = Panel(
        individual_panel.y[:, permutation],
        3,
        2,
        units=[individual_panel.units[i] for i in permutation],
    )
    fit = TwoStageIndividualSC(backend="fixed_metric", n_bootstrap=0, n_neighbors=1).fit(reordered)
    assert fit.metadata["selected_donors"] == ["B"]


def test_2sisc_never_uses_donor_or_treated_post_outcomes_for_weights(individual_panel):
    changed = individual_panel.y.copy()
    changed[2, :] = [-1000, 2000, -3000, 4000]
    other = Panel(changed, 3, 2, units=individual_panel.units)
    model = TwoStageIndividualSC(
        backend="fixed_metric", n_bootstrap=5, n_neighbors=2, random_state=3
    )
    before, after = model.fit(individual_panel), model.fit(other)
    assert before.metadata["selected_donors"] == after.metadata["selected_donors"]
    np.testing.assert_array_equal(before.weights, after.weights)


def test_2sisc_fit_many_retains_screening_and_person_weights(individual_panel):
    changed = individual_panel.y.copy()
    changed[2, -1] += 2
    other = Panel(changed, 3, 2, units=individual_panel.units)
    result = TwoStageIndividualSC(backend="fixed_metric", n_bootstrap=0, n_neighbors=1).fit_many(
        {"first": individual_panel, "second": other},
        person_weights={"first": 1, "second": 3},
    )
    assert result.att == 5.5
    assert result.summary.loc[0, "effect"] == 5.5
    for estimate in result.estimates.values():
        assert estimate.method == "2SISC"
        assert estimate.metadata["selected_donors"] == ["A"]


@pytest.mark.parametrize("n_neighbors", [-1, 1.5, None, True])
def test_2sisc_rejects_invalid_neighbor_count(individual_panel, n_neighbors):
    with pytest.raises(ValueError, match="n_neighbors must be a positive integer"):
        TwoStageIndividualSC(backend="fixed_metric", n_bootstrap=0, n_neighbors=n_neighbors).fit(
            individual_panel
        )


def test_isc_rejects_old_screening_configuration():
    with pytest.raises(TypeError):
        IndividualSC(backend="fixed_metric", n_bootstrap=0, n_neighbors=3)
    # A former positional neighbor count must not silently become n_bootstrap.
    with pytest.raises(TypeError):
        IndividualSC(3)


def test_original_isc_rejects_post_treatment_covariate_rows(individual_panel):
    with pytest.raises(ValueError, match="n_pre-by-units"):
        IndividualSC().fit(individual_panel, predictors={"age": individual_panel.y})


def test_original_isc_requires_named_groups_instead_of_fixed_metric_features(individual_panel):
    with pytest.raises(ValueError, match="named time-series"):
        IndividualSC().fit(individual_panel, features=individual_panel.y[:2])


@pytest.mark.parametrize("seed", [-1, 1.5, True, 2147483648])
def test_original_isc_rejects_invalid_r_seeds(individual_panel, seed):
    with pytest.raises(ValueError, match="random_state must be"):
        IndividualSC(random_state=seed).fit(individual_panel)


@pytest.mark.parametrize("scale", [1e-180, 1e180])
def test_two_stage_order_survives_nonrepresentable_squared_distances(scale):
    panel = Panel(np.array([[3, 1, 0], [2, 1, 0], [4, 2, 1]]) * scale, 2, 2)
    fit = TwoStageIndividualSC(n_neighbors=1).fit(panel)
    assert fit.metadata["selected_donors"] == [1]
    np.testing.assert_array_equal(fit.weights, [0, 1])


@pytest.mark.parametrize("scale", [1e-180, 1e-160, 1e180])
def test_geometrically_distinct_adjacent_extreme_donors_are_never_tied(scale):
    # The larger distance is first. Log-distance ranking gives them the same key.
    panel = Panel([[np.nextafter(scale, np.inf), scale, 0], [0, 0, 0], [0, 4, 5]], 2, 2)
    fit = TwoStageIndividualSC(n_neighbors=1).fit(panel)
    assert fit.metadata["selected_donors"] == [1]
    assert fit.metadata["distance_ordering"] == "exact"
    assert fit.att == 1.0


def test_explicit_event_offsets_align_skipped_waves_and_keep_the_person_att():
    first = Panel(
        [[0, 0], [0, 0], [0, 2], [0, 8]],
        1,
        2,
        times=[2018, 2019, 2020, 2022],
        units=["A", "first"],
    )
    second = Panel(
        [[0, 0], [0, 0], [0, 4], [0, 6], [0, 10]],
        1,
        2,
        times=[2011, 2012, 2013, 2014, 2015],
        units=["B", "second"],
    )
    model = TwoStageIndividualSC(n_neighbors=1)
    cases = {"first": first, "second": second}
    weights = {"first": 1, "second": 3}
    events = {
        "first": pd.Series(first.times - 2020, index=first.times).iloc[::-1],
        "second": [-2, -1, 0, 1, 2],
    }
    result = model.fit_many(cases, person_weights=weights, event_times=events)
    np.testing.assert_array_equal(result.summary.n, [2, 2, 2, 1, 2])
    np.testing.assert_array_equal(result.summary.weight_sum, [4, 4, 4, 3, 4])
    np.testing.assert_allclose(result.summary.effect, [0, 0, 3.5, 6, 9.5])
    positional = model.fit_many(cases, person_weights=weights)
    assert positional.summary.loc[1, "effect"] == 6.5
    assert result.att == positional.att == pytest.approx(6.25)


@pytest.mark.parametrize(
    "offsets",
    [
        {},
        {"first": [-1, 0, 1]},
        {"first": [-1, -1, 0]},
        {"first": [-2, -1, 0.5]},
        {"first": [0, 1]},
        {"first": [-2, -1, False]},
        {"first": np.array([-2, -1, 0], dtype="timedelta64[D]")},
        {"first": pd.Series([-2, -1, 0], index=[0, 1, 3])},
    ],
)
def test_invalid_event_times_raise_before_fitting(individual_panel, offsets):
    with pytest.raises(ValueError, match="event_times|Event-time dates"):
        TwoStageIndividualSC(n_neighbors=1).fit_many(
            {"first": individual_panel}, event_times=offsets
        )


def test_weighted_effect_avoids_overflow_in_products():
    panel = Panel([[1, 1], [2, 2], [1, 101]], 1, 2)
    fit = TwoStageIndividualSC(n_neighbors=1).fit_many(
        {"a": panel, "b": panel},
        person_weights={"a": 1e307, "b": 2e307},
    )
    assert fit.att == pytest.approx(100)
    assert fit.summary.loc[0, "effect"] == pytest.approx(100)
    assert fit.summary.loc[0, "weight_sum"] == pytest.approx(3e307)


def test_labelled_matching_features_align_donors_and_time():
    panel = Panel(
        [[1, 1, 1], [1, 1, 1], [20, -20, 0]], 2, 2, times=[1999, 2000, 2001], units=["A", "B", "Z"]
    )
    covariate = pd.DataFrame([[0, 10, 0], [1, 11, 1]], index=panel.times[:2], columns=panel.units)
    shuffled = covariate.loc[[2000, 1999], ["B", "A", "Z"]]
    result = TwoStageIndividualSC(n_neighbors=1).fit(panel, predictors={"x": shuffled})
    fixed = TwoStageIndividualSC(n_neighbors=1, backend="fixed_metric").fit(
        panel, features=shuffled
    )
    for fit in (fixed, result):
        assert fit.metadata["selected_donors"] == ["A"]
        assert fit.att == -20


def test_object_covariate_cannot_discard_a_complex_component(individual_panel):
    covariate = individual_panel.y[:2].astype(object)
    covariate[0, 0] = np.complex128(1j)
    with pytest.raises(ValueError, match="observed real"):
        TwoStageIndividualSC(n_neighbors=1).fit(individual_panel, predictors={"x": covariate})


@pytest.mark.parametrize("alteration", ["post", "duplicate_dates", "wrong_unit", "duplicate_units"])
@pytest.mark.parametrize("model", [IndividualSC(), TwoStageIndividualSC(n_neighbors=1)])
def test_mislabeled_predictors_cannot_include_posttreatment_or_other_units(
    individual_panel,
    alteration,
    model,
):
    panel = individual_panel
    value = pd.DataFrame(panel.y[:2], index=panel.times[:2], columns=panel.units)
    if alteration == "post":
        value.index = panel.times[-2:]
    elif alteration == "duplicate_dates":
        value.index = [panel.times[0], panel.times[0]]
    elif alteration == "wrong_unit":
        value.columns = ["A", "B", "other", "treated"]
    else:
        value.columns = ["A", "B", "B", "treated"]
    with pytest.raises(ValueError, match="panel labels"):
        model.fit(panel, predictors={"covariate": value})
