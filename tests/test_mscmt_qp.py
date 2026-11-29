"""Analytic optimality checks for failed-MSCMT quadratic repairs."""

import numpy as np
import pytest

from pysynth._mscmt_qp import solve


def test_weighted_quadratic_analytic_solution_and_scale_invariance():
    design = np.array([[-1.0, 1.0], [-3.0, 1.0]])
    weights, diagnostics = solve(design)
    np.testing.assert_allclose(weights, [0.3, 0.7], atol=1e-10)
    assert diagnostics["objective"] == pytest.approx(0.1)
    assert diagnostics["dual_gap"] < 1e-10
    scaled, other = solve(design * 1e6)
    np.testing.assert_allclose(weights, scaled, atol=1e-10)
    assert other["objective"] == pytest.approx(diagnostics["objective"] * 1e12)


def test_duplicate_sampled_donors_keep_identical_quadratic():
    design = np.array([[-1.0, 1.0, 1.0], [-3.0, 1.0, 1.0]])
    weights, diagnostics = solve(design)
    assert weights[0] == pytest.approx(0.3, abs=1e-10)
    assert weights[1:].sum() == pytest.approx(0.7, abs=1e-10)
    assert diagnostics["objective"] == pytest.approx(0.1)
    assert diagnostics["dual_gap"] < 1e-10


def test_exact_fit_has_zero_loss_even_when_squared_scale_overflows():
    weights, diagnostics = solve([[-1e200, 1e200]])
    np.testing.assert_array_equal(weights, [0.5, 0.5])
    assert diagnostics["objective"] == 0.0


def test_distant_unused_donor_does_not_mask_an_improving_transfer():
    design = np.array([[-0.9, 0.1, -0.9], [0.0, 0.0, 1e4]])
    weights, diagnostics = solve(design)
    np.testing.assert_allclose(weights, [0.1, 0.9, 0.0], atol=1e-12)
    assert diagnostics["objective"] < 1e-20
