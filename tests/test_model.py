"""Validation tests for the two-compartment IV bolus model."""

from __future__ import annotations

import numpy as np
import pytest

from pk_modeling import (
    PKParams,
    analytical_concentration,
    generate_synthetic_data,
    hybrid_parameters,
    simulate_ode,
)


# Distinct micro-constant regimes used for ODE vs analytical checks.
PARAMETER_REGIMES = [
    PKParams(V1=10.0, k10=0.25, k12=0.40, k21=0.20),
    PKParams(V1=5.0, k10=0.80, k12=1.50, k21=0.90),
    PKParams(V1=20.0, k10=0.05, k12=0.10, k21=0.08),
    PKParams(V1=12.0, k10=0.15, k12=0.02, k21=0.30),
    PKParams(V1=8.0, k10=0.40, k12=1.20, k21=0.10),
]


@pytest.fixture
def reference_params() -> PKParams:
    return PKParams(V1=10.0, k10=0.25, k12=0.40, k21=0.20)


@pytest.fixture
def reference_dose() -> float:
    return 100.0


@pytest.mark.parametrize("params", PARAMETER_REGIMES)
def test_ode_matches_analytical_solution(params: PKParams) -> None:
    dose = 100.0
    t_eval = np.linspace(0.0, 24.0, 97)

    numerical = simulate_ode(t_eval, dose, params)
    analytical = analytical_concentration(t_eval, dose, params)

    np.testing.assert_allclose(
        numerical["C1"],
        analytical,
        rtol=1e-6,
        atol=1e-8,
    )


@pytest.mark.parametrize("params", PARAMETER_REGIMES)
def test_mass_balance_is_conserved(params: PKParams) -> None:
    dose = 75.0
    t_eval = np.linspace(0.0, 36.0, 73)
    result = simulate_ode(t_eval, dose, params)

    total_mass = result["A1"] + result["A2"] + result["A_elim"]
    np.testing.assert_allclose(total_mass, dose, rtol=1e-8, atol=1e-10)


def test_initial_concentration_equals_dose_over_volume(
    reference_params: PKParams,
    reference_dose: float,
) -> None:
    result = simulate_ode([0.0], reference_dose, reference_params)
    expected = reference_dose / reference_params.V1

    assert result["C1"][0] == pytest.approx(expected)
    assert analytical_concentration(0.0, reference_dose, reference_params)[0] == pytest.approx(
        expected
    )


def test_hybrid_intercepts_recover_initial_concentration(
    reference_params: PKParams,
    reference_dose: float,
) -> None:
    hybrid = hybrid_parameters(reference_dose, reference_params)
    assert hybrid.A + hybrid.B == pytest.approx(reference_dose / reference_params.V1)
    assert hybrid.alpha > hybrid.beta > 0.0


def test_derived_pk_metrics(
    reference_params: PKParams,
    reference_dose: float,
) -> None:
    hybrid = hybrid_parameters(reference_dose, reference_params)

    assert hybrid.clearance == pytest.approx(reference_params.k10 * reference_params.V1)
    assert hybrid.auc_inf == pytest.approx(reference_dose / hybrid.clearance)
    assert hybrid.auc_inf == pytest.approx(hybrid.A / hybrid.alpha + hybrid.B / hybrid.beta)
    assert hybrid.t_half_alpha == pytest.approx(np.log(2.0) / hybrid.alpha)
    assert hybrid.t_half_beta == pytest.approx(np.log(2.0) / hybrid.beta)
    assert hybrid.t_half_alpha < hybrid.t_half_beta


@pytest.mark.parametrize(
    "kwargs",
    [
        {"V1": 0.0, "k10": 0.2, "k12": 0.3, "k21": 0.1},
        {"V1": 10.0, "k10": 0.0, "k12": 0.3, "k21": 0.1},
        {"V1": 10.0, "k10": 0.2, "k12": 0.0, "k21": 0.1},
        {"V1": 10.0, "k10": 0.2, "k12": 0.3, "k21": 0.0},
        {"V1": -1.0, "k10": 0.2, "k12": 0.3, "k21": 0.1},
        {"V1": 10.0, "k10": -0.2, "k12": 0.3, "k21": 0.1},
        {"V1": 10.0, "k10": 0.2, "k12": -0.3, "k21": 0.1},
        {"V1": 10.0, "k10": 0.2, "k12": 0.3, "k21": -0.1},
    ],
)
def test_pkparams_rejects_non_positive_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PKParams(**kwargs)


@pytest.mark.parametrize("dose", [0.0, -10.0])
def test_functions_reject_non_positive_dose(
    dose: float,
    reference_params: PKParams,
) -> None:
    t_eval = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        simulate_ode(t_eval, dose, reference_params)
    with pytest.raises(ValueError):
        hybrid_parameters(dose, reference_params)
    with pytest.raises(ValueError):
        analytical_concentration(t_eval, dose, reference_params)
    with pytest.raises(ValueError):
        generate_synthetic_data(t_eval, dose, reference_params)


def test_simulate_ode_rejects_negative_or_unsorted_times(
    reference_params: PKParams,
    reference_dose: float,
) -> None:
    with pytest.raises(ValueError):
        simulate_ode([-0.1, 1.0], reference_dose, reference_params)
    with pytest.raises(ValueError):
        simulate_ode([0.0, 2.0, 1.0], reference_dose, reference_params)


def test_synthetic_data_is_reproducible(
    reference_params: PKParams,
    reference_dose: float,
) -> None:
    t_samples = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0])

    first = generate_synthetic_data(
        t_samples,
        reference_dose,
        reference_params,
        rel_noise=0.06,
        add_noise=0.05,
        seed=42,
    )
    second = generate_synthetic_data(
        t_samples,
        reference_dose,
        reference_params,
        rel_noise=0.06,
        add_noise=0.05,
        seed=42,
    )
    other_seed = generate_synthetic_data(
        t_samples,
        reference_dose,
        reference_params,
        rel_noise=0.06,
        add_noise=0.05,
        seed=7,
    )

    np.testing.assert_array_equal(first, second)
    assert first.shape == t_samples.shape
    assert np.all(first > 0.0)
    assert not np.array_equal(first, other_seed)


def test_synthetic_data_without_noise_matches_analytical_curve(
    reference_params: PKParams,
    reference_dose: float,
) -> None:
    t_samples = np.array([0.0, 0.5, 1.0, 4.0, 12.0])
    observed = generate_synthetic_data(
        t_samples,
        reference_dose,
        reference_params,
        rel_noise=0.0,
        add_noise=0.0,
        seed=42,
    )
    expected = analytical_concentration(t_samples, reference_dose, reference_params)
    np.testing.assert_allclose(observed, expected)
