"""Linear two-compartment IV bolus pharmacokinetics.

The model tracks drug amounts in a central compartment, a peripheral
compartment, and the cumulative amount eliminated. After an intravenous
bolus the plasma concentration in the central compartment follows a
bi-exponential decline: a faster distribution phase, then a slower
elimination phase.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp


def _require_positive(name: str, value: float) -> float:
    """Return ``value`` as float if it is finite and strictly positive."""
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite number strictly greater than 0, got {value!r}")
    return number


def _as_time_array(t: ArrayLike, *, name: str = "t") -> NDArray[np.float64]:
    """Convert times to a 1-D float array and check they are finite."""
    times = np.asarray(t, dtype=float)
    if times.ndim == 0:
        times = times.reshape(1)
    if times.ndim != 1:
        raise ValueError(f"{name} must be a scalar or a one-dimensional sequence of times")
    if times.size == 0:
        raise ValueError(f"{name} must contain at least one time point")
    if not np.all(np.isfinite(times)):
        raise ValueError(f"{name} must contain only finite values")
    return times


def _require_sorted_nonnegative_times(t_eval: ArrayLike) -> NDArray[np.float64]:
    """Validate a simulation time grid: finite, non-negative, and sorted."""
    times = _as_time_array(t_eval, name="t_eval")
    if np.any(times < 0.0):
        raise ValueError("t_eval must contain only non-negative times")
    if np.any(np.diff(times) < 0.0):
        raise ValueError("t_eval must be sorted in non-decreasing order")
    return times


@dataclass(frozen=True)
class PKParams:
    """Micro-constants of a linear two-compartment IV bolus model.

    Parameters
    ----------
    V1:
        Volume of the central compartment, in litres.
    k10:
        First-order elimination rate constant from the central compartment,
        in 1/h.
    k12:
        First-order transfer rate constant from the central to the peripheral
        compartment, in 1/h.
    k21:
        First-order transfer rate constant from the peripheral to the central
        compartment, in 1/h.
    """

    V1: float
    k10: float
    k12: float
    k21: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "V1", _require_positive("V1", self.V1))
        object.__setattr__(self, "k10", _require_positive("k10", self.k10))
        object.__setattr__(self, "k12", _require_positive("k12", self.k12))
        object.__setattr__(self, "k21", _require_positive("k21", self.k21))


class HybridParameters(NamedTuple):
    """Macro-constants and derived metrics of the bi-exponential solution.

    ``alpha`` and ``beta`` are the hybrid rate constants (1/h), with
    ``alpha > beta``. ``A`` and ``B`` are the corresponding intercepts of
    plasma concentration (same units as dose / V1). Half-lives are in hours,
    clearance in L/h, and ``auc_inf`` in concentration-time units.
    """

    alpha: float
    beta: float
    A: float
    B: float
    t_half_alpha: float
    t_half_beta: float
    clearance: float
    auc_inf: float


def hybrid_parameters(dose: float, params: PKParams) -> HybridParameters:
    """Return hybrid constants and derived PK metrics for an IV bolus.

    For the linear two-compartment model the central concentration is

        C1(t) = A * exp(-alpha * t) + B * exp(-beta * t)

    with

        alpha, beta = 0.5 * (k10 + k12 + k21 +/- sqrt(discriminant))
        discriminant = (k10 + k12 + k21)^2 - 4 * k10 * k21

    and intercepts chosen so that C1(0) = dose / V1 and the initial
    distribution flux matches the micro-constants.
    """
    dose = _require_positive("dose", dose)

    k_sum = params.k10 + params.k12 + params.k21
    discriminant = np.sqrt(k_sum**2 - 4.0 * params.k10 * params.k21)
    alpha = 0.5 * (k_sum + discriminant)
    beta = 0.5 * (k_sum - discriminant)

    c0 = dose / params.V1
    A = c0 * (alpha - params.k21) / (alpha - beta)
    B = c0 * (params.k21 - beta) / (alpha - beta)

    clearance = params.k10 * params.V1
    auc_inf = dose / clearance

    return HybridParameters(
        alpha=float(alpha),
        beta=float(beta),
        A=float(A),
        B=float(B),
        t_half_alpha=float(np.log(2.0) / alpha),
        t_half_beta=float(np.log(2.0) / beta),
        clearance=float(clearance),
        auc_inf=float(auc_inf),
    )


def analytical_concentration(
    t: ArrayLike,
    dose: float,
    params: PKParams,
) -> NDArray[np.float64]:
    """Exact central-compartment concentration after an IV bolus.

    Implements C1(t) = A * exp(-alpha * t) + B * exp(-beta * t).
    ``t`` may be a scalar or a one-dimensional array of times in hours.
    """
    times = _as_time_array(t, name="t")
    if np.any(times < 0.0):
        raise ValueError("t must contain only non-negative times")

    hybrid = hybrid_parameters(dose, params)
    concentration = hybrid.A * np.exp(-hybrid.alpha * times) + hybrid.B * np.exp(
        -hybrid.beta * times
    )
    return np.asarray(concentration, dtype=float)


def _two_compartment_rhs(
    _t: float,
    y: NDArray[np.float64],
    params: PKParams,
) -> list[float]:
    """Mass balances for central amount, peripheral amount, and eliminated amount."""
    a1, a2, _a_elim = y
    da1 = -(params.k10 + params.k12) * a1 + params.k21 * a2
    da2 = params.k12 * a1 - params.k21 * a2
    da_elim = params.k10 * a1
    return [da1, da2, da_elim]


def simulate_ode(
    t_eval: ArrayLike,
    dose: float,
    params: PKParams,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> dict[str, NDArray[np.float64]]:
    """Integrate the two-compartment mass balances after an IV bolus.

    The state is ``[A1, A2, A_elim]`` with initial condition
    ``[dose, 0, 0]``. Integration always starts at t = 0, even if the first
    requested time is later. Returns a dictionary with arrays ``t``, ``A1``,
    ``A2``, ``A_elim``, and ``C1 = A1 / V1``.
    """
    dose = _require_positive("dose", dose)
    times = _require_sorted_nonnegative_times(t_eval)

    y0 = np.array([dose, 0.0, 0.0], dtype=float)
    t_end = float(times[-1])

    if t_end == 0.0:
        a1 = np.full(times.shape, dose, dtype=float)
        zeros = np.zeros(times.shape, dtype=float)
        return {
            "t": times.copy(),
            "A1": a1,
            "A2": zeros.copy(),
            "A_elim": zeros.copy(),
            "C1": a1 / params.V1,
        }

    solution = solve_ivp(
        fun=lambda t, y: _two_compartment_rhs(t, y, params),
        t_span=(0.0, t_end),
        y0=y0,
        t_eval=times,
        rtol=rtol,
        atol=atol,
        method="RK45",
        dense_output=False,
    )
    if not solution.success:
        raise RuntimeError(f"ODE solver failed: {solution.message}")

    a1 = np.asarray(solution.y[0], dtype=float)
    a2 = np.asarray(solution.y[1], dtype=float)
    a_elim = np.asarray(solution.y[2], dtype=float)
    return {
        "t": np.asarray(solution.t, dtype=float),
        "A1": a1,
        "A2": a2,
        "A_elim": a_elim,
        "C1": a1 / params.V1,
    }


def generate_synthetic_data(
    t_samples: ArrayLike,
    dose: float,
    params: PKParams,
    rel_noise: float = 0.06,
    add_noise: float = 0.0,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Draw noisy plasma concentrations from the analytical IV bolus curve.

    The observation model is proportional plus optional additive Gaussian
    error:

        C_obs = C_true * (1 + rel_noise * z1) + add_noise * z2

    where ``z1`` and ``z2`` are independent standard normal draws. Values
    are clipped so that every returned concentration is strictly positive.
    The same ``seed`` always reproduces the same sample.
    """
    times = _as_time_array(t_samples, name="t_samples")
    if np.any(times < 0.0):
        raise ValueError("t_samples must contain only non-negative times")

    rel_noise = float(rel_noise)
    add_noise = float(add_noise)
    if not np.isfinite(rel_noise) or rel_noise < 0.0:
        raise ValueError(f"rel_noise must be a finite number >= 0, got {rel_noise!r}")
    if not np.isfinite(add_noise) or add_noise < 0.0:
        raise ValueError(f"add_noise must be a finite number >= 0, got {add_noise!r}")

    c_true = analytical_concentration(times, dose, params)
    rng = np.random.default_rng(seed)

    c_obs = c_true.copy()
    if rel_noise > 0.0:
        c_obs = c_obs * (1.0 + rel_noise * rng.normal(0.0, 1.0, size=c_true.shape))
    if add_noise > 0.0:
        c_obs = c_obs + add_noise * rng.normal(0.0, 1.0, size=c_true.shape)

    # Keep every reported concentration strictly above zero.
    positive_floor = np.finfo(float).tiny
    return np.maximum(c_obs, positive_floor)
