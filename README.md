# pk-inverse-modeling

This repository is a learning project on a linear two-compartment pharmacokinetic model after an intravenous bolus. The longer-term aim is to go from a verified forward model to inverse modeling: estimate the model parameters from noisy concentration-time data, quantify uncertainty in those estimates, and choose sampling times with a D-optimal design.

The work is organised in six milestones:

1. Forward model, analytical solution, synthetic data, and numerical checks.
2. Nonlinear least-squares estimation of the micro-constants from plasma concentrations.
3. Residual analysis and goodness-of-fit checks for the fitted model.
4. Uncertainty quantification: standard errors and confidence intervals for the estimated parameters.
5. Sensitivity of the concentration curve to each parameter, and practical identifiability with sparse samples.
6. D-optimal sampling design: choose measurement times that maximise information about the parameters.

## Milestone 1

Milestone 1 implements the forward model only.

- `PKParams` stores the central volume `V1` and the first-order rate constants `k10`, `k12`, and `k21`.
- `simulate_ode` integrates the mass balances for the central amount, peripheral amount, and cumulative eliminated amount.
- `hybrid_parameters` returns the bi-exponential constants `alpha`, `beta`, `A`, and `B`, together with half-lives, clearance, and AUC from time zero to infinity.
- `analytical_concentration` evaluates the closed-form plasma curve `C1(t) = A exp(-alpha t) + B exp(-beta t)`.
- `generate_synthetic_data` draws reproducible noisy concentrations with proportional error and optional additive error.

Parameter estimation, uncertainty quantification, and D-optimal design are left for later milestones.

## Setup

Python 3.10 or newer is required.

```bash
python -m pip install -e .
python -m pip install pytest jupyter
```

The same third-party packages are listed in `requirements.txt`.

## Tests

```bash
pytest -v
```

## Notebook

`notebooks/01_model_and_validation.ipynb` plots the plasma curve, checks mass balance, compares the ODE solution with the analytical solution, and shows one synthetic sampling experiment. The last cells are left for changing noise, transfer rates, and sampling times.
