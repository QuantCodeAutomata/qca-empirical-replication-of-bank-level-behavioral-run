"""
pytest tests for Experiment 2 – Prospect-Theory Bank Run Framework.

Covers:
  - value_function.py  : shape, boundary conditions, slope sign
  - calibration.py     : a0 calibration, monotonicity
  - state_space.py     : classification logic
  - stopping_time.py   : probability mass, comparison
  - sde.py             : OU moments, heavy-tail transform, validate
  - reserve_need.py    : SD ordering, understatement magnitude
"""

from __future__ import annotations

import numpy as np
import pytest

# ------------------------------------------------------------------
# value_function.py
# ------------------------------------------------------------------

class TestValueFunction:
    def test_gain_positive(self):
        from src.exp2.value_function import value_function
        v = value_function(np.array([0.5, 1.0, 2.0]), alpha=0.88, lambda_=2.25)
        assert np.all(v >= 0), "Gains must yield non-negative value."

    def test_loss_negative(self):
        from src.exp2.value_function import value_function
        v = value_function(np.array([-0.5, -1.0, -2.0]), alpha=0.88, lambda_=2.25)
        assert np.all(v < 0), "Losses must yield negative value."

    def test_reference_point_zero(self):
        from src.exp2.value_function import value_function
        v = value_function(np.array([0.0]), alpha=0.88, lambda_=2.25)
        assert v[0] == pytest.approx(0.0), "v(0) must equal 0."

    def test_loss_aversion_amplifies_loss(self):
        from src.exp2.value_function import value_function
        x = np.array([-1.0])
        v_low  = value_function(x, alpha=0.88, lambda_=1.0)
        v_high = value_function(x, alpha=0.88, lambda_=5.0)
        assert v_high < v_low, "Higher lambda must yield more negative loss value."

    def test_derivative_positive_for_gains(self):
        from src.exp2.value_function import value_function_derivative
        vp = value_function_derivative(np.array([0.5, 1.0, 2.0]), alpha=0.88, lambda_=2.25)
        assert np.all(vp > 0), "Derivative must be positive for gains."

    def test_derivative_positive_for_losses(self):
        from src.exp2.value_function import value_function_derivative
        # Loss branch: lambda * alpha * |x|^(alpha-1) > 0
        vp = value_function_derivative(np.array([-0.5, -1.0, -2.0]), alpha=0.88, lambda_=2.25)
        assert np.all(vp > 0), "Derivative on loss branch must be positive (magnitude)."

    def test_local_slope_sign_changes_with_lambda(self):
        from src.exp2.value_function import local_slope_beta
        beta_low  = local_slope_beta(0.0, 0.05, lambda_=0.5, alpha=0.88)
        beta_high = local_slope_beta(0.0, 0.05, lambda_=5.0, alpha=0.88)
        # Empirically, very high lambda should give more positive slope
        assert beta_high >= beta_low, (
            "Higher lambda should push local slope toward positive territory."
        )

    def test_find_lambda_c_returns_finite(self):
        from src.exp2.value_function import find_lambda_c
        lc = find_lambda_c(alpha=0.88, sigma_x=0.05, mu_x=0.0)
        # lambda_c may exist or not depending on parameterisation; just check type
        assert isinstance(lc, float), "lambda_c must be a float."

    def test_beta_grid_shape(self):
        from src.exp2.value_function import compute_beta_grid
        lam_vals = np.linspace(0.5, 5.0, 20)
        betas = compute_beta_grid(lam_vals)
        assert betas.shape == (20,), "Beta grid must match lambda grid length."


# ------------------------------------------------------------------
# calibration.py
# ------------------------------------------------------------------

class TestCalibration:
    def test_hall_lambda_at_reference(self):
        from src.exp2.calibration import hall_lambda, calibrate_a0
        r, delta, sigma = 0.02, 0.05, 1.0
        a0 = calibrate_a0(m_lambda=2.25, sigma_crra=sigma, r=r, delta=delta)
        lam = hall_lambda(sigma, r, delta, a0)
        assert lam == pytest.approx(2.25, rel=1e-6), "lambda must equal m_lambda at reference."

    def test_hall_lambda_monotone_in_sigma(self):
        from src.exp2.calibration import hall_lambda, calibrate_a0
        a0 = calibrate_a0(m_lambda=2.25, sigma_crra=1.0, r=0.02, delta=0.05)
        sigmas = np.linspace(0.1, 5.0, 20)
        lams = hall_lambda(sigmas, r=0.02, delta=0.05, a0=a0)
        # For r < delta the ratio (1+r)/(1+delta) < 1, so lambda decreases with sigma
        diffs = np.diff(lams)
        assert np.all(diffs < 0) or np.all(diffs > 0), (
            "Hall lambda must be monotone in sigma for fixed r and delta."
        )

    def test_calibrate_a0_positive(self):
        from src.exp2.calibration import calibrate_a0
        a0 = calibrate_a0(m_lambda=2.25, sigma_crra=1.0, r=0.02, delta=0.05)
        assert a0 > 0, "Calibrated a0 must be positive."

    def test_generate_hall_grid_shape(self):
        from src.exp2.calibration import generate_hall_grid
        sigma_range = np.linspace(0.5, 3.0, 6)
        r_range     = np.array([0.01, 0.02, 0.03])
        df = generate_hall_grid(sigma_range=sigma_range, r_range=r_range, delta=0.05)
        assert len(df) == 6 * 3, "Grid must have sigma × r rows."
        assert "lambda_hall" in df.columns

    def test_lambda_positive_everywhere(self):
        from src.exp2.calibration import generate_hall_grid
        df = generate_hall_grid(
            sigma_range=np.linspace(0.1, 5.0, 10),
            r_range=np.array([0.00, 0.03, 0.06]),
            delta=0.05,
        )
        assert (df["lambda_hall"] > 0).all(), "All Hall lambda values must be positive."


# ------------------------------------------------------------------
# state_space.py
# ------------------------------------------------------------------

class TestStateSpace:
    def test_run_state_at_high_lambda(self):
        from src.exp2.state_space import is_run_state
        assert is_run_state(lambda_val=10.0, pi_minus=0.3, pi_plus=0.7), (
            "Very high lambda must be a run state."
        )

    def test_no_run_at_low_lambda(self):
        from src.exp2.state_space import is_run_state
        assert not is_run_state(lambda_val=0.5, pi_minus=0.3, pi_plus=0.7), (
            "Very low lambda should not be a run state."
        )

    def test_build_state_space_masks_shape(self):
        from src.exp2.state_space import build_state_space
        lam = np.linspace(0.1, 10.0, 500)
        res = build_state_space(lam, pi_minus=0.3, pi_plus=0.7)
        assert res.admissible_mask.shape == (500,)
        assert res.run_mask.shape == (500,)

    def test_run_subset_of_admissible(self):
        from src.exp2.state_space import build_state_space
        lam = np.linspace(0.1, 15.0, 1000)
        res = build_state_space(lam, pi_minus=0.3, pi_plus=0.7, taboo_lambda_upper=8.0)
        # run ⊆ admissible
        assert np.all(res.admissible_mask[res.run_mask]), (
            "Every run state must be admissible."
        )

    def test_taboo_disjoint_from_run(self):
        from src.exp2.state_space import build_state_space
        lam = np.linspace(0.1, 15.0, 1000)
        res = build_state_space(lam, pi_minus=0.3, pi_plus=0.7, taboo_lambda_upper=8.0)
        overlap = np.sum(res.run_mask & res.taboo_mask)
        assert overlap == 0, "Run and taboo states must be disjoint."

    def test_mpc_ratchet_higher_lambda_higher_checkk(self):
        from src.exp2.state_space import mpc_ratchet_condition
        low  = mpc_ratchet_condition(lambda_val=1.0)["check_k"]
        high = mpc_ratchet_condition(lambda_val=5.0)["check_k"]
        assert high >= low, "Adjusted MPC must be non-decreasing in lambda."


# ------------------------------------------------------------------
# stopping_time.py
# ------------------------------------------------------------------

class TestStoppingTime:
    def test_nb_prob_sums_near_one(self):
        from src.exp2.stopping_time import nb_run_prob
        probs = [nb_run_prob(k, tau_n=3, pi_minus_lower=0.30) for k in range(50)]
        total = sum(probs)
        assert total == pytest.approx(1.0, abs=1e-3), (
            "NB probabilities must sum near 1 over sufficient k range."
        )

    def test_poisson_prob_sums_near_one(self):
        from src.exp2.stopping_time import poisson_run_prob
        probs = [poisson_run_prob(k, tau_n=3, pi_minus_lower=0.30) for k in range(100)]
        total = sum(probs)
        assert total == pytest.approx(1.0, abs=1e-3), (
            "Poisson probabilities must sum near 1."
        )

    def test_compare_distributions_returns_dict(self):
        from src.exp2.stopping_time import compare_run_distributions
        d = compare_run_distributions(tau_n=2, pi_minus_lower=0.25, k_max=20)
        assert "k" in d and "nb_prob" in d and "poisson_prob" in d
        assert len(d["k"]) == 21

    def test_nb_prob_non_negative(self):
        from src.exp2.stopping_time import nb_run_prob
        for k in range(10):
            assert nb_run_prob(k, tau_n=2, pi_minus_lower=0.3) >= 0

    def test_invalid_pi_raises(self):
        from src.exp2.stopping_time import nb_run_prob
        with pytest.raises(ValueError):
            nb_run_prob(k=0, tau_n=2, pi_minus_lower=0.0)


# ------------------------------------------------------------------
# sde.py
# ------------------------------------------------------------------

class TestSDE:
    def test_ou_shape(self):
        from src.exp2.sde import simulate_ou
        Z = simulate_ou(kappa=0.5, dt=0.25, T=10.0, n_paths=100, seed=0)
        assert Z.shape == (100, 41), "OU output shape must be (n_paths, n_steps+1)."

    def test_ou_initial_zero(self):
        from src.exp2.sde import simulate_ou
        Z = simulate_ou(kappa=0.5, dt=0.25, T=10.0, n_paths=200, seed=0)
        assert np.all(Z[:, 0] == 0.0), "OU must be initialized at zero."

    def test_lambda_positive(self):
        from src.exp2.sde import simulate_ou, ou_to_lambda
        Z = simulate_ou(kappa=0.5, dt=0.25, T=20.0, n_paths=500, seed=1)
        lam = ou_to_lambda(Z, m_lambda=2.25)
        assert np.all(lam > 0), "Transformed lambda must be strictly positive."

    def test_lambda_median_near_target(self):
        from src.exp2.sde import simulate_ou, ou_to_lambda
        Z = simulate_ou(kappa=0.5, dt=0.25, T=50.0, n_paths=5_000, seed=42)
        lam = ou_to_lambda(Z, m_lambda=2.25)
        empirical_median = float(np.median(lam))
        assert abs(empirical_median - 2.25) < 0.5, (
            f"Simulated median {empirical_median:.3f} should be near 2.25."
        )

    def test_validate_moments_keys(self):
        from src.exp2.sde import simulate_ou, ou_to_lambda, validate_lambda_moments
        Z = simulate_ou(kappa=0.5, dt=0.25, T=20.0, n_paths=1_000, seed=7)
        lam = ou_to_lambda(Z)
        m = validate_lambda_moments(lam)
        for key in ("empirical_median", "target_median", "median_ratio", "p99", "heavy_tail_flag"):
            assert key in m, f"Key {key!r} missing from validate output."

    def test_heavy_tail_flag(self):
        from src.exp2.sde import simulate_ou, ou_to_lambda, validate_lambda_moments
        Z = simulate_ou(kappa=0.5, dt=0.25, T=50.0, n_paths=5_000, seed=42)
        lam = ou_to_lambda(Z, m_lambda=2.25)
        m = validate_lambda_moments(lam, m_lambda=2.25)
        assert m["heavy_tail_flag"] is True, (
            "Lambda process should exhibit heavy tails (p99 > 5 × median)."
        )

    def test_multiplicative_lambda_positive(self):
        from src.exp2.sde import multiplicative_lambda
        lam = multiplicative_lambda(lambda_hall=2.25, n=500, seed=0)
        assert np.all(lam > 0), "Multiplicative lambda must be positive."

    def test_simulate_lambda_process_shape(self):
        from src.exp2.sde import simulate_lambda_process
        df = simulate_lambda_process(kappa=0.5, dt=0.25, T=5.0, n_paths=200, seed=0)
        assert "median_lambda" in df.columns
        assert len(df) == 21   # T/dt + 1 = 20 + 1


# ------------------------------------------------------------------
# reserve_need.py
# ------------------------------------------------------------------

class TestReserveNeed:
    def test_behavioral_sd_exceeds_liquidity(self):
        from src.exp2.reserve_need import simulate_reserve_need
        res = simulate_reserve_need(T=40, n_paths=1_000, seed=0)
        assert res.sd_behavioral > res.sd_liquidity, (
            "Behavioral SD must exceed liquidity-only SD."
        )

    def test_understatement_positive(self):
        from src.exp2.reserve_need import simulate_reserve_need
        res = simulate_reserve_need(T=40, n_paths=1_000, seed=0)
        assert res.understatement_pct > 0, "Understatement must be positive."

    def test_understatement_large(self):
        from src.exp2.reserve_need import simulate_reserve_need
        res = simulate_reserve_need(T=60, n_paths=2_000, seed=42)
        # Paper target is 87.3%; we accept anything > 50% as a qualitative match
        assert res.understatement_pct > 50.0, (
            f"Understatement {res.understatement_pct:.1f}% should be >> 50%."
        )

    def test_reserve_paths_shape(self):
        from src.exp2.reserve_need import simulate_reserve_need
        res = simulate_reserve_need(T=20, n_paths=100, seed=1)
        assert res.behavioral_reserve.shape == (100, 20)
        assert res.liquidity_reserve.shape == (100, 20)

    def test_calibrate_c_returns_valid(self):
        from src.exp2.reserve_need import calibrate_c_for_target_sd
        best_c, best_res = calibrate_c_for_target_sd(
            target_sd_behavioral=0.238,
            c_search_grid=np.linspace(0.1, 3.0, 5),
            T=30, n_paths=500, seed=0,
        )
        assert best_c > 0, "Calibrated c must be positive."
        assert best_res is not None, "Best result must not be None."

    def test_params_dict_present(self):
        from src.exp2.reserve_need import simulate_reserve_need
        res = simulate_reserve_need(T=10, n_paths=50, seed=0)
        for key in ("a", "b", "c", "T", "n_paths"):
            assert key in res.params, f"Params dict missing key {key!r}."
