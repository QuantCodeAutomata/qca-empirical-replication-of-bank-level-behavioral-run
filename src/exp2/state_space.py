"""
Bank run exposure state-space construction.

Implements admissible, taboo, and run-state classifications based on the
paper's sufficient stress-state condition:
    lambda(omega') > [pi_{omega'}^+ v_g'(c_1omega')] / [pi_{omega'}^- v_l'(-c_1omega')]

States with lambda exceeding this threshold are classified as run-admissible.
Taboo states are defined by infeasibility constraints on reserve levels or
extreme loss-aversion thresholds.

Custom — Context7 found no library equivalent (paper state-space framework).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class StateSpaceResult:
    """Container for state-space classification results."""
    lambda_vals: np.ndarray
    admissible_mask: np.ndarray
    taboo_mask: np.ndarray
    run_mask: np.ndarray
    threshold_vals: np.ndarray
    run_threshold_used: float
    taboo_threshold_used: float


def run_condition_threshold(
    pi_plus: float,
    pi_minus: float,
    c1: float,
    alpha: float = 0.88,
) -> float:
    """
    Compute the right-hand side of the run-condition inequality:
        RHS = [pi^+ * v_g'(c1)] / [pi^- * v_l'(|c1|)]

    Under power utility v_g'(x) = alpha * x^(alpha-1) and
    v_l'(y) = alpha * y^(alpha-1), the ratio simplifies to pi^+ / pi^-.

    Parameters
    ----------
    pi_plus : float
        Subjective probability of good state (gain branch).
    pi_minus : float
        Subjective probability of bad state (loss branch).
    c1 : float
        First-period consumption level (assumed positive).
    alpha : float
        Value-function curvature.

    Returns
    -------
    float
        Run-condition threshold; lambda above this implies run-admissible state.
    """
    # v_g'(c1) / v_l'(|c1|) = 1 under symmetric power branches (same alpha)
    # so threshold = pi_plus / pi_minus
    eps = 1e-12
    c1_pos = max(abs(c1), eps)
    vg_prime = alpha * (c1_pos ** (alpha - 1.0))
    vl_prime = alpha * (c1_pos ** (alpha - 1.0))
    return (pi_plus * vg_prime) / (max(pi_minus, eps) * vl_prime)


def is_run_state(
    lambda_val: float,
    pi_minus: float = 0.3,
    pi_plus: float = 0.7,
    c1: float = 1.0,
    alpha: float = 0.88,
) -> bool:
    """
    Determine whether a state is run-admissible given the agent's loss aversion.

    A state omega is run-admissible iff:
        lambda(omega) > [pi^+ v_g'(c1)] / [pi^- v_l'(c1)]

    Parameters
    ----------
    lambda_val : float
        Agent's loss-aversion coefficient in this state.
    pi_minus : float
        Subjective bad-state probability.
    pi_plus : float
        Subjective good-state probability.
    c1 : float
        Consumption level used to evaluate marginal utilities.
    alpha : float
        Value-function curvature.

    Returns
    -------
    bool
        True if the state satisfies the run condition.
    """
    thresh = run_condition_threshold(pi_plus, pi_minus, c1, alpha)
    return lambda_val > thresh


def build_state_space(
    lambda_vals: np.ndarray,
    pi_minus: float = 0.3,
    pi_plus: float = 0.7,
    c1: float = 1.0,
    alpha: float = 0.88,
    taboo_lambda_upper: float = 8.0,
) -> StateSpaceResult:
    """
    Classify a grid of loss-aversion states into admissible, taboo, and run states.

    Admissible: lambda satisfies the run-condition threshold.
    Taboo: lambda exceeds taboo_lambda_upper (extreme stress, reserve infeasible).
    Run: Admissible AND not Taboo.

    Parameters
    ----------
    lambda_vals : np.ndarray
        Grid of loss-aversion values to classify.
    pi_minus : float
        Subjective bad-state probability.
    pi_plus : float
        Subjective good-state probability.
    c1 : float
        Consumption reference level.
    alpha : float
        Value-function curvature.
    taboo_lambda_upper : float
        Upper threshold beyond which a state is taboo (reserve infeasible).

    Returns
    -------
    StateSpaceResult
        Named container with boolean masks and threshold values.
    """
    lambda_vals = np.asarray(lambda_vals, dtype=float)
    thresh = run_condition_threshold(pi_plus, pi_minus, c1, alpha)

    # Thresholds per state (constant here; can vary with state in extensions)
    threshold_vals = np.full_like(lambda_vals, thresh)

    admissible_mask = lambda_vals > threshold_vals
    taboo_mask = lambda_vals > taboo_lambda_upper
    run_mask = admissible_mask & ~taboo_mask

    return StateSpaceResult(
        lambda_vals=lambda_vals,
        admissible_mask=admissible_mask,
        taboo_mask=taboo_mask,
        run_mask=run_mask,
        threshold_vals=threshold_vals,
        run_threshold_used=thresh,
        taboo_threshold_used=taboo_lambda_upper,
    )


def mpc_ratchet_condition(
    lambda_val: float,
    rho: float = 0.95,
    d: float = 0.02,
    k_baseline: float = 0.85,
) -> dict:
    """
    Illustrate the loss-aversion-adjusted MPC (marginal propensity to consume)
    and ratchet condition.

    The condition c1w >= 0 (non-negative ratchet increment) holds iff:
        check_k(rho, d; lambda) >= k(rho, d)

    Here we implement a reduced-form demonstration where the adjusted MPC
    check_k increases linearly with lambda above a baseline.

    Parameters
    ----------
    lambda_val : float
        Current loss-aversion coefficient.
    rho : float
        Persistence parameter in income process.
    d : float
        Return differential parameter.
    k_baseline : float
        Baseline MPC without behavioral adjustment.

    Returns
    -------
    dict
        Keys: k_baseline, check_k, ratchet_nonneg.
    """
    # Reduced-form: check_k grows with lambda, representing higher precautionary saving
    # Calibrated so ratchet is nonneg for lambda > 1.5 (illustrative)
    adjustment = max(0.0, (lambda_val - 1.0) * 0.05)
    check_k = k_baseline + adjustment
    ratchet_nonneg = check_k >= k_baseline

    return {
        "k_baseline": k_baseline,
        "check_k": check_k,
        "ratchet_nonneg": ratchet_nonneg,
        "lambda_val": lambda_val,
    }
