"""
Stopping-time run framework and run-probability approximations.

Implements:
  1. Negative-binomial run probability Pr(K=k) from the paper's count formula.
  2. Poisson approximation with mean mu = tau_n*(1 - pi^-_lower) / pi^-_lower.
  3. Discrete-time reserve depletion simulation to compute stopping time tau_n.

Custom — Context7 found no library equivalent (paper stopping-time framework).
"""

from __future__ import annotations

import numpy as np
from math import comb
from scipy.stats import poisson, nbinom


def nb_run_prob(
    k: int,
    tau_n: int,
    pi_minus_lower: float,
) -> float:
    """
    Negative-binomial run probability from the paper's count approximation.

    Pr(K=k) = C(tau_n + k - 1, k) * (pi^-_lower)^tau_n * (1 - pi^-_lower)^k

    Parameters
    ----------
    k : int
        Number of additional bad-state periods after tau_n successes.
    tau_n : int
        Stopping time / number of run-state successes needed.
    pi_minus_lower : float
        Lower bound of bad-state probability used for the approximation.

    Returns
    -------
    float
        Pr(K=k) under the negative-binomial approximation.
    """
    if not (0 < pi_minus_lower < 1):
        raise ValueError("pi_minus_lower must be in (0, 1).")
    if k < 0 or tau_n < 1:
        raise ValueError("k >= 0 and tau_n >= 1 required.")
    coef = comb(tau_n + k - 1, k)
    return coef * (pi_minus_lower ** tau_n) * ((1.0 - pi_minus_lower) ** k)


def poisson_run_prob(
    k: int,
    tau_n: int,
    pi_minus_lower: float,
) -> float:
    """
    Poisson approximation for run probability.

    mu = tau_n * (1 - pi^-_lower) / pi^-_lower
    Pr(K=k) ≈ Poisson(k; mu)

    Parameters
    ----------
    k : int
        Number of bad-state periods.
    tau_n : int
        Number of run-state stopping steps.
    pi_minus_lower : float
        Bad-state probability used for the Poisson rate.

    Returns
    -------
    float
        Poisson-approximated Pr(K=k).
    """
    if not (0 < pi_minus_lower < 1):
        raise ValueError("pi_minus_lower must be in (0, 1).")
    mu = tau_n * (1.0 - pi_minus_lower) / pi_minus_lower
    return poisson.pmf(k, mu=mu)


def compare_run_distributions(
    tau_n: int,
    pi_minus_lower: float,
    k_max: int = 30,
) -> dict[str, np.ndarray]:
    """
    Compare negative-binomial and Poisson run-probability distributions.

    Parameters
    ----------
    tau_n : int
        Stopping time.
    pi_minus_lower : float
        Bad-state probability.
    k_max : int
        Maximum k to evaluate.

    Returns
    -------
    dict
        Keys: 'k', 'nb_prob', 'poisson_prob'.
    """
    k_vals = np.arange(0, k_max + 1)
    nb_probs = np.array([nb_run_prob(int(k), tau_n, pi_minus_lower) for k in k_vals])
    poi_probs = np.array([poisson_run_prob(int(k), tau_n, pi_minus_lower) for k in k_vals])
    return {"k": k_vals, "nb_prob": nb_probs, "poisson_prob": poi_probs}


def simulate_stopping_time(
    lambda_path: np.ndarray,
    sigma_path: np.ndarray,
    CR0: float = 1.0,
    run_threshold: float = 0.8,
    withdrawal_scale: float = 0.1,
    pi_minus: float = 0.3,
    pi_plus: float = 0.7,
    alpha: float = 0.88,
    seed: int = 42,
) -> int:
    """
    Simulate the discrete-time reserve depletion stopping time tau_n.

    At each period t:
      1. Classify state as run or not using is_run_state().
      2. If run state, withdrawal demand x_t = withdrawal_scale * lambda_t * sigma_t.
      3. Reserve CR_t is depleted by x_t in run states.
      4. tau_n = first t where CR_t < (1 - run_threshold) * CR0.

    Parameters
    ----------
    lambda_path : np.ndarray
        Simulated loss-aversion process (T,).
    sigma_path : np.ndarray
        Simulated deposit-growth volatility process (T,).
    CR0 : float
        Initial reserve level.
    run_threshold : float
        Reserve depletion fraction that triggers run (default 0.8 = 80% depleted).
    withdrawal_scale : float
        Scaling factor for withdrawal demand in run states.
    pi_minus : float
        Bad-state probability for threshold evaluation.
    pi_plus : float
        Good-state probability for threshold evaluation.
    alpha : float
        Value-function curvature.
    seed : int
        Random seed for any stochastic elements.

    Returns
    -------
    int
        Stopping time tau_n; returns len(lambda_path) if no stopping occurs.
    """
    from src.exp2.state_space import run_condition_threshold

    rng = np.random.default_rng(seed)
    T = len(lambda_path)
    thresh = run_condition_threshold(pi_plus, pi_minus, c1=1.0, alpha=alpha)
    run_floor = (1.0 - run_threshold) * CR0

    CR = CR0
    for t in range(T):
        lam_t = lambda_path[t]
        sig_t = sigma_path[t]
        in_run = lam_t > thresh

        if in_run:
            withdrawal = withdrawal_scale * lam_t * sig_t
            CR -= withdrawal

        if CR < run_floor:
            return t + 1  # 1-indexed stopping time

    return T  # no run occurred within horizon
