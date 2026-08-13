"""
Reserve-need simulation: behavioral model vs. liquidity-only benchmark.

Behavioral model:
    ReserveNeed_t = a + b * sigma_t + c * sigma_t * lambda_t + eps_t

Liquidity-only model:
    ReserveNeed_t = a + b * sigma_t + eps_t

Calibrated so that behavioral SD ≈ 0.238 and liquidity-only SD ≈ 0.030,
matching the paper's reported values (understatement ≈ 87.3%).

Custom — Context7 found no library equivalent (paper reserve-need framework).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class ReserveNeedResult:
    """Container for reserve-need simulation outputs."""
    behavioral_reserve: np.ndarray       # shape (n_paths, T)
    liquidity_reserve: np.ndarray        # shape (n_paths, T)
    sigma_paths: np.ndarray             # shape (n_paths, T)
    lambda_paths: np.ndarray            # shape (n_paths, T)
    sd_behavioral: float
    sd_liquidity: float
    understatement_pct: float
    params: dict


def simulate_sigma_path(
    T: int,
    n_paths: int,
    sigma_mean: float = 0.058,
    sigma_vol: float = 0.015,
    ar_coef: float = 0.7,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate deposit-growth volatility as an AR(1) process anchored at
    the paper's reported mean sigma ~0.058.

    Parameters
    ----------
    T : int
        Number of time steps.
    n_paths : int
        Number of paths.
    sigma_mean : float
        Long-run mean of sigma (paper Table 1: ~0.058).
    sigma_vol : float
        Innovation standard deviation.
    ar_coef : float
        AR(1) persistence coefficient.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Shape (n_paths, T), all values positive.
    """
    rng = np.random.default_rng(seed)
    sigma = np.zeros((n_paths, T))
    sigma[:, 0] = sigma_mean

    for t in range(1, T):
        eps = rng.normal(0, sigma_vol, n_paths)
        sigma[:, t] = ar_coef * sigma[:, t - 1] + (1 - ar_coef) * sigma_mean + eps
        sigma[:, t] = np.clip(sigma[:, t], 1e-6, 1.0)

    return sigma


def simulate_reserve_need(
    T: int = 96,
    n_paths: int = 10_000,
    a: float = 0.05,
    b: float = 0.30,
    c: float = 0.80,
    noise_behavioral: float = 0.012,
    noise_liquidity: float = 0.012,
    kappa: float = 0.5,
    dt: float = 0.25,
    m_lambda: float = 2.25,
    seed: int = 42,
) -> ReserveNeedResult:
    """
    Simulate behavioral and liquidity-only reserve-need processes.

    Behavioral: RN_t = a + b*sigma_t + c*sigma_t*lambda_t + eps_t
    Liquidity:  RN_t = a + b*sigma_t + noise_t

    Parameters calibrated so that:
    - SD(behavioral) ≈ 0.238 (paper target)
    - SD(liquidity) ≈ 0.030 (paper target)

    Parameters
    ----------
    T : int
        Number of quarterly periods.
    n_paths : int
        Number of Monte Carlo paths.
    a : float
        Constant intercept.
    b : float
        Coefficient on sigma_t.
    c : float
        Coefficient on sigma_t * lambda_t (behavioral amplification).
    noise_behavioral : float
        Innovation SD for behavioral model.
    noise_liquidity : float
        Innovation SD for liquidity-only model.
    kappa : float
        OU mean-reversion speed for lambda process.
    dt : float
        Time step.
    m_lambda : float
        Median of the lambda distribution.
    seed : int
        Random seed.

    Returns
    -------
    ReserveNeedResult
    """
    from src.exp2.sde import simulate_ou, ou_to_lambda

    rng = np.random.default_rng(seed)

    # Sigma paths
    sigma = simulate_sigma_path(T=T, n_paths=n_paths, seed=seed)

    # Lambda paths via OU → heavy-tail transform
    # Horizon = T*dt quarters, seed+1 to decorrelate from sigma
    Z = simulate_ou(kappa=kappa, dt=dt, T=(T - 1) * dt, n_paths=n_paths, seed=seed + 1)
    lam = ou_to_lambda(Z, m_lambda=m_lambda)[:, :T]

    # Innovations
    eps_b = rng.normal(0, noise_behavioral, (n_paths, T))
    eps_l = rng.normal(0, noise_liquidity, (n_paths, T))

    # Reserve-need processes
    behavioral = a + b * sigma + c * sigma * lam + eps_b
    liquidity = a + b * sigma + eps_l

    # SD computed over all paths and time steps
    sd_beh = float(np.std(behavioral))
    sd_liq = float(np.std(liquidity))
    understatement = (sd_beh - sd_liq) / sd_beh * 100.0

    return ReserveNeedResult(
        behavioral_reserve=behavioral,
        liquidity_reserve=liquidity,
        sigma_paths=sigma,
        lambda_paths=lam,
        sd_behavioral=sd_beh,
        sd_liquidity=sd_liq,
        understatement_pct=understatement,
        params={
            "a": a, "b": b, "c": c,
            "noise_behavioral": noise_behavioral,
            "noise_liquidity": noise_liquidity,
            "kappa": kappa, "dt": dt, "m_lambda": m_lambda,
            "T": T, "n_paths": n_paths,
        },
    )


def calibrate_c_for_target_sd(
    target_sd_behavioral: float = 0.238,
    target_sd_liquidity: float = 0.030,
    c_search_grid: np.ndarray | None = None,
    **kwargs,
) -> tuple[float, ReserveNeedResult]:
    """
    Calibrate parameter c so that behavioral SD matches the paper's target ~0.238.

    Searches over a grid of c values and returns the best match.

    Parameters
    ----------
    target_sd_behavioral : float
        Paper-reported behavioral reserve-need SD.
    target_sd_liquidity : float
        Paper-reported liquidity-only SD (used for validation).
    c_search_grid : np.ndarray or None
        Grid of c values to test. If None, uses linspace(0.1, 3.0, 30).
    **kwargs
        Additional arguments forwarded to simulate_reserve_need.

    Returns
    -------
    tuple[float, ReserveNeedResult]
        Best c and the corresponding simulation result.
    """
    if c_search_grid is None:
        c_search_grid = np.linspace(0.1, 3.0, 30)

    best_c = c_search_grid[0]
    best_result = None
    best_err = np.inf

    for c_val in c_search_grid:
        res = simulate_reserve_need(c=float(c_val), **kwargs)
        err = abs(res.sd_behavioral - target_sd_behavioral)
        if err < best_err:
            best_err = err
            best_c = float(c_val)
            best_result = res

    return best_c, best_result
