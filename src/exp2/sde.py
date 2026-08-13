"""
Ornstein-Uhlenbeck latent state and heavy-tailed stochastic loss-aversion process.

The paper's model:
  dZ_t = -kappa * Z_t * dt + sqrt(2 * kappa) * dB(t)          [OU latent]
  check_lambda(t) = m_lambda * tan((pi/2) * Phi(Z_t))         [heavy-tail transform]

The tangent transform maps a Gaussian latent factor into a positive half-Cauchy-like
distribution with median m_lambda. The latent Z_t is mean-reverting around 0, so
Phi(Z_t) has stationary distribution Uniform(0, 1) at long horizons, yielding a
half-Cauchy stationary distribution for check_lambda.

Custom — Context7 found no library equivalent (paper Eq. for OU-tangent transform).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, cauchy


def simulate_ou(
    kappa: float = 0.5,
    dt: float = 0.25,
    T: float = 25.0,
    n_paths: int = 1_000,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate latent OU process using Euler-Maruyama discretization.

    dZ_t = -kappa * Z_t * dt + sqrt(2 * kappa) * dB_t
    Z_{t+dt} = Z_t - kappa * Z_t * dt + sqrt(2 * kappa * dt) * eps_t

    The stationary variance is 1 (since diffusion = sqrt(2*kappa) and
    reversion rate = kappa → variance = diffusion^2 / (2*kappa) = 1).

    Parameters
    ----------
    kappa : float
        Mean-reversion speed.
    dt : float
        Time step (e.g., 0.25 = quarterly).
    T : float
        Total simulation horizon (in same units as dt).
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Shape (n_paths, n_steps + 1). Z[i, 0] = 0 (initialized at stationary mean).
    """
    rng = np.random.default_rng(seed)
    n_steps = int(T / dt)
    Z = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    sqrt_term = np.sqrt(2.0 * kappa * dt)

    for t in range(n_steps):
        eps = rng.standard_normal(n_paths)
        Z[:, t + 1] = Z[:, t] - kappa * Z[:, t] * dt + sqrt_term * eps

    return Z


def ou_to_lambda(Z: np.ndarray, m_lambda: float = 2.25) -> np.ndarray:
    """
    Transform OU latent state Z to positive heavy-tailed loss aversion.

    check_lambda(t) = m_lambda * tan((pi/2) * Phi(Z_t))

    where Phi is the standard normal CDF. Phi(Z_t) is clipped to (eps, 1-eps)
    to avoid singularities in the tangent function.

    Parameters
    ----------
    Z : np.ndarray
        OU latent state, any shape.
    m_lambda : float
        Median of the resulting heavy-tailed distribution (m_lambda * tan(pi/4) = m_lambda).

    Returns
    -------
    np.ndarray
        Positive heavy-tailed loss-aversion values, same shape as Z.
    """
    u = norm.cdf(Z).clip(1e-10, 1.0 - 1e-10)
    return m_lambda * np.tan(0.5 * np.pi * u)


def simulate_lambda_process(
    kappa: float = 0.5,
    dt: float = 0.25,
    T: float = 25.0,
    m_lambda: float = 2.25,
    n_paths: int = 5_000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate the full stochastic loss-aversion process.

    Returns path statistics and summary DataFrame with columns:
    time, median_lambda, p25_lambda, p75_lambda, p95_lambda, p99_lambda.

    Parameters
    ----------
    kappa : float
        Mean-reversion speed of the latent OU process.
    dt : float
        Time step.
    T : float
        Simulation horizon.
    m_lambda : float
        Median target for the heavy-tailed lambda distribution.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Time-series of cross-path quantiles of lambda.
    """
    Z = simulate_ou(kappa=kappa, dt=dt, T=T, n_paths=n_paths, seed=seed)
    lam = ou_to_lambda(Z, m_lambda=m_lambda)

    n_steps = int(T / dt)
    times = np.arange(n_steps + 1) * dt

    rows = []
    for i, t in enumerate(times):
        col = lam[:, i]
        rows.append(
            {
                "time": t,
                "median_lambda": np.median(col),
                "p25_lambda": np.percentile(col, 25),
                "p75_lambda": np.percentile(col, 75),
                "p95_lambda": np.percentile(col, 95),
                "p99_lambda": np.percentile(col, 99),
                "mean_lambda": np.mean(col),
            }
        )

    return pd.DataFrame(rows)


def multiplicative_lambda(
    lambda_hall: float,
    n: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """
    Multiplicative calibration: lambda_r = lambda_r^Hall * |xi_r|, xi_r ~ Cauchy(0,1).

    Provides a static cross-sectional construction of heavy-tailed loss aversion
    as an alternative to the OU-transform approach.

    Parameters
    ----------
    lambda_hall : float
        Hall/CRRA baseline lambda value.
    n : int
        Number of draws.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Absolute-value Cauchy scaling of lambda_hall, shape (n,).
    """
    rng = np.random.default_rng(seed)
    xi = cauchy.rvs(loc=0, scale=1, size=n, random_state=seed)
    return lambda_hall * np.abs(xi)


def validate_lambda_moments(lam_array: np.ndarray, m_lambda: float = 2.25) -> dict:
    """
    Validate that the simulated lambda array matches expected moment properties.

    Parameters
    ----------
    lam_array : np.ndarray
        Simulated loss-aversion values (flattened or 1-D).
    m_lambda : float
        Target median.

    Returns
    -------
    dict
        Keys: empirical_median, target_median, median_ratio, p99, heavy_tail_flag.
    """
    flat = lam_array.ravel()
    flat = flat[np.isfinite(flat)]
    empirical_median = float(np.median(flat))
    p99 = float(np.percentile(flat, 99))

    return {
        "empirical_median": empirical_median,
        "target_median": m_lambda,
        "median_ratio": empirical_median / m_lambda,
        "p99": p99,
        "p75": float(np.percentile(flat, 75)),
        "heavy_tail_flag": p99 > 5.0 * empirical_median,
    }
