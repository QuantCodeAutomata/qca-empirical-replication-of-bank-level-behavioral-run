"""
Prospect-theory value function, local mean-risk slope, and critical loss-aversion
threshold lambda_c.

Methodology: Paper prospect-theory framework (Exp 2).
All integrals approximated via dense Gauss-Hermite / uniform z-grid quadrature.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def value_function(x: np.ndarray, alpha: float = 0.88, lambda_: float = 2.25) -> np.ndarray:
    """
    Kahneman-Tversky prospect-theory value function.

    v(x) = x^alpha           for x >= 0
    v(x) = -lambda * |x|^alpha  for x < 0

    Parameters
    ----------
    x : np.ndarray
        Outcome values relative to reference point (gains positive, losses negative).
    alpha : float
        Curvature parameter for both branches (0 < alpha <= 1). Default 0.88 (K-T 1992).
    lambda_ : float
        Loss-aversion coefficient. Default 2.25 (K-T 1992).

    Returns
    -------
    np.ndarray
        Prospect-theory value at each x.
    """
    x = np.asarray(x, dtype=float)
    gain_mask = x >= 0
    v = np.empty_like(x)
    v[gain_mask] = np.power(x[gain_mask], alpha)
    v[~gain_mask] = -lambda_ * np.power(-x[~gain_mask], alpha)
    return v


def value_function_derivative(x: np.ndarray, alpha: float = 0.88, lambda_: float = 2.25) -> np.ndarray:
    """
    First derivative of the prospect-theory value function v'(x).

    v'(x) = alpha * x^(alpha-1)         for x > 0
    v'(x) = lambda * alpha * |x|^(alpha-1) for x < 0
    v'(0) approximated by the gain branch limit.

    Parameters
    ----------
    x : np.ndarray
        Outcome values.
    alpha : float
        Curvature parameter.
    lambda_ : float
        Loss-aversion coefficient.

    Returns
    -------
    np.ndarray
        Derivative at each x; clipped to avoid division-by-zero at x=0.
    """
    x = np.asarray(x, dtype=float)
    eps = 1e-12
    gain_mask = x >= 0
    v_prime = np.empty_like(x)
    v_prime[gain_mask] = alpha * np.power(np.maximum(x[gain_mask], eps), alpha - 1)
    v_prime[~gain_mask] = lambda_ * alpha * np.power(np.maximum(-x[~gain_mask], eps), alpha - 1)
    return v_prime


def local_slope_beta(
    mu_x: float,
    sigma_x: float,
    lambda_: float,
    alpha: float = 0.88,
    n_grid: int = 10_000,
) -> float:
    """
    Numerically compute the local mean-risk tradeoff slope.

    The slope is defined as:
        beta(mu_x, sigma_x; lambda) = dmu_x / dsigma_x
            = -[∫ z v'(mu_x + z sigma_x) dΦ(z)] / [∫ v'(mu_x + z sigma_x) dΦ(z)]

    Approximated by summing over a uniform z-grid weighted by standard-normal density.

    Parameters
    ----------
    mu_x : float
        Mean outcome (location parameter).
    sigma_x : float
        Outcome standard deviation (scale parameter, > 0).
    lambda_ : float
        Loss-aversion coefficient.
    alpha : float
        Value-function curvature.
    n_grid : int
        Number of quadrature grid points.

    Returns
    -------
    float
        Local slope beta.
    """
    sigma_x = max(sigma_x, 1e-10)
    z = np.linspace(-6.0, 6.0, n_grid)
    dz = z[1] - z[0]
    phi_z = norm.pdf(z)          # standard normal density weights
    x_z = mu_x + z * sigma_x    # outcome at each z

    vp = value_function_derivative(x_z, alpha=alpha, lambda_=lambda_)
    numerator = np.sum(z * vp * phi_z) * dz
    denominator = np.sum(vp * phi_z) * dz

    if abs(denominator) < 1e-15:
        return 0.0
    return -numerator / denominator


def compute_beta_grid(
    lambda_vals: np.ndarray,
    sigma_x: float = 0.05,
    mu_x: float = 0.0,
    alpha: float = 0.88,
) -> np.ndarray:
    """
    Compute the local slope beta for a range of loss-aversion values.

    Parameters
    ----------
    lambda_vals : np.ndarray
        Grid of lambda values to evaluate.
    sigma_x : float
        Fixed sigma_x value.
    mu_x : float
        Fixed mu_x value.
    alpha : float
        Value-function curvature.

    Returns
    -------
    np.ndarray
        Beta values corresponding to each lambda.
    """
    return np.array(
        [local_slope_beta(mu_x, sigma_x, lam, alpha) for lam in lambda_vals]
    )


def find_lambda_c(
    alpha: float = 0.88,
    sigma_x: float = 0.05,
    mu_x: float = 0.0,
    lambda_lo: float = 0.1,
    lambda_hi: float = 10.0,
) -> float:
    """
    Find the critical loss-aversion threshold lambda_c where the local slope
    beta changes sign from negative (benign) to positive (stress-amplifying).

    lambda_c = inf { lambda > 0 : beta(mu_x, sigma_x; lambda) > 0 }

    Uses Brent's root-finding method.

    Parameters
    ----------
    alpha : float
        Value-function curvature.
    sigma_x : float
        Fixed sigma_x level for the slope computation.
    mu_x : float
        Fixed mu_x level.
    lambda_lo : float
        Lower bound of search interval.
    lambda_hi : float
        Upper bound of search interval.

    Returns
    -------
    float
        Critical threshold lambda_c; returns np.nan if no crossing found.
    """
    def psi(lam: float) -> float:
        return local_slope_beta(mu_x, sigma_x, lam, alpha)

    beta_lo = psi(lambda_lo)
    beta_hi = psi(lambda_hi)

    if beta_lo * beta_hi > 0:
        # No sign change in the interval — scan for approximate crossing
        lams = np.linspace(lambda_lo, lambda_hi, 200)
        betas = np.array([psi(l) for l in lams])
        sign_changes = np.where(np.diff(np.sign(betas)) != 0)[0]
        if len(sign_changes) == 0:
            return np.nan
        idx = sign_changes[0]
        lambda_lo, lambda_hi = lams[idx], lams[idx + 1]

    try:
        return brentq(psi, lambda_lo, lambda_hi, xtol=1e-6)
    except ValueError:
        return np.nan
