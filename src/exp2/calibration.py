"""
Hall/CRRA loss-aversion calibration.

Maps the Euler-equation return-discount ratio and CRRA risk-aversion coefficient
to a behaviorally calibrated loss-aversion parameter lambda, following the paper's
heuristic:
    lambda(sigma; r, delta) = a0 * ((1 + r) / (1 + delta)) ** sigma

where a0 is calibrated so that lambda equals m_lambda at a reference parameter pair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def hall_lambda(
    sigma_crra: float | np.ndarray,
    r: float | np.ndarray,
    delta: float,
    a0: float = 1.0,
) -> float | np.ndarray:
    """
    Compute loss-aversion lambda via the Hall/CRRA mapping.

    lambda = a0 * ((1 + r) / (1 + delta)) ** sigma_crra

    Parameters
    ----------
    sigma_crra : float or array
        CRRA risk-aversion / EIS parameter.
    r : float or array
        Real interest rate.
    delta : float
        Subjective discount rate.
    a0 : float
        Scaling constant (calibrated externally).

    Returns
    -------
    float or np.ndarray
        Calibrated loss-aversion value(s).
    """
    return a0 * ((1.0 + r) / (1.0 + delta)) ** sigma_crra


def calibrate_a0(
    m_lambda: float = 2.25,
    sigma_crra: float = 1.0,
    r: float = 0.02,
    delta: float = 0.05,
) -> float:
    """
    Calibrate the scaling constant a0 so that hall_lambda equals m_lambda
    at the reference parameter tuple (sigma_crra, r, delta).

    a0 = m_lambda / ((1 + r) / (1 + delta)) ** sigma_crra

    Parameters
    ----------
    m_lambda : float
        Target behavioral median loss aversion (~2.25 from the paper).
    sigma_crra : float
        Reference CRRA parameter.
    r : float
        Reference real interest rate.
    delta : float
        Reference discount rate.

    Returns
    -------
    float
        Calibrated a0.
    """
    ratio = (1.0 + r) / (1.0 + delta)
    denom = ratio ** sigma_crra
    if abs(denom) < 1e-15:
        raise ValueError("Degenerate calibration: ratio^sigma is near zero.")
    return m_lambda / denom


def generate_hall_grid(
    sigma_range: np.ndarray,
    r_range: np.ndarray,
    delta: float = 0.05,
    a0: float | None = None,
    m_lambda: float = 2.25,
) -> pd.DataFrame:
    """
    Generate a grid of Hall/CRRA lambda values over (sigma, r) combinations.

    Parameters
    ----------
    sigma_range : np.ndarray
        Array of CRRA parameter values to sweep.
    r_range : np.ndarray
        Array of real interest rate values to sweep.
    delta : float
        Fixed discount rate.
    a0 : float or None
        Scaling constant. If None, calibrated from m_lambda at midpoints.
    m_lambda : float
        Target lambda for a0 calibration when a0 is None.

    Returns
    -------
    pd.DataFrame
        Columns: sigma, r, lambda_hall.
    """
    if a0 is None:
        sigma_ref = float(np.median(sigma_range))
        r_ref = float(np.median(r_range))
        a0 = calibrate_a0(m_lambda=m_lambda, sigma_crra=sigma_ref, r=r_ref, delta=delta)

    rows = []
    for s in sigma_range:
        for r_val in r_range:
            lam = hall_lambda(s, r_val, delta=delta, a0=a0)
            rows.append({"sigma": s, "r": r_val, "lambda_hall": lam})

    return pd.DataFrame(rows)


def compute_lambda_e_reference(
    r: float = 0.02,
    delta: float = 0.05,
    target_lambda: float = np.e,
) -> tuple[float, float]:
    """
    Find the sigma value at which lambda = e (~2.718) and return (sigma, a0).

    This provides a secondary calibration anchor mentioned in the paper
    alongside m_lambda ~2.25.

    Parameters
    ----------
    r : float
        Real interest rate.
    delta : float
        Discount rate.
    target_lambda : float
        Target lambda value (default e ≈ 2.718).

    Returns
    -------
    tuple[float, float]
        (sigma_at_target, a0) pair.
    """
    # Solve: target_lambda = a0 * ratio**sigma
    # Choose a0 calibrated at sigma=1, then find sigma that hits target_lambda
    a0 = calibrate_a0(m_lambda=2.25, sigma_crra=1.0, r=r, delta=delta)
    ratio = (1.0 + r) / (1.0 + delta)

    def eq(sigma: float) -> float:
        return hall_lambda(sigma, r, delta, a0) - target_lambda

    # Search for sigma
    try:
        sigma_star = brentq(eq, 0.01, 20.0)
    except ValueError:
        sigma_star = np.nan

    return sigma_star, a0
