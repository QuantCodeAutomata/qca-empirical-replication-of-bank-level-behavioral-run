"""
Panel construction pipeline for the FFIEC bank panel.

Implements deposit aggregation, growth-rate and volatility computation,
cross-sectional winsorisation, and sample-exclusion logic that mirrors
the paper's data-cleaning steps.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mstats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _quarter_to_int(period: pd.Period) -> int:
    """Convert a quarterly Period to year*4+quarter (monotone integer)."""
    return period.year * 4 + period.quarter


# ---------------------------------------------------------------------------
# Individual transformation functions
# ---------------------------------------------------------------------------

def compute_total_deposits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute total_deposits from Call Report fields.

    Primary: RCFD2200 (domestic offices) + RCFN2200 (foreign offices).
    Fallback: RCON2200 + RCFN2200 when RCFD2200 is absent.

    Parameters
    ----------
    df : pd.DataFrame
        Raw panel; must contain RCFN2200. Either RCFD2200 or RCON2200
        must be present.

    Returns
    -------
    pd.DataFrame
        Input dataframe with new column ``total_deposits`` (float64, $000s).
    """
    df = df.copy()
    if "RCFD2200" in df.columns:
        domestic = df["RCFD2200"]
    elif "RCON2200" in df.columns:
        domestic = df["RCON2200"]
    else:
        raise KeyError("Neither RCFD2200 nor RCON2200 found in dataframe.")

    foreign = df["RCFN2200"] if "RCFN2200" in df.columns else 0.0
    df["total_deposits"] = (domestic + foreign).astype(float)
    return df


def compute_delta_cr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the quarter-over-quarter change in the cash-to-asset ratio.

    delta_cr_{b,t} = (cash_{b,t} / total_assets_{b,t})
                   - (cash_{b,t-1} / total_assets_{b,t-1})

    Requires columns: ``cash``, ``total_assets``, ``bank_id``, ``quarter``.
    The result is NaN for the first observation of each bank.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Input with new columns ``cash_ratio`` and ``delta_cr``.
    """
    df = df.copy()
    df = df.sort_values(["bank_id", "quarter"])
    df["cash_ratio"] = df["cash"] / df["total_assets"]
    df["delta_cr"] = df.groupby("bank_id")["cash_ratio"].diff()
    return df


def compute_deposit_growth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute quarter-over-quarter log deposit growth (g_{b,t}).

    g_{b,t} = log(total_deposits_{b,t} / total_deposits_{b,t-1})

    Requires columns: ``total_deposits``, ``bank_id``.
    The result is NaN for the first observation of each bank.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Input with new column ``deposit_growth``.
    """
    df = df.copy()
    df = df.sort_values(["bank_id", "quarter"])
    log_dep = np.log(df["total_deposits"].clip(lower=1.0))
    df["log_deposits"] = log_dep
    df["deposit_growth"] = df.groupby("bank_id")["log_deposits"].diff()
    df.drop(columns=["log_deposits"], inplace=True)
    return df


def compute_sigma_bt(
    df: pd.DataFrame,
    min_periods_strict: int = 4,
    min_periods_partial: int = 2,
) -> pd.DataFrame:
    """
    Compute rolling 4-quarter standard deviation of deposit growth (σ_{b,t}).

    Uses a window of 4 quarters. Observations requiring at least
    ``min_periods_strict`` non-NaN values use the full rolling window;
    the ``min_periods_partial`` setting allows inclusion of banks with
    at least 2 growth observations (reduces start-up attrition).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``deposit_growth`` and ``bank_id``.
    min_periods_strict : int
        Minimum non-NaN periods required for the rolling SD window.
    min_periods_partial : int
        Fallback minimum if strict threshold cannot be met.

    Returns
    -------
    pd.DataFrame
        Input with new column ``sigma_bt``.
    """
    df = df.copy()
    df = df.sort_values(["bank_id", "quarter"])

    def _rolling_sd(series: pd.Series) -> pd.Series:
        strict = series.rolling(window=4, min_periods=min_periods_strict).std()
        partial = series.rolling(window=4, min_periods=min_periods_partial).std()
        return strict.fillna(partial)

    df["sigma_bt"] = (
        df.groupby("bank_id")["deposit_growth"]
        .transform(_rolling_sd)
    )
    return df


def winsorize_by_quarter(
    df: pd.DataFrame,
    cols: list[str],
    lower: float = 0.01,
    upper: float = 0.99,
) -> pd.DataFrame:
    """
    Cross-sectionally winsorise specified columns within each quarter.

    Values below the ``lower`` quantile or above the ``upper`` quantile
    of the cross-sectional distribution are clamped to those limits,
    computed separately for each quarter.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``quarter`` column.
    cols : list[str]
        Column names to winsorise.
    lower : float
        Lower quantile (default 0.01).
    upper : float
        Upper quantile (default 0.99).

    Returns
    -------
    pd.DataFrame
        Modified copy with winsorised columns (suffixed _raw added for audit).
    """
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            warnings.warn(f"Column '{col}' not found; skipping winsorisation.")
            continue
        df[f"{col}_raw"] = df[col].copy()

        def _clamp(group: pd.Series) -> pd.Series:
            lo = group.quantile(lower)
            hi = group.quantile(upper)
            return group.clip(lower=lo, upper=hi)

        df[col] = df.groupby("quarter")[col].transform(_clamp)
    return df


def apply_exclusions(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply sample-exclusion criteria matching the paper's cleaning steps.

    Exclusion rules (applied sequentially):
    1. Drop observations with non-positive total assets or deposits.
    2. Drop observations missing delta_cr or sigma_bt.
    3. Drop bank-quarters where sigma_bt > 1 (extreme outliers).
    4. Drop banks with fewer than 4 usable bank-quarter observations
       (insufficient for rolling SD computation).

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    (clean_df, exclusion_log) : tuple
        ``clean_df`` is the filtered DataFrame; ``exclusion_log`` is a dict
        mapping each exclusion criterion to the number of dropped rows.
    """
    log: dict[str, int] = {}
    n0 = len(df)

    # 1. Non-positive assets / deposits
    mask_assets = (df["total_assets"] > 0) & (df["total_deposits"] > 0)
    df = df[mask_assets].copy()
    log["non_positive_assets_or_deposits"] = n0 - len(df)
    n0 = len(df)

    # 2. Missing key variables
    mask_complete = df["delta_cr"].notna() & df["sigma_bt"].notna()
    df = df[mask_complete].copy()
    log["missing_delta_cr_or_sigma"] = n0 - len(df)
    n0 = len(df)

    # 3. sigma_bt > 1 (winsorisation should have handled this, belt-and-suspenders)
    mask_sigma = df["sigma_bt"] <= 1.0
    df = df[mask_sigma].copy()
    log["sigma_bt_gt_1"] = n0 - len(df)
    n0 = len(df)

    # 4. Banks with < 4 clean observations
    obs_per_bank = df.groupby("bank_id")["bank_id"].transform("count")
    mask_minobs = obs_per_bank >= 4
    df = df[mask_minobs].copy()
    log["fewer_than_4_obs"] = n0 - len(df)

    log["total_excluded"] = sum(log.values())
    log["final_obs"] = len(df)
    return df.reset_index(drop=True), log


# ---------------------------------------------------------------------------
# Master pipeline
# ---------------------------------------------------------------------------

def build_master_panel(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Execute the full panel-construction pipeline on raw FFIEC data.

    Steps
    -----
    1. Compute total_deposits (RCFD2200 + RCFN2200).
    2. Add quarter_int (integer FE identifier).
    3. Compute cash_ratio and delta_cr.
    4. Compute deposit_growth and sigma_bt.
    5. Winsorise delta_cr and sigma_bt by quarter (1 %–99 %).
    6. Apply exclusion criteria.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Output of ``generate_synthetic_panel`` or analogously structured
        real FFIEC data.

    Returns
    -------
    pd.DataFrame
        Clean, analysis-ready bank-quarter panel.
    """
    df = df_raw.copy()

    # Step 1 – deposits
    df = compute_total_deposits(df)

    # Step 2 – quarter integer
    df["quarter_int"] = df["quarter"].apply(_quarter_to_int)

    # Step 3 – cash ratio and its first difference
    df = compute_delta_cr(df)

    # Step 4 – deposit growth and rolling volatility
    df = compute_deposit_growth(df)
    df = compute_sigma_bt(df)

    # Step 5 – cross-sectional winsorisation
    df = winsorize_by_quarter(df, cols=["delta_cr", "sigma_bt"])

    # Step 6 – exclusions
    df, exclusion_log = apply_exclusions(df)

    df.attrs["exclusion_log"] = exclusion_log
    return df
