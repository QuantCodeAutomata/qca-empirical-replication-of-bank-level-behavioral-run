"""
Variable construction for the FFIEC bank panel replication.

Implements retail/loyalty deposit share, uninsured share, composite
liquidity proxies, small-bank indicators, and recession dummies that
correspond to the paper's Tables 1–6.
"""

from __future__ import annotations

import pandas as pd
from src.exp1.panel_construction import winsorize_by_quarter


# ---------------------------------------------------------------------------
# Primary deposit-share proxies
# ---------------------------------------------------------------------------

def compute_retail_share(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the retail (loyalty) deposit share.

    LA_{b,t} = 1 - brokered_deposits_{b,t} / total_deposits_{b,t}

    High values indicate that a bank funds itself primarily with core
    (non-brokered) retail deposits rather than rate-sensitive brokered funds.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``brokered_deposits`` and ``total_deposits``.

    Returns
    -------
    pd.DataFrame
        Input with new column ``retail_share`` (float in [0, 1] after
        winsorisation; raw values may fall outside this range).
    """
    df = df.copy()
    df["retail_share"] = 1.0 - df["brokered_deposits"] / df["total_deposits"]
    return df


def compute_uninsured_share(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the uninsured deposit share.

    uninsured_share_{b,t} = uninsured_deposits_{b,t} / total_deposits_{b,t}

    A higher uninsured share implies greater run risk because uninsured
    depositors have stronger incentives to withdraw in a stress event.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``uninsured_deposits`` and ``total_deposits``.

    Returns
    -------
    pd.DataFrame
        Input with new column ``uninsured_share``.
    """
    df = df.copy()
    df["uninsured_share"] = df["uninsured_deposits"] / df["total_deposits"]
    return df


# ---------------------------------------------------------------------------
# Composite-index components
# ---------------------------------------------------------------------------

def compute_composite_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the three raw components of the composite liquidity proxy.

    Components
    ----------
    txn_share : (nonint_demand_deposits + int_bearing_txn) / total_deposits
        Transaction-account share; higher → more sticky retail funding.
    core_share : identical to retail_share (1 − brokered / total)
        Core-deposit share.
    cons_loan_share : consumer_loans / total_loans
        Consumer-loan penetration; higher → more community/retail banking.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``nonint_demand_deposits``, ``int_bearing_txn``,
        ``total_deposits``, ``retail_share``, ``consumer_loans``,
        ``total_loans``.

    Returns
    -------
    pd.DataFrame
        Input with new columns ``txn_share``, ``core_share``,
        ``cons_loan_share``.
    """
    df = df.copy()
    df["txn_share"] = (
        df["nonint_demand_deposits"] + df["int_bearing_txn"]
    ) / df["total_deposits"]
    df["core_share"] = df["retail_share"]
    df["cons_loan_share"] = df["consumer_loans"] / df["total_loans"]
    return df


def standardize_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score the three composite components using full-sample moments.

    Each component x is transformed as  z = (x − μ) / σ  where μ and σ
    are computed over the entire analysis sample (not within groups).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``txn_share``, ``core_share``, ``cons_loan_share``.

    Returns
    -------
    pd.DataFrame
        Input with new columns ``txn_z``, ``core_z``, ``cons_loan_z``.
    """
    df = df.copy()
    for raw, z in [
        ("txn_share", "txn_z"),
        ("core_share", "core_z"),
        ("cons_loan_share", "cons_loan_z"),
    ]:
        mu = df[raw].mean()
        sd = df[raw].std(ddof=1)
        df[z] = (df[raw] - mu) / sd
    return df


def compute_composite_proxies(
    df: pd.DataFrame,
    weights_reg: tuple[float, float, float] = (0.169, 0.537, 0.294),
) -> pd.DataFrame:
    """
    Compute the composite deposit-loyalty proxies LA_reg and LA_equal.

    LA_reg uses regression-derived weights (from ``estimate_component_weights``);
    LA_equal assigns equal weight to each standardised component.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``txn_z``, ``core_z``, ``cons_loan_z``.
    weights_reg : tuple[float, float, float]
        Weights (w_txn, w_core, w_cons_loan) for the regression-derived proxy.
        Default values are taken from the paper's Table 3 estimates.

    Returns
    -------
    pd.DataFrame
        Input with new columns ``LA_reg`` and ``LA_equal``.
    """
    df = df.copy()
    w_txn, w_core, w_cons = weights_reg
    df["LA_reg"] = w_txn * df["txn_z"] + w_core * df["core_z"] + w_cons * df["cons_loan_z"]
    df["LA_equal"] = (df["txn_z"] + df["core_z"] + df["cons_loan_z"]) / 3.0
    return df


# ---------------------------------------------------------------------------
# Sample indicators
# ---------------------------------------------------------------------------

def compute_small_bank_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag observations belonging to small community banks.

    A bank-quarter is classified as a small-bank observation if:
      (1) total_assets < $1 billion  AND
      (2) RCFN2200 = 0  (no foreign office deposits).

    Condition (2) ensures the observation is from a purely domestic bank
    that cannot access global wholesale funding markets.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``total_assets`` (in $000s) and ``RCFN2200``.

    Returns
    -------
    pd.DataFrame
        Input with new boolean column ``small_bank``.
    """
    df = df.copy()
    df["small_bank"] = (df["total_assets"] < 1_000_000) & (df["RCFN2200"] == 0)
    return df


def compute_recession_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct binary recession / stress-period indicators.

    Periods
    -------
    GreatRecession : 2007Q4 – 2009Q2  (NBER recession)
    COVID          : 2020Q1 – 2020Q2  (pandemic shock)
    PostSVB_v1     : 2023Q2 onwards   (post-Silicon Valley Bank stress, broad)
    PostSVB_v2     : 2023Q2 – 2023Q4  (post-Silicon Valley Bank stress, narrow)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``quarter`` column of type pd.Period (quarterly).

    Returns
    -------
    pd.DataFrame
        Input with four new int (0/1) columns.
    """
    df = df.copy()

    yr = df["quarter"].apply(lambda p: p.year)
    qt = df["quarter"].apply(lambda p: p.quarter)

    gr_start = (yr > 2007) | ((yr == 2007) & (qt >= 4))
    gr_end   = (yr < 2009) | ((yr == 2009) & (qt <= 2))
    df["GreatRecession"] = (gr_start & gr_end).astype(int)

    df["COVID"] = (
        ((yr == 2020) & (qt <= 2))
    ).astype(int)

    df["PostSVB_v1"] = (
        (yr > 2023) | ((yr == 2023) & (qt >= 2))
    ).astype(int)

    df["PostSVB_v2"] = (
        ((yr == 2023) & (qt >= 2) & (qt <= 4))
    ).astype(int)

    return df


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def build_all_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the complete variable-construction pipeline to a clean panel.

    Sequentially calls:
    1. compute_retail_share
    2. compute_uninsured_share
    3. Winsorise retail_share and uninsured_share by quarter (1–99 %)
       so that raw data anomalies (brokered > total, uninsured > total)
       are clamped before the regression stage.
    4. compute_composite_components
    5. standardize_components
    6. compute_composite_proxies
    7. compute_small_bank_indicator
    8. compute_recession_indicators

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``build_master_panel``.

    Returns
    -------
    pd.DataFrame
        Analysis-ready panel with all derived variables.
    """
    df = compute_retail_share(df)
    df = compute_uninsured_share(df)
    # Winsorise shares so raw anomalies do not distort regressions
    df = winsorize_by_quarter(df, cols=["retail_share", "uninsured_share"])
    df = compute_composite_components(df)
    df = standardize_components(df)
    df = compute_composite_proxies(df)
    df = compute_small_bank_indicator(df)
    df = compute_recession_indicators(df)
    return df
