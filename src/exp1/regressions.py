"""
pyfixest-based fixed-effects regressions for the FFIEC bank panel replication.

All models include bank and quarter fixed effects (FE) and use two-way
cluster-robust variance estimation (CRV1) by bank and quarter.

Baseline specification (Tables 2–3):
    delta_cr ~ sigma_bt + sigma_bt:proxy | bank_id + quarter_int

where ``proxy`` is one of: retail_share, uninsured_share, LA_reg, LA_equal.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_VCOV = {"CRV1": "bank_id + quarter_int"}
_FE = "bank_id + quarter_int"


def _feols(fml: str, data: pd.DataFrame, **kwargs: Any) -> Any:
    """Thin wrapper around ``pf.feols`` with project-wide defaults."""
    return pf.feols(fml, data=data, vcov=_VCOV, fixef_rm="singleton", **kwargs)


# ---------------------------------------------------------------------------
# Individual regression specifications
# ---------------------------------------------------------------------------

def run_baseline_regression(
    df: pd.DataFrame,
    proxy_col: str = "retail_share",
) -> Any:
    """
    Estimate the baseline cash-buffer regression (Table 2, column 1).

    Model
    -----
    delta_cr_{b,t} = α_b + α_t
                   + β₁ · σ_{b,t}
                   + β₂ · σ_{b,t} × proxy_{b,t}
                   + ε_{b,t}

    Parameters
    ----------
    df : pd.DataFrame
        Analysis-ready panel with columns ``delta_cr``, ``sigma_bt``,
        ``bank_id``, ``quarter_int``, and the specified ``proxy_col``.
    proxy_col : str
        Column name for the deposit-loyalty proxy.

    Returns
    -------
    pyfixest.Feols
        Fitted model object with clustered standard errors.
    """
    fml = f"delta_cr ~ sigma_bt + sigma_bt:{proxy_col} | {_FE}"
    return _feols(fml, df)


def run_uninsured_extension(
    df: pd.DataFrame,
    proxy_col: str = "retail_share",
) -> Any:
    """
    Extend the baseline by also interacting sigma with uninsured share.

    Model
    -----
    delta_cr ~ sigma_bt + sigma_bt:proxy + sigma_bt:uninsured_share
             | bank_id + quarter_int

    Parameters
    ----------
    df : pd.DataFrame
        Must additionally contain ``uninsured_share``.
    proxy_col : str
        Primary deposit-loyalty proxy column.

    Returns
    -------
    pyfixest.Feols
    """
    fml = (
        f"delta_cr ~ sigma_bt + sigma_bt:{proxy_col}"
        f" + sigma_bt:uninsured_share | {_FE}"
    )
    return _feols(fml, df)


def run_postsvb_triple(
    df: pd.DataFrame,
    proxy_col: str = "retail_share",
    postsvb_col: str = "PostSVB_v1",
) -> Any:
    """
    Triple-interaction specification around the March 2023 SVB collapse.

    Model
    -----
    delta_cr ~ sigma_bt
             + sigma_bt:proxy
             + sigma_bt:PostSVB
             + sigma_bt:proxy:PostSVB
             | bank_id + quarter_int

    The key coefficient of interest is σ × proxy × PostSVB, which captures
    whether the deposit-loyalty amplification intensified after SVB.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``PostSVB_v1`` or ``PostSVB_v2`` column.
    proxy_col : str
    postsvb_col : str
        Either ``'PostSVB_v1'`` (broad) or ``'PostSVB_v2'`` (narrow).

    Returns
    -------
    pyfixest.Feols
    """
    fml = (
        f"delta_cr ~ sigma_bt"
        f" + sigma_bt:{proxy_col}"
        f" + sigma_bt:{postsvb_col}"
        f" + sigma_bt:{proxy_col}:{postsvb_col}"
        f" | {_FE}"
    )
    return _feols(fml, df)


def run_small_bank_triple(
    df: pd.DataFrame,
    proxy_col: str = "retail_share",
) -> Any:
    """
    Triple-interaction specification for small vs. large banks.

    Model
    -----
    delta_cr ~ sigma_bt
             + sigma_bt:proxy
             + sigma_bt:small_bank
             + sigma_bt:proxy:small_bank
             | bank_id + quarter_int

    Tests whether the deposit-loyalty amplification mechanism is stronger
    for community banks (small_bank = 1).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``small_bank`` (0/1 integer or bool).
    proxy_col : str

    Returns
    -------
    pyfixest.Feols
    """
    fml = (
        f"delta_cr ~ sigma_bt"
        f" + sigma_bt:{proxy_col}"
        f" + sigma_bt:small_bank"
        f" + sigma_bt:{proxy_col}:small_bank"
        f" | {_FE}"
    )
    return _feols(fml, df)


def run_recession_interaction(
    df: pd.DataFrame,
    proxy_col: str = "retail_share",
    recession_col: str = "GreatRecession",
) -> Any:
    """
    Triple-interaction specification for recession / stress periods.

    Model
    -----
    delta_cr ~ sigma_bt
             + sigma_bt:proxy
             + sigma_bt:recession
             + sigma_bt:proxy:recession
             | bank_id + quarter_int

    Parameters
    ----------
    df : pd.DataFrame
        Must contain the specified ``recession_col`` (0/1).
    proxy_col : str
    recession_col : str
        One of ``'GreatRecession'``, ``'COVID'``, ``'PostSVB_v1'``,
        ``'PostSVB_v2'``.

    Returns
    -------
    pyfixest.Feols
    """
    fml = (
        f"delta_cr ~ sigma_bt"
        f" + sigma_bt:{proxy_col}"
        f" + sigma_bt:{recession_col}"
        f" + sigma_bt:{proxy_col}:{recession_col}"
        f" | {_FE}"
    )
    return _feols(fml, df)


# ---------------------------------------------------------------------------
# Component-weight estimation
# ---------------------------------------------------------------------------

def estimate_component_weights(df: pd.DataFrame) -> dict[str, float]:
    """
    Estimate regression-derived weights for the composite deposit-loyalty proxy.

    Regresses delta_cr on sigma_bt interacted with each standardised
    component (txn_z, core_z, cons_loan_z), then normalises the three
    interaction coefficients to sum to 1.  The resulting shares serve as
    the weights in ``compute_composite_proxies``.

    Model
    -----
    delta_cr ~ sigma_bt
             + sigma_bt:txn_z
             + sigma_bt:core_z
             + sigma_bt:cons_loan_z
             | bank_id + quarter_int

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``delta_cr``, ``sigma_bt``, ``txn_z``, ``core_z``,
        ``cons_loan_z``, ``bank_id``, ``quarter_int``.

    Returns
    -------
    dict
        Keys: ``'w_TxnZ'``, ``'w_CoreZ'``, ``'w_ConsLoanZ'``.
        Values: normalised weights (sum to 1.0).
    """
    fml = (
        f"delta_cr ~ sigma_bt"
        f" + sigma_bt:txn_z"
        f" + sigma_bt:core_z"
        f" + sigma_bt:cons_loan_z"
        f" | {_FE}"
    )
    fit = _feols(fml, df)
    coefs = fit.coef()

    raw = {
        "w_TxnZ": float(coefs.get("sigma_bt:txn_z", 0.0)),
        "w_CoreZ": float(coefs.get("sigma_bt:core_z", 0.0)),
        "w_ConsLoanZ": float(coefs.get("sigma_bt:cons_loan_z", 0.0)),
    }

    # Normalise so weights sum to 1 (take absolute values first so sign
    # does not matter – the composite is used as a scalar index)
    abs_vals = np.array([abs(v) for v in raw.values()])
    total = abs_vals.sum()
    if total == 0:
        weights = [1 / 3, 1 / 3, 1 / 3]
    else:
        weights = (abs_vals / total).tolist()

    return {
        "w_TxnZ": weights[0],
        "w_CoreZ": weights[1],
        "w_ConsLoanZ": weights[2],
    }


# ---------------------------------------------------------------------------
# Table formatting
# ---------------------------------------------------------------------------

def format_regression_table(
    results: list[Any],
    names: list[str],
) -> pd.DataFrame:
    """
    Combine multiple pyfixest results into a publication-style summary table.

    For each specification the table reports:
    - Coefficient estimate
    - Cluster-robust standard error (in parentheses)
    - Significance stars (* p<0.10, ** p<0.05, *** p<0.01)
    - Number of observations
    - Within R²

    Parameters
    ----------
    results : list[pyfixest.Feols]
        Fitted model objects.
    names : list[str]
        Column labels for each specification (same length as ``results``).

    Returns
    -------
    pd.DataFrame
        Multi-level column index (spec_name, stat) where stat is one of
        ``'coef'``, ``'se'``, ``'stars'``, ``'N'``, ``'R2_within'``.
        Variable-name rows + two footer rows (N, R2_within).
    """
    def _stars(pval: float) -> str:
        if pval < 0.01:
            return "***"
        if pval < 0.05:
            return "**"
        if pval < 0.10:
            return "*"
        return ""

    # Gather all variable names across all specifications
    all_vars: list[str] = []
    for fit in results:
        for v in fit.coef().index:
            if v not in all_vars:
                all_vars.append(v)

    records: dict[str, dict[str, Any]] = {v: {} for v in all_vars}
    meta: dict[str, dict[str, Any]] = {"N": {}, "R2_within": {}}

    for name, fit in zip(names, results):
        coefs = fit.coef()
        ses = fit.se()
        pvals = fit.pvalue()

        for v in all_vars:
            if v in coefs.index:
                records[v][(name, "coef")] = round(float(coefs[v]), 4)
                records[v][(name, "se")] = round(float(ses[v]), 4)
                records[v][(name, "stars")] = _stars(float(pvals[v]))
            else:
                records[v][(name, "coef")] = np.nan
                records[v][(name, "se")] = np.nan
                records[v][(name, "stars")] = ""

        meta["N"][name] = fit._N
        meta["R2_within"][name] = round(float(fit._r2_within), 4)

    # Build multi-index columns
    tuples = [(n, stat) for n in names for stat in ("coef", "se", "stars")]
    mi = pd.MultiIndex.from_tuples(tuples)

    rows = []
    for v in all_vars:
        row = []
        for n in names:
            row += [
                records[v].get((n, "coef"), np.nan),
                records[v].get((n, "se"), np.nan),
                records[v].get((n, "stars"), ""),
            ]
        rows.append(row)

    df_table = pd.DataFrame(rows, index=all_vars, columns=mi)

    # Append footer rows
    for label, store in meta.items():
        row_data = []
        for n in names:
            row_data += [store.get(n, np.nan), np.nan, ""]
        df_table.loc[label] = row_data

    return df_table
