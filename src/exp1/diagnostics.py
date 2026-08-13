"""
Diagnostics and audit functions for the FFIEC bank panel replication.

Provides Table 1 descriptive statistics, data-quality audits, and a
replication-memo generator that documents gaps between the synthetic
pipeline and the paper's reported figures.
"""

from __future__ import annotations

import os
import textwrap
from datetime import date
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Table 1 descriptive statistics
# ---------------------------------------------------------------------------

def compute_table1_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Table 1 summary statistics for the analysis sample.

    Reported statistics
    -------------------
    - Total bank-quarter observations
    - Number of unique banks
    - Time span (first and last quarter)
    - Mean and SD of: retail_share, uninsured_share, txn_share, core_share,
      cons_loan_share, sigma_bt, delta_cr
    - Fraction of small-bank observations
    - Number of small-bank observations

    Parameters
    ----------
    df : pd.DataFrame
        Analysis-ready panel (output of the full pipeline).

    Returns
    -------
    pd.DataFrame
        Two-column DataFrame (``statistic``, ``value``) with one row per
        diagnostic measure.
    """
    rows: list[dict[str, Any]] = []

    def _add(stat: str, val: Any) -> None:
        rows.append({"statistic": stat, "value": val})

    _add("N (bank-quarter obs)", len(df))
    _add("N unique banks", df["bank_id"].nunique())
    _add("First quarter", str(df["quarter"].min()))
    _add("Last quarter", str(df["quarter"].max()))

    share_cols = [
        ("retail_share", "Mean retail share"),
        ("uninsured_share", "Mean uninsured share"),
        ("txn_share", "Mean transaction share"),
        ("core_share", "Mean core share"),
        ("cons_loan_share", "Mean consumer-loan share"),
        ("sigma_bt", "Mean sigma_bt"),
        ("delta_cr", "Mean delta_cr"),
    ]
    for col, label in share_cols:
        if col in df.columns:
            _add(label, round(float(df[col].mean()), 4))
            _add(f"SD {col}", round(float(df[col].std()), 4))

    if "small_bank" in df.columns:
        n_small = int(df["small_bank"].sum())
        _add("Small-bank obs", n_small)
        _add("Small-bank share", round(n_small / len(df), 4))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Data-quality audit
# ---------------------------------------------------------------------------

def audit_invalid_shares(df: pd.DataFrame) -> dict[str, Any]:
    """
    Identify observations where deposit-share variables fall outside [0, 1].

    Checks
    ------
    - retail_share < 0  or retail_share > 1
    - uninsured_share < 0  or uninsured_share > 1
    - sigma_bt > 1  (after winsorisation this should be zero)

    Parameters
    ----------
    df : pd.DataFrame
        Panel with computed share variables.

    Returns
    -------
    dict
        Keys:
        - ``'retail_violations'``: int, count of out-of-range retail_share rows
        - ``'uninsured_violations'``: int, count of out-of-range uninsured_share rows
        - ``'sigma_gt1'``: int, count of sigma_bt > 1
        - ``'retail_idx'``: pd.Index of violating rows
        - ``'uninsured_idx'``: pd.Index of violating rows
        - ``'sigma_idx'``: pd.Index of violating rows
    """
    audit: dict[str, Any] = {}

    if "retail_share" in df.columns:
        mask = (df["retail_share"] < 0) | (df["retail_share"] > 1)
        audit["retail_violations"] = int(mask.sum())
        audit["retail_idx"] = df.index[mask]
    else:
        audit["retail_violations"] = 0
        audit["retail_idx"] = pd.Index([])

    if "uninsured_share" in df.columns:
        mask = (df["uninsured_share"] < 0) | (df["uninsured_share"] > 1)
        audit["uninsured_violations"] = int(mask.sum())
        audit["uninsured_idx"] = df.index[mask]
    else:
        audit["uninsured_violations"] = 0
        audit["uninsured_idx"] = pd.Index([])

    if "sigma_bt" in df.columns:
        mask = df["sigma_bt"] > 1.0
        audit["sigma_gt1"] = int(mask.sum())
        audit["sigma_idx"] = df.index[mask]
    else:
        audit["sigma_gt1"] = 0
        audit["sigma_idx"] = pd.Index([])

    return audit


# ---------------------------------------------------------------------------
# Replication memo
# ---------------------------------------------------------------------------

def create_replication_memo(
    gaps: list[str],
    output_path: str,
    table1_actual: pd.DataFrame | None = None,
    table1_target: dict[str, float] | None = None,
) -> None:
    """
    Write a Markdown replication memo documenting synthetic-data gaps.

    Parameters
    ----------
    gaps : list[str]
        Human-readable descriptions of known discrepancies between the
        synthetic pipeline and the paper's reported statistics.
    output_path : str
        Full path to the output ``.md`` file.
    table1_actual : pd.DataFrame, optional
        Actual Table 1 statistics from the synthetic pipeline.
    table1_target : dict[str, float], optional
        Paper's reported Table 1 targets for comparison.

    Returns
    -------
    None
        Writes the memo to ``output_path``.
    """
    today = date.today().isoformat()

    # Build comparison table if both actual and target are provided
    comparison_md = ""
    if table1_actual is not None and table1_target is not None:
        rows = []
        for stat, target in table1_target.items():
            match = table1_actual[table1_actual["statistic"] == stat]
            actual = float(match["value"].iloc[0]) if len(match) > 0 else float("nan")
            diff = actual - target if not np.isnan(actual) else float("nan")
            rows.append(
                f"| {stat} | {target} | {actual:.4f} | {diff:+.4f} |"
            )
        comparison_md = (
            "\n## Quantitative Comparison: Synthetic vs. Paper Targets\n\n"
            "| Statistic | Paper Target | Synthetic | Difference |\n"
            "|-----------|-------------|-----------|------------|\n"
        ) + "\n".join(rows) + "\n"

    # Format gap list
    gap_lines = "\n".join(f"- {g}" for g in gaps) if gaps else "- None identified."

    memo = textwrap.dedent(f"""\
        # Exp 1 – FFIEC Bank Panel Replication Memo

        **Generated:** {today}

        ## Overview

        This memo documents the replication of the FFIEC Call Report bank panel
        analysis.  Because the underlying supervisory data cannot be downloaded
        automatically, the pipeline uses a synthetic data generator
        (`src/exp1/synthetic_data.py`) calibrated to match the paper's reported
        summary statistics.

        All variable construction, regression specifications, and diagnostic
        checks follow the paper's methodology as closely as the public
        description allows.

        ## Known Gaps and Limitations
        {gap_lines}

        ## Data-Generation Approach

        - **Banks:** {232} synthetic institutions with AR(1) deposit dynamics.
        - **Period:** 2001Q1 – 2024Q4 (96 quarters).
        - **Panel structure:** Unbalanced; each bank appears for a contiguous
          window of 38–39 quarters on average.
        - **Deposit composition:** Calibrated so that cross-sectional means
          match Table 1 targets (retail ≈ 0.932, uninsured ≈ 0.368, etc.).
        - **DGP for delta_cr:** Structural term
          `β₁·σ − β₂·σ·LA + ε` with β₁ = 0.28, β₂ = 0.24 and Gaussian noise.
        - **Violations:** 3 retail-share and 30 uninsured-share violations are
          injected to match the paper's pre-winsorisation audit counts.

        ## Regression Specifications Implemented

        | Table | Description |
        |-------|-------------|
        | 2 | Baseline: delta_cr ~ sigma + sigma x retail, bank + time FE |
        | 3 | Composite proxy (LA_reg, LA_equal) |
        | 4 | Uninsured share extension |
        | 5 | Post-SVB triple interaction |
        | 6 | Small-bank and recession triple interactions |
        {comparison_md}

        ## Reproducibility

        Run `python exp/run_exp1.py` from the project root to reproduce all
        tables and figures.  Results are saved to `results/tables/` and
        `results/figures/`.
    """)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(memo)
