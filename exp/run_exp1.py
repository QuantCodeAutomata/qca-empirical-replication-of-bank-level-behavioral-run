"""
Exp 1 – FFIEC Bank Panel Replication
=====================================

End-to-end runner that:
  1. Generates the synthetic FFIEC bank panel.
  2. Runs the panel-construction pipeline (deposits, sigma, delta_cr).
  3. Constructs all derived variables (shares, z-scores, indicators).
  4. Produces Table 1 descriptive statistics.
  5. Estimates all regression specifications (Tables 2–6).
  6. Saves formatted tables to ``results/tables/``.
  7. Creates distribution and coefficient plots in ``results/figures/``.
  8. Writes a replication memo to ``docs/replication_memo.md``.

Usage
-----
    python exp/run_exp1.py
"""

from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── make project root importable ────────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.exp1.synthetic_data import generate_synthetic_panel
from src.exp1.panel_construction import build_master_panel
from src.exp1.variable_construction import build_all_variables
from src.exp1.regressions import (
    run_baseline_regression,
    run_uninsured_extension,
    run_postsvb_triple,
    run_small_bank_triple,
    run_recession_interaction,
    estimate_component_weights,
    format_regression_table,
)
from src.exp1.diagnostics import (
    compute_table1_diagnostics,
    audit_invalid_shares,
    create_replication_memo,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TABLES_DIR = os.path.join(_PROJECT_ROOT, "results", "tables")
FIGS_DIR   = os.path.join(_PROJECT_ROOT, "results", "figures")
DOCS_DIR   = os.path.join(_PROJECT_ROOT, "docs")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGS_DIR,   exist_ok=True)
os.makedirs(DOCS_DIR,   exist_ok=True)

# ---------------------------------------------------------------------------
# Paper validation targets (Table 1)
# ---------------------------------------------------------------------------
PAPER_TARGETS: dict[str, float] = {
    "N (bank-quarter obs)":    8909,
    "N unique banks":           232,
    "Mean retail share":        0.932,
    "Mean uninsured share":     0.368,
    "Mean transaction share":   0.145,
    "Mean core share":          0.932,
    "Mean consumer-loan share": 0.008,
    "Mean sigma_bt":            0.058,
    "Small-bank obs":           796,
    "Small-bank share":         0.089,
}


# ===========================================================================
# Step 1 – Synthetic panel
# ===========================================================================

def step1_generate(verbose: bool = True) -> pd.DataFrame:
    """Generate the raw synthetic FFIEC panel."""
    if verbose:
        print("=" * 70)
        print("STEP 1 – Generating synthetic FFIEC panel …")
    df_raw = generate_synthetic_panel(n_banks=232, start_q="2001Q1", end_q="2024Q4", seed=42)
    if verbose:
        print(f"  Raw panel: {len(df_raw):,} rows, {df_raw['bank_id'].nunique()} banks")
    return df_raw


# ===========================================================================
# Step 2 – Panel construction
# ===========================================================================

def step2_panel(df_raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Run the panel-construction pipeline (deposits, delta_cr, sigma)."""
    if verbose:
        print("\nSTEP 2 – Panel construction pipeline …")
    df_panel = build_master_panel(df_raw)
    log = df_panel.attrs.get("exclusion_log", {})
    if verbose:
        print(f"  After exclusions: {len(df_panel):,} obs")
        for k, v in log.items():
            print(f"    {k}: {v}")
    return df_panel


# ===========================================================================
# Step 3 – Variable construction
# ===========================================================================

def step3_variables(df_panel: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Construct all share variables, z-scores, and indicators."""
    if verbose:
        print("\nSTEP 3 – Variable construction …")
    df = build_all_variables(df_panel)
    if verbose:
        print(f"  Columns: {sorted(df.columns.tolist())}")
    return df


# ===========================================================================
# Step 4 – Table 1 diagnostics
# ===========================================================================

def step4_diagnostics(
    df_raw: pd.DataFrame,
    df: pd.DataFrame,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute and save Table 1 descriptive statistics."""
    if verbose:
        print("\nSTEP 4 – Table 1 diagnostics …")

    # --- Raw-panel audit (violations before exclusion / winsorisation) ----
    # Compute raw shares on the raw panel for the violation count
    df_raw_dep = df_raw.copy()
    df_raw_dep["total_deposits"] = df_raw_dep["RCFD2200"] + df_raw_dep["RCFN2200"]
    df_raw_dep["retail_share_raw"] = (
        1.0 - df_raw_dep["brokered_deposits"] / df_raw_dep["total_deposits"]
    )
    df_raw_dep["uninsured_share_raw"] = (
        df_raw_dep["uninsured_deposits"] / df_raw_dep["total_deposits"]
    )
    retail_viol = int(
        ((df_raw_dep["retail_share_raw"] < 0) | (df_raw_dep["retail_share_raw"] > 1)).sum()
    )
    unins_viol = int(
        ((df_raw_dep["uninsured_share_raw"] < 0) | (df_raw_dep["uninsured_share_raw"] > 1)).sum()
    )

    # --- Clean-panel diagnostics -----------------------------------------
    t1 = compute_table1_diagnostics(df)
    audit = audit_invalid_shares(df)
    sigma_gt1 = audit["sigma_gt1"]

    # Append raw-violation rows
    extra = pd.DataFrame([
        {"statistic": "Raw retail-share violations",   "value": retail_viol},
        {"statistic": "Raw uninsured violations",       "value": unins_viol},
        {"statistic": "sigma_bt > 1 (post-winsor)",     "value": sigma_gt1},
    ])
    t1_full = pd.concat([t1, extra], ignore_index=True)

    if verbose:
        print("\n  TABLE 1 – Descriptive Statistics")
        print("  " + "-" * 50)
        for _, row in t1_full.iterrows():
            target = PAPER_TARGETS.get(row["statistic"])
            tgt_str = f"  [target: {target}]" if target is not None else ""
            print(f"  {row['statistic']:<40} {row['value']}{tgt_str}")
        print()

    t1_full.to_csv(os.path.join(TABLES_DIR, "table1_diagnostics.csv"), index=False)
    if verbose:
        print(f"  Saved → results/tables/table1_diagnostics.csv")
    return t1_full


# ===========================================================================
# Step 5 – Regressions (Tables 2–6)
# ===========================================================================

def step5_regressions(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Run all regression specifications and save formatted tables."""
    if verbose:
        print("\nSTEP 5 – Regressions (Tables 2–6) …")

    # -------------------------------------------------------------------
    # TABLE 2 – Baseline: retail_share proxy
    # -------------------------------------------------------------------
    if verbose:
        print("  Table 2 – Baseline regressions …")

    fit_t2_retail   = run_baseline_regression(df, proxy_col="retail_share")
    fit_t2_unins    = run_baseline_regression(df, proxy_col="uninsured_share")
    fit_t2_la_reg   = run_baseline_regression(df, proxy_col="LA_reg")
    fit_t2_la_equal = run_baseline_regression(df, proxy_col="LA_equal")

    tbl2 = format_regression_table(
        results=[fit_t2_retail, fit_t2_unins, fit_t2_la_reg, fit_t2_la_equal],
        names=["Retail share", "Uninsured share", "LA_reg", "LA_equal"],
    )
    tbl2.to_csv(os.path.join(TABLES_DIR, "table2_baseline.csv"))
    if verbose:
        print(f"    Saved → results/tables/table2_baseline.csv")
        _print_key_coefs(fit_t2_retail, label="retail_share (baseline)")

    # -------------------------------------------------------------------
    # TABLE 3 – Component weight estimation
    # -------------------------------------------------------------------
    if verbose:
        print("  Table 3 – Component weight estimation …")

    weights = estimate_component_weights(df)
    if verbose:
        print(f"    Estimated weights: {weights}")
        print(f"    Paper targets: w_TxnZ=0.169, w_CoreZ=0.537, w_ConsLoanZ=0.294")

    weights_df = pd.DataFrame([weights])
    weights_df.to_csv(os.path.join(TABLES_DIR, "table3_component_weights.csv"), index=False)
    if verbose:
        print(f"    Saved → results/tables/table3_component_weights.csv")

    # -------------------------------------------------------------------
    # TABLE 4 – Uninsured extension
    # -------------------------------------------------------------------
    if verbose:
        print("  Table 4 – Uninsured share extension …")

    fit_t4_r  = run_uninsured_extension(df, proxy_col="retail_share")
    fit_t4_u  = run_uninsured_extension(df, proxy_col="LA_reg")

    tbl4 = format_regression_table(
        results=[fit_t4_r, fit_t4_u],
        names=["Retail + Uninsured", "LA_reg + Uninsured"],
    )
    tbl4.to_csv(os.path.join(TABLES_DIR, "table4_uninsured_extension.csv"))
    if verbose:
        print(f"    Saved → results/tables/table4_uninsured_extension.csv")

    # -------------------------------------------------------------------
    # TABLE 5 – Post-SVB triple interaction
    # -------------------------------------------------------------------
    if verbose:
        print("  Table 5 – Post-SVB triple interactions …")

    fit_t5_v1 = run_postsvb_triple(df, proxy_col="retail_share", postsvb_col="PostSVB_v1")
    fit_t5_v2 = run_postsvb_triple(df, proxy_col="retail_share", postsvb_col="PostSVB_v2")
    fit_t5_la = run_postsvb_triple(df, proxy_col="LA_reg",       postsvb_col="PostSVB_v1")

    tbl5 = format_regression_table(
        results=[fit_t5_v1, fit_t5_v2, fit_t5_la],
        names=["Retail×PostSVB_v1", "Retail×PostSVB_v2", "LA_reg×PostSVB_v1"],
    )
    tbl5.to_csv(os.path.join(TABLES_DIR, "table5_postsvb_triple.csv"))
    if verbose:
        print(f"    Saved → results/tables/table5_postsvb_triple.csv")

    # -------------------------------------------------------------------
    # TABLE 6 – Small-bank and recession triple interactions
    # -------------------------------------------------------------------
    if verbose:
        print("  Table 6 – Small-bank and recession interactions …")

    fit_t6_small = run_small_bank_triple(df, proxy_col="retail_share")
    fit_t6_gr    = run_recession_interaction(df, proxy_col="retail_share", recession_col="GreatRecession")
    fit_t6_cov   = run_recession_interaction(df, proxy_col="retail_share", recession_col="COVID")

    tbl6 = format_regression_table(
        results=[fit_t6_small, fit_t6_gr, fit_t6_cov],
        names=["Small-bank", "Great Recession", "COVID"],
    )
    tbl6.to_csv(os.path.join(TABLES_DIR, "table6_triple_interactions.csv"))
    if verbose:
        print(f"    Saved → results/tables/table6_triple_interactions.csv")

    # Return all results for figure-making
    return {
        "t2_retail":    fit_t2_retail,
        "t2_unins":     fit_t2_unins,
        "t2_la_reg":    fit_t2_la_reg,
        "t2_la_equal":  fit_t2_la_equal,
        "t5_v1":        fit_t5_v1,
        "t6_small":     fit_t6_small,
        "t6_gr":        fit_t6_gr,
        "weights":      weights,
    }


def _print_key_coefs(fit: object, label: str) -> None:
    """Print coefficient summary for one model."""
    coefs = fit.coef()
    ses   = fit.se()
    pvals = fit.pvalue()
    print(f"    ── {label} ──")
    for var in coefs.index:
        stars = "***" if pvals[var] < 0.01 else "**" if pvals[var] < 0.05 else "*" if pvals[var] < 0.10 else ""
        print(f"      {var:<40} {coefs[var]:+.4f}  ({ses[var]:.4f}){stars}")
    print(f"      N={fit._N:,}  R²_within={fit._r2_within:.4f}")


# ===========================================================================
# Step 6 – Figures
# ===========================================================================

def step6_figures(df: pd.DataFrame, reg_results: dict, verbose: bool = True) -> None:
    """Create and save distribution plots and coefficient plots."""
    if verbose:
        print("\nSTEP 6 – Figures …")

    sns.set_theme(style="whitegrid", font_scale=0.95)
    palette = sns.color_palette("tab10")

    # ------------------------------------------------------------------ #
    # Figure 1 – Distributions of key share variables
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()

    plot_vars = [
        ("retail_share",    "Retail Share (1 − brokered)"),
        ("uninsured_share", "Uninsured Share"),
        ("txn_share",       "Transaction Share"),
        ("cons_loan_share", "Consumer-Loan Share"),
        ("sigma_bt",        "σ_bt (Deposit Volatility)"),
        ("delta_cr",        "Δ Cash/Asset Ratio"),
    ]
    for ax, (col, title) in zip(axes, plot_vars):
        if col in df.columns:
            vals = df[col].dropna()
            ax.hist(vals, bins=60, color=palette[0], edgecolor="white", linewidth=0.3)
            ax.axvline(vals.mean(), color="crimson", lw=1.5, ls="--", label=f"mean={vals.mean():.3f}")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(col, fontsize=8)
            ax.set_ylabel("Frequency", fontsize=8)
            ax.legend(fontsize=8)
    fig.suptitle("Figure 1 – Distribution of Key Variables (Synthetic Panel)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "fig1_variable_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print("  Saved → results/figures/fig1_variable_distributions.png")

    # ------------------------------------------------------------------ #
    # Figure 2 – Time series of mean sigma_bt (deposit volatility)
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(11, 4))
    sigma_ts = df.groupby("quarter_int")["sigma_bt"].mean()
    quarter_labels = df.groupby("quarter_int")["quarter"].first().astype(str)
    ax.plot(sigma_ts.index, sigma_ts.values, color=palette[1], lw=1.5)
    ax.fill_between(sigma_ts.index, sigma_ts.values, alpha=0.25, color=palette[1])

    # Shade crisis periods
    crisis = [
        (df[df["GreatRecession"] == 1]["quarter_int"].min(),
         df[df["GreatRecession"] == 1]["quarter_int"].max(), "Great Recession", "salmon"),
        (df[df["COVID"] == 1]["quarter_int"].min(),
         df[df["COVID"] == 1]["quarter_int"].max(), "COVID", "lightblue"),
        (df[df["PostSVB_v1"] == 1]["quarter_int"].min(),
         df[df["PostSVB_v1"] == 1]["quarter_int"].max(), "Post-SVB", "lightyellow"),
    ]
    for lo, hi, lbl, clr in crisis:
        if pd.notna(lo) and pd.notna(hi):
            ax.axvspan(lo, hi, alpha=0.35, color=clr, label=lbl)

    ax.set_xlabel("Quarter", fontsize=9)
    ax.set_ylabel("Mean σ_bt", fontsize=9)
    ax.set_title("Figure 2 – Cross-Sectional Mean of Deposit Volatility (σ_bt)", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "fig2_sigma_timeseries.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print("  Saved → results/figures/fig2_sigma_timeseries.png")

    # ------------------------------------------------------------------ #
    # Figure 3 – Coefficient plot: main sigma and sigma×proxy across specs
    # ------------------------------------------------------------------ #
    spec_labels = [
        "Retail\nshare",
        "Uninsured\nshare",
        "LA_reg",
        "LA_equal",
    ]
    fits_for_plot = [
        reg_results["t2_retail"],
        reg_results["t2_unins"],
        reg_results["t2_la_reg"],
        reg_results["t2_la_equal"],
    ]
    coef_sigma      = []
    ci_sigma        = []
    coef_interact   = []
    ci_interact     = []

    for fit in fits_for_plot:
        coefs = fit.coef()
        cis   = fit.confint()
        sigma_coef = float(coefs.get("sigma_bt", np.nan))
        coef_sigma.append(sigma_coef)
        ci_sigma.append((
            sigma_coef - float(cis.loc["sigma_bt", "2.5%"])  if "sigma_bt" in cis.index else 0,
            float(cis.loc["sigma_bt", "97.5%"]) - sigma_coef if "sigma_bt" in cis.index else 0,
        ))
        # Pick the interaction coefficient (second coef in model)
        int_vars = [v for v in coefs.index if ":" in v]
        if int_vars:
            iv = int_vars[0]
            ic = float(coefs[iv])
            coef_interact.append(ic)
            ci_interact.append((
                ic - float(cis.loc[iv, "2.5%"]),
                float(cis.loc[iv, "97.5%"]) - ic,
            ))
        else:
            coef_interact.append(np.nan)
            ci_interact.append((0, 0))

    x = np.arange(len(spec_labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax, coefs_list, cis_list, title in [
        (axes[0], coef_sigma,    ci_sigma,    "β₁: σ_bt coefficient"),
        (axes[1], coef_interact, ci_interact, "β₂: σ_bt × proxy coefficient"),
    ]:
        errs = np.array([[c[0] for c in cis_list], [c[1] for c in cis_list]])
        ax.bar(x, coefs_list, color=palette[2], alpha=0.75, width=0.5, zorder=2)
        ax.errorbar(x, coefs_list, yerr=errs, fmt="none", color="black", capsize=5, lw=1.5, zorder=3)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(spec_labels, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Coefficient estimate", fontsize=9)
        ax.grid(axis="y", alpha=0.4)

    fig.suptitle("Figure 3 – Coefficient Plot: Baseline Regression Specifications", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "fig3_coefficient_plot.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print("  Saved → results/figures/fig3_coefficient_plot.png")

    # ------------------------------------------------------------------ #
    # Figure 4 – Scatter: sigma_bt vs delta_cr coloured by retail_share
    # ------------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(8, 5))
    sample = df.dropna(subset=["sigma_bt", "delta_cr", "retail_share"]).sample(
        min(4000, len(df)), random_state=42
    )
    sc = ax.scatter(
        sample["sigma_bt"], sample["delta_cr"],
        c=sample["retail_share"], cmap="RdYlGn",
        alpha=0.35, s=8, linewidths=0,
    )
    plt.colorbar(sc, ax=ax, label="Retail Share")
    ax.set_xlabel("σ_bt (Deposit Volatility)", fontsize=9)
    ax.set_ylabel("Δ Cash/Asset Ratio", fontsize=9)
    ax.set_title("Figure 4 – σ_bt vs Δ Cash Ratio (colour = Retail Share)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, "fig4_scatter_sigma_deltacr.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print("  Saved → results/figures/fig4_scatter_sigma_deltacr.png")


# ===========================================================================
# Step 7 – Replication memo
# ===========================================================================

def step7_memo(
    t1_full: pd.DataFrame,
    weights: dict,
    verbose: bool = True,
) -> None:
    """Write the replication memo to docs/replication_memo.md."""
    if verbose:
        print("\nSTEP 7 – Replication memo …")

    gaps = [
        "FFIEC Call Report data are proprietary and cannot be downloaded "
        "automatically.  All statistics are reproduced from a calibrated "
        "synthetic generator.",
        "The synthetic panel uses a simplified AR(1) deposit-growth DGP; "
        "real data exhibit more complex seasonality and cross-sectional "
        "dependence.",
        "Regulatory reporting changes over 2001–2024 (e.g., FDIC insurance "
        "limit increase from $100 K to $250 K in 2008) are not modelled "
        "explicitly.",
        "Post-SVB period indicators (2023Q2+) cover only the end of the "
        "synthetic sample window and may have fewer observations than the "
        "paper's reported figures.",
        f"Estimated composite weights [{weights}] differ from the paper's "
        "targets (0.169, 0.537, 0.294) because the synthetic DGP only "
        "approximates the true cross-sectional correlation structure.",
        "Singleton fixed effects are dropped by pyfixest; the paper may "
        "use a different singleton-removal rule.",
    ]

    memo_path = os.path.join(DOCS_DIR, "replication_memo.md")
    create_replication_memo(
        gaps=gaps,
        output_path=memo_path,
        table1_actual=t1_full,
        table1_target=PAPER_TARGETS,
    )
    if verbose:
        print(f"  Saved → docs/replication_memo.md")


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    print("\n" + "=" * 70)
    print("  EXP 1 – FFIEC BANK PANEL REPLICATION")
    print("=" * 70)

    # 1 – Generate raw panel
    df_raw = step1_generate()

    # 2 – Panel construction (total_deposits, delta_cr, sigma_bt, winsorise)
    df_panel = step2_panel(df_raw)

    # 3 – Variable construction (shares, z-scores, indicators)
    df = step3_variables(df_panel)

    # 4 – Table 1 diagnostics
    t1_full = step4_diagnostics(df_raw, df)

    # 5 – Regressions (Tables 2–6)
    reg_results = step5_regressions(df)

    # 6 – Figures
    step6_figures(df, reg_results)

    # 7 – Replication memo
    step7_memo(t1_full, reg_results["weights"])

    # -------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Final analysis sample : {len(df):,} bank-quarter observations")
    print(f"  Unique banks          : {df['bank_id'].nunique()}")
    print(f"  Small-bank obs        : {int(df['small_bank'].sum())} "
          f"({df['small_bank'].mean():.3f} of sample)")
    print(f"  σ_bt mean             : {df['sigma_bt'].mean():.4f}")
    print(f"  Retail share mean     : {df['retail_share'].mean():.4f}")
    print(f"  Uninsured share mean  : {df['uninsured_share'].mean():.4f}")
    print(f"\n  Tables saved to       : results/tables/")
    print(f"  Figures saved to      : results/figures/")
    print(f"  Memo saved to         : docs/replication_memo.md")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
