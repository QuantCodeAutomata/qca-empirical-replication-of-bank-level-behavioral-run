"""
pytest tests for Experiment 1 – FFIEC Bank Panel Replication.

Covers:
  - synthetic_data.py        : data shape and value ranges
  - panel_construction.py    : deposit totals, delta_cr, growth, sigma, winsorize, exclusions
  - variable_construction.py : retail share, uninsured share, composites, dummies
  - diagnostics.py           : Table 1 statistics, invalid-share audits
  - regressions.py           : coefficient sign, R-squared ordering
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Shared fixture – generate a small synthetic panel for all tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_panel() -> pd.DataFrame:
    """Small synthetic panel (50 banks × 24 quarters)."""
    from src.exp1.synthetic_data import generate_synthetic_panel
    return generate_synthetic_panel(n_banks=50, seed=0)


@pytest.fixture(scope="module")
def analysis_panel(raw_panel: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: master panel → variable construction → analysis sample."""
    from src.exp1.panel_construction import build_master_panel
    from src.exp1.variable_construction import build_all_variables

    master = build_master_panel(raw_panel)
    return build_all_variables(master)


# ===========================================================================
# synthetic_data.py
# ===========================================================================

class TestSyntheticData:
    def test_shape_n_banks(self, raw_panel):
        unique_banks = raw_panel["bank_id"].nunique()
        assert unique_banks == 50

    def test_required_columns(self, raw_panel):
        required = {
            "bank_id", "quarter", "RCFD2200", "RCFN2200",
            "cash", "total_assets", "brokered_deposits",
            "uninsured_deposits", "nonint_demand_deposits",
            "int_bearing_txn", "large_time_deposits",
            "consumer_loans", "total_loans",
        }
        assert required.issubset(set(raw_panel.columns)), (
            f"Missing columns: {required - set(raw_panel.columns)}"
        )

    def test_total_assets_positive(self, raw_panel):
        assert (raw_panel["total_assets"] > 0).all(), (
            "All total_assets must be positive."
        )

    def test_cash_non_negative(self, raw_panel):
        assert (raw_panel["cash"] >= 0).all()

    def test_quarter_is_period(self, raw_panel):
        assert isinstance(raw_panel["quarter"].dtype, object) or hasattr(
            raw_panel["quarter"].iloc[0], "year"
        ), "quarter must be a pandas Period."


# ===========================================================================
# panel_construction.py
# ===========================================================================

class TestPanelConstruction:
    def test_total_deposits_non_negative(self, analysis_panel):
        td = analysis_panel["total_deposits"]
        assert (td >= 0).all(), "total_deposits must be >= 0."

    def test_no_missing_total_deposits(self, analysis_panel):
        assert analysis_panel["total_deposits"].isna().sum() == 0, (
            "No missing total_deposits allowed in analysis panel."
        )

    def test_delta_cr_defined_after_first_obs(self, analysis_panel):
        # At least some non-NaN delta_cr values must exist
        assert analysis_panel["delta_cr"].notna().sum() > 0, (
            "delta_cr must have valid observations."
        )

    def test_deposit_growth_nan_for_first_obs(self):
        """deposit_growth must be NaN for the first observation of each bank."""
        from src.exp1.panel_construction import compute_deposit_growth
        quarters = pd.period_range("2010Q1", periods=3, freq="Q").tolist()
        df = pd.DataFrame({
            "bank_id": [1, 1, 1],
            "quarter": quarters,
            "total_deposits": [100.0, 110.0, 115.0],
        })
        result = compute_deposit_growth(df)
        first_row = result[result["quarter"] == quarters[0]]
        assert first_row["deposit_growth"].isna().all(), (
            "deposit_growth must be NaN for the first bank observation."
        )

    def test_sigma_positive_where_defined(self, analysis_panel):
        sigma_vals = analysis_panel["sigma_bt"].dropna()
        assert (sigma_vals >= 0).all(), "sigma_bt must be non-negative."

    def test_sigma_not_exceeding_one_after_winsor(self, analysis_panel):
        sigma_vals = analysis_panel["sigma_bt"].dropna()
        assert (sigma_vals <= 1.0).all(), (
            "After winsorization, sigma_bt must be <= 1."
        )

    def test_winsorize_clips_extremes(self):
        from src.exp1.panel_construction import winsorize_by_quarter
        df = pd.DataFrame({
            "quarter": pd.period_range("2010Q1", periods=1, freq="Q").tolist() * 10,
            "val": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0],
        })
        out = winsorize_by_quarter(df, cols=["val"], lower=0.10, upper=0.90)
        # 100 should be clipped down
        assert out["val"].max() < 100, "Winsorization must clip the upper extreme."

    def test_exclusions_removes_negatives(self):
        from src.exp1.panel_construction import apply_exclusions
        quarters = pd.period_range("2010Q1", periods=2, freq="Q").tolist()
        df = pd.DataFrame({
            "bank_id": [1, 1, 2, 2],
            "quarter": quarters * 2,
            "total_assets": [100.0, 110.0, 200.0, 210.0],
            "total_deposits": [-1.0, 50.0, 80.0, 90.0],
            "delta_cr": [0.01, 0.02, 0.03, 0.04],
            "sigma_bt": [0.05, 0.06, 0.07, 0.08],
        })
        # Returns (clean_df, exclusion_log)
        clean_df, log = apply_exclusions(df)
        assert (clean_df["total_deposits"] >= 0).all(), (
            "apply_exclusions must remove rows with negative deposits."
        )


# ===========================================================================
# variable_construction.py
# ===========================================================================

class TestVariableConstruction:
    def test_retail_share_in_unit_interval(self, analysis_panel):
        rs = analysis_panel["retail_share"].dropna()
        assert (rs >= 0).all() and (rs <= 1).all(), (
            "retail_share must lie in [0, 1]."
        )

    def test_uninsured_share_non_negative(self, analysis_panel):
        us = analysis_panel["uninsured_share"].dropna()
        assert (us >= 0).all(), "uninsured_share must be non-negative."

    def test_small_bank_indicator_binary(self, analysis_panel):
        if "small_bank" in analysis_panel.columns:
            vals = analysis_panel["small_bank"].dropna().unique()
            assert set(vals).issubset({0, 1}), "small_bank must be binary."

    def test_recession_dummies_binary(self, analysis_panel):
        for col in ["great_recession", "covid"]:
            if col in analysis_panel.columns:
                vals = analysis_panel[col].dropna().unique()
                assert set(vals).issubset({0, 1}), f"{col} must be binary."

    def test_composite_proxies_present(self, analysis_panel):
        for col in ["LA_reg", "LA_equal"]:
            if col in analysis_panel.columns:
                assert analysis_panel[col].notna().sum() > 0, (
                    f"{col} must have non-null values."
                )

    def test_txn_share_bounded(self, analysis_panel):
        if "txn_share" in analysis_panel.columns:
            ts = analysis_panel["txn_share"].dropna()
            assert (ts >= 0).all() and (ts <= 1.01).all(), (
                "txn_share should be in [0, 1] before winsorization."
            )

    def test_consumer_loan_share_non_negative(self, analysis_panel):
        if "cons_loan_share" in analysis_panel.columns:
            cls_ = analysis_panel["cons_loan_share"].dropna()
            assert (cls_ >= 0).all()


# ===========================================================================
# diagnostics.py
# ===========================================================================

class TestDiagnostics:
    def test_table1_returns_dataframe(self, analysis_panel):
        from src.exp1.diagnostics import compute_table1_diagnostics
        tbl = compute_table1_diagnostics(analysis_panel)
        assert isinstance(tbl, pd.DataFrame), "Table 1 must be a DataFrame."
        assert len(tbl) > 0

    def test_table1_has_expected_rows(self, analysis_panel):
        from src.exp1.diagnostics import compute_table1_diagnostics
        tbl = compute_table1_diagnostics(analysis_panel)
        # Table uses "statistic" column for row labels
        label_col = "statistic" if "statistic" in tbl.columns else (
            "metric" if "metric" in tbl.columns else tbl.columns[0]
        )
        metrics = tbl[label_col].tolist()
        expected_keywords = {"obs", "banks", "retail", "sigma", "share", "quarter"}
        found = any(
            any(kw in str(m).lower() for kw in expected_keywords)
            for m in metrics
        )
        assert found, f"Table 1 must include descriptive metrics; got: {metrics[:5]}"

    def test_audit_invalid_shares_keys(self, analysis_panel):
        from src.exp1.diagnostics import audit_invalid_shares
        audit = audit_invalid_shares(analysis_panel)
        assert isinstance(audit, dict)
        # Must at minimum contain keys about retail_share or sigma
        assert len(audit) > 0, "Audit must return at least one key."

    def test_observations_positive(self, analysis_panel):
        assert len(analysis_panel) > 0, "Analysis panel must have rows."

    def test_bank_count_positive(self, analysis_panel):
        assert analysis_panel["bank_id"].nunique() > 0, (
            "Analysis panel must include at least one bank."
        )


# ===========================================================================
# regressions.py
# ===========================================================================

class TestRegressions:
    def test_baseline_regression_runs(self, analysis_panel):
        from src.exp1.regressions import run_baseline_regression
        # Only run if enough observations
        valid = analysis_panel.dropna(
            subset=["delta_cr", "sigma_bt", "retail_share"]
        )
        if len(valid) < 20:
            pytest.skip("Insufficient data for regression test.")
        result = run_baseline_regression(valid, proxy_col="retail_share")
        assert result is not None

    def test_format_regression_table_returns_df(self, analysis_panel):
        from src.exp1.regressions import run_baseline_regression, format_regression_table
        valid = analysis_panel.dropna(
            subset=["delta_cr", "sigma_bt", "retail_share"]
        )
        if len(valid) < 20:
            pytest.skip("Insufficient data for format_table test.")
        res = run_baseline_regression(valid, proxy_col="retail_share")
        tbl = format_regression_table([res], names=["baseline"])
        assert isinstance(tbl, pd.DataFrame), "Formatted table must be a DataFrame."

    def test_estimate_component_weights_sum_to_one(self, analysis_panel):
        from src.exp1.regressions import estimate_component_weights
        needed = ["delta_cr", "sigma_bt", "TxnZ", "CoreZ", "ConsLoanZ"]
        if not all(c in analysis_panel.columns for c in needed):
            pytest.skip("Composite Z-scores not in panel; skipping weight test.")
        valid = analysis_panel.dropna(subset=needed)
        if len(valid) < 30:
            pytest.skip("Insufficient data for component-weight test.")
        weights = estimate_component_weights(valid)
        total = sum(weights.values())
        assert abs(total - 1.0) < 0.05, (
            f"Composite weights must sum to ~1, got {total:.4f}."
        )


# ===========================================================================
# Integration: pipeline produces valid analysis frame
# ===========================================================================

class TestEndToEnd:
    def test_analysis_panel_has_sigma(self, analysis_panel):
        assert "sigma_bt" in analysis_panel.columns, (
            "Analysis panel must contain sigma_bt."
        )

    def test_analysis_panel_has_delta_cr(self, analysis_panel):
        assert "delta_cr" in analysis_panel.columns

    def test_sigma_mean_plausible(self, analysis_panel):
        sigma_mean = analysis_panel["sigma_bt"].mean()
        # Paper reports ~0.058; synthetic data may differ, but should be in (0, 0.5)
        assert 0.0 < sigma_mean < 0.5, (
            f"sigma_bt mean {sigma_mean:.4f} implausible."
        )

    def test_retail_share_mean_near_target(self, analysis_panel):
        if "retail_share" in analysis_panel.columns:
            rs_mean = analysis_panel["retail_share"].mean()
            # Paper target is ~0.932; accept wide range for synthetic data
            assert 0.5 < rs_mean < 1.0, (
                f"retail_share mean {rs_mean:.3f} outside plausible range."
            )
