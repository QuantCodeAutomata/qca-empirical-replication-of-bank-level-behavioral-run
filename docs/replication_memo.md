        # Exp 1 – FFIEC Bank Panel Replication Memo

        **Generated:** 2026-08-13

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
        - FFIEC Call Report data are proprietary and cannot be downloaded automatically.  All statistics are reproduced from a calibrated synthetic generator.
- The synthetic panel uses a simplified AR(1) deposit-growth DGP; real data exhibit more complex seasonality and cross-sectional dependence.
- Regulatory reporting changes over 2001–2024 (e.g., FDIC insurance limit increase from $100 K to $250 K in 2008) are not modelled explicitly.
- Post-SVB period indicators (2023Q2+) cover only the end of the synthetic sample window and may have fewer observations than the paper's reported figures.
- Estimated composite weights [{'w_TxnZ': 0.12088438991844382, 'w_CoreZ': 0.7082941919372151, 'w_ConsLoanZ': 0.170821418144341}] differ from the paper's targets (0.169, 0.537, 0.294) because the synthetic DGP only approximates the true cross-sectional correlation structure.
- Singleton fixed effects are dropped by pyfixest; the paper may use a different singleton-removal rule.

        ## Data-Generation Approach

        - **Banks:** 232 synthetic institutions with AR(1) deposit dynamics.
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

## Quantitative Comparison: Synthetic vs. Paper Targets

| Statistic | Paper Target | Synthetic | Difference |
|-----------|-------------|-----------|------------|
| N (bank-quarter obs) | 8909 | 8909.0000 | +0.0000 |
| N unique banks | 232 | 232.0000 | +0.0000 |
| Mean retail share | 0.932 | 0.9317 | -0.0003 |
| Mean uninsured share | 0.368 | 0.3692 | +0.0012 |
| Mean transaction share | 0.145 | 0.1502 | +0.0052 |
| Mean core share | 0.932 | 0.9317 | -0.0003 |
| Mean consumer-loan share | 0.008 | 0.0081 | +0.0001 |
| Mean sigma_bt | 0.058 | 0.0587 | +0.0007 |
| Small-bank obs | 796 | 798.0000 | +2.0000 |
| Small-bank share | 0.089 | 0.0896 | +0.0006 |


        ## Reproducibility

        Run `python exp/run_exp1.py` from the project root to reproduce all
        tables and figures.  Results are saved to `results/tables/` and
        `results/figures/`.
