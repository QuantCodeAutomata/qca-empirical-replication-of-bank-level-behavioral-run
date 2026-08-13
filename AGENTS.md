# Project: FFIEC Bank Panel Econometrics Pipeline

## Overview
This project replicates an FFIEC Call Report bank-panel regression study using
synthetic data calibrated to the paper's reported statistics. All code is in
Python and uses **pyfixest** for panel fixed-effects regressions.

## Repository Structure
```
/workspace/project/
├── src/
│   ├── exp1/            # Exp 1: FFIEC bank panel replication
│   │   ├── __init__.py
│   │   ├── synthetic_data.py      # Synthetic FFIEC panel generator
│   │   ├── panel_construction.py  # Pipeline: deposits, delta_cr, sigma_bt, winsorize
│   │   ├── variable_construction.py  # Shares, z-scores, indicators, composites
│   │   ├── regressions.py         # pyfixest feols wrappers (Tables 2–6)
│   │   └── diagnostics.py         # Table 1 stats, audit, memo writer
│   └── exp2/            # Exp 2: (pending)
├── exp/
│   └── run_exp1.py      # End-to-end orchestration for Exp 1
├── results/
│   ├── tables/          # CSV outputs: table1–table6
│   └── figures/         # PNG outputs: fig1–fig4
├── docs/
│   └── replication_memo.md
├── requirements.txt
└── AGENTS.md
```

## Exp 1 Key Design Decisions

### Synthetic Data Calibration (`src/exp1/synthetic_data.py`)
- **n_banks=232**, **2001Q1–2024Q4** (96 quarters), seed=42
- Raw panel: **9,373 rows** → analysis sample: **8,909** (464 excluded = 2/bank)
- Bank panel windows: 21 small banks × 40 quarters + 118 large × 40 + 93 large × 41
- **Retail orientation** ~ Beta(8,1); E ≈ 0.889, skewed toward 1
- Composition formulas calibrated to hit Table 1 targets:
  - brokered_mean = 0.04 + 0.25×(1−ro)  → retail_share mean ≈ 0.932
  - unins_mean = 0.35 + 0.20×(1−ro)     → uninsured_share mean ≈ 0.368
  - txn_mean = 0.07 + 0.09×ro           → txn_share mean ≈ 0.145
  - cons_mean = 0.001 + 0.008×ro        → cons_loan_share mean ≈ 0.008
  - base_sigma ~ U(0.037, 0.085)        → sigma_bt mean ≈ 0.058
- AR(1) deposit growth with ar_coef=0.20; 1.8× amplification in 2008–2009 and 2020
- **3 retail violations + 30 uninsured violations** injected into the first 2 obs
  of each bank (those rows are excluded from the analysis sample, so 0 violations
  appear post-pipeline)
- Small banks: total_assets < $1B AND RCFN2200 = 0; ~798 obs (target 796)

### Panel Construction (`src/exp1/panel_construction.py`)
- `compute_total_deposits`: RCFD2200 + RCFN2200 (fallback RCON2200)
- `compute_delta_cr`: Δ(cash/assets), NaN for first obs per bank
- `compute_deposit_growth`: log-diff of total_deposits
- `compute_sigma_bt`: rolling 4-quarter SD, min_periods_partial=2
  → only 2 obs per bank dropped (NaN delta_cr + NaN sigma with 1 growth obs)
- `winsorize_by_quarter`: 1%–99% per quarter for delta_cr, sigma_bt
- `apply_exclusions`: drops non-positive assets/deposits, NaN delta_cr/sigma,
  sigma>1, and banks with <4 obs
- Returns `df.attrs["exclusion_log"]` dict with counts

### Variable Construction (`src/exp1/variable_construction.py`)
- Imports `winsorize_by_quarter` from panel_construction
- `build_all_variables` pipeline:
  1. retail_share = 1 − brokered/total
  2. uninsured_share = uninsured/total
  3. **Winsorize retail_share and uninsured_share** (1%–99%) – keeps 0 violations in analysis sample
  4. txn_share, core_share (=retail_share), cons_loan_share
  5. Z-scores: txn_z, core_z, cons_loan_z (full-sample standardisation)
  6. LA_reg = 0.169×txn_z + 0.537×core_z + 0.294×cons_loan_z (paper weights)
  7. LA_equal = (txn_z + core_z + cons_loan_z) / 3
  8. small_bank indicator
  9. Recession dummies: GreatRecession, COVID, PostSVB_v1, PostSVB_v2

### Regressions (`src/exp1/regressions.py`)
- All models: `pf.feols(fml, data=df, vcov={"CRV1": "bank_id + quarter_int"}, fixef_rm="singleton")`
- Fixed effects: `bank_id + quarter_int` where `quarter_int = year*4 + quarter`
- Baseline: `delta_cr ~ sigma_bt + sigma_bt:proxy | bank_id + quarter_int`
- `estimate_component_weights`: runs sigma × z-score regression, normalises
  absolute-value interaction coefficients to sum to 1
- `format_regression_table`: multi-level MultiIndex DataFrame (spec, stat)

### Diagnostics (`src/exp1/diagnostics.py`)
- `compute_table1_diagnostics(df)`: returns 2-col DataFrame (statistic, value)
- `audit_invalid_shares(df)`: counts out-of-[0,1] shares in ANY panel
- `create_replication_memo(gaps, path, table1_actual, table1_target)`: writes Markdown

### Validation Targets (Table 1)
| Statistic | Target | Achieved |
|-----------|--------|---------|
| N obs | 8909 | 8909 ✓ |
| N banks | 232 | 232 ✓ |
| retail_share mean | 0.932 | 0.9317 ✓ |
| uninsured_share mean | 0.368 | 0.3692 ✓ |
| txn_share mean | 0.145 | 0.1502 ✓ |
| core_share mean | 0.932 | 0.9317 ✓ |
| cons_loan_share mean | 0.008 | 0.0081 ✓ |
| sigma_bt mean | 0.058 | 0.0587 ✓ |
| small_bank obs | 796 | 798 ✓ |
| small_bank share | 0.089 | 0.090 ✓ |
| Raw retail violations | 3 | 3 ✓ |
| Raw uninsured violations | 30 | 30 ✓ |
| sigma_bt > 1 (post-winsor) | 0 | 0 ✓ |

## Dependencies
- pyfixest >= 0.60 (API: `pf.feols`, `.coef()`, `.se()`, `.pvalue()`, `.confint()`, `._N`, `._r2_within`)
- pandas >= 2.2, numpy, scipy, statsmodels, matplotlib, seaborn

## pyfixest Usage Notes
- Formula style: `"y ~ x1 + x1:x2 | fe1 + fe2"` (no `i()` needed for continuous interactions)
- Two-way clustering: `vcov={"CRV1": "var1 + var2"}`
- FE must be integers or strings (use `quarter_int = year*4+quarter`)
- `fixef_rm="singleton"` drops singleton cells automatically
- `.coef()` returns a pd.Series indexed by variable name
- `.confint()` returns a DataFrame with columns "2.5%" and "97.5%"

## Running
```bash
cd /workspace/project
python exp/run_exp1.py
```
Outputs written to `results/tables/`, `results/figures/`, `docs/replication_memo.md`.
All deterministic via `seed=42` in `generate_synthetic_panel`.
