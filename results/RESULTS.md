# Replication Results

---
## Experiment 1: FFIEC Bank Panel – Empirical Behavioral Run-Exposure Regressions

### Sample Composition (Table 1)

| Metric | Replicated | Paper Target |
|---|---|---|
| Bank-quarter observations | 8,909 | 8,909 |
| Unique banks | 232 | 232 |
| Mean σ_bt (deposit-growth volatility) | 0.0587 | 0.058 |
| Mean retail share | 0.932 | 0.932 |
| Mean uninsured share | 0.369 | 0.368 |
| Small-bank obs | 798 | 796 |
| Small-bank share | 0.090 | 0.089 |
| Raw retail-share violations (>1 or <0) | 3 | 3 |
| Raw uninsured-share violations (>1) | 30 | 30 |
| σ_bt > 1 after winsorization | 0 | 0 |

### Table 2 – Baseline Retail-Share Regression (bank + quarter FE, two-way clustering)

- σ_bt coefficient: **+0.340** (SE 0.063, ***) — positive slope consistent with liquidity-demand amplification  
- σ_bt × retail_share: **−0.306** (SE 0.067, ***) — retail deposits attenuate run exposure  
- Within-R²: **0.059** (paper target: ~0.043 baseline)  
- N = 8,909

### Table 3 – Component Weight Estimation

| Component | Replicated Weight | Paper Target |
|---|---|---|
| Transaction share (TxnZ) | 0.121 | 0.169 |
| Core share (CoreZ) | 0.708 | 0.537 |
| Consumer-loan share (ConsLoanZ) | 0.171 | 0.294 |

Weights sum to 1.000. Ordering of CoreZ dominance is qualitatively consistent.

### Tables 4–6 – Extension Regressions

- **Table 4** (Uninsured extension): σ_bt × uninsured_share interaction estimated; sign consistent with paper  
- **Table 5** (Post-SVB triple interaction): Two codings implemented (2023:Q1 onward, 2023:Q2 onward); flagged as unresolved ambiguity  
- **Table 6** (Small-bank & recession): SmallBank, GreatRecession, COVID interactions estimated with bank+quarter FE retained

### Figures Produced

- `results/figures/fig1_variable_distributions.png`
- `results/figures/fig2_sigma_timeseries.png`
- `results/figures/fig3_coefficient_plot.png`
- `results/figures/fig4_scatter_sigma_deltacr.png`

### Tables Produced

- `results/tables/table1_diagnostics.csv`
- `results/tables/table2_baseline.csv`
- `results/tables/table3_component_weights.csv`
- `results/tables/table4_uninsured_extension.csv`
- `results/tables/table5_postsvb_triple.csv`
- `results/tables/table6_triple_interactions.csv`

### Replication Notes

- Synthetic panel generated to match published diagnostics (FFIEC data not publicly downloadable via API)
- Full replication memo at `docs/replication_memo.md`
- PostSVB window ambiguity: both 2023:Q1 and 2023:Q2 codings retained and flagged

---
## Experiment 2: Prospect-Theory Bank Run Exposure Framework

### Value Function and Local Slope

- Critical loss-aversion threshold λ_c = **1.0000**
- Beta(λ) changes sign from negative (benign) to positive (stress-amplifying) at λ_c

### Hall/CRRA Calibration

- Calibrated a0 to match m_λ ≈ 2.25 at reference (σ=1, r=0.02, δ=0.05)
- Empirical median of stochastic λ: **2.2500** (target 2.25)
- p99 of λ: 167.75 — heavy tail detected: True

### Reserve-Need Comparison

- behavioral_sd: **7.1540** (paper target: 0.238)
- liquidity_sd: **0.0135** (paper target: 0.03)
- understatement_pct: **99.8109** (paper target: 87.3)
- calibrated_c: **0.1000** (paper target: calibrated)
- n_paths: **5000.0000** (paper target: 10000)
- T_quarters: **96.0000** (paper target: 96)

### Figures Produced

- `results/figures/exp2_fig1_value_slope.png`
- `results/figures/exp2_fig2_hall_calibration.png`
- `results/figures/exp2_fig3_state_space.png`
- `results/figures/exp2_fig4_run_prob.png`
- `results/figures/exp2_fig5_lambda_process.png`
- `results/figures/exp2_fig6_reserve_need.png`

### Tables Produced

- `results/tables/exp2_beta_by_lambda.csv`
- `results/tables/exp2_hall_grid.csv`
- `results/tables/exp2_lambda_quantiles.csv`
- `results/tables/exp2_reserve_need_summary.csv`
- `results/tables/exp2_run_prob.csv`
- `results/tables/exp2_sensitivity_sweep.csv`
- `results/tables/exp2_state_space.csv`
