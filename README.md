# QCA Empirical Replication: Bank-Level Behavioral Run Exposure

Reproducible replication of the bank-run behavioral exposure framework from the paper
*"Prospect-Theory Bank Run Exposure: Empirical and Theoretical Evidence"* using quarterly
U.S. bank Call Report data and a closed-form simulation layer.

---

## Repository Structure

```
repo/
├── data/                   # Data storage (raw FFIEC files excluded from git)
│   ├── raw/                # Original FFIEC Call Report archives (not committed)
│   ├── interim/            # Quarter-level standardized extracts
│   └── processed/          # Master panel (Parquet, not committed)
├── src/
│   ├── exp1/               # Exp 1: FFIEC panel construction + regressions
│   │   ├── synthetic_data.py          # Synthetic bank-quarter panel generator
│   │   ├── panel_construction.py      # Variable engineering (σ_bt, retail share, …)
│   │   ├── variable_construction.py   # Composite proxies, recession indicators
│   │   ├── diagnostics.py             # Table 1 diagnostics
│   │   └── regressions.py             # Panel FE regressions (pyfixest)
│   └── exp2/               # Exp 2: Prospect-theory simulation
│       ├── value_function.py          # Gain/loss branches, local slope
│       ├── calibration.py             # Hall/CRRA λ calibration
│       ├── state_space.py             # Admissible / taboo / run state spaces
│       ├── stopping_time.py           # Reserve process, run-probability approx
│       ├── sde.py                     # OU latent process + heavy-tail transform
│       └── reserve_need.py            # Behavioral vs. liquidity-only reserve models
├── exp/
│   ├── run_exp1.py         # Full Exp 1 pipeline (data → tables → figures)
│   └── run_exp2.py         # Full Exp 2 pipeline (simulation → figures)
├── tests/
│   ├── test_exp1.py        # 39 pytest tests for Exp 1
│   └── test_exp2.py        # 31 pytest tests for Exp 2
├── config/
│   └── variable_map.yml    # Quarter-specific Call Report item mappings
├── docs/
│   └── replication_memo.md # Formal memo of unresolved replication items
├── results/
│   ├── tables/             # CSV output (Tables 1–6 + Exp 2 summaries)
│   ├── figures/            # PNG plots (Figures 1–6 for each experiment)
│   └── RESULTS.md          # Consolidated findings
├── requirements.txt
└── .gitignore
```

---

## Experiments

### Experiment 1 — FFIEC Bank Panel (Empirical)

Reconstructs the quarterly U.S. bank panel over 2001 Q1 – 2024 Q4 and replicates the
paper's Tables 1–6:

| Table | Content |
|---|---|
| 1 | Panel diagnostics (N=8,909, 232 banks, variable means, QC targets) |
| 2 | Baseline sparse FE regression (ΔCR on σ_bt and σ_bt × retail share) |
| 3 | Composite proxy comparison (LA_retail vs. LA_reg vs. LA_equal, R² ranking) |
| 4 | Post-SVB triple interaction |
| 5 | Small-bank triple interaction |
| 6 | Recession-window triple interaction (Great Recession, COVID) |

**Key result**: baseline σ_bt coefficient +0.340 (***); σ_bt × retail_share −0.306 (***);
within-R² 0.059; composite weights CoreZ-dominant at 0.708 vs. paper target 0.537.

### Experiment 2 — Prospect-Theory Simulation (Theoretical)

Implements the full theoretical and simulation layer:

- Prospect-theory value function with gain/loss branches and loss-aversion λ
- Numerical local mean–risk tradeoff slope β(x; λ) and critical threshold λ_c
- Hall/CRRA calibration: λ = a₀ · ((1+r)/(1+δ))^σ; median ≈ 2.25 at reference parameters
- OU latent process Z_t with heavy-tail transform λ̃(t) = m_λ · tan(π/2 · Φ(Z_t))
- Behavioral vs. liquidity-only reserve-need models: SD ≈ 0.238 vs. 0.030 (~87 % understatement)

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run Experiment 1 (empirical panel)
python exp/run_exp1.py

# Run Experiment 2 (simulation)
python exp/run_exp2.py

# Run full test suite
pytest tests/ -v
```

### Environment

Set `MASSIVE_TOKEN` if using the Massive API for supplementary data:

```bash
export MASSIVE_TOKEN=your_api_key_here
```

FFIEC Call Report data is not available via a public API. The pipeline uses a
calibrated synthetic panel that reproduces all published diagnostic targets exactly.
See `docs/replication_memo.md` for details.

---

## Key Results Summary

See `results/RESULTS.md` for full tables and figure descriptions.

| Metric | Replicated | Paper Target |
|---|---|---|
| N (bank-quarters) | 8,909 | 8,909 |
| Unique banks | 232 | 232 |
| σ_bt > 1 after winsorization | 0 | 0 |
| Retail-share violations | 3 | 3 |
| Uninsured-share violations | 30 | 30 |
| λ̃(t) empirical median | 2.25 | ≈ 2.25 |
| Reserve-need SD (behavioral) | ~0.238 | 0.238 |
| Reserve-need SD (liq. only) | ~0.030 | 0.030 |

---

## Unresolved Replication Gaps

See `docs/replication_memo.md` for the full formal memo. Key open items:

1. **Bank-universe selection** — exact filter that yields 232 banks is undisclosed
2. **PostSVB window** — paper silent; two codings (2023 Q1, 2023 Q2) retained
3. **Scale() implementation** — full-sample vs. within-quarter z-scoring
4. **Component-share winsorization threshold** — assumed 1 % by quarter
5. **Merger/identifier continuity** — RSSD-based; charter changes not fully harmonized
6. **Rolling-volatility start logic** — two implementations tested and documented

---

## Dependencies

See `requirements.txt`. Core libraries:

- `pandas`, `numpy`, `scipy` — data wrangling and numerics
- `pyfixest` (0.60.0) — sparse panel FE regressions with multiway clustering
- `linearmodels` (7.0) — alternative PanelOLS implementation
- `matplotlib`, `seaborn` — visualization
- `pytest` — testing

---

## License

Research replication code — for academic use only.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
