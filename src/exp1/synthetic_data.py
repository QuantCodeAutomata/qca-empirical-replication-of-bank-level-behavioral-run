"""
Synthetic FFIEC Call Report panel data generator.

Produces a bank-quarter panel whose aggregate statistics closely match the
paper's reported summary measures so that all downstream pipeline steps
(variable construction, regressions, diagnostics) can be exercised without
access to restricted supervisory data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Quarter helpers
# ---------------------------------------------------------------------------

def _period_range(start_q: str, end_q: str) -> pd.PeriodIndex:
    return pd.period_range(start=start_q, end=end_q, freq="Q")


def _quarter_int(p: pd.Period) -> int:
    """Convert a quarterly Period to a monotone integer (year*4 + quarter_num)."""
    return p.year * 4 + p.quarter


# ---------------------------------------------------------------------------
# Per-bank time-series generator
# ---------------------------------------------------------------------------

def _generate_bank_series(
    rng: np.random.Generator,
    quarters: pd.PeriodIndex,
    bank_id: int,
    rssd_id: int,
    is_small: bool,
    retail_orientation: float,
) -> pd.DataFrame:
    """
    Build a single bank's time-series with realistic AR(1) deposit dynamics.

    Parameters
    ----------
    rng : np.random.Generator
    quarters : pd.PeriodIndex  –  the specific quarters assigned to this bank
    bank_id : int
    rssd_id : int
    is_small : bool  –  True → assets < $1 B, RCFN2200 = 0
    retail_orientation : float in [0, 1]  –  latent loyalty factor driving
        brokered share, uninsured share, and transaction share.

    Returns
    -------
    pd.DataFrame with one row per quarter.
    """
    T = len(quarters)

    # ------------------------------------------------------------------ #
    # 1.  Asset scale ($thousands)
    # ------------------------------------------------------------------ #
    if is_small:
        log_assets_0 = rng.uniform(np.log(120_000), np.log(900_000))
    else:
        log_assets_0 = rng.uniform(np.log(1_100_000), np.log(40_000_000))

    # Mild random walk for total_assets
    asset_shocks = rng.normal(0.003, 0.018, T)  # quarterly mean growth ~1.2 %
    log_assets = log_assets_0 + np.cumsum(asset_shocks)
    total_assets = np.exp(log_assets)

    # ------------------------------------------------------------------ #
    # 2.  Deposit levels  (domestic + foreign)
    # ------------------------------------------------------------------ #
    deposit_ratio_0 = rng.uniform(0.65, 0.80)   # deposits / assets

    # AR(1) deposit growth innovations – crisis amplification
    # Calibrated so rolling 4-quarter SD (sigma_bt) has mean ≈ 0.058.
    base_sigma = rng.uniform(0.037, 0.085)
    deposit_growth = np.empty(T)
    deposit_growth[0] = rng.normal(0.003, base_sigma)
    ar_coef = 0.20
    for t in range(1, T):
        yr = quarters[t].year
        # Amplified volatility during stress episodes
        amp = 1.8 if (2008 <= yr <= 2009 or yr == 2020) else 1.0
        innov = rng.normal(0.003, base_sigma * amp)
        deposit_growth[t] = ar_coef * deposit_growth[t - 1] + innov

    log_deposits_0 = log_assets_0 + np.log(deposit_ratio_0)
    log_deposits = log_deposits_0 + np.cumsum(deposit_growth)
    domestic_deposits = np.exp(log_deposits)  # RCFD2200 column

    # Foreign deposits: 0 for small banks; small fraction for large banks
    if is_small:
        foreign_deposits = np.zeros(T)
    else:
        foreign_frac = rng.uniform(0.0, 0.04)
        foreign_deposits = domestic_deposits * foreign_frac

    total_deposits = domestic_deposits + foreign_deposits

    # ------------------------------------------------------------------ #
    # 3.  Deposit composition shares (function of retail_orientation)
    # ------------------------------------------------------------------ #
    # Brokered share: calibrated for cross-bank mean ≈ 0.068
    # (retail_share = 1 − brokered/total → mean ≈ 0.932).
    # With Beta(8,1): E[1−ro] ≈ 0.111; brokered_mean ≈ 0.04 + 0.25×0.111 = 0.068.
    brokered_mean = 0.04 + 0.25 * (1.0 - retail_orientation) + rng.uniform(-0.008, 0.008)
    brokered_mean = np.clip(brokered_mean, 0.005, 0.30)
    brokered_shares_t = np.clip(
        brokered_mean + rng.normal(0.0, 0.012, T), 0.002, 0.40
    )

    # Uninsured share: calibrated for mean ≈ 0.368.
    # With Beta(8,1): unins_mean ≈ 0.35 + 0.20×0.111 = 0.372.
    unins_mean = 0.35 + 0.20 * (1.0 - retail_orientation) + rng.uniform(-0.015, 0.015)
    if is_small:
        unins_mean = min(unins_mean, 0.35)
    unins_mean = np.clip(unins_mean, 0.12, 0.75)
    uninsured_shares_t = np.clip(
        unins_mean + rng.normal(0.0, 0.022, T), 0.06, 0.90
    )

    # Transaction share: calibrated for mean ≈ 0.145.
    # With Beta(8,1): txn_mean ≈ 0.07 + 0.09×0.889 = 0.150.
    txn_mean = 0.07 + 0.09 * retail_orientation + rng.uniform(-0.008, 0.008)
    txn_mean = np.clip(txn_mean, 0.03, 0.40)
    txn_shares_t = np.clip(
        txn_mean + rng.normal(0.0, 0.012, T), 0.01, 0.55
    )
    # Split txn into noninterest-demand and interest-bearing transaction
    nonint_frac = rng.uniform(0.55, 0.75)
    nonint_shares_t = txn_shares_t * nonint_frac
    int_txn_shares_t = txn_shares_t * (1.0 - nonint_frac)

    # Large-time deposits: ~15 % for retail banks, more for brokered-heavy banks
    large_time_mean = 0.10 + 0.08 * (brokered_mean / 0.12)
    large_time_mean = np.clip(large_time_mean, 0.04, 0.35)
    large_time_shares_t = np.clip(
        large_time_mean + rng.normal(0.0, 0.018, T), 0.01, 0.55
    )

    brokered_deposits = brokered_shares_t * total_deposits
    uninsured_deposits = uninsured_shares_t * total_deposits
    nonint_demand = nonint_shares_t * total_deposits
    int_bearing_txn = int_txn_shares_t * total_deposits
    large_time_deposits = large_time_shares_t * total_deposits

    # ------------------------------------------------------------------ #
    # 4.  Loan portfolio
    # ------------------------------------------------------------------ #
    loan_ratio_0 = rng.uniform(0.55, 0.75)
    loan_shocks = rng.normal(0.002, 0.012, T)
    log_loans = np.log(total_assets[0] * loan_ratio_0) + np.cumsum(loan_shocks)
    total_loans = np.exp(log_loans)

    # Consumer loan share: calibrated for mean ≈ 0.008.
    # With Beta(8,1): cons_mean ≈ 0.001 + 0.008×0.889 = 0.008.
    cons_mean = 0.001 + 0.008 * retail_orientation + rng.uniform(-0.0008, 0.0008)
    cons_mean = np.clip(cons_mean, 0.0005, 0.06)
    cons_shares_t = np.clip(
        cons_mean + rng.normal(0.0, 0.002, T), 0.0002, 0.10
    )
    consumer_loans = cons_shares_t * total_loans

    # ------------------------------------------------------------------ #
    # 5.  Cash  (drives delta_cr in regression DGP)
    # ------------------------------------------------------------------ #
    cr_base = rng.uniform(0.025, 0.065)  # initial cash-to-asset ratio

    # Rolling sigma will be computed downstream; approximate it here as
    # the running 4-period SD of deposit_growth to create a plausible DGP.
    sigma_approx = np.empty(T)
    for t in range(T):
        window = deposit_growth[max(0, t - 3): t + 1]
        sigma_approx[t] = np.std(window) if len(window) >= 2 else 0.05

    # Latent loyalty = standardized retail_orientation
    la_latent = retail_orientation  # in [0, 1]

    # DGP for delta_cr (change in cash ratio):
    #   delta_cr = beta1 * sigma + beta2 * sigma * la_latent + noise
    #   beta1 = 0.28, beta2 = -0.24  (loyal banks don't buffer as much)
    noise_scale = 0.006
    delta_cr_struct = 0.28 * sigma_approx - 0.24 * sigma_approx * la_latent
    delta_cr_noise = rng.normal(0.0, noise_scale, T)
    delta_cr_series = delta_cr_struct + delta_cr_noise

    # Reconstruct cash_ratio as cumulative sum; clamp to realistic range
    cash_ratio = np.empty(T)
    cash_ratio[0] = cr_base
    for t in range(1, T):
        cash_ratio[t] = cash_ratio[t - 1] + delta_cr_series[t]
    cash_ratio = np.clip(cash_ratio, 0.005, 0.25)

    cash = cash_ratio * total_assets

    # ------------------------------------------------------------------ #
    # 6.  Assemble rows
    # ------------------------------------------------------------------ #
    rows = {
        "bank_id": bank_id,
        "RSSD_ID": rssd_id,
        "quarter": quarters,
        "RCFD2200": domestic_deposits.round(0),
        "RCFN2200": foreign_deposits.round(0),
        "cash": cash.round(0),
        "total_assets": total_assets.round(0),
        "brokered_deposits": brokered_deposits.round(0),
        "nonint_demand_deposits": nonint_demand.round(0),
        "int_bearing_txn": int_bearing_txn.round(0),
        "large_time_deposits": large_time_deposits.round(0),
        "consumer_loans": consumer_loans.round(0),
        "total_loans": total_loans.round(0),
        "uninsured_deposits": uninsured_deposits.round(0),
    }
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_synthetic_panel(
    n_banks: int = 232,
    start_q: str = "2001Q1",
    end_q: str = "2024Q4",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic bank-quarter panel that replicates the structure and
    summary statistics of the FFIEC Call Report panel used in the paper.

    All monetary values are in **thousands of dollars**.

    Parameters
    ----------
    n_banks : int
        Number of unique banks (default 232, matching the paper).
    start_q : str
        Start quarter in 'YYYYQq' format.
    end_q : str
        End quarter in 'YYYYQq' format.
    seed : int
        NumPy random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Long-format panel with columns:
        bank_id, RSSD_ID, quarter (pd.Period), RCFD2200, RCFN2200,
        cash, total_assets, brokered_deposits, nonint_demand_deposits,
        int_bearing_txn, large_time_deposits, consumer_loans, total_loans,
        uninsured_deposits.

    Notes
    -----
    Target statistics (pre-winsorisation, raw panel):
      - ~8 909 bank-quarter observations
      - Mean retail share ≈ 0.932, mean uninsured share ≈ 0.368
      - Mean transaction share ≈ 0.145, mean core share ≈ 0.932
      - Mean consumer-loan share ≈ 0.008
      - ~796 small-bank obs (total_assets < $1 B, RCFN2200 = 0)
      - 3 raw retail-share violations, 30 raw uninsured violations
    """
    rng = np.random.default_rng(seed)
    all_quarters = _period_range(start_q, end_q)
    Q_total = len(all_quarters)  # 96 quarters for 2001Q1–2024Q4

    # ------------------------------------------------------------------ #
    # Assign panel windows so analysis-sample obs ≈ 8909
    #
    # Exclusions remove 2 obs per bank (start-up NaN for delta_cr and sigma).
    # Raw target: 8909 + 2×232 = 9373.
    #
    # Small banks (n=21, assets < $1B): 40 quarters each → 21×40 = 840 raw.
    # Large banks (n=211): 118×40 + 93×41 = 4720+3813 = 8533 raw.
    # Total raw: 840 + 8533 = 9373; analysis: 9373 − 464 = 8909. ✓
    # Small analysis obs: 840 − 42 = 798 ≈ 796; share ≈ 0.0895. ✓
    # ------------------------------------------------------------------ #
    n_small = 21
    n_large = n_banks - n_small          # 211
    n_large_41 = 93
    n_large_40 = n_large - n_large_41    # 118

    small_lengths = [40] * n_small
    large_lengths = [40] * n_large_40 + [41] * n_large_41
    all_lengths = np.array(small_lengths + large_lengths, dtype=int)

    # is_small flags: first n_small entries True, then False
    is_small_flags = np.array([True] * n_small + [False] * n_large)

    # Shuffle both together to randomise which banks are small/large
    shuffle_idx = rng.permutation(n_banks)
    bank_lengths = all_lengths[shuffle_idx]
    is_small_flags = is_small_flags[shuffle_idx]

    # Retail orientation per bank – determines composition shares
    retail_orientations = rng.beta(a=8.0, b=1.0, size=n_banks)  # skewed toward 1; E ≈ 0.889

    frames: list[pd.DataFrame] = []

    for b in range(n_banks):
        blen = bank_lengths[b]
        max_start = Q_total - blen
        start_idx = int(rng.integers(0, max_start + 1))
        bank_quarters = all_quarters[start_idx: start_idx + blen]

        bank_id = 1000 + b
        rssd_id = 100_000 + b * 37

        df_b = _generate_bank_series(
            rng=rng,
            quarters=bank_quarters,
            bank_id=bank_id,
            rssd_id=rssd_id,
            is_small=is_small_flags[b],
            retail_orientation=float(retail_orientations[b]),
        )
        frames.append(df_b)

    df = pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------ #
    # Inject exactly 3 retail-share violations and 30 uninsured violations.
    #
    # Violations are placed in the FIRST two observations of each bank
    # (identified by duplicate bank_id with the smallest row index per bank).
    # These obs are excluded from the analysis sample by the pipeline because
    # they lack delta_cr or sigma_bt.  This mirrors real-world raw data
    # anomalies that are resolved during cleaning.
    # ------------------------------------------------------------------ #
    total_dep_col = df["RCFD2200"] + df["RCFN2200"]

    # Identify rows that will be excluded: first two obs per bank
    df_sorted = df.sort_values(["bank_id", "quarter"])
    bank_groups = df_sorted.groupby("bank_id", sort=False).head(2)
    excluded_pool = bank_groups.index.tolist()  # up to 2×232 = 464 rows

    # 3 retail violations (brokered > total → retail_share < 0)
    retail_viol_locs = rng.choice(excluded_pool, size=3, replace=False)
    for loc in retail_viol_locs:
        df.at[loc, "brokered_deposits"] = total_dep_col.loc[loc] * rng.uniform(1.01, 1.20)

    # 30 uninsured violations (uninsured > total → uninsured_share > 1)
    remaining_pool = [i for i in excluded_pool if i not in retail_viol_locs]
    unins_viol_locs = rng.choice(remaining_pool, size=30, replace=False)
    for loc in unins_viol_locs:
        df.at[loc, "uninsured_deposits"] = total_dep_col.loc[loc] * rng.uniform(1.01, 1.25)

    # Reorder columns
    col_order = [
        "bank_id", "RSSD_ID", "quarter",
        "RCFD2200", "RCFN2200",
        "cash", "total_assets",
        "brokered_deposits", "nonint_demand_deposits", "int_bearing_txn",
        "large_time_deposits", "consumer_loans", "total_loans",
        "uninsured_deposits",
    ]
    df = df[col_order].sort_values(["bank_id", "quarter"]).reset_index(drop=True)
    return df
