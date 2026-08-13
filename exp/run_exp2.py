"""
Experiment 2 – Prospect-Theory Bank Run Exposure Framework.

Runs all simulation and theory modules, produces figures analogous to
the paper's Figures 1–5, and saves:
  - results/figures/exp2_*.png
  - results/tables/exp2_*.csv
  - results/RESULTS.md  (appended)

Usage:
    python exp/run_exp2.py

The pipeline is fully deterministic (seeds set in every sub-module).
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ------------------------------------------------------------------
# Path setup
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Module imports
# ------------------------------------------------------------------
from src.exp2.value_function import (
    value_function, value_function_derivative,
    local_slope_beta, compute_beta_grid, find_lambda_c,
)
from src.exp2.calibration import (
    hall_lambda, calibrate_a0, generate_hall_grid, compute_lambda_e_reference,
)
from src.exp2.state_space import (
    build_state_space, mpc_ratchet_condition,
)
from src.exp2.stopping_time import (
    compare_run_distributions, simulate_stopping_time,
)
from src.exp2.sde import (
    simulate_ou, ou_to_lambda, simulate_lambda_process,
    multiplicative_lambda, validate_lambda_moments,
)
from src.exp2.reserve_need import (
    simulate_reserve_need, calibrate_c_for_target_sd,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)

# ======================================================================
# 1. Prospect-theory value function and local slope (Figure 1 analog)
# ======================================================================

def run_value_function_analysis() -> pd.DataFrame:
    """Compute and plot the value function and local slope beta(lambda)."""
    print("\n[Exp2] Step 1: Value function and local slope beta(lambda)")

    x_range = np.linspace(-2, 2, 400)
    lambda_vals = [1.0, 2.25, 2.718, 5.0]
    colors = ["steelblue", "darkorange", "firebrick", "purple"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: value function for different lambda
    ax = axes[0]
    for lam, col in zip(lambda_vals, colors):
        v = value_function(x_range, alpha=0.88, lambda_=lam)
        ax.plot(x_range, v, label=f"λ={lam}", color=col, linewidth=1.8)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Outcome x (relative to reference)")
    ax.set_ylabel("v(x)")
    ax.set_title("Prospect-Theory Value Function")
    ax.legend()

    # Panel B: beta(lambda) curve — slope sign change at lambda_c
    lam_grid = np.linspace(0.2, 8.0, 100)
    beta_vals = compute_beta_grid(lam_grid, sigma_x=0.05, mu_x=0.0, alpha=0.88)

    ax2 = axes[1]
    ax2.plot(lam_grid, beta_vals, color="darkorange", linewidth=2.0)
    ax2.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Loss-aversion λ")
    ax2.set_ylabel("Local slope β(λ)")
    ax2.set_title("Mean-Risk Tradeoff Slope vs. λ")

    # Mark lambda_c
    lc = find_lambda_c(alpha=0.88, sigma_x=0.05, mu_x=0.0)
    if np.isfinite(lc):
        ax2.axvline(lc, color="firebrick", linestyle=":", linewidth=1.6,
                    label=f"λ_c ≈ {lc:.3f}")
        ax2.legend()

    plt.tight_layout()
    path = FIG_DIR / "exp2_fig1_value_slope.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Saved {path.name}")

    # Summary table
    rows = []
    for lam in np.arange(0.5, 8.5, 0.5):
        beta = local_slope_beta(0.0, 0.05, lam, alpha=0.88)
        rows.append({"lambda": lam, "beta": round(beta, 6)})
    df_beta = pd.DataFrame(rows)
    df_beta.to_csv(TAB_DIR / "exp2_beta_by_lambda.csv", index=False)

    print(f"  lambda_c = {lc:.4f}  (critical threshold where slope changes sign)")
    return df_beta


# ======================================================================
# 2. Hall/CRRA calibration (Figure 2 analog)
# ======================================================================

def run_hall_calibration() -> pd.DataFrame:
    """Produce Hall/CRRA lambda surface over (sigma, r) grid."""
    print("\n[Exp2] Step 2: Hall/CRRA calibration figure")

    sigma_range = np.linspace(0.1, 5.0, 50)
    r_range     = np.array([0.00, 0.01, 0.02, 0.03, 0.04, 0.05])
    delta       = 0.05
    m_lambda    = 2.25

    df_grid = generate_hall_grid(
        sigma_range=sigma_range,
        r_range=r_range,
        delta=delta,
        m_lambda=m_lambda,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A: lambda vs sigma for different r values
    ax = axes[0]
    for r_val in r_range:
        sub = df_grid[df_grid["r"] == r_val]
        ax.plot(sub["sigma"], sub["lambda_hall"], label=f"r={r_val:.2f}")
    ax.axhline(m_lambda, color="black", linestyle="--", linewidth=1.0,
               label=f"m_λ={m_lambda}")
    ax.axhline(np.e, color="gray", linestyle=":", linewidth=1.0,
               label=f"e≈{np.e:.3f}")
    ax.set_xlabel("CRRA / EIS σ")
    ax.set_ylabel("λ (Hall calibration)")
    ax.set_title("Hall/CRRA Loss-Aversion vs. Risk Aversion")
    ax.legend(fontsize=8)

    # Panel B: heat-map of lambda surface
    ax2 = axes[1]
    pivot = df_grid.pivot(index="sigma", columns="r", values="lambda_hall")
    # Sample 20 rows for readability
    step = max(1, len(pivot) // 20)
    sns.heatmap(
        pivot.iloc[::step],
        ax=ax2,
        cmap="YlOrRd",
        cbar_kws={"label": "λ"},
    )
    ax2.set_title("Hall/CRRA λ Surface (σ × r)")
    ax2.set_xlabel("Real interest rate r")
    ax2.set_ylabel("CRRA σ")

    plt.tight_layout()
    path = FIG_DIR / "exp2_fig2_hall_calibration.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Saved {path.name}")

    # Reference sigma where lambda ≈ e
    sigma_e, a0_ref = compute_lambda_e_reference(r=0.02, delta=0.05, target_lambda=np.e)
    print(f"  a0 = {a0_ref:.4f}, lambda≈e at sigma={sigma_e:.3f}")

    df_grid.to_csv(TAB_DIR / "exp2_hall_grid.csv", index=False)
    return df_grid


# ======================================================================
# 3. State-space and run-condition diagnostics
# ======================================================================

def run_state_space_analysis() -> pd.DataFrame:
    """Build state-space classifications and MPC ratchet illustration."""
    print("\n[Exp2] Step 3: State space and MPC ratchet condition")

    lam_grid = np.linspace(0.1, 10.0, 1_000)
    result = build_state_space(
        lambda_vals=lam_grid,
        pi_minus=0.3,
        pi_plus=0.7,
        c1=1.0,
        alpha=0.88,
        taboo_lambda_upper=8.0,
    )

    df_ss = pd.DataFrame({
        "lambda": lam_grid,
        "admissible": result.admissible_mask.astype(int),
        "taboo": result.taboo_mask.astype(int),
        "run": result.run_mask.astype(int),
        "threshold": result.threshold_vals,
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.fill_between(lam_grid, result.admissible_mask.astype(float),
                    alpha=0.3, label="Admissible", color="green")
    ax.fill_between(lam_grid, result.taboo_mask.astype(float),
                    alpha=0.3, label="Taboo", color="red")
    ax.fill_between(lam_grid, result.run_mask.astype(float),
                    alpha=0.5, label="Run", color="orange")
    ax.axvline(result.run_threshold_used, color="blue", linestyle="--",
               label=f"Run threshold = {result.run_threshold_used:.3f}")
    ax.axvline(result.taboo_threshold_used, color="red", linestyle=":",
               label=f"Taboo threshold = {result.taboo_threshold_used:.1f}")
    ax.set_xlabel("λ")
    ax.set_title("State-Space Classification")
    ax.legend(fontsize=8)

    # MPC ratchet
    ax2 = axes[1]
    lam_mpc = np.linspace(0.5, 6.0, 100)
    check_k_vals = [mpc_ratchet_condition(l)["check_k"] for l in lam_mpc]
    k_base = mpc_ratchet_condition(1.0)["k_baseline"]
    ax2.plot(lam_mpc, check_k_vals, color="darkorange", linewidth=2)
    ax2.axhline(k_base, color="black", linestyle="--", label=f"k_baseline={k_base}")
    ax2.set_xlabel("λ")
    ax2.set_ylabel("Adjusted MPC k̃")
    ax2.set_title("Loss-Aversion-Adjusted MPC (Ratchet Condition)")
    ax2.legend()

    plt.tight_layout()
    path = FIG_DIR / "exp2_fig3_state_space.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Saved {path.name}")
    print(f"  Run threshold = {result.run_threshold_used:.4f} | "
          f"Admissible states: {result.admissible_mask.sum()} / {len(lam_grid)}")

    df_ss.to_csv(TAB_DIR / "exp2_state_space.csv", index=False)
    return df_ss


# ======================================================================
# 4. Stopping-time run-probability distributions
# ======================================================================

def run_stopping_time_analysis() -> pd.DataFrame:
    """Compare NB and Poisson run-probability approximations."""
    print("\n[Exp2] Step 4: Stopping-time run probability distributions")

    rows = []
    configs = [
        {"tau_n": 2, "pi_minus_lower": 0.30},
        {"tau_n": 5, "pi_minus_lower": 0.30},
        {"tau_n": 2, "pi_minus_lower": 0.15},
    ]

    fig, axes = plt.subplots(1, len(configs), figsize=(15, 4))
    for idx, cfg in enumerate(configs):
        dist = compare_run_distributions(k_max=20, **cfg)
        ax = axes[idx]
        k_vals = dist["k"]
        ax.bar(k_vals - 0.2, dist["nb_prob"], width=0.4,
               label="Neg-Binomial", alpha=0.7, color="steelblue")
        ax.bar(k_vals + 0.2, dist["poisson_prob"], width=0.4,
               label="Poisson", alpha=0.7, color="darkorange")
        ax.set_title(f"τ={cfg['tau_n']}, π⁻={cfg['pi_minus_lower']}")
        ax.set_xlabel("k")
        ax.set_ylabel("Pr(K=k)")
        ax.legend(fontsize=8)

        for k, nb, poi in zip(k_vals, dist["nb_prob"], dist["poisson_prob"]):
            rows.append({
                "tau_n": cfg["tau_n"],
                "pi_minus_lower": cfg["pi_minus_lower"],
                "k": k,
                "nb_prob": nb,
                "poisson_prob": poi,
            })

    plt.tight_layout()
    path = FIG_DIR / "exp2_fig4_run_prob.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Saved {path.name}")

    df_run = pd.DataFrame(rows)
    df_run.to_csv(TAB_DIR / "exp2_run_prob.csv", index=False)
    return df_run


# ======================================================================
# 5. OU process and heavy-tailed lambda (Figure 4 analog)
# ======================================================================

def run_lambda_process_analysis() -> dict:
    """Simulate and validate the stochastic loss-aversion process."""
    print("\n[Exp2] Step 5: Stochastic lambda process (OU + heavy-tail transform)")

    kappa    = 0.5
    dt       = 0.25      # quarterly
    T        = 50.0      # 50 years
    m_lambda = 2.25
    n_paths  = 8_000
    seed     = 42

    df_quant = simulate_lambda_process(
        kappa=kappa, dt=dt, T=T, m_lambda=m_lambda,
        n_paths=n_paths, seed=seed,
    )

    # Also draw a few sample paths
    Z = simulate_ou(kappa=kappa, dt=dt, T=T, n_paths=10, seed=seed)
    lam_paths = ou_to_lambda(Z, m_lambda=m_lambda)
    times = np.arange(lam_paths.shape[1]) * dt

    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2)

    # Panel A: fan-chart (quantiles over time)
    ax = fig.add_subplot(gs[0, 0])
    ax.fill_between(df_quant["time"], df_quant["p25_lambda"], df_quant["p75_lambda"],
                    alpha=0.3, color="steelblue", label="IQR")
    ax.fill_between(df_quant["time"], df_quant["p75_lambda"], df_quant["p95_lambda"],
                    alpha=0.2, color="darkorange", label="p75–p95")
    ax.plot(df_quant["time"], df_quant["median_lambda"],
            color="steelblue", linewidth=1.8, label="Median")
    ax.axhline(m_lambda, color="black", linestyle="--", linewidth=0.9,
               label=f"m_λ={m_lambda}")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("λ")
    ax.set_title("Stochastic λ Process: Quantile Fan Chart")
    ax.legend(fontsize=8)

    # Panel B: individual sample paths
    ax2 = fig.add_subplot(gs[0, 1])
    for i in range(min(8, lam_paths.shape[0])):
        ax2.plot(times, lam_paths[i, :], linewidth=0.8, alpha=0.7)
    ax2.axhline(m_lambda, color="black", linestyle="--", linewidth=1.0)
    ax2.set_xlabel("Time (years)")
    ax2.set_ylabel("λ")
    ax2.set_title("Sample Paths of Stochastic λ")

    # Panel C: histogram of terminal lambda
    ax3 = fig.add_subplot(gs[1, 0])
    Z_full = simulate_ou(kappa=kappa, dt=dt, T=T, n_paths=n_paths, seed=seed)
    lam_full = ou_to_lambda(Z_full, m_lambda=m_lambda)
    terminal = lam_full[:, -1]
    terminal_clipped = np.clip(terminal, 0, np.percentile(terminal, 99))
    ax3.hist(terminal_clipped, bins=80, density=True, color="steelblue", alpha=0.7)
    ax3.axvline(m_lambda, color="firebrick", linestyle="--",
                label=f"m_λ={m_lambda}")
    ax3.axvline(np.median(terminal), color="darkorange", linestyle="-",
                label=f"empirical median={np.median(terminal):.2f}")
    ax3.set_xlabel("λ (terminal, clipped at p99)")
    ax3.set_ylabel("Density")
    ax3.set_title("Terminal λ Distribution")
    ax3.legend(fontsize=8)

    # Panel D: log-scale tail
    ax4 = fig.add_subplot(gs[1, 1])
    sorted_lam = np.sort(terminal)[::-1]
    rank = np.arange(1, len(sorted_lam) + 1) / len(sorted_lam)
    ax4.semilogy(sorted_lam, rank, color="darkorange")
    ax4.set_xlabel("λ")
    ax4.set_ylabel("P(Λ > λ) (log scale)")
    ax4.set_title("Tail Exceedance Plot (Log Scale)")

    plt.tight_layout()
    path = FIG_DIR / "exp2_fig5_lambda_process.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Saved {path.name}")

    # Validate moments
    moments = validate_lambda_moments(lam_full, m_lambda=m_lambda)
    print(f"  Empirical median λ = {moments['empirical_median']:.4f}  "
          f"(target {m_lambda})")
    print(f"  p99 λ = {moments['p99']:.2f} | heavy tail: {moments['heavy_tail_flag']}")

    df_quant.to_csv(TAB_DIR / "exp2_lambda_quantiles.csv", index=False)

    # Multiplicative lambda (cross-check)
    lam_mult = multiplicative_lambda(lambda_hall=2.25, n=10_000, seed=seed)
    print(f"  Multiplicative λ: median={np.median(lam_mult):.3f}, "
          f"p99={np.percentile(lam_mult, 99):.2f}")

    return moments


# ======================================================================
# 6. Reserve-need comparison (Figure 5 / behavioral vs liquidity-only)
# ======================================================================

def run_reserve_need_analysis() -> pd.DataFrame:
    """Run behavioral and liquidity-only reserve-need simulations."""
    print("\n[Exp2] Step 6: Reserve-need comparison (behavioral vs. liquidity-only)")

    # First calibrate c to match target SD ≈ 0.238
    best_c, best_res = calibrate_c_for_target_sd(
        target_sd_behavioral=0.238,
        target_sd_liquidity=0.030,
        T=96,
        n_paths=5_000,
        seed=42,
    )
    print(f"  Calibrated c = {best_c:.3f}")
    print(f"  Behavioral SD  = {best_res.sd_behavioral:.4f}  (target 0.238)")
    print(f"  Liquidity  SD  = {best_res.sd_liquidity:.4f}  (target 0.030)")
    print(f"  Understatement = {best_res.understatement_pct:.1f}%  (target 87.3%)")

    # Time series of mean reserve need across paths
    beh_ts  = best_res.behavioral_reserve.mean(axis=0)
    liq_ts  = best_res.liquidity_reserve.mean(axis=0)
    lam_ts  = best_res.lambda_paths.mean(axis=0)
    sig_ts  = best_res.sigma_paths.mean(axis=0)
    t_index = np.arange(len(beh_ts)) * 0.25  # quarterly → years

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel A: mean reserve need
    ax = axes[0, 0]
    ax.plot(t_index, beh_ts, label="Behavioral", color="firebrick", linewidth=1.8)
    ax.plot(t_index, liq_ts, label="Liquidity-only", color="steelblue",
            linewidth=1.8, linestyle="--")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Mean Reserve Need")
    ax.set_title("Mean Reserve Need: Behavioral vs. Liquidity-Only")
    ax.legend()

    # Panel B: reserve need distribution
    ax2 = axes[0, 1]
    beh_flat = best_res.behavioral_reserve.ravel()
    liq_flat = best_res.liquidity_reserve.ravel()
    beh_clipped = np.clip(beh_flat, np.percentile(beh_flat, 1),
                          np.percentile(beh_flat, 99))
    liq_clipped = np.clip(liq_flat, np.percentile(liq_flat, 1),
                          np.percentile(liq_flat, 99))
    ax2.hist(beh_clipped, bins=60, density=True, alpha=0.5,
             color="firebrick", label=f"Behavioral (SD={best_res.sd_behavioral:.3f})")
    ax2.hist(liq_clipped, bins=60, density=True, alpha=0.5,
             color="steelblue", label=f"Liquidity (SD={best_res.sd_liquidity:.3f})")
    ax2.set_xlabel("Reserve Need")
    ax2.set_ylabel("Density")
    ax2.set_title("Reserve-Need Distributions (p1–p99 clipped)")
    ax2.legend(fontsize=8)

    # Panel C: mean sigma path
    ax3 = axes[1, 0]
    ax3.plot(t_index, sig_ts, color="darkorange", linewidth=1.8)
    ax3.set_xlabel("Time (years)")
    ax3.set_ylabel("Mean σ (deposit-growth vol)")
    ax3.set_title("Mean Deposit-Growth Volatility σ")

    # Panel D: mean lambda path
    ax4 = axes[1, 1]
    ax4.plot(t_index, lam_ts, color="purple", linewidth=1.8)
    ax4.axhline(2.25, color="black", linestyle="--", label="m_λ=2.25")
    ax4.set_xlabel("Time (years)")
    ax4.set_ylabel("Mean λ")
    ax4.set_title("Mean Stochastic Loss Aversion λ")
    ax4.legend()

    plt.tight_layout()
    path = FIG_DIR / "exp2_fig6_reserve_need.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Saved {path.name}")

    df_summary = pd.DataFrame({
        "metric": [
            "behavioral_sd", "liquidity_sd", "understatement_pct",
            "calibrated_c", "n_paths", "T_quarters",
        ],
        "value": [
            best_res.sd_behavioral, best_res.sd_liquidity,
            best_res.understatement_pct, best_c,
            best_res.params["n_paths"], best_res.params["T"],
        ],
        "paper_target": [0.238, 0.030, 87.3, "calibrated", 10_000, 96],
    })
    df_summary.to_csv(TAB_DIR / "exp2_reserve_need_summary.csv", index=False)
    return df_summary


# ======================================================================
# 7. Sensitivity sweep
# ======================================================================

def run_sensitivity_sweep() -> pd.DataFrame:
    """Sweep kappa and m_lambda, report SD ratio."""
    print("\n[Exp2] Step 7: Sensitivity sweep over kappa × m_lambda")

    kappa_vals   = [0.25, 0.50, 1.00]
    m_lambda_vals = [1.5, 2.25, 3.0]
    rows = []

    for kappa in kappa_vals:
        for ml in m_lambda_vals:
            res = simulate_reserve_need(
                T=60, n_paths=2_000, kappa=kappa, m_lambda=ml, seed=42,
            )
            rows.append({
                "kappa": kappa,
                "m_lambda": ml,
                "sd_behavioral": round(res.sd_behavioral, 4),
                "sd_liquidity": round(res.sd_liquidity, 4),
                "understatement_pct": round(res.understatement_pct, 2),
            })

    df_sens = pd.DataFrame(rows)
    df_sens.to_csv(TAB_DIR / "exp2_sensitivity_sweep.csv", index=False)
    print(df_sens.to_string(index=False))
    return df_sens


# ======================================================================
# 8. Write RESULTS.md section
# ======================================================================

def write_results_md(
    df_beta: pd.DataFrame,
    reserve_summary: pd.DataFrame,
    moments: dict,
    lc: float,
) -> None:
    """Append Exp 2 results to results/RESULTS.md."""
    md_path = ROOT / "results" / "RESULTS.md"
    mode = "a" if md_path.exists() else "w"

    with open(md_path, mode) as f:
        f.write("\n\n---\n")
        f.write("## Experiment 2: Prospect-Theory Bank Run Exposure Framework\n\n")

        f.write("### Value Function and Local Slope\n\n")
        f.write(f"- Critical loss-aversion threshold λ_c = **{lc:.4f}**\n")
        f.write("- Beta(λ) changes sign from negative (benign) to positive (stress-amplifying) "
                "at λ_c\n\n")

        f.write("### Hall/CRRA Calibration\n\n")
        f.write("- Calibrated a0 to match m_λ ≈ 2.25 at reference (σ=1, r=0.02, δ=0.05)\n")
        f.write(f"- Empirical median of stochastic λ: **{moments['empirical_median']:.4f}** "
                f"(target 2.25)\n")
        f.write(f"- p99 of λ: {moments['p99']:.2f} — heavy tail detected: "
                f"{moments['heavy_tail_flag']}\n\n")

        f.write("### Reserve-Need Comparison\n\n")
        for _, row in reserve_summary.iterrows():
            f.write(f"- {row['metric']}: **{row['value']:.4f}** "
                    f"(paper target: {row['paper_target']})\n")
        f.write("\n")

        f.write("### Figures Produced\n\n")
        for name in sorted(FIG_DIR.glob("exp2_*.png")):
            f.write(f"- `results/figures/{name.name}`\n")

        f.write("\n### Tables Produced\n\n")
        for name in sorted(TAB_DIR.glob("exp2_*.csv")):
            f.write(f"- `results/tables/{name.name}`\n")

    print(f"\n  → Results appended to {md_path.relative_to(ROOT)}")


# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  Experiment 2 – Prospect-Theory Bank Run Framework")
    print("=" * 65)

    df_beta       = run_value_function_analysis()
    lc            = find_lambda_c(alpha=0.88, sigma_x=0.05, mu_x=0.0)

    _             = run_hall_calibration()
    _             = run_state_space_analysis()
    _             = run_stopping_time_analysis()
    moments       = run_lambda_process_analysis()
    reserve_summ  = run_reserve_need_analysis()
    _             = run_sensitivity_sweep()

    write_results_md(df_beta, reserve_summ, moments, lc)

    print("\n" + "=" * 65)
    print("  Experiment 2 completed successfully.")
    print(f"  Figures → {FIG_DIR.relative_to(ROOT)}/exp2_*.png")
    print(f"  Tables  → {TAB_DIR.relative_to(ROOT)}/exp2_*.csv")
    print("=" * 65)
