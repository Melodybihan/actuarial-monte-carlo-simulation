"""
Demo: Actuarial Monte Carlo Simulator

Two worked examples:

1. Cyber liability portfolio (3 industry segments, correlated via Gaussian copula)
2. Commercial auto fleet (single segment, comparing Poisson vs Negative Binomial)

Run:
    python demo.py
"""

import json
import numpy as np
from src.simulator import (
    SimulationConfig,
    FrequencyParams,
    SeverityParams,
    PolicyLimits,
    FrequencyModel,
    SeverityModel,
    simulate,
)
from src.portfolio import simulate_correlated_portfolio
from src.visualization import (
    plot_loss_distribution,
    plot_exceedance_curve,
    plot_portfolio_summary,
)


# ─────────────────────────────────────────────────────────────────────────────
# Example 1: Cyber Liability Portfolio
# Three segments: Technology, Healthcare, Financial Services
# Correlated via Gaussian copula — systemic cyber events affect all three
# ─────────────────────────────────────────────────────────────────────────────

def run_cyber_portfolio():
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Cyber Liability — Correlated Portfolio")
    print("=" * 60)

    # Technology segment — highest frequency, moderate severity
    tech = SimulationConfig(
        name="Technology",
        frequency=FrequencyParams(
            model=FrequencyModel.NEGATIVE_BINOMIAL,
            r=5.0,
            p=0.55,   # mean ≈ 4.1 claims/year
        ),
        severity=SeverityParams(
            model=SeverityModel.LOGNORMAL,
            mu=11.5,   # exp(11.5) ≈ $98K mean severity
            sigma=1.8, # heavy tail
        ),
        limits=PolicyLimits(
            deductible=10_000,
            per_occ_limit=5_000_000,
            aggregate_limit=10_000_000,
        ),
        n_simulations=20_000,
        random_seed=42,
    )

    # Healthcare segment — lower frequency, higher severity (regulatory exposure)
    healthcare = SimulationConfig(
        name="Healthcare",
        frequency=FrequencyParams(
            model=FrequencyModel.NEGATIVE_BINOMIAL,
            r=3.0,
            p=0.60,   # mean ≈ 2.0 claims/year
        ),
        severity=SeverityParams(
            model=SeverityModel.LOGNORMAL,
            mu=12.0,   # exp(12) ≈ $162K mean severity
            sigma=2.0, # heavier tail — HIPAA penalties, class actions
        ),
        limits=PolicyLimits(
            deductible=25_000,
            per_occ_limit=10_000_000,
        ),
        n_simulations=20_000,
        random_seed=42,
    )

    # Financial services — low frequency, very high severity
    financial = SimulationConfig(
        name="Financial Services",
        frequency=FrequencyParams(
            model=FrequencyModel.POISSON,
            lambda_=1.5,  # mean 1.5 claims/year
        ),
        severity=SeverityParams(
            model=SeverityModel.LOGNORMAL,
            mu=13.0,   # exp(13) ≈ $442K mean severity
            sigma=2.2, # very heavy tail — systemic financial exposure
        ),
        limits=PolicyLimits(
            deductible=50_000,
            per_occ_limit=20_000_000,
        ),
        n_simulations=20_000,
        random_seed=42,
    )

    # Correlation matrix: segments are correlated due to shared cloud/infra exposure
    # Technology-Healthcare: 0.4 (both cloud-dependent)
    # Technology-Financial:  0.35
    # Healthcare-Financial:  0.25
    corr = np.array([
        [1.00, 0.40, 0.35],
        [0.40, 1.00, 0.25],
        [0.35, 0.25, 1.00],
    ])

    print("\nSimulating correlated portfolio (20,000 iterations)...")
    portfolio = simulate_correlated_portfolio(
        configs=[tech, healthcare, financial],
        correlation_matrix=corr,
        n_simulations=20_000,
        random_seed=42,
    )

    # Print results
    summary = portfolio.summary()
    print("\nPORTFOLIO SUMMARY:")
    print(json.dumps(summary["portfolio"], indent=2))

    print("\nSEGMENT RESULTS:")
    for seg in summary["segments"]:
        print(f"\n  {seg['segment']}:")
        print(f"    Expected Loss:  ${seg['expected_loss']:>12,.0f}")
        print(f"    VaR 99%:        ${seg['risk_measures']['VaR_99']:>12,.0f}")
        print(f"    TVaR 99%:       ${seg['risk_measures']['TVaR_99']:>12,.0f}")
        print(f"    Claim Count:     {seg['mean_claim_count']:>12.2f}")

    print(f"\n  Diversification Benefit (VaR 99%): ${portfolio.diversification_benefit:,.0f}")

    # Plots
    print("\nGenerating charts...")
    plot_exceedance_curve(
        portfolio.segment_results,
        output_path="outputs/cyber_exceedance_curve.png",
        show=False,
    )
    plot_portfolio_summary(
        portfolio,
        output_path="outputs/cyber_portfolio_summary.png",
        show=False,
    )
    print("  Saved: outputs/cyber_exceedance_curve.png")
    print("  Saved: outputs/cyber_portfolio_summary.png")

    return portfolio


# ─────────────────────────────────────────────────────────────────────────────
# Example 2: Commercial Auto Fleet
# Compares Poisson vs Negative Binomial frequency
# Shows impact of overdispersion on tail risk
# ─────────────────────────────────────────────────────────────────────────────

def run_commercial_auto():
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Commercial Auto Fleet — Frequency Model Comparison")
    print("=" * 60)
    print("Comparing Poisson vs Negative Binomial with same expected frequency")
    print("NegBin captures overdispersion — variance > mean")

    # Poisson frequency — variance = mean
    config_poisson = SimulationConfig(
        name="Commercial Auto (Poisson)",
        frequency=FrequencyParams(
            model=FrequencyModel.POISSON,
            lambda_=8.0,  # 8 claims/year expected
        ),
        severity=SeverityParams(
            model=SeverityModel.GAMMA,
            alpha=2.0,    # Shape
            theta=15_000, # Scale → mean severity = alpha × theta = $30K
        ),
        limits=PolicyLimits(
            deductible=5_000,
            per_occ_limit=500_000,
        ),
        n_simulations=50_000,
        random_seed=99,
    )

    # Negative Binomial — same mean (8.0) but overdispersed
    # mean = r*(1-p)/p = 8 → with r=4, p=0.333
    config_negbin = SimulationConfig(
        name="Commercial Auto (Negative Binomial)",
        frequency=FrequencyParams(
            model=FrequencyModel.NEGATIVE_BINOMIAL,
            r=4.0,
            p=0.333,  # mean ≈ 8.0, variance ≈ 24 (3x Poisson)
        ),
        severity=SeverityParams(
            model=SeverityModel.GAMMA,
            alpha=2.0,
            theta=15_000,
        ),
        limits=PolicyLimits(
            deductible=5_000,
            per_occ_limit=500_000,
        ),
        n_simulations=50_000,
        random_seed=99,
    )

    print("\nSimulating Poisson model (50,000 iterations)...")
    result_poisson = simulate(config_poisson)

    print("Simulating Negative Binomial model (50,000 iterations)...")
    result_negbin = simulate(config_negbin)

    print("\nCOMPARISON:")
    print(f"{'Metric':<30} {'Poisson':>15} {'Neg Binomial':>15} {'Difference':>15}")
    print("-" * 75)

    metrics = [
        ("Expected Loss", result_poisson.mean, result_negbin.mean),
        ("Std Dev", result_poisson.std, result_negbin.std),
        ("CV", result_poisson.cv, result_negbin.cv),
        ("VaR 90%", result_poisson.var_90, result_negbin.var_90),
        ("VaR 95%", result_poisson.var_95, result_negbin.var_95),
        ("VaR 99%", result_poisson.var_99, result_negbin.var_99),
        ("TVaR 99%", result_poisson.tvar_99, result_negbin.tvar_99),
    ]

    for label, pois_val, nb_val in metrics:
        diff = nb_val - pois_val
        pct = f"(+{diff/pois_val:.1%})" if diff > 0 else f"({diff/pois_val:.1%})"
        print(f"  {label:<28} {pois_val:>15,.0f} {nb_val:>15,.0f} {pct:>15}")

    print(
        "\nKey insight: NegBin VaR_99 is significantly higher than Poisson "
        "despite identical expected frequency.\nOverdispersion inflates tail risk — "
        "using Poisson would underestimate required reserves."
    )

    # Plots
    print("\nGenerating charts...")
    plot_loss_distribution(
        result_poisson,
        output_path="outputs/auto_poisson_distribution.png",
        show=False,
    )
    plot_loss_distribution(
        result_negbin,
        output_path="outputs/auto_negbin_distribution.png",
        show=False,
    )
    plot_exceedance_curve(
        [result_poisson, result_negbin],
        output_path="outputs/auto_frequency_comparison.png",
        show=False,
    )
    print("  Saved: outputs/auto_poisson_distribution.png")
    print("  Saved: outputs/auto_negbin_distribution.png")
    print("  Saved: outputs/auto_frequency_comparison.png")

    return result_poisson, result_negbin


if __name__ == "__main__":
    print("Actuarial Monte Carlo Simulator — Demo")
    print("=" * 60)

    import os
    os.makedirs("outputs", exist_ok=True)

    run_cyber_portfolio()
    run_commercial_auto()

    print("\n" + "=" * 60)
    print("Demo complete. Charts saved to outputs/")
    print("=" * 60)
