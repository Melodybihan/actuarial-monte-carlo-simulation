"""
Correlated portfolio simulation using Gaussian copula.

In a real insurance portfolio, losses across segments are not independent.
A systemic cyber event (e.g. major cloud outage) simultaneously affects
multiple insureds across industry segments.

This module uses a Gaussian copula to model the dependence structure
between segments while preserving each segment's individual marginal
loss distribution.

Algorithm:
    1. Simulate correlated standard normals using Cholesky decomposition
    2. Convert to uniform [0,1] via standard normal CDF
    3. Use these correlated uniforms to drive each segment's simulation
       (correlation is injected at the frequency sampling stage)

Why Gaussian copula vs t-copula:
    Gaussian is simpler and sufficient for moderate correlations.
    For insurance portfolios with systemic tail risk, a t-copula would
    capture stronger tail dependence — an extension for future work.
"""

import numpy as np
from typing import List, Optional
from scipy.stats import norm
from .simulator import SimulationConfig, SimulationResult, simulate, _sample_severity, _apply_coverage_terms
from dataclasses import dataclass


@dataclass
class PortfolioResult:
    """Results from a correlated multi-segment portfolio simulation."""
    segment_results: List[SimulationResult]
    portfolio_aggregate: np.ndarray        # Sum across all segments per simulation
    correlation_matrix: np.ndarray

    @property
    def portfolio_mean(self) -> float:
        return float(np.mean(self.portfolio_aggregate))

    @property
    def portfolio_var_99(self) -> float:
        return float(np.percentile(self.portfolio_aggregate, 99))

    @property
    def portfolio_tvar_99(self) -> float:
        var = self.portfolio_var_99
        tail = self.portfolio_aggregate[self.portfolio_aggregate >= var]
        return float(np.mean(tail)) if len(tail) > 0 else var

    @property
    def diversification_benefit(self) -> float:
        """
        Diversification benefit at 99th percentile.

        Sum of individual segment VaR_99 vs portfolio VaR_99.
        Positive value = diversification reduces tail risk.
        """
        sum_individual_var = sum(r.var_99 for r in self.segment_results)
        return sum_individual_var - self.portfolio_var_99

    def summary(self) -> dict:
        return {
            "portfolio": {
                "expected_loss": round(self.portfolio_mean, 2),
                "VaR_99": round(self.portfolio_var_99, 2),
                "TVaR_99": round(self.portfolio_tvar_99, 2),
                "sum_of_individual_VaR_99": round(
                    sum(r.var_99 for r in self.segment_results), 2
                ),
                "diversification_benefit_VaR_99": round(self.diversification_benefit, 2),
            },
            "segments": [r.summary() for r in self.segment_results],
        }


def simulate_correlated_portfolio(
    configs: List[SimulationConfig],
    correlation_matrix: np.ndarray,
    n_simulations: int = 10_000,
    random_seed: Optional[int] = None,
) -> PortfolioResult:
    """
    Simulate a portfolio of correlated risk segments using Gaussian copula.

    Args:
        configs:            List of SimulationConfig, one per segment
        correlation_matrix: Symmetric positive-definite correlation matrix
                            Shape (n_segments, n_segments)
        n_simulations:      Number of Monte Carlo iterations
        random_seed:        For reproducibility

    Returns:
        PortfolioResult with per-segment and portfolio-level loss distributions
    """
    n_segments = len(configs)
    assert correlation_matrix.shape == (n_segments, n_segments), (
        f"Correlation matrix must be {n_segments}x{n_segments}"
    )

    rng = np.random.default_rng(random_seed)

    # ── Step 1: Cholesky decomposition of correlation matrix ──────────────────
    # Ensures we can sample correlated normals efficiently
    try:
        L = np.linalg.cholesky(correlation_matrix)
    except np.linalg.LinAlgError:
        raise ValueError(
            "Correlation matrix is not positive definite. "
            "Check that all correlations are valid and the matrix is symmetric."
        )

    # ── Step 2: Simulate correlated standard normals ──────────────────────────
    # Z ~ N(0, I), then L @ Z gives correlated normals with cov = correlation_matrix
    Z = rng.standard_normal(size=(n_simulations, n_segments))
    correlated_normals = Z @ L.T          # Shape: (n_simulations, n_segments)

    # ── Step 3: Convert to correlated uniforms via standard normal CDF ─────────
    correlated_uniforms = norm.cdf(correlated_normals)  # Shape: (n_simulations, n_segments)

    # ── Step 4: Simulate each segment driven by correlated uniforms ────────────
    segment_losses = np.zeros((n_simulations, n_segments))
    segment_results = []

    for j, config in enumerate(configs):
        config.frequency.validate()
        config.severity.validate()

        seg_rng = np.random.default_rng(random_seed + j if random_seed else None)
        segment_aggregate = np.zeros(n_simulations)
        all_severities = []
        claim_counts = np.zeros(n_simulations)

        for i in range(n_simulations):
            # Use correlated uniform to drive frequency sampling
            u = correlated_uniforms[i, j]

            # Inverse CDF transform to get correlated claim count
            if config.frequency.model.value == "poisson":
                from scipy.stats import poisson
                count = int(poisson.ppf(u, mu=config.frequency.lambda_))
            else:
                from scipy.stats import nbinom
                count = int(nbinom.ppf(u, n=config.frequency.r, p=config.frequency.p))

            claim_counts[i] = count

            if count == 0:
                continue

            individual = _sample_severity(config.severity, count, seg_rng)
            all_severities.extend(individual.tolist())
            segment_aggregate[i] = _apply_coverage_terms(individual, config.limits)

        segment_losses[:, j] = segment_aggregate

        # Build SimulationResult for this segment
        from .simulator import SimulationResult
        mean_loss = float(np.mean(segment_aggregate))
        std_loss = float(np.std(segment_aggregate))

        def tvar(losses, q):
            var = float(np.percentile(losses, q * 100))
            tail = losses[losses >= var]
            return float(np.mean(tail)) if len(tail) > 0 else var

        segment_results.append(SimulationResult(
            name=config.name,
            n_simulations=n_simulations,
            aggregate_losses=segment_aggregate,
            mean=mean_loss,
            std=std_loss,
            cv=std_loss / mean_loss if mean_loss > 0 else 0.0,
            var_90=float(np.percentile(segment_aggregate, 90)),
            var_95=float(np.percentile(segment_aggregate, 95)),
            var_99=float(np.percentile(segment_aggregate, 99)),
            var_999=float(np.percentile(segment_aggregate, 99.9)),
            tvar_90=tvar(segment_aggregate, 0.90),
            tvar_95=tvar(segment_aggregate, 0.95),
            tvar_99=tvar(segment_aggregate, 0.99),
            mean_claim_count=float(np.mean(claim_counts)),
            mean_severity=float(np.mean(all_severities)) if all_severities else 0.0,
            zero_loss_probability=float(np.mean(segment_aggregate == 0)),
        ))

    # ── Step 5: Portfolio aggregate losses ────────────────────────────────────
    portfolio_aggregate = segment_losses.sum(axis=1)

    return PortfolioResult(
        segment_results=segment_results,
        portfolio_aggregate=portfolio_aggregate,
        correlation_matrix=correlation_matrix,
    )
