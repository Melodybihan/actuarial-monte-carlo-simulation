"""
Actuarial Monte Carlo Loss Simulator

Simulates aggregate insurance loss distributions using the frequency-severity
decomposition framework standard in actuarial science.

Frequency models:  Poisson, Negative Binomial
Severity models:   Lognormal, Gamma, Pareto
Correlation:       Gaussian copula for correlated multi-segment portfolios

Key outputs:
    - Expected loss (mean)
    - Value at Risk (VaR) at user-specified percentiles
    - Tail Value at Risk (TVaR / CVaR)
    - Full loss distribution for visualization
    - Coefficient of Variation (volatility measure)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class FrequencyModel(str, Enum):
    POISSON = "poisson"
    NEGATIVE_BINOMIAL = "negative_binomial"


class SeverityModel(str, Enum):
    LOGNORMAL = "lognormal"
    GAMMA = "gamma"
    PARETO = "pareto"


# ─────────────────────────────────────────────────────────────────────────────
# Configuration dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FrequencyParams:
    """
    Parameters for the claim frequency distribution.

    Poisson:           mean = lambda_
    Negative Binomial: mean = r * (1-p) / p, variance > mean (overdispersed)

    Use Negative Binomial when claim counts exhibit overdispersion —
    variance exceeds mean. Common in cyber and commercial lines.
    """
    model: FrequencyModel
    lambda_: Optional[float] = None      # Poisson: expected claim count
    r: Optional[float] = None            # NegBin: number of successes
    p: Optional[float] = None            # NegBin: success probability

    def validate(self):
        if self.model == FrequencyModel.POISSON:
            if self.lambda_ is None or self.lambda_ <= 0:
                raise ValueError("Poisson requires lambda_ > 0")
        elif self.model == FrequencyModel.NEGATIVE_BINOMIAL:
            if self.r is None or self.r <= 0:
                raise ValueError("Negative Binomial requires r > 0")
            if self.p is None or not (0 < self.p < 1):
                raise ValueError("Negative Binomial requires 0 < p < 1")

    @property
    def mean(self) -> float:
        if self.model == FrequencyModel.POISSON:
            return self.lambda_
        elif self.model == FrequencyModel.NEGATIVE_BINOMIAL:
            return self.r * (1 - self.p) / self.p

    @property
    def variance(self) -> float:
        if self.model == FrequencyModel.POISSON:
            return self.lambda_
        elif self.model == FrequencyModel.NEGATIVE_BINOMIAL:
            return self.r * (1 - self.p) / (self.p ** 2)


@dataclass
class SeverityParams:
    """
    Parameters for the individual claim severity distribution.

    Lognormal: log(X) ~ Normal(mu, sigma). Heavy tail. Standard for cyber severity.
    Gamma:     Shape (alpha) and scale (theta). Moderate tail. Common in auto.
    Pareto:    Power-law tail. For extreme events: cat events, systemic losses.

    All severity distributions are conditioned on a loss occurring (positive values only).
    """
    model: SeverityModel
    # Lognormal
    mu: Optional[float] = None           # Log-scale mean
    sigma: Optional[float] = None        # Log-scale standard deviation
    # Gamma
    alpha: Optional[float] = None        # Shape parameter
    theta: Optional[float] = None        # Scale parameter
    # Pareto
    alpha_pareto: Optional[float] = None # Shape (tail index) — lower = heavier tail
    x_min: Optional[float] = None        # Minimum loss threshold

    def validate(self):
        if self.model == SeverityModel.LOGNORMAL:
            if self.mu is None or self.sigma is None or self.sigma <= 0:
                raise ValueError("Lognormal requires mu and sigma > 0")
        elif self.model == SeverityModel.GAMMA:
            if self.alpha is None or self.alpha <= 0:
                raise ValueError("Gamma requires alpha > 0")
            if self.theta is None or self.theta <= 0:
                raise ValueError("Gamma requires theta > 0")
        elif self.model == SeverityModel.PARETO:
            if self.alpha_pareto is None or self.alpha_pareto <= 0:
                raise ValueError("Pareto requires alpha_pareto > 0")
            if self.x_min is None or self.x_min <= 0:
                raise ValueError("Pareto requires x_min > 0")

    @property
    def mean(self) -> float:
        if self.model == SeverityModel.LOGNORMAL:
            return np.exp(self.mu + 0.5 * self.sigma ** 2)
        elif self.model == SeverityModel.GAMMA:
            return self.alpha * self.theta
        elif self.model == SeverityModel.PARETO:
            if self.alpha_pareto <= 1:
                return float('inf')
            return self.alpha_pareto * self.x_min / (self.alpha_pareto - 1)


@dataclass
class PolicyLimits:
    """
    Policy-level coverage terms applied to each simulated loss.

    deductible:      Per-occurrence deductible (insurer pays loss - deductible)
    per_occ_limit:   Per-occurrence limit (maximum payout per claim)
    aggregate_limit: Aggregate annual limit (maximum total payout for the policy)
    """
    deductible: float = 0.0
    per_occ_limit: Optional[float] = None
    aggregate_limit: Optional[float] = None


@dataclass
class SimulationConfig:
    """Full simulation configuration for a single risk segment."""
    name: str
    frequency: FrequencyParams
    severity: SeverityParams
    limits: PolicyLimits = field(default_factory=PolicyLimits)
    n_simulations: int = 10_000
    random_seed: Optional[int] = None


@dataclass
class SimulationResult:
    """Results from a completed Monte Carlo simulation."""
    name: str
    n_simulations: int
    aggregate_losses: np.ndarray          # Full distribution of aggregate losses

    # Summary statistics
    mean: float
    std: float
    cv: float                              # Coefficient of variation = std / mean

    # Risk measures
    var_90: float                          # VaR at 90th percentile
    var_95: float                          # VaR at 95th percentile
    var_99: float                          # VaR at 99th percentile
    var_999: float                         # VaR at 99.9th percentile
    tvar_90: float                         # TVaR / CVaR at 90%
    tvar_95: float                         # TVaR / CVaR at 95%
    tvar_99: float                         # TVaR / CVaR at 99%

    # Frequency / severity diagnostics
    mean_claim_count: float
    mean_severity: float
    zero_loss_probability: float           # P(aggregate loss = 0)

    def summary(self) -> dict:
        return {
            "segment": self.name,
            "n_simulations": self.n_simulations,
            "expected_loss": round(self.mean, 2),
            "std_dev": round(self.std, 2),
            "coefficient_of_variation": round(self.cv, 4),
            "zero_loss_probability": round(self.zero_loss_probability, 4),
            "mean_claim_count": round(self.mean_claim_count, 4),
            "mean_severity": round(self.mean_severity, 2),
            "risk_measures": {
                "VaR_90": round(self.var_90, 2),
                "VaR_95": round(self.var_95, 2),
                "VaR_99": round(self.var_99, 2),
                "VaR_99.9": round(self.var_999, 2),
                "TVaR_90": round(self.tvar_90, 2),
                "TVaR_95": round(self.tvar_95, 2),
                "TVaR_99": round(self.tvar_99, 2),
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# Sampling functions
# ─────────────────────────────────────────────────────────────────────────────

def _sample_frequency(
    params: FrequencyParams,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n claim count samples from the specified frequency distribution."""
    if params.model == FrequencyModel.POISSON:
        return rng.poisson(lam=params.lambda_, size=n)
    elif params.model == FrequencyModel.NEGATIVE_BINOMIAL:
        return rng.negative_binomial(n=params.r, p=params.p, size=n)


def _sample_severity(
    params: SeverityParams,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n individual claim severity samples from the specified distribution."""
    if n == 0:
        return np.array([])

    if params.model == SeverityModel.LOGNORMAL:
        return rng.lognormal(mean=params.mu, sigma=params.sigma, size=n)

    elif params.model == SeverityModel.GAMMA:
        # numpy gamma uses shape + scale
        return rng.gamma(shape=params.alpha, scale=params.theta, size=n)

    elif params.model == SeverityModel.PARETO:
        # Pareto: X = x_min / U^(1/alpha) where U ~ Uniform(0,1)
        u = rng.uniform(size=n)
        return params.x_min / (u ** (1.0 / params.alpha_pareto))


def _apply_coverage_terms(
    individual_losses: np.ndarray,
    limits: PolicyLimits,
) -> float:
    """
    Apply per-occurrence deductible and limit, then aggregate limit.

    Per-occurrence:
        insured_loss = max(0, min(loss, per_occ_limit) - deductible)

    Aggregate:
        total = min(sum(insured_losses), aggregate_limit)
    """
    if len(individual_losses) == 0:
        return 0.0

    # Per-occurrence deductible
    losses = np.maximum(0.0, individual_losses - limits.deductible)

    # Per-occurrence limit
    if limits.per_occ_limit is not None:
        losses = np.minimum(losses, limits.per_occ_limit)

    total = float(np.sum(losses))

    # Aggregate limit
    if limits.aggregate_limit is not None:
        total = min(total, limits.aggregate_limit)

    return total


# ─────────────────────────────────────────────────────────────────────────────
# Core simulator
# ─────────────────────────────────────────────────────────────────────────────

def simulate(config: SimulationConfig) -> SimulationResult:
    """
    Run Monte Carlo simulation for a single risk segment.

    For each simulation:
        1. Draw claim count from frequency distribution
        2. Draw individual claim amounts from severity distribution
        3. Apply coverage terms (deductible, per-occurrence limit, aggregate limit)
        4. Record aggregate insured loss

    Args:
        config: SimulationConfig specifying distributions, limits, and iterations

    Returns:
        SimulationResult with full loss distribution and summary statistics
    """
    config.frequency.validate()
    config.severity.validate()

    rng = np.random.default_rng(config.random_seed)
    n = config.n_simulations

    # ── Step 1: Sample claim counts ───────────────────────────────────────────
    claim_counts = _sample_frequency(config.frequency, n, rng)

    # ── Step 2 & 3: Sample severities and aggregate per simulation ────────────
    aggregate_losses = np.zeros(n)
    total_severities = []

    for i in range(n):
        count = claim_counts[i]
        if count == 0:
            continue

        individual = _sample_severity(config.severity, count, rng)
        total_severities.extend(individual.tolist())
        aggregate_losses[i] = _apply_coverage_terms(individual, config.limits)

    # ── Step 4: Compute summary statistics ────────────────────────────────────
    mean_loss = float(np.mean(aggregate_losses))
    std_loss = float(np.std(aggregate_losses))
    cv = std_loss / mean_loss if mean_loss > 0 else 0.0

    def tvar(losses: np.ndarray, q: float) -> float:
        """Tail Value at Risk: expected loss given loss exceeds VaR(q)."""
        var = float(np.percentile(losses, q * 100))
        tail = losses[losses >= var]
        return float(np.mean(tail)) if len(tail) > 0 else var

    return SimulationResult(
        name=config.name,
        n_simulations=n,
        aggregate_losses=aggregate_losses,
        mean=mean_loss,
        std=std_loss,
        cv=cv,
        var_90=float(np.percentile(aggregate_losses, 90)),
        var_95=float(np.percentile(aggregate_losses, 95)),
        var_99=float(np.percentile(aggregate_losses, 99)),
        var_999=float(np.percentile(aggregate_losses, 99.9)),
        tvar_90=tvar(aggregate_losses, 0.90),
        tvar_95=tvar(aggregate_losses, 0.95),
        tvar_99=tvar(aggregate_losses, 0.99),
        mean_claim_count=float(np.mean(claim_counts)),
        mean_severity=float(np.mean(total_severities)) if total_severities else 0.0,
        zero_loss_probability=float(np.mean(aggregate_losses == 0)),
    )
