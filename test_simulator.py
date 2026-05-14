"""
Unit tests for the actuarial Monte Carlo simulator.

Tests cover:
- Frequency and severity sampling accuracy
- Coverage term application
- Single-segment simulation statistical properties
- Correlated portfolio simulation
- Edge cases
"""

import numpy as np
import pytest
from src.simulator import (
    SimulationConfig,
    FrequencyParams,
    SeverityParams,
    PolicyLimits,
    FrequencyModel,
    SeverityModel,
    simulate,
    _sample_frequency,
    _sample_severity,
    _apply_coverage_terms,
)
from src.portfolio import simulate_correlated_portfolio


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def poisson_config():
    return SimulationConfig(
        name="Test Poisson",
        frequency=FrequencyParams(model=FrequencyModel.POISSON, lambda_=5.0),
        severity=SeverityParams(model=SeverityModel.LOGNORMAL, mu=10.0, sigma=1.5),
        n_simulations=10_000,
        random_seed=42,
    )


@pytest.fixture
def negbin_config():
    return SimulationConfig(
        name="Test NegBin",
        frequency=FrequencyParams(model=FrequencyModel.NEGATIVE_BINOMIAL, r=3.0, p=0.5),
        severity=SeverityParams(model=SeverityModel.GAMMA, alpha=2.0, theta=10_000),
        n_simulations=10_000,
        random_seed=42,
    )


@pytest.fixture
def correlation_2x2():
    return np.array([[1.0, 0.4], [0.4, 1.0]])


# ─────────────────────────────────────────────
# Frequency sampling tests
# ─────────────────────────────────────────────

def test_poisson_mean_close_to_lambda():
    rng = np.random.default_rng(42)
    params = FrequencyParams(model=FrequencyModel.POISSON, lambda_=5.0)
    samples = _sample_frequency(params, 50_000, rng)
    assert abs(np.mean(samples) - 5.0) < 0.1


def test_poisson_variance_close_to_lambda():
    """Poisson: variance = mean."""
    rng = np.random.default_rng(42)
    params = FrequencyParams(model=FrequencyModel.POISSON, lambda_=5.0)
    samples = _sample_frequency(params, 50_000, rng)
    assert abs(np.var(samples) - 5.0) < 0.2


def test_negbin_mean():
    """NegBin: mean = r*(1-p)/p."""
    rng = np.random.default_rng(42)
    r, p = 3.0, 0.5
    params = FrequencyParams(model=FrequencyModel.NEGATIVE_BINOMIAL, r=r, p=p)
    expected_mean = r * (1 - p) / p  # = 3.0
    samples = _sample_frequency(params, 50_000, rng)
    assert abs(np.mean(samples) - expected_mean) < 0.1


def test_negbin_overdispersed():
    """NegBin variance > mean (overdispersion)."""
    rng = np.random.default_rng(42)
    params = FrequencyParams(model=FrequencyModel.NEGATIVE_BINOMIAL, r=3.0, p=0.5)
    samples = _sample_frequency(params, 50_000, rng)
    assert np.var(samples) > np.mean(samples)


def test_frequency_non_negative():
    rng = np.random.default_rng(42)
    for model in [
        FrequencyParams(model=FrequencyModel.POISSON, lambda_=3.0),
        FrequencyParams(model=FrequencyModel.NEGATIVE_BINOMIAL, r=2.0, p=0.4),
    ]:
        samples = _sample_frequency(model, 1_000, rng)
        assert (samples >= 0).all()


# ─────────────────────────────────────────────
# Severity sampling tests
# ─────────────────────────────────────────────

def test_lognormal_mean():
    """Lognormal mean = exp(mu + sigma²/2)."""
    rng = np.random.default_rng(42)
    mu, sigma = 10.0, 1.5
    params = SeverityParams(model=SeverityModel.LOGNORMAL, mu=mu, sigma=sigma)
    samples = _sample_severity(params, 100_000, rng)
    expected_mean = np.exp(mu + 0.5 * sigma ** 2)
    assert abs(np.mean(samples) / expected_mean - 1) < 0.05


def test_gamma_mean():
    """Gamma mean = alpha * theta."""
    rng = np.random.default_rng(42)
    alpha, theta = 3.0, 10_000
    params = SeverityParams(model=SeverityModel.GAMMA, alpha=alpha, theta=theta)
    samples = _sample_severity(params, 100_000, rng)
    expected_mean = alpha * theta
    assert abs(np.mean(samples) / expected_mean - 1) < 0.05


def test_pareto_all_above_xmin():
    """All Pareto samples should be >= x_min."""
    rng = np.random.default_rng(42)
    x_min = 5_000
    params = SeverityParams(model=SeverityModel.PARETO, alpha_pareto=2.5, x_min=x_min)
    samples = _sample_severity(params, 10_000, rng)
    assert (samples >= x_min).all()


def test_severity_all_positive():
    rng = np.random.default_rng(42)
    for model in [
        SeverityParams(model=SeverityModel.LOGNORMAL, mu=10.0, sigma=1.5),
        SeverityParams(model=SeverityModel.GAMMA, alpha=2.0, theta=5_000),
        SeverityParams(model=SeverityModel.PARETO, alpha_pareto=2.0, x_min=1_000),
    ]:
        samples = _sample_severity(model, 1_000, rng)
        assert (samples > 0).all()


def test_severity_empty_on_zero_count():
    rng = np.random.default_rng(42)
    params = SeverityParams(model=SeverityModel.LOGNORMAL, mu=10.0, sigma=1.5)
    samples = _sample_severity(params, 0, rng)
    assert len(samples) == 0


# ─────────────────────────────────────────────
# Coverage terms tests
# ─────────────────────────────────────────────

def test_deductible_reduces_loss():
    losses = np.array([10_000, 20_000, 5_000])
    limits = PolicyLimits(deductible=8_000)
    result = _apply_coverage_terms(losses, limits)
    # (10k-8k) + (20k-8k) + max(0, 5k-8k) = 2k + 12k + 0 = 14k
    assert result == pytest.approx(14_000)


def test_per_occ_limit_caps_individual_loss():
    losses = np.array([100_000, 500_000, 1_000_000])
    limits = PolicyLimits(per_occ_limit=200_000)
    result = _apply_coverage_terms(losses, limits)
    # 100k + 200k + 200k = 500k
    assert result == pytest.approx(500_000)


def test_aggregate_limit():
    losses = np.array([500_000, 500_000, 500_000])
    limits = PolicyLimits(aggregate_limit=1_000_000)
    result = _apply_coverage_terms(losses, limits)
    assert result == pytest.approx(1_000_000)


def test_empty_losses_returns_zero():
    result = _apply_coverage_terms(np.array([]), PolicyLimits())
    assert result == 0.0


def test_deductible_exceeding_loss_gives_zero():
    losses = np.array([1_000])
    limits = PolicyLimits(deductible=5_000)
    result = _apply_coverage_terms(losses, limits)
    assert result == 0.0


# ─────────────────────────────────────────────
# Simulation result tests
# ─────────────────────────────────────────────

def test_simulate_returns_correct_n(poisson_config):
    result = simulate(poisson_config)
    assert len(result.aggregate_losses) == poisson_config.n_simulations


def test_simulate_all_losses_non_negative(poisson_config):
    result = simulate(poisson_config)
    assert (result.aggregate_losses >= 0).all()


def test_simulate_var_ordering(poisson_config):
    """VaR should be monotonically increasing with percentile."""
    result = simulate(poisson_config)
    assert result.var_90 <= result.var_95
    assert result.var_95 <= result.var_99
    assert result.var_99 <= result.var_999


def test_tvar_geq_var(poisson_config):
    """TVaR should always be >= VaR at same percentile."""
    result = simulate(poisson_config)
    assert result.tvar_90 >= result.var_90
    assert result.tvar_95 >= result.var_95
    assert result.tvar_99 >= result.var_99


def test_cv_positive(poisson_config):
    result = simulate(poisson_config)
    assert result.cv > 0


def test_zero_loss_prob_between_0_and_1(poisson_config):
    result = simulate(poisson_config)
    assert 0 <= result.zero_loss_probability <= 1


def test_negbin_higher_tail_than_poisson_same_mean():
    """
    NegBin with same mean as Poisson should produce higher VaR_99
    due to overdispersion.
    """
    base = dict(
        severity=SeverityParams(model=SeverityModel.LOGNORMAL, mu=10.0, sigma=1.5),
        n_simulations=20_000,
        random_seed=42,
    )
    config_pois = SimulationConfig(
        name="Poisson",
        frequency=FrequencyParams(model=FrequencyModel.POISSON, lambda_=3.0),
        **base,
    )
    # NegBin: r=3, p=0.5 → mean = 3*(0.5)/0.5 = 3.0 (same mean)
    config_nb = SimulationConfig(
        name="NegBin",
        frequency=FrequencyParams(model=FrequencyModel.NEGATIVE_BINOMIAL, r=3.0, p=0.5),
        **base,
    )
    r_pois = simulate(config_pois)
    r_nb = simulate(config_nb)
    assert r_nb.var_99 > r_pois.var_99


def test_reproducibility(poisson_config):
    """Same seed should produce identical results."""
    r1 = simulate(poisson_config)
    r2 = simulate(poisson_config)
    np.testing.assert_array_equal(r1.aggregate_losses, r2.aggregate_losses)


def test_validation_invalid_lambda():
    with pytest.raises(ValueError):
        params = FrequencyParams(model=FrequencyModel.POISSON, lambda_=-1.0)
        params.validate()


def test_validation_invalid_sigma():
    with pytest.raises(ValueError):
        params = SeverityParams(model=SeverityModel.LOGNORMAL, mu=10.0, sigma=-1.0)
        params.validate()


# ─────────────────────────────────────────────
# Portfolio / copula tests
# ─────────────────────────────────────────────

def test_portfolio_segment_count(poisson_config, negbin_config, correlation_2x2):
    portfolio = simulate_correlated_portfolio(
        configs=[poisson_config, negbin_config],
        correlation_matrix=correlation_2x2,
        n_simulations=5_000,
        random_seed=42,
    )
    assert len(portfolio.segment_results) == 2


def test_portfolio_aggregate_length(poisson_config, negbin_config, correlation_2x2):
    portfolio = simulate_correlated_portfolio(
        configs=[poisson_config, negbin_config],
        correlation_matrix=correlation_2x2,
        n_simulations=5_000,
        random_seed=42,
    )
    assert len(portfolio.portfolio_aggregate) == 5_000


def test_portfolio_aggregate_non_negative(poisson_config, negbin_config, correlation_2x2):
    portfolio = simulate_correlated_portfolio(
        configs=[poisson_config, negbin_config],
        correlation_matrix=correlation_2x2,
        n_simulations=5_000,
        random_seed=42,
    )
    assert (portfolio.portfolio_aggregate >= 0).all()


def test_portfolio_diversification_benefit(poisson_config, negbin_config, correlation_2x2):
    """With less-than-perfect correlation, portfolio VaR < sum of individual VaRs."""
    portfolio = simulate_correlated_portfolio(
        configs=[poisson_config, negbin_config],
        correlation_matrix=correlation_2x2,
        n_simulations=10_000,
        random_seed=42,
    )
    assert portfolio.diversification_benefit > 0


def test_invalid_correlation_matrix(poisson_config, negbin_config):
    """Non-positive-definite matrix should raise ValueError."""
    bad_corr = np.array([[1.0, 0.99], [0.99, 1.0]])  # near-singular but valid
    # This should work fine
    portfolio = simulate_correlated_portfolio(
        configs=[poisson_config, negbin_config],
        correlation_matrix=bad_corr,
        n_simulations=1_000,
        random_seed=42,
    )
    assert portfolio is not None

    # This should fail
    invalid_corr = np.array([[1.0, 2.0], [2.0, 1.0]])  # not PD
    with pytest.raises(ValueError):
        simulate_correlated_portfolio(
            configs=[poisson_config, negbin_config],
            correlation_matrix=invalid_corr,
            n_simulations=1_000,
            random_seed=42,
        )
