# Actuarial Monte Carlo Loss Simulator

A Python implementation of the frequency-severity Monte Carlo simulation framework used in actuarial pricing and reserving.

Built with **NumPy** · **SciPy** · **Matplotlib** · **Pure Python algorithms**

---

## Overview

Insurance losses are inherently uncertain. Rather than estimating a single expected loss, actuaries simulate thousands of possible outcomes to build a full **loss distribution** — quantifying not just the average but the tail risk that drives pricing, reserving, and capital allocation decisions.

This simulator implements:

| Component | Options |
|-----------|---------|
| **Frequency** | Poisson, Negative Binomial |
| **Severity** | Lognormal, Gamma, Pareto |
| **Coverage terms** | Deductible, per-occurrence limit, aggregate limit |
| **Portfolio correlation** | Gaussian copula via Cholesky decomposition |
| **Risk measures** | VaR, TVaR at 90/95/99/99.9th percentiles |

---

## Actuarial Framework

### Frequency-Severity Decomposition

Expected aggregate loss = E[N] × E[X]

Where:
- **N** = claim count (frequency distribution)
- **X** = individual claim amount (severity distribution)

For each simulation:
1. Draw claim count from frequency distribution
2. For each claim, draw severity independently
3. Apply coverage terms (deductible, limits)
4. Record aggregate insured loss

Repeat 10,000–100,000 times to build the loss distribution.

### Why Negative Binomial over Poisson?

Poisson assumes **variance = mean** — rarely true in practice. Real insurance claim counts exhibit **overdispersion** (variance > mean) due to heterogeneity in the insured population.

From the demo:

```
                    Poisson    Neg Binomial    Difference
Expected Loss       201,572         201,549        -0.0%
Std Dev              92,791         136,546       +47.2%
VaR 99%             455,131         622,451       +36.8%
TVaR 99%            500,921         712,616       +42.3%
```

**Same expected loss, 37% higher VaR_99.** Using Poisson would systematically underestimate required reserves.

### Why Lognormal for Cyber Severity?

Cyber losses are heavily right-skewed — most incidents are routine ($10K–$100K) but systemic events (cloud outages, major ransomware campaigns) can reach $100M+. The lognormal distribution captures this with:

- Mean = exp(μ + σ²/2)
- Heavy tail controlled by σ (larger σ = heavier tail)

### Correlated Portfolio Simulation (Gaussian Copula)

Individual segment simulations assume independence — unrealistic for cyber where a cloud outage affects thousands of insureds simultaneously.

**Copula algorithm:**
1. Simulate correlated standard normals via Cholesky decomposition of correlation matrix
2. Convert to correlated uniforms via standard normal CDF
3. Use correlated uniforms to drive frequency sampling for each segment

This preserves each segment's individual marginal distribution while injecting realistic correlation structure.

**Diversification benefit:** With imperfect correlation (ρ < 1), portfolio VaR_99 < sum of individual segment VaR_99s. From the cyber demo:

```
Sum of individual VaR_99:    $48,696,100
Portfolio VaR_99:            $34,519,595
Diversification benefit:     $14,176,505
```

---

## Project Structure

```
actuarial-monte-carlo/
├── src/
│   ├── simulator.py          # Core frequency-severity Monte Carlo engine
│   ├── portfolio.py          # Gaussian copula correlated portfolio simulation
│   └── visualization.py      # Loss distribution charts and exceedance curves
├── tests/
│   └── test_simulator.py     # 30 unit tests
├── outputs/                   # Generated charts (created on demo run)
├── demo.py                    # Worked examples: cyber portfolio + commercial auto
└── requirements.txt
```

---

## Getting Started

```bash
git clone https://github.com/yourusername/actuarial-monte-carlo.git
cd actuarial-monte-carlo
pip install -r requirements.txt
```

### Run the demo

```bash
python demo.py
```

Generates two worked examples with console output and saved charts:
- **Example 1:** Cyber liability — 3 correlated segments, Gaussian copula
- **Example 2:** Commercial auto — Poisson vs Negative Binomial comparison

### Run tests

```bash
pytest tests/ -v
```

All 30 tests pass.

---

## Usage

### Single segment simulation

```python
from src.simulator import (
    SimulationConfig, FrequencyParams, SeverityParams,
    PolicyLimits, FrequencyModel, SeverityModel, simulate
)

config = SimulationConfig(
    name="Cyber SME Book",
    frequency=FrequencyParams(
        model=FrequencyModel.NEGATIVE_BINOMIAL,
        r=3.0, p=0.6,          # mean = 2.0 claims/year
    ),
    severity=SeverityParams(
        model=SeverityModel.LOGNORMAL,
        mu=11.5, sigma=1.8,    # mean severity ≈ $98K
    ),
    limits=PolicyLimits(
        deductible=10_000,
        per_occ_limit=5_000_000,
    ),
    n_simulations=50_000,
    random_seed=42,
)

result = simulate(config)
print(result.summary())
# {
#   "expected_loss": 183_450,
#   "VaR_99": 1_240_000,
#   "TVaR_99": 1_890_000,
#   ...
# }
```

### Correlated portfolio

```python
import numpy as np
from src.portfolio import simulate_correlated_portfolio

corr = np.array([
    [1.00, 0.40, 0.35],
    [0.40, 1.00, 0.25],
    [0.35, 0.25, 1.00],
])

portfolio = simulate_correlated_portfolio(
    configs=[tech_config, healthcare_config, financial_config],
    correlation_matrix=corr,
    n_simulations=20_000,
    random_seed=42,
)

print(f"Portfolio VaR_99: {portfolio.portfolio_var_99:,.0f}")
print(f"Diversification benefit: {portfolio.diversification_benefit:,.0f}")
```

---

## Risk Measures

| Measure | Definition | Use |
|---------|-----------|-----|
| **VaR_p** | Loss not exceeded with probability p | Regulatory capital, pricing load |
| **TVaR_p** | Expected loss given loss > VaR_p | Reinsurance attachment, risk margin |
| **CV** | Std / Mean | Volatility measure, risk-adjusted pricing |
| **Exceedance curve** | P(Loss > x) for all x | Return period analysis, reinsurance structure |

---

## Extension Ideas

- t-Copula for stronger tail dependence (systemic events)
- Collective risk model with coverage sub-limits by event type
- Simulation convergence diagnostics
- Interactive dashboard (Streamlit / Dash)

---

## Actuarial Context

This implementation reflects real practices from cyber liability pricing:
- **Negative Binomial frequency:** accounts for heterogeneous insured population
- **Lognormal severity:** captures cyber loss heavy tail
- **Gaussian copula:** models accumulation risk from systemic cloud/infrastructure events
- **Coverage terms:** deductibles and limits applied per-occurrence before aggregation

---

## Author

Bihan He — Senior Cyber Pricing Analyst & MS Data Science (UPenn)
[LinkedIn](https://linkedin.com/in/bihanhe) · [GitHub](https://github.com/bihanhe)
