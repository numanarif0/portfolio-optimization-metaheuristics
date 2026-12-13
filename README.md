# Portfolio Optimization with Recent Metaheuristics

Markowitz mean–variance portfolio optimization solved with five metaheuristic algorithms published in 2023–2024, compared against a classic PSO baseline on **real stock-market data**. The objective is to distribute capital across assets so that the **Sharpe ratio** (risk-adjusted return) is as high as possible.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)

Optimization Algorithms course project, Software Engineering, Kocaeli University.

---

## Algorithms

| Code | Algorithm | Year | Role |
|---|---|---|---|
| PSO | Particle Swarm Optimization | 1995 | baseline |
| DBO | Dung Beetle Optimizer | 2023 | recent |
| COA | Crayfish Optimization Algorithm | 2023 | recent |
| KOA | Kepler Optimization Algorithm | 2023 | recent |
| CPO | Crested Porcupine Optimizer | 2024 | recent |
| SBOA | Secretary Bird Optimization Algorithm | 2024 | recent |

All algorithms share one `optimize()` interface and the same fitness function, so they are compared on equal terms.

## Results

30 independent runs, 200 iterations each, population 30, risk-free rate 2%.

| Algorithm | Best Sharpe | Mean Sharpe | Worst Sharpe | Std |
|---|---|---|---|---|
| **CPO** (2024) | 1.5517 | **1.5516** | **1.5510** | **0.0001** |
| SBOA (2024) | 1.5517 | 1.5515 | 1.5510 | 0.0002 |
| DBO (2023) | **1.5517** | 1.5496 | 1.5422 | 0.0025 |
| COA (2023) | 1.5511 | 1.5377 | 1.4410 | 0.0228 |
| PSO (baseline) | 1.5497 | 1.5344 | 1.4404 | 0.0238 |
| KOA (2023) | 1.5493 | 1.4977 | 1.4018 | 0.0418 |

- **CPO** is the most reliable optimizer: it reaches the best portfolio in almost every run.
- The Wilcoxon rank-sum test shows CPO is significantly better than every other algorithm (p < 0.001).
- Several recent algorithms find the same best Sharpe; the real difference is **consistency** across runs.

| Convergence | Sharpe distribution over 30 runs |
|---|---|
| ![Convergence](results/convergence.png) | ![Boxplot](results/boxplot.png) |

| Efficient frontier | Best portfolio weights |
|---|---|
| ![Efficient frontier](results/efficient_frontier.png) | ![Weights](results/weights.png) |

## Problem formulation

- **Decision variables:** portfolio weights *w*, with *w ≥ 0* and *Σw = 1* (raw candidate vectors are clipped and normalized)
- **Objective:** maximize Sharpe = (*wᵀμ − r_f*) / √(*wᵀΣw*)
- **Optional cardinality constraint:** at most *K* assets with non-zero weight, enforced with a penalty term

## Data

12 sector-diversified U.S. large-cap stocks (AAPL, MSFT, NVDA, JPM, GS, JNJ, PFE, KO, PG, WMT, XOM, CAT) with about 6 years of daily prices from `yfinance`. The first successful download is cached in `results/prices.csv`, so later runs work offline.

## Getting started

```bash
pip install -r requirements.txt

python main.py                         # 30 runs × 200 iterations (default)
python main.py --runs 10 --iter 100    # quicker
python main.py --cardinality 5         # at most 5 assets
python main.py --pop 50 --rf 0.03      # population size and risk-free rate
```

`tuning.py` runs a parameter sweep (population and iteration count) for the leading algorithms and writes `results/tuning.csv`.

## Outputs

| File | Content |
|---|---|
| `summary.csv` | Best, mean, worst and std of Sharpe, time and function evaluations per algorithm |
| `sharpe_per_run.csv` | Sharpe of every run (used for the boxplot) |
| `wilcoxon.csv` | Significance against the best algorithm |
| `best_weights.csv` | Best portfolio weights found by each algorithm |
| `*.png` | Convergence, boxplot, efficient frontier and weights figures |

## Project structure

```
portfolio-optimization-metaheuristics/
├── data_loader.py     # stock prices -> mean returns μ and covariance Σ
├── objective.py       # Sharpe-ratio fitness with constraints
├── algorithms/        # one file per optimizer with a common optimize() interface
│   ├── pso.py  dbo.py  coa.py  koa.py  cpo.py  sboa.py
│   └── __init__.py    # ALGORITHMS registry
├── experiment.py      # independent runs, metrics, Wilcoxon test
├── tuning.py          # parameter sweep
├── plots.py           # figures
├── main.py            # end-to-end runner
└── results/           # CSV tables and PNG figures
```

> This is an academic comparison of optimization algorithms, not investment advice.
