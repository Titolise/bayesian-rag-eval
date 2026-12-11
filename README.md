# Bayesian RAG Evaluation (`bayesian-rag-eval`)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyMC](https://img.shields.io/badge/PyMC-Hierarchical%202PL--IRT-orange.svg)](https://www.pymc.io/)
[![ArviZ](https://img.shields.io/badge/ArviZ-Diagnostics%20%26%20PSIS--LOO-teal.svg)](https://python.arviz.org/)
[![LiteLLM](https://img.shields.io/badge/LiteLLM-Async%20Pipeline-purple.svg)](https://docs.litellm.ai/)

A **Hierarchical Bayesian 2PL-IRT (Item Response Theory)** evaluation framework for Retrieval-Augmented Generation (RAG) and LLM pipelines. Instead of relying on raw accuracy averages, it jointly models **system capability**, **query difficulty & discrimination**, **LLM-as-a-judge systematic bias**, and **economic cost–quality Pareto frontiers**.

![Bayesian RAG Evaluation Portfolio Figure](assets/fig6_bayesian_rag_irt.png)

---

## Why Hierarchical IRT for RAG?

Standard RAG benchmarks report a single average accuracy score per pipeline. That hides three major sources of distortion:

1. **Query heterogeneity**: Easy queries inflate all scores; noisy or ambiguous queries ($\alpha_i \to 0$) add variance without separating strong systems from weak ones.
2. **LLM-as-a-judge bias**: Different judge models exhibit systematic leniency or strictness ($\gamma_j$).
3. **Cost vs. quality trade-offs**: A slightly more accurate pipeline may cost 3–5× more per 1,000 queries without being Pareto-optimal under posterior uncertainty.

---

## Statistical Model

For each binary faithfulness evaluation $y_{imj} \in \{0, 1\}$ (query $i$, RAG configuration $m$, judge $j$):

$$\text{logit}\,P(y_{imj} = 1) = \alpha_i (\theta_m - \beta_i) + \gamma_j$$

| Parameter | Prior | Interpretation |
| :--- | :--- | :--- |
| $\theta_m$ | $\mathcal{N}(0, 1)$ | Latent capability of RAG pipeline $m$ |
| $\beta_i$ | $\mu_\beta + \sigma_\beta z_i$, $\mu_\beta \sim \mathcal{N}(0, 1.5)$, $\sigma_\beta \sim \text{HalfNormal}(1)$ | Non-centered hierarchical query difficulty |
| $\alpha_i$ | $\text{LogNormal}(0, 0.5)$ | Query discrimination (flags noisy queries) |
| $\gamma_j$ | $\text{ZeroSumNormal}(\sigma_\gamma)$, $\sigma_\gamma \sim \text{HalfNormal}(0.5)$ | Zero-sum systematic leniency/strictness bias of judge $j$ |

---

## Key Features

- **Async Benchmark Runner (`src/rag_pipeline/runner.py`)**: Concurrent generation and evaluation via `litellm.acompletion` with `asyncio.Semaphore` rate limiting, `tenacity` exponential backoff, and incremental Parquet checkpointing/resume.
- **Structured Faithfulness Judge (`src/judges/evaluator.py`)**: Uses Pydantic (`FaithfulnessVerdict`) to extract claims, unsupported operations, reasoning, and binary faithfulness.
- **MCMC Diagnostics & PPC (`src/stats_models/irt_model.py`)**: Tracks $\hat{R}$, bulk ESS, divergences, Posterior Predictive Checks (observed vs. replicated accuracy), dominance probability matrix $P(\theta_A > \theta_B)$, and low-discrimination query detection.
- **PSIS-LOO Ablation Comparison (`--compare-models`)**: Compares the full `2PL + Judge Bias` model against `2PL (No Judge Bias)` and `1PL + Judge Bias` using `arviz.compare`.
- **Economic Pareto Frontier (`src/stats_models/pareto.py`)**: Computes the posterior probability that each RAG configuration lies on the cost–quality Pareto frontier ($P_{\text{Pareto}}$).
- **Publication-Ready Visualization (`src/stats_models/visualize.py`)**: Generates a 3-panel figure (Forest ranking with 50%/94% HDI, Item Characteristic Curves, and Cost–Quality Pareto frontier).

---

## Project Structure

```text
bayesian-rag-eval/
├── assets/
│   └── fig6_bayesian_rag_irt.png        # 3-panel portfolio figure
├── data/
│   └── results/                         # Parquet checkpoints & InferenceData (.nc)
├── src/
│   ├── judges/
│   │   └── evaluator.py                 # Structured LLM faithfulness judge (sync & async)
│   ├── rag_pipeline/
│   │   ├── generator.py                 # LiteLLM RAG generator (sync & async)
│   │   └── runner.py                    # BenchmarkRunner with Parquet resume & concurrency
│   └── stats_models/
│       ├── irt_model.py                 # HierarchicalRAGRT (PyMC, PPC, PSIS-LOO, dominance)
│       ├── pareto.py                    # Posterior cost-quality Pareto frontier
│       └── visualize.py                 # 3-panel Matplotlib/ArviZ visualization
├── tests/
│   ├── test_irt_recovery.py             # Synthetic parameter recovery & HDI coverage tests
│   └── test_pipeline_and_analysis.py    # Async runner, judge, Pareto, PPC, and LOO tests
├── run_benchmark.py                     # Runs RAGBench (FinQA) generation & evaluation
├── run_analysis.py                      # Fits IRT model, diagnostics, Pareto & figure
└── pyproject.toml                       # Project metadata, dependencies, pytest config
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/<your-username>/bayesian-rag-eval.git
cd bayesian-rag-eval
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Test Suite

Includes MCMC parameter recovery tests and mocked async pipeline/judge integration tests (no API keys required):

```bash
pytest -v
```

### 3. Run Offline Synthetic Analysis (No API Keys Required)

Generate a synthetic benchmark, fit the hierarchical 2PL-IRT model, run Posterior Predictive Checks, optionally compare ablations via PSIS-LOO, and produce `assets/fig6_bayesian_rag_irt.png`:

```bash
python run_analysis.py --synthetic
# With PSIS-LOO ablation comparison (2PL+Bias vs 2PL vs 1PL+Bias):
python run_analysis.py --synthetic --compare-models
```

### 4. Run the Full Real Benchmark (`RAGBench / FinQA`)

Create a `.env` file with your provider keys (used by LiteLLM in `run_benchmark.py`):

```env
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...
```

Then run the async benchmark and Bayesian analysis:

```bash
python run_benchmark.py
python run_analysis.py --compare-models
```
