from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import expit

from src.stats_models.irt_model import HierarchicalRAGRT
from src.stats_models.pareto import compute_cost_quality_frontier
from src.stats_models.visualize import plot_portfolio_figure


def generate_synthetic_benchmark(
    n_queries: int = 80,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic generations and evaluations for offline analysis."""
    rng = np.random.default_rng(seed)
    models = [
        ("Base | Llama-3.1-8B", -0.9, 0.00018, 280.0),
        ("BM25-Rank | Llama-3.1-8B", -0.3, 0.00019, 295.0),
        ("Base | Llama-3.3-70B", 0.2, 0.00085, 610.0),
        ("BM25-Rank | Llama-3.3-70B", 0.75, 0.00088, 630.0),
        ("Base | GPT-4o-mini", 0.4, 0.00045, 520.0),
        ("BM25-Rank | GPT-4o-mini", 1.05, 0.00048, 540.0),
    ]
    judges = [("Judge_GPT4o_mini", -0.25), ("Judge_Llama70B", 0.25)]

    beta_true = rng.normal(loc=0.1, scale=0.85, size=n_queries)
    alpha_true = rng.lognormal(mean=0.1, sigma=0.45, size=n_queries)

    gen_rows: list[dict] = []
    eval_rows: list[dict] = []

    for q in range(n_queries):
        query_id = f"FIN_{q:03d}"
        for model_id, theta, mean_cost, mean_lat in models:
            cost = float(max(1e-5, rng.normal(mean_cost, mean_cost * 0.1)))
            lat = float(max(50.0, rng.normal(mean_lat, mean_lat * 0.15)))
            gen_rows.append(
                {
                    "query_id": query_id,
                    "model_id": model_id,
                    "question": f"Synthetic question {q}",
                    "context": "Synthetic context",
                    "answer": "Synthetic answer",
                    "prompt_tokens": 300,
                    "completion_tokens": 80,
                    "cost_usd": cost,
                    "latency_ms": lat,
                }
            )
            for judge_id, gamma in judges:
                p = expit(alpha_true[q] * (theta - beta_true[q]) + gamma)
                outcome = int(rng.binomial(1, p))
                eval_rows.append(
                    {
                        "query_id": query_id,
                        "model_id": model_id,
                        "judge_id": judge_id,
                        "outcome": outcome,
                        "unsupported_count": 0 if outcome == 1 else int(rng.integers(1, 3)),
                        "reasoning": "Synthetic evaluation",
                        "judge_cost_usd": 0.0002,
                    }
                )

    return pd.DataFrame(gen_rows), pd.DataFrame(eval_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bayesian 2PL-IRT analysis on RAG benchmark results.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a synthetic benchmark dataset instead of reading data/results/*.parquet.",
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=1500,
        help="Number of MCMC posterior draws per chain.",
    )
    parser.add_argument(
        "--tune",
        type=int,
        default=1000,
        help="Number of MCMC tuning steps per chain.",
    )
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Run PSIS-LOO ablation comparison (2PL+Bias vs 2PL vs 1PL+Bias).",
    )
    args = parser.parse_args()

    results_dir = Path("data/results")
    if args.synthetic:
        print("Generating synthetic benchmark dataset...")
        gen_df, eval_df = generate_synthetic_benchmark()
    else:
        gen_path = results_dir / "generations.parquet"
        eval_path = results_dir / "evaluations.parquet"
        if not gen_path.exists() or not eval_path.exists():
            raise FileNotFoundError(
                f"Missing benchmark results in {results_dir}. "
                "Run `python run_benchmark.py` first or pass `--synthetic`."
            )
        gen_df = pd.read_parquet(gen_path)
        eval_df = pd.read_parquet(eval_path)

    irt = HierarchicalRAGRT()
    idata = irt.fit(eval_df, draws=args.draws, tune=args.tune, chains=4, random_seed=42)
    results_dir.mkdir(parents=True, exist_ok=True)
    try:
        idata.to_netcdf(results_dir / "irt_idata.nc")
    except (ValueError, ImportError) as exc:
        print(f"Skipping NetCDF export ({exc}). Install `h5netcdf` or `netCDF4` to persist InferenceData.")

    diag = irt.get_diagnostics()
    print(
        f"\n--- MCMC Diagnostics ---\n"
        f"max R-hat: {diag['max_rhat']:.4f} | min ESS bulk: {diag['min_ess_bulk']:.1f} | divergences: {diag['divergences']}"
    )

    judge_summary = az.summary(idata, var_names=["gamma"], ci_prob=0.94, ci_kind="hdi")
    hdi_cols = sorted([c for c in judge_summary.columns if c.startswith("hdi")])
    print("\n--- Systematic Bias of Judges (gamma_j) ---")
    print(judge_summary[["mean", "sd", *hdi_cols, "r_hat", "ess_bulk"]])

    pareto_df = compute_cost_quality_frontier(idata, gen_df, hdi_prob=0.94)
    print("\n--- Pareto Frontiers ---")
    print(pareto_df.to_string(index=False))

    dominance_df = irt.compute_dominance_matrix()
    print("\n--- Dominance Matrix ---")
    print(dominance_df.round(3))

    noisy_df = irt.get_noisy_queries(alpha_threshold=0.35)
    print(f"\nLow-discrimination queries identified: {len(noisy_df)} out of {eval_df['query_id'].nunique()}")

    ppc_df = irt.compute_ppc_summary(eval_df, hdi_prob=0.94)
    print("\n--- Posterior Predictive Check (Observed vs Replicated Accuracy) ---")
    print(ppc_df.to_string(index=False))

    if args.compare_models:
        print("\n--- PSIS-LOO Model Comparison ---")
        loo_df = HierarchicalRAGRT.compare_ablations(
            eval_df, draws=min(args.draws, 800), tune=min(args.tune, 600), chains=2, random_seed=42
        )
        print(loo_df)

    plot_portfolio_figure(
        idata=idata,
        eval_df=eval_df,
        pareto_df=pareto_df,
        output_path="assets/fig6_bayesian_rag_irt.png",
    )
    print("\nFigure saved to assets/fig6_bayesian_rag_irt.png")


if __name__ == "__main__":
    main()
