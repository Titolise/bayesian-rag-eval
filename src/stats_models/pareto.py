from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd 

def compute_cost_quality_frontier(
    idata: az.InferenceData,
    generations_df: pd.DataFrame,
    hdi_prob: float = 0.94,
) -> pd.DataFrame:
    cost_stats = (
        generations_df.groupby("model_id", as_index=False)
        .agg(
            mean_cost_usd = ("cost_usd", "mean"),
            latency_p50_ms = ("latency_ms", "median"),
            raw_accuracy = ("cost_usd", "count")
        )
        .drop(columns=["raw_accuracy"])
    )
    cost_stats["cost_per_1k_usd"] = cost_stats["mean_cost_usd"] * 1000


    theta_da = idata.posterior["theta"]
    model_names = theta_da.coords["model"].to_numpy()
    theta_samples = (
        theta_da.stack(sample = ("chain", "draw"))
        .transpose("sample", "model")
        .to_numpy()
    )

    summary_theta = az.summary(
        idata,
        var_names=["theta"],
        ci_prob=hdi_prob,
        ci_kind="hdi",
    )
    summary_theta.index = model_names

    cost_map = dict(zip(cost_stats["model_id"], cost_stats["cost_per_1k_usd"]))
    costs_vec = np.array([cost_map[m] for m in model_names], dtype = float)

    n_samples, n_models = theta_samples.shape
    is_pareto = np.ones((n_samples, n_models), dtype=bool)

    for s in range(n_samples):
        for i in range(n_models):
            dominated = np.any(
                (costs_vec <= costs_vec[i])
                & (theta_samples[s] >= theta_samples[s, i])
                & ((costs_vec < costs_vec[i]) | (theta_samples[s] > theta_samples[s, i]))
            )
            if dominated:
                is_pareto[s, i] = False

    pareto_probs = is_pareto.mean(axis = 0)

    hdi_cols = sorted([c for c in summary_theta.columns if c.startswith("hdi")])
    result = pd.DataFrame(
        {
            "model_id": model_names,
            "theta_mean": summary_theta["mean"].to_numpy(),
            "theta_sd": summary_theta["sd"].to_numpy(),
            "theta_hdi_low": summary_theta[hdi_cols[0]].to_numpy(),
            "theta_hdi_high": summary_theta[hdi_cols[-1]].to_numpy(),
            "pareto_prob": np.round(pareto_probs, 3),
        }
    ).merge(cost_stats[["model_id", "cost_per_1k_usd", "latency_p50_ms"]], on = "model_id")

    return result.sort_values(by="theta_mean", ascending=False).reset_index(drop=True)