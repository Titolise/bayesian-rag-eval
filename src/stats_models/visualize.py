from __future__ import annotations

from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit


def plot_portfolio_figure(
    idata: az.InferenceData,
    eval_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    output_path: str | Path = "assets/fig6_bayesian_rag_irt.png",
) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax_forest = axes[0]
    df_plot = pareto_df.iloc[::-1].reset_index(drop=True)

    raw_acc = (
        eval_df.groupby("model_id")["outcome"].mean().reindex(df_plot["model_id"]).to_numpy()
    )

    theta_da = idata.posterior["theta"]
    hdi_50 = az.hdi(idata, var_names=["theta"], prob=0.50)["theta"]
    model_to_hdi50 = {
        str(m): hdi_50.sel(model=m).to_numpy() for m in theta_da.coords["model"].to_numpy()
    }

    y_pos = np.arange(len(df_plot))
    for idx, row in df_plot.iterrows():
        m_id = row["model_id"]
        low50, high50 = model_to_hdi50[m_id]
        color = "#1f4e78" if row["pareto_prob"] >= 0.5 else "#6b7280"

        ax_forest.plot(
            [row["theta_hdi_low"], row["theta_hdi_high"]],
            [idx, idx],
            color=color,
            linewidth=1.6,
            alpha=0.55,
        )

        ax_forest.plot(
            [low50, high50],
            [idx, idx],
            color=color,
            linewidth=4.2,
            alpha=0.9,
        )

        ax_forest.scatter(
            row["theta_mean"],
            idx,
            color=color,
            s=55,
            zorder=4,
            edgecolor="white",
            linewidth=0.8,
        )

        ax_forest.text(
            row["theta_hdi_high"] + 0.08,
            idx,
            f"raw: {raw_acc[idx]:.1%}",
            va="center",
            fontsize=8.5,
            color="#374151",
        )

    ax_forest.axvline(0, color="#9ca3af", linestyle=":", linewidth=1.1)
    ax_forest.set_yticks(y_pos)
    ax_forest.set_yticklabels(df_plot["model_id"], fontsize=9.5, fontweight="medium")
    ax_forest.set_xlabel("Latent Ability ($\\theta_m$, 50% & 94% HDI)", fontsize=10)
    ax_forest.set_title("Bayesian Ranking vs. Raw Accuracy", fontsize=11, fontweight="bold", pad=10)
    x_min, x_max = ax_forest.get_xlim()
    ax_forest.set_xlim(x_min, x_max + 0.45)


    ax_icc = axes[1]
    alpha_mean = idata.posterior["alpha"].mean(dim=("chain", "draw")).to_numpy()
    beta_mean = idata.posterior["beta"].mean(dim=("chain", "draw")).to_numpy()
    query_ids = idata.posterior["alpha"].coords["query"].to_numpy()

    idx_high_disc = int(np.argmax(alpha_mean))
    idx_noisy = int(np.argmin(alpha_mean))
    idx_hard = int(np.argmax(beta_mean))

    selected = [
        (idx_high_disc, "High Discriminability", "#0f766e", "-"),
        (idx_hard, "High Difficulty", "#b45309", "--"),
        (idx_noisy, "Noisy Query", "#dc2626", ":"),
    ]

    theta_grid = np.linspace(-2.5, 2.5, 200)
    for q_idx, label, col, ls in selected:
        a_val = alpha_mean[q_idx]
        b_val = beta_mean[q_idx]
        prob_curve = expit(a_val * (theta_grid - b_val))
        ax_icc.plot(
            theta_grid,
            prob_curve,
            label=f"{label}\n({query_ids[q_idx]}: $\\alpha$={a_val:.2f}, $\\beta$={b_val:.2f})",
            color=col,
            linestyle=ls,
            linewidth=2.1,
        )

    ax_icc.axhline(0.5, color="#9ca3af", linestyle=":", linewidth=1.0)
    ax_icc.set_xlabel("Latent Capability of the RAG System ($\\theta$)", fontsize=10)
    ax_icc.set_ylabel("$P(\\text{Faithful Response} = 1 \\mid \\theta, \\alpha_i, \\beta_i)$", fontsize=10)
    ax_icc.set_title("Query Diagnostics: Item Characteristic Curves", fontsize=11, fontweight="bold", pad=10)
    ax_icc.set_ylim(-0.03, 1.05)
    ax_icc.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)


    ax_pareto = axes[2]
    df_sorted_cost = pareto_df.sort_values("cost_per_1k_usd").reset_index(drop=True)


    frontier_x, frontier_y = [], []
    best_theta_so_far = -np.inf
    for _, row in df_sorted_cost.iterrows():
        if row["theta_mean"] > best_theta_so_far:
            frontier_x.append(row["cost_per_1k_usd"])
            frontier_y.append(row["theta_mean"])
            best_theta_so_far = row["theta_mean"]

    ax_pareto.plot(
        frontier_x,
        frontier_y,
        color="#1f4e78",
        linestyle="--",
        linewidth=1.5,
        alpha=0.75,
        label="Pareto Frontier (mean)",
        zorder=2,
    )

    for _, row in df_sorted_cost.iterrows():
        is_eff = row["pareto_prob"] >= 0.5
        col = "#1f4e78" if is_eff else "#9ca3af"
        ax_pareto.errorbar(
            row["cost_per_1k_usd"],
            row["theta_mean"],
            yerr=[[row["theta_mean"] - row["theta_hdi_low"]], [row["theta_hdi_high"] - row["theta_mean"]]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.3,
            capsize=3,
            markersize=7 + 6 * row["pareto_prob"],
            zorder=3,
        )
        ax_pareto.annotate(
            f"{row['model_id']}\n(P_Pareto={row['pareto_prob']:.0%})",
            (row["cost_per_1k_usd"], row["theta_mean"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color="#1f2937",
        )

    if (df_sorted_cost["cost_per_1k_usd"] > 0).all():
        ax_pareto.set_xscale("log")
        ax_pareto.set_xlabel("Cost per 1,000 Queries (USD, log scale)", fontsize=10)
    else:
        ax_pareto.set_xlabel("Cost per 1,000 Queries (USD)", fontsize=10)
    ax_pareto.set_ylabel("Latent Ability ($\\theta_m$)", fontsize=10)
    ax_pareto.set_title("Economic Cost-Quality Frontier", fontsize=11, fontweight="bold", pad=10)

    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
