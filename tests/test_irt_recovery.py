import arviz as az
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import pearsonr

from src.stats_models.irt_model import HierarchicalRAGRT


def simulate_rag_benchmark(
    n_queries: int = 150,
    n_models: int = 6,
    n_judges: int = 2,
    seed: int = 123,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Genera un dataset sintetico completo secondo il modello 2PL-IRT con bias del giudice."""
    rng = np.random.default_rng(seed)

    theta_true = np.linspace(-1.4, 1.4, n_models)
    beta_true = rng.normal(loc=0.1, scale=0.9, size=n_queries)
    alpha_true = rng.lognormal(mean=0.1, sigma=0.35, size=n_queries)
    gamma_true = np.array([-0.35, 0.35]) if n_judges == 2 else rng.normal(0, 0.3, n_judges)
    gamma_true = gamma_true - np.mean(gamma_true)

    records = []
    for q in range(n_queries):
        for m in range(n_models):
            for j in range(n_judges):
                logit = alpha_true[q] * (theta_true[m] - beta_true[q]) + gamma_true[j]
                p = expit(logit)
                y = rng.binomial(1, p)
                records.append(
                    {
                        "query_id": f"Q_{q:03d}",
                        "model_id": f"RAG_pipeline_{m}",
                        "judge_id": f"Judge_{j}",
                        "outcome": y,
                    }
                )

    truth = {
        "theta": theta_true,
        "beta": beta_true,
        "alpha": alpha_true,
        "gamma": gamma_true,
    }
    return pd.DataFrame(records), truth


def test_irt_parameters_recovery() -> None:
    df_sim, truth = simulate_rag_benchmark(n_queries=150, n_models=6, n_judges=2, seed=123)

    irt = HierarchicalRAGRT()
    idata = irt.fit(df_sim, draws=1000, tune=800, chains=4, random_seed=42)

    # 1. Verifica convergenza MCMC (R-hat < 1.02 su tutti i parametri chiave)
    summary = az.summary(
        idata,
        var_names=["theta", "alpha", "beta", "gamma"],
        ci_prob=0.94,
        ci_kind="hdi",
    )
    max_rhat = summary["r_hat"].max()
    assert max_rhat < 1.02, f"Convergenza subottimale: max R-hat = {max_rhat}"

    # 2. Recupero abilità latenti theta_m
    theta_post = idata.posterior["theta"].mean(dim=("chain", "draw")).to_numpy()
    r_theta, _ = pearsonr(truth["theta"], theta_post)
    assert r_theta > 0.97, f"Correlazione theta troppo bassa: {r_theta:.3f}"

    # 3. Copertura HDI al 94% per theta_m (almeno 5 su 6 dentro l'intervallo)
    theta_hdi = az.hdi(idata, var_names=["theta"], prob=0.94)["theta"].to_numpy()
    in_hdi = (truth["theta"] >= theta_hdi[:, 0]) & (truth["theta"] <= theta_hdi[:, 1])
    assert in_hdi.mean() >= 0.80, f"Copertura HDI theta insufficiente: {in_hdi.mean():.2f}"

    # 4. Recupero bias dei giudici gamma_j
    gamma_post = idata.posterior["gamma"].mean(dim=("chain", "draw")).to_numpy()
    assert np.allclose(truth["gamma"], gamma_post, atol=0.12), (
        f"Bias giudice non recuperato: vero={truth['gamma']}, stimato={gamma_post}"
    )
    # 5. Recupero difficoltà query beta_i (12 osservazioni binarie per query + shrinkage gerarchico)
    beta_post = idata.posterior["beta"].mean(dim=("chain", "draw")).to_numpy()
    r_beta, _ = pearsonr(truth["beta"], beta_post)
    assert r_beta > 0.75, f"Correlazione beta troppo bassa: {r_beta:.3f}"

    beta_hdi = az.hdi(idata, var_names=["beta"], prob=0.94)["beta"].to_numpy()
    beta_in_hdi = (truth["beta"] >= beta_hdi[:, 0]) & (truth["beta"] <= beta_hdi[:, 1])
    assert beta_in_hdi.mean() >= 0.88, f"Copertura HDI beta insufficiente: {beta_in_hdi.mean():.2f}"


if __name__ == "__main__":
    test_irt_parameters_recovery()
    print("Test di parameter recovery superato con successo.")
