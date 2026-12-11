from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

class HierarchicalRAGRT:
    """
    Hierarchical Bayesian 2PL-IRT model for RAG and LLM pipelines.
    """

    def __init__(self) -> None:
        self.model: pm.Model | None = None
        self.idata: az.InferenceData | None = None
        self._model_names: np.ndarray | None = None
        self._query_names: np.ndarray | None = None
        self._judge_names: np.ndarray | None = None

    def build_model(
        self,
        df: pd.DataFrame,
        use_discrimination: bool = True,
        use_judge_bias: bool = True,
    ) -> pm.Model:
        """
        Build the hierarchical Bayesian IRT model from the given DataFrame.
        Supports ablations via `use_discrimination` (2PL vs 1PL) and `use_judge_bias`.
        """
        required_cols = {"query_id", "model_id", "judge_id", "outcome"}
        if not required_cols.issubset(df.columns):
            missing = required_cols - set(df.columns)
            raise ValueError(f"Missing required columns: {missing}")

        query_idx, query_names = pd.factorize(df["query_id"], sort = True)
        model_idx, model_names = pd.factorize(df["model_id"], sort = True)
        judge_idx, judge_names = pd.factorize(df["judge_id"], sort = True)

        self._query_names = np.asarray(query_names)
        self._model_names = np.asarray(model_names)
        self._judge_names = np.asarray(judge_names)

        coords = {
            "query": self._query_names,
            "model": self._model_names,
            "judge": self._judge_names,
            "obs": np.arange(len(df))
        }

        with pm.Model(coords = coords) as model:
            # Observed model and indices
            q_id = pm.Data("q_id", query_idx, dims = "obs")
            m_id = pm.Data("m_id", model_idx, dims = "obs")
            j_id = pm.Data("j_id", judge_idx, dims = "obs")
            y_obs = pm.Data("y_obs", df["outcome"].to_numpy(dtype=np.int32), dims = "obs")

            theta = pm.Normal("theta", mu = 0.0, sigma = 1.0, dims = "model")
            mu_beta = pm.Normal("mu_beta", mu = 0.0, sigma = 1.5)
            sigma_beta = pm.HalfNormal("sigma_beta", sigma = 1.0)
            z_beta = pm.Normal("z_beta", mu = 0.0, sigma = 1.0, dims = "query")
            beta = pm.Deterministic("beta", mu_beta + sigma_beta * z_beta, dims = "query")

            ability_diff = theta[m_id] - beta[q_id]
            if use_discrimination:
                alpha = pm.LogNormal("alpha", mu = 0.0, sigma = 0.5, dims = "query")
                logit_p = alpha[q_id] * ability_diff
            else:
                logit_p = ability_diff

            if use_judge_bias:
                sigma_gamma = pm.HalfNormal("sigma_gamma", sigma = 0.5)
                gamma = pm.ZeroSumNormal("gamma", sigma = sigma_gamma, dims = "judge")
                logit_p = logit_p + gamma[j_id]

            pm.Bernoulli("y", logit_p = logit_p, observed = y_obs, dims = "obs")

        self.model = model
        return model

    def fit(
        self,
        df: pd.DataFrame,
        draws: int = 1500,
        tune: int = 1000,
        chains: int = 4,
        target_accept: float = 0.9,
        random_seed: int = 42,
    ) -> az.InferenceData:
        if self.model is None:
            self.build_model(df)

        with self.model:
            self.idata = pm.sample(
                draws = draws,
                tune = tune,
                chains = chains,
                target_accept = target_accept,
                random_seed = random_seed,
                progressbar = True
            )
            pm.compute_log_likelihood(self.idata, extend_inferencedata = True)
            pm.sample_posterior_predictive(
                self.idata, extend_inferencedata = True, random_seed = random_seed
            )
        return self.idata

    def get_ability_summary(self, ci_prob: float = 0.94) -> pd.DataFrame:
        self._check_fitted()
        summary = az.summary(
            self.idata,
            var_names=["theta"],
            ci_prob=ci_prob,
            ci_kind="hdi",
        )
        summary.index = self._model_names
        return summary.sort_values(by="mean", ascending=False)

    def compute_dominance_matrix(self) -> pd.DataFrame:
        self._check_fitted()
        theta_samples = (
            self.idata.posterior["theta"]
            .stack(sample = ("chain", "draw"))
            .transpose("sample", "model")
            .to_numpy()
        )
        n_models = len(self._model_names)
        prob_matrix = np.zeros((n_models, n_models))

        for i in range(n_models):
            for j in range(n_models):
                if i != j:
                    prob_matrix[i, j] = np.mean(theta_samples[:, i] > theta_samples[:, j])
                else:
                    prob_matrix[i, j] = 0.5
        return pd.DataFrame(prob_matrix, index = self._model_names, columns = self._model_names)

    def get_noisy_queries(self, alpha_threshold: float = 0.35) -> pd.DataFrame:
        self._check_fitted()
        alpha_summary = az.summary(self.idata, var_names=["alpha"], ci_prob=0.94, ci_kind="hdi")
        beta_summary = az.summary(self.idata, var_names=["beta"], ci_prob=0.94, ci_kind="hdi")

        hdi_high_col = [
            c for c in alpha_summary.columns
            if c.startswith("hdi") and (c.endswith("_ub") or c.endswith("%"))
        ][-1]

        df_items = pd.DataFrame(
            {
                "query_id": self._query_names,
                "alpha_mean": alpha_summary["mean"].to_numpy(),
                "alpha_hdi_high": alpha_summary[hdi_high_col].to_numpy(),
                "beta_mean": beta_summary["mean"].to_numpy(),
            }
        )
        return df_items[df_items["alpha_mean"] < alpha_threshold].sort_values("alpha_mean")

    def get_diagnostics(self) -> dict[str, float | int]:
        """Return MCMC convergence diagnostics (max R-hat, min bulk ESS, divergences)."""
        self._check_fitted()
        summary = az.summary(
            self.idata,
            var_names=["theta", "alpha", "beta", "gamma"],
            ci_prob=0.94,
            ci_kind="hdi",
        )
        divergences = int(self.idata.sample_stats["diverging"].sum().item())
        return {
            "max_rhat": float(summary["r_hat"].max()),
            "min_ess_bulk": float(summary["ess_bulk"].min()),
            "divergences": divergences,
        }

    def compute_ppc_summary(self, df: pd.DataFrame, hdi_prob: float = 0.94) -> pd.DataFrame:
        """Compare observed per-model faithfulness against posterior predictive replicates."""
        self._check_fitted()
        y_rep = (
            self.idata.posterior_predictive["y"]
            .stack(sample=("chain", "draw"))
            .transpose("sample", "obs")
            .to_numpy()
        )
        model_ids = df["model_id"].to_numpy()
        y_obs = df["outcome"].to_numpy(dtype=float)

        alpha_q = (1.0 - hdi_prob) / 2.0
        rows = []
        for m in self._model_names:
            mask = model_ids == m
            obs_acc = float(y_obs[mask].mean())
            rep_acc = y_rep[:, mask].mean(axis=1)
            low, high = np.quantile(rep_acc, [alpha_q, 1.0 - alpha_q])
            rows.append(
                {
                    "model_id": str(m),
                    "observed_acc": obs_acc,
                    "ppc_mean_acc": float(rep_acc.mean()),
                    "ppc_low": float(low),
                    "ppc_high": float(high),
                    "in_ppc_interval": bool(low <= obs_acc <= high),
                }
            )
        return pd.DataFrame(rows).sort_values("observed_acc", ascending=False).reset_index(drop=True)

    @classmethod
    def compare_ablations(
        cls,
        df: pd.DataFrame,
        draws: int = 800,
        tune: int = 600,
        chains: int = 2,
        random_seed: int = 42,
    ) -> pd.DataFrame:
        """Compare 2PL+Bias against 2PL (no judge bias) and 1PL+Bias using PSIS-LOO."""
        specs = {
            "2PL + Judge Bias": (True, True),
            "2PL (No Judge Bias)": (True, False),
            "1PL + Judge Bias": (False, True),
        }
        idatas: dict[str, az.InferenceData] = {}
        for name, (use_disc, use_bias) in specs.items():
            inst = cls()
            inst.build_model(df, use_discrimination=use_disc, use_judge_bias=use_bias)
            idatas[name] = inst.fit(
                df, draws=draws, tune=tune, chains=chains, random_seed=random_seed
            )
        return az.compare(idatas)

    def _check_fitted(self) -> None:
        if self.idata is None:
            raise ValueError("Model not fitted")
