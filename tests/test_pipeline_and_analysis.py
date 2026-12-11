from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import pytest

from src.judges.evaluator import LLMjudge
from src.rag_pipeline.generator import RAGConfig, RAGGenerator
from src.rag_pipeline.runner import BenchmarkRunner
from src.stats_models.irt_model import HierarchicalRAGRT
from src.stats_models.pareto import compute_cost_quality_frontier
from src.stats_models.visualize import plot_portfolio_figure
from tests.test_irt_recovery import simulate_rag_benchmark


def test_irt_unfitted_raises() -> None:
    irt = HierarchicalRAGRT()
    with pytest.raises(ValueError, match="Model not fitted"):
        irt.get_ability_summary()
    with pytest.raises(ValueError, match="Model not fitted"):
        irt.compute_dominance_matrix()
    with pytest.raises(ValueError, match="Model not fitted"):
        irt.get_noisy_queries()
    with pytest.raises(ValueError, match="Model not fitted"):
        irt.get_diagnostics()


def test_irt_downstream_pareto_and_visualization(tmp_path: Path) -> None:
    df_sim, _ = simulate_rag_benchmark(n_queries=30, n_models=4, n_judges=2, seed=7)
    irt = HierarchicalRAGRT()
    idata = irt.fit(df_sim, draws=300, tune=300, chains=2, random_seed=42)

    ability_df = irt.get_ability_summary()
    assert len(ability_df) == 4

    dominance_df = irt.compute_dominance_matrix()
    assert dominance_df.shape == (4, 4)
    assert np.allclose(np.diag(dominance_df.to_numpy()), 0.5)

    noisy_df = irt.get_noisy_queries(alpha_threshold=10.0)
    assert len(noisy_df) == 30

    diag = irt.get_diagnostics()
    assert "max_rhat" in diag and "min_ess_bulk" in diag and "divergences" in diag

    gen_rows = []
    for q in df_sim["query_id"].unique():
        for idx, m in enumerate(sorted(df_sim["model_id"].unique())):
            gen_rows.append(
                {
                    "query_id": q,
                    "model_id": m,
                    "cost_usd": 0.0002 * (idx + 1),
                    "latency_ms": 200.0 + 50.0 * idx,
                }
            )
    gen_df = pd.DataFrame(gen_rows)

    pareto_df = compute_cost_quality_frontier(idata, gen_df, hdi_prob=0.94)
    expected_cols = {
        "model_id",
        "theta_mean",
        "theta_sd",
        "theta_hdi_low",
        "theta_hdi_high",
        "pareto_prob",
        "cost_per_1k_usd",
        "latency_p50_ms",
    }
    assert expected_cols.issubset(pareto_df.columns)
    assert ((pareto_df["pareto_prob"] >= 0.0) & (pareto_df["pareto_prob"] <= 1.0)).all()

    fig_path = tmp_path / "portfolio.png"
    plot_portfolio_figure(idata=idata, eval_df=df_sim, pareto_df=pareto_df, output_path=fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 10_000


def test_llm_judge_evaluate_parses_verdict() -> None:
    payload = {
        "extracted_claims": ["Revenue grew 10%."],
        "unsupported_operations": ["Assumed 2025 margin"],
        "reasoning": "One unsupported extrapolation.",
        "is_faithful": False,
    }
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```json\n{json.dumps(payload)}\n```"))],
    )
    with (
        patch("src.judges.evaluator.litellm.completion", return_value=fake_response),
        patch("src.judges.evaluator.litellm.completion_cost", return_value=0.00015),
    ):
        judge = LLMjudge("Judge_Test", "gpt-4o-mini")
        rec = judge.evaluate("FIN_000", "Model_A", "What grew?", "Revenue grew 10%.", "Revenue grew 10% and 2025 margin.")

    assert rec.outcome == 0
    assert isinstance(rec.outcome, int)
    assert rec.unsupported_count == 1
    assert rec.judge_cost_usd == pytest.approx(0.00015)


def test_benchmark_runner_resume_deduplication(tmp_path: Path) -> None:
    queries = [
        {
            "query_id": "Q1",
            "question": "What is X?",
            "chunks_by_retriever": {"dense": ["X is 1."]},
        }
    ]
    configs = [RAGConfig("M1", "gpt-4o-mini", "dense")]

    fake_gen_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="X is 1."))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    with (
        patch("src.rag_pipeline.generator.litellm.completion", return_value=fake_gen_response),
        patch("src.rag_pipeline.generator.litellm.completion_cost", return_value=0.0001),
    ):
        runner = BenchmarkRunner(output_dir=tmp_path)
        gen_df_1 = runner.run_generations(queries, configs, RAGGenerator())
        gen_df_2 = runner.run_generations(queries, configs, RAGGenerator())
    assert len(gen_df_1) == 1
    assert len(gen_df_2) == 1

    fake_eval_payload = {
        "extracted_claims": ["X is 1."],
        "unsupported_operations": [],
        "reasoning": "Supported.",
        "is_faithful": True,
    }
    fake_eval_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(fake_eval_payload)))],
    )
    judges = [LLMjudge("J1", "gpt-4o-mini"), LLMjudge("J2", "gpt-4o-mini")]
    with (
        patch("src.judges.evaluator.litellm.completion", return_value=fake_eval_response),
        patch("src.judges.evaluator.litellm.completion_cost", return_value=0.0001),
    ):
        eval_df_1 = runner.run_evaluations(gen_df_1, judges[:1])
        eval_df_2 = runner.run_evaluations(gen_df_1, judges)
    assert len(eval_df_1) == 1
    assert len(eval_df_2) == 2
    assert set(eval_df_2["judge_id"]) == {"J1", "J2"}


def test_benchmark_runner_async_generations_and_evaluations(tmp_path: Path) -> None:
    queries = [
        {
            "query_id": f"Q{i}",
            "question": f"Question {i}?",
            "chunks_by_retriever": {"dense": [f"Fact {i}."]},
        }
        for i in range(4)
    ]
    configs = [RAGConfig("M1", "gpt-4o-mini", "dense")]

    fake_gen_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Fact."))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    fake_eval_payload = {
        "extracted_claims": ["Fact."],
        "unsupported_operations": [],
        "reasoning": "Supported.",
        "is_faithful": True,
    }
    fake_eval_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(fake_eval_payload)))],
    )

    runner = BenchmarkRunner(output_dir=tmp_path)
    judges = [LLMjudge("J1", "gpt-4o-mini"), LLMjudge("J2", "gpt-4o-mini")]

    async def _run() -> tuple[pd.DataFrame, pd.DataFrame]:
        with (
            patch(
                "src.rag_pipeline.generator.litellm.acompletion",
                new=AsyncMock(return_value=fake_gen_response),
            ),
            patch("src.rag_pipeline.generator.litellm.completion_cost", return_value=0.0001),
        ):
            gen_df = await runner.run_generations_async(
                queries, configs, RAGGenerator(), max_concurrency=3
            )
        with (
            patch(
                "src.judges.evaluator.litellm.acompletion",
                new=AsyncMock(return_value=fake_eval_response),
            ),
            patch("src.judges.evaluator.litellm.completion_cost", return_value=0.0001),
        ):
            eval_df = await runner.run_evaluations_async(gen_df, judges, max_concurrency=3)
        return gen_df, eval_df

    gen_df, eval_df = asyncio.run(_run())
    assert len(gen_df) == 4
    assert len(eval_df) == 8


def test_ppc_and_ablation_loo_comparison() -> None:
    df_sim, _ = simulate_rag_benchmark(n_queries=30, n_models=4, n_judges=2, seed=11)
    irt = HierarchicalRAGRT()
    irt.fit(df_sim, draws=300, tune=300, chains=2, random_seed=42)

    ppc_df = irt.compute_ppc_summary(df_sim)
    assert len(ppc_df) == 4
    assert ppc_df["in_ppc_interval"].mean() >= 0.75

    loo_df = HierarchicalRAGRT.compare_ablations(
        df_sim, draws=300, tune=300, chains=2, random_seed=42
    )
    assert len(loo_df) == 3
    assert set(loo_df.index) == {
        "2PL + Judge Bias",
        "2PL (No Judge Bias)",
        "1PL + Judge Bias",
    }
