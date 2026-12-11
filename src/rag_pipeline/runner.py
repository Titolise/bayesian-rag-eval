from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.judges.evaluator import LLMjudge
from src.rag_pipeline.generator import RAGConfig, RAGGenerator

class BenchmarkRunner:
    def __init__(self, output_dir: str | Path = "data/results") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gen_path = self.output_dir / "generations.parquet"
        self.eval_path = self.output_dir / "evaluations.parquet"

    def run_generations(
        self,
        queries: list[dict],
        configs: list[RAGConfig],
        generator: RAGGenerator
    ) -> pd.DataFrame:
        existing = pd.read_parquet(self.gen_path) if self.gen_path.exists() else pd.DataFrame()
        done_keys = (
            set(zip(existing["query_id"], existing["model_id"])) if not existing.empty else set()
        )
        new_rows: list[dict] = []
        for q in queries:
            for cfg in configs:
                key = (q["query_id"], cfg.model_id)
                if key in done_keys:
                    continue
                chunks = q["chunks_by_retriever"][cfg.retriever_type]
                res = generator.generate(
                    config=cfg,
                    query_id=q["query_id"],
                    question=q["question"],
                    retriever_chunks=chunks,
                )
                new_rows.append(asdict(res))

                if len(new_rows) >= 10:
                    existing = self._append_parquet(existing, new_rows, self.gen_path)
                    new_rows.clear()

        if new_rows:
            existing = self._append_parquet(existing, new_rows, self.gen_path)
        return existing

    def run_evaluations(
        self,
        generations_df: pd.DataFrame,
        judges: list[LLMjudge],
    ) -> pd.DataFrame:
        existing = pd.read_parquet(self.eval_path) if self.eval_path.exists() else pd.DataFrame()
        done_keys = (
            set(zip(existing["query_id"], existing["model_id"], existing["judge_id"]))
            if not existing.empty
            else set()
        )
        new_rows: list[dict] = []
        for row in generations_df.itertuples(index=False):
            for judge in judges:
                key = (row.query_id, row.model_id, judge.judge_id)
                if key in done_keys:
                    continue
                verdict = judge.evaluate(
                    query_id=row.query_id,
                    model_id=row.model_id,
                    question=row.question,
                    context=row.context,
                    answer=row.answer,
                )
                new_rows.append(asdict(verdict))

                if len(new_rows) >= 10:
                    existing = self._append_parquet(existing, new_rows, self.eval_path)
                    new_rows.clear()

        if new_rows:
            existing = self._append_parquet(existing, new_rows, self.eval_path)
        return existing

    async def run_generations_async(
        self,
        queries: list[dict],
        configs: list[RAGConfig],
        generator: RAGGenerator,
        max_concurrency: int = 8,
    ) -> pd.DataFrame:
        """Run RAG generations concurrently with semaphore-bounded rate limiting."""
        existing = pd.read_parquet(self.gen_path) if self.gen_path.exists() else pd.DataFrame()
        done_keys = (
            set(zip(existing["query_id"], existing["model_id"])) if not existing.empty else set()
        )
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _run_one(q: dict, cfg: RAGConfig) -> dict:
            chunks = q["chunks_by_retriever"][cfg.retriever_type]
            async with semaphore:
                res = await generator.agenerate(
                    config=cfg,
                    query_id=q["query_id"],
                    question=q["question"],
                    retriever_chunks=chunks,
                )
            return asdict(res)

        tasks = [
            asyncio.create_task(_run_one(q, cfg))
            for q in queries
            for cfg in configs
            if (q["query_id"], cfg.model_id) not in done_keys
        ]
        new_rows: list[dict] = []
        for coro in asyncio.as_completed(tasks):
            new_rows.append(await coro)
            if len(new_rows) >= 10:
                existing = self._append_parquet(existing, new_rows, self.gen_path)
                new_rows.clear()
        if new_rows:
            existing = self._append_parquet(existing, new_rows, self.gen_path)
        return existing

    async def run_evaluations_async(
        self,
        generations_df: pd.DataFrame,
        judges: list[LLMjudge],
        max_concurrency: int = 8,
    ) -> pd.DataFrame:
        """Run LLM-as-a-judge evaluations concurrently with semaphore-bounded rate limiting."""
        existing = pd.read_parquet(self.eval_path) if self.eval_path.exists() else pd.DataFrame()
        done_keys = (
            set(zip(existing["query_id"], existing["model_id"], existing["judge_id"]))
            if not existing.empty
            else set()
        )
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _run_one(row: tuple, judge: LLMjudge) -> dict:
            async with semaphore:
                verdict = await judge.aevaluate(
                    query_id=row.query_id,
                    model_id=row.model_id,
                    question=row.question,
                    context=row.context,
                    answer=row.answer,
                )
            return asdict(verdict)

        tasks = [
            asyncio.create_task(_run_one(row, judge))
            for row in generations_df.itertuples(index=False)
            for judge in judges
            if (row.query_id, row.model_id, judge.judge_id) not in done_keys
        ]
        new_rows: list[dict] = []
        for coro in asyncio.as_completed(tasks):
            new_rows.append(await coro)
            if len(new_rows) >= 10:
                existing = self._append_parquet(existing, new_rows, self.eval_path)
                new_rows.clear()
        if new_rows:
            existing = self._append_parquet(existing, new_rows, self.eval_path)
        return existing

    @staticmethod
    def _append_parquet(
        existing: pd.DataFrame,
        new_rows: list[dict],
        path: Path,
    ) -> pd.DataFrame:
        updated = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        updated.to_parquet(path, index=False)
        return updated
