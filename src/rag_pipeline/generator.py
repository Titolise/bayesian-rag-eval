from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import litellm
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

litellm.suppress_debug_info = True

@dataclass(frozen = True)
class RAGConfig:
    """
    Configuration for the RAG pipeline.
    """
    model_id: str
    llm_model: str
    retriever_type: str
    temperature: float = 0.0
    max_tokens: int = 512

@dataclass
class GenerationResult:
    query_id: str
    model_id: str
    question: str
    context: str
    answer: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float


SYSTEM_PROMPT= """You are a precise and rigorous technical assistant.
Answer the question using EXCLUSIVELY the information provided in the CONTEXT.
Rules:
1. Do not add external knowledge, hypotheses, or deductions not supported by the text.
2. If the context does not contain sufficient information to answer, explicitly state: "Information not present in the provided context."
3. Be concise and cite the exact data found in the text."""

class RAGGenerator:
    @staticmethod
    def _build_prompt(question: str, retriever_chunks: list[str]) -> tuple[str, list[dict[str, str]]]:
        context_block = "\n\n---\n\n".join(
            f"[Document {idx + 1}]\n{chunk}"
            for idx, chunk in enumerate(retriever_chunks)
        )
        user_prompt = f"Context:\n{context_block}\n\nQuestion:\n{question}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        return context_block, messages

    @staticmethod
    def _to_result(
        response: Any,
        config: RAGConfig,
        query_id: str,
        question: str,
        context_block: str,
        latency_ms: float,
    ) -> GenerationResult:
        answer = response.choices[0].message.content.strip()
        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0))
        completion_tokens = int(getattr(usage, "completion_tokens", 0))

        try:
            cost_usd = float(litellm.completion_cost(completion_response=response))
        except Exception:
            cost_usd = 0.0

        return GenerationResult(
            query_id=query_id,
            model_id=config.model_id,
            question=question,
            context=context_block,
            answer=answer,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def generate(
        self,
        config: RAGConfig,
        query_id: str,
        question: str,
        retriever_chunks: list[str],
    ) -> GenerationResult:
        context_block, messages = self._build_prompt(question, retriever_chunks)
        t0 = time.perf_counter()
        response: Any = litellm.completion(
            model=config.llm_model,
            messages=messages,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._to_result(response, config, query_id, question, context_block, latency_ms)

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def agenerate(
        self,
        config: RAGConfig,
        query_id: str,
        question: str,
        retriever_chunks: list[str],
    ) -> GenerationResult:
        context_block, messages = self._build_prompt(question, retriever_chunks)
        t0 = time.perf_counter()
        response: Any = await litellm.acompletion(
            model=config.llm_model,
            messages=messages,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._to_result(response, config, query_id, question, context_block, latency_ms)
