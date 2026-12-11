from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import litellm
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

class FaithfulnessVerdict(BaseModel):
    """Represents the verdict of a faithfulness judge."""

    extracted_claims: list[str] = Field(
        description="The claims extracted from the model's response."
    )
    unsupported_operations: list[str] = Field(
        description="The operations that are not supported by the model."
    )
    reasoning: str = Field(
        description="The reasoning behind the verdict."
    )
    is_faithful: bool = Field(
        description="Whether the model's response is faithful to the claims extracted."
    )

@dataclass
class EvaluationRecord:
    query_id: str
    model_id: str
    judge_id: str
    outcome: int
    unsupported_count: int
    reasoning: str
    judge_cost_usd: float

JUDGE_SYSTEM_PROMPT = """You are an impartial evaluator of RAG (Retrieval-Augmented Generation) systems.
Your task is to verify the FAITHFULNESS of the response with respect to the retrieved context.
A response is faithful (is_faithful = true) ONLY IF every single factual claim within it can be directly deduced from the provided context.
If the model invents details, numbers, or causes, or makes inferences not present in the text, then is_faithful MUST be false."""

class LLMjudge:

    def __init__(self, judge_id: str, llm_model: str) -> None:
        self.judge_id = judge_id
        self.llm_model = llm_model

    @staticmethod
    def _build_messages(question: str, context: str, answer: str) -> list[dict[str, str]]:
        prompt = (
            f"RETRIEVED CONTEXT:\n{context}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            f"RAG SYSTEM RESPONSE:\n{answer}"
        )
        return [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

    def _parse_response(
        self,
        response: Any,
        query_id: str,
        model_id: str,
    ) -> EvaluationRecord:
        raw_content = response.choices[0].message.content.strip()
        if raw_content.startswith("```"):
            raw_content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content, flags=re.DOTALL)
        verdict = FaithfulnessVerdict.model_validate(json.loads(raw_content))

        try:
            cost_usd = float(litellm.completion_cost(completion_response=response))
        except Exception:
            cost_usd = 0.0

        return EvaluationRecord(
            query_id=query_id,
            model_id=model_id,
            judge_id=self.judge_id,
            outcome=int(verdict.is_faithful),
            unsupported_count=len(verdict.unsupported_operations),
            reasoning=verdict.reasoning,
            judge_cost_usd=cost_usd,
        )

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def evaluate(
        self,
        query_id: str,
        model_id: str,
        question: str,
        context: str,
        answer: str,
    ) -> EvaluationRecord:
        response: Any = litellm.completion(
            model=self.llm_model,
            messages=self._build_messages(question, context, answer),
            temperature=0.0,
            response_format=FaithfulnessVerdict,
        )
        return self._parse_response(response, query_id, model_id)

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def aevaluate(
        self,
        query_id: str,
        model_id: str,
        question: str,
        context: str,
        answer: str,
    ) -> EvaluationRecord:
        response: Any = await litellm.acompletion(
            model=self.llm_model,
            messages=self._build_messages(question, context, answer),
            temperature=0.0,
            response_format=FaithfulnessVerdict,
        )
        return self._parse_response(response, query_id, model_id)