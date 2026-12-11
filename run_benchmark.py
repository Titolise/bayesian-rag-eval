from dotenv import load_dotenv
load_dotenv()

import asyncio

from datasets import load_dataset
from rank_bm25 import BM25Okapi

from src.judges.evaluator import LLMjudge
from src.rag_pipeline.generator import RAGConfig, RAGGenerator
from src.rag_pipeline.runner import BenchmarkRunner

N_QUERIES = 25  # Porta a 200 per il run definitivo del portfolio


def load_ragbench_sample(n: int = 25) -> list[dict]:
    """
    Scarica un campione di query con documenti recuperati da RAGBench (subset FinQA/TechQA).
    Costruisce due varianti di contesto:
      - 'dense': prime 3 passaggi grezzi
      - 'hybrid': top 3 passaggi riordinati con BM25 sulla query
    """
    ds = load_dataset("rungalileo/ragbench", "finqa", split=f"test[:{n}]")

    queries = []
    for idx, row in enumerate(ds):
        docs: list[str] = row["documents"]
        question: str = row["question"]

        # Contesto base (primi 3 documenti)
        dense_chunks = docs[:3]

        # Contesto riordinato tramite BM25 lexical matching
        tokenized_docs = [doc.lower().split() for doc in docs]
        bm25 = BM25Okapi(tokenized_docs)
        scores = bm25.get_scores(question.lower().split())
        ranked_indices = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        hybrid_chunks = [docs[i] for i in ranked_indices[:3]]

        queries.append(
            {
                "query_id": f"FIN_{idx:03d}",
                "question": question,
                "chunks_by_retriever": {
                    "dense": dense_chunks,
                    "hybrid": hybrid_chunks,
                },
            }
        )
    return queries


async def main() -> None:
    print(f"Caricamento di {N_QUERIES} query da RAGBench...")
    queries = load_ragbench_sample(n=N_QUERIES)

    # Matrice 2 retriever x 3 generatori = 6 configurazioni RAG
    configs = [
        RAGConfig("Base | Llama-3.1-8B", "groq/llama-3.1-8b-instant", "dense"),
        RAGConfig("BM25-Rank | Llama-3.1-8B", "groq/llama-3.1-8b-instant", "hybrid"),
        RAGConfig("Base | Llama-3.3-70B", "groq/llama-3.3-70b-versatile", "dense"),
        RAGConfig("BM25-Rank | Llama-3.3-70B", "groq/llama-3.3-70b-versatile", "hybrid"),
        RAGConfig("Base | GPT-4o-mini", "gpt-4o-mini", "dense"),
        RAGConfig("BM25-Rank | GPT-4o-mini", "gpt-4o-mini", "hybrid"),
    ]

    judges = [
        LLMjudge("Judge_GPT4o_mini", "gpt-4o-mini"),
        LLMjudge("Judge_Llama70B", "groq/llama-3.3-70b-versatile"),
    ]

    runner = BenchmarkRunner(output_dir="data/results")

    print("1/2 Generazione risposte RAG in corso (async)...")
    gen_df = await runner.run_generations_async(queries, configs, RAGGenerator(), max_concurrency=8)
    print(f"Generazioni salvate: {len(gen_df)} righe.")

    print("2/2 Valutazione dei giudici LLM in corso (async)...")
    eval_df = await runner.run_evaluations_async(gen_df, judges, max_concurrency=8)
    print(f"Valutazioni salvate: {len(eval_df)} righe.")


if __name__ == "__main__":
    asyncio.run(main())
