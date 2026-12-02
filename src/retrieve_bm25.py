"""Evaluate BM25 retrieval on a small labeled question set."""

import json
import re
from pathlib import Path

from ingest_corpus import ChunkRecord, load_chunks
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens for lexical search."""
    return re.findall(r"\w+", text.casefold())


def rank_chunks(
    query: str,
    records: list[ChunkRecord],
    bm25: BM25Okapi,
    top_k: int,
) -> list[tuple[ChunkRecord, float]]:
    """Return the highest-scoring chunks for a query."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    query_tokens = tokenize(query)
    if not query_tokens:
        raise ValueError("The query contains no searchable words")

    scores = bm25.get_scores(query_tokens)
    ranked_results = sorted(
        zip(records, scores, strict=True),
        key=lambda result: result[1],
        reverse=True,
    )
    return ranked_results[:top_k]


def recall_at_k(
    ranked_results: list[tuple[ChunkRecord, float]],
    relevant_sources: set[str],
    k: int,
) -> float:
    """Calculate the fraction of relevant sources found in the top k chunks."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sources:
        raise ValueError("Each evaluation query needs a relevant source")

    # A source counts once even if multiple overlapping chunks come from it.
    retrieved_sources = {
        record.source for record, _ in ranked_results[:k]
    }
    return len(retrieved_sources & relevant_sources) / len(relevant_sources)


def main() -> None:
    """Run the labeled queries and report source-level Recall@k."""
    project_root = Path(__file__).resolve().parents[1]
    records = load_chunks(project_root / "data" / "demo")

    if not records:
        raise ValueError("The demo corpus contains no non-empty chunks")

    tokenized_corpus = [tokenize(record.text) for record in records]
    print(f"Loaded {len(records)} chunks from {len(tokenized_corpus)} documents")
    bm25 = BM25Okapi(tokenized_corpus)

    evaluation_path = (
        project_root / "data" / "evaluation" / "retrieval_queries.json"
    )
    with evaluation_path.open(encoding="utf-8") as file:
        evaluation_cases = json.load(file)

    if not evaluation_cases:
        raise ValueError("The evaluation set contains no queries")

    k_values = (1, 3)
    recall_totals = {k: 0.0 for k in k_values}

    for case in evaluation_cases:
        query = case["query"]
        relevant_sources = set(case["relevant_sources"])
        ranked_results = rank_chunks(
            query,
            records,
            bm25,
            top_k=max(k_values),
        )

        print(f"\nQuery: {query}")
        for record, score in ranked_results:
            print(f"{score:.3f} | {record.chunk_id} | {record.source}")

        for k in k_values:
            score = recall_at_k(ranked_results, relevant_sources, k)
            recall_totals[k] += score
            print(f"Recall@{k}: {score:.2f}")

    print("\nAverage source-level recall:")
    for k in k_values:
        average = recall_totals[k] / len(evaluation_cases)
        print(f"Recall@{k}: {average:.2f}")


if __name__ == "__main__":
    main()