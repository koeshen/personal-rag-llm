"""Evaluate local dense-vector retrieval on the demo corpus."""

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from ingest_corpus import load_chunks
from retrieval_metrics import recall_at_k


def main() -> None:
    """Embed the corpus and evaluate semantic retrieval."""
    project_root = Path(__file__).resolve().parents[1]
    records = load_chunks(project_root / "data" / "demo")

    if not records:
        raise ValueError("The demo corpus contains no non-empty chunks")

    # The first run downloads this model; subsequent runs use the local cache.
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print(f"Model device: {model.device}")

    corpus_embeddings = model.encode(
        [record.text for record in records],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    print(f"Corpus embedding shape: {corpus_embeddings.shape}")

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

        query_embedding = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # Normalized vectors make their dot product equal cosine similarity.
        similarity_scores = query_embedding @ corpus_embeddings.T
        ranked_results = sorted(
            zip(records, similarity_scores, strict=True),
            key=lambda result: result[1],
            reverse=True,
        )[: max(k_values)]

        print(f"\nQuery: {query}")
        for record, score in ranked_results:
            print(f"{score:.3f} | {record.chunk_id} | {record.source}")

        retrieved_sources = [
            record.source for record, _ in ranked_results
        ]
        for k in k_values:
            score = recall_at_k(retrieved_sources, relevant_sources, k)
            recall_totals[k] += score
            print(f"Recall@{k}: {score:.2f}")

    print("\nAverage source-level recall:")
    for k in k_values:
        average = recall_totals[k] / len(evaluation_cases)
        print(f"Recall@{k}: {average:.2f}")


if __name__ == "__main__":
    main()