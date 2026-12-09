"""Compare BM25, dense, and hybrid retrieval on the demo corpus."""

import json
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest_corpus import load_chunks
from reciprocal_rank_fusion import reciprocal_rank_fusion
from retrieval_metrics import recall_at_k
from retrieve_bm25 import rank_chunks, tokenize

from context_builder import build_context
from citation_checks import citations_reference_context

from ollama_generation import generate_answer


def main() -> None:
    """Evaluate the three retrieval methods on the labeled queries."""
    project_root = Path(__file__).resolve().parents[1]
    records = load_chunks(project_root / "data" / "demo")

    if not records:
        raise ValueError("The demo corpus contains no non-empty chunks")

    tokenized_corpus = [tokenize(record.text) for record in records]
    bm25 = BM25Okapi(tokenized_corpus)

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print(f"Model device: {model.device}")
    corpus_embeddings = model.encode(
        [record.text for record in records],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    print(f"Corpus embedding shape: {corpus_embeddings.shape}")

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

    evaluation_path = (
        project_root / "data" / "evaluation" / "retrieval_queries.json"
    )
    with evaluation_path.open(encoding="utf-8") as file:
        evaluation_cases = json.load(file)

    if not evaluation_cases:
        raise ValueError("The evaluation set contains no queries")

    k_values = (1, 3)
    candidate_k = len(records)
    method_names = ("BM25", "Dense", "Hybrid", "Reranked")
    recall_totals = {
        method: {k: 0.0 for k in k_values}
        for method in method_names
    }

    for case in evaluation_cases:
        query = case["query"]
        relevant_sources = set(case["relevant_sources"])

        # Rank the whole tiny corpus so RRF can combine every candidate.
        bm25_results = rank_chunks(query, records, bm25, top_k=candidate_k)

        query_embedding = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        dense_scores = query_embedding @ corpus_embeddings.T
        dense_results = sorted(
            zip(records, dense_scores, strict=True),
            key=lambda result: result[1],
            reverse=True,
        )[:candidate_k]

        # Rerank unique candidates from both first-stage retrievers.
        candidate_records = []
        seen_chunk_ids = set()

        for record, _ in [*bm25_results[:3], *dense_results[:3]]:
            if record.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(record.chunk_id)
                candidate_records.append(record)

        reranker_scores = reranker.predict(
            [(query, record.text) for record in candidate_records]
        )
        reranked_results = sorted(
            zip(candidate_records, reranker_scores, strict=True),
            key=lambda result: result[1],
            reverse=True,
        )

        # RRF combines ranks, not the differently scaled BM25 and cosine scores.
        hybrid_results = reciprocal_rank_fusion(
            [
                [record for record, _ in bm25_results],
                [record for record, _ in dense_results],
            ]
        )

        ranked_chunks = {
            "BM25": [record for record, _ in bm25_results],
            "Dense": [record for record, _ in dense_results],
            "Hybrid": [record for record, _ in hybrid_results],
            "Reranked": [record for record, _ in reranked_results],
        }

        print(f"\nQuery: {query}")
        for method in method_names:
            top_ids = [record.chunk_id for record in ranked_chunks[method][:3]]
            print(f"{method} top 3: {', '.join(top_ids)}")

        # Preview the evidence that a later generation step could receive.
        context = build_context(ranked_chunks["Reranked"][:3], max_chunks=3)
        print("\nEvidence context preview:")
        print(context)
        answer = generate_answer(query, context)
        print(f"\nGenerated answer: {answer}")

        citation_labels_valid = citations_reference_context(answer, context)
        print(f"Citations reference evidence labels: {citation_labels_valid}")

        for k in k_values:
            query_recalls = {}
            for method in method_names:
                sources = [record.source for record in ranked_chunks[method]]
                score = recall_at_k(sources, relevant_sources, k)
                recall_totals[method][k] += score
                query_recalls[method] = score

            print(
                f"Recall@{k}: "
                + " | ".join(
                    f"{method} {query_recalls[method]:.2f}"
                    for method in method_names
                )
            )

    print("\nAverage source-level recall:")
    for k in k_values:
        averages = {
            method: recall_totals[method][k] / len(evaluation_cases)
            for method in method_names
        }
        print(
            f"Recall@{k}: "
            + " | ".join(
                f"{method} {averages[method]:.2f}"
                for method in method_names
            )
        )


if __name__ == "__main__":
    main()