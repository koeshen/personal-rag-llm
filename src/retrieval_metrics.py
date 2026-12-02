"""Metrics shared by the retrieval baselines."""


def recall_at_k(
    retrieved_sources: list[str],
    relevant_sources: set[str],
    k: int,
) -> float:
    """Return the fraction of relevant sources present in the top k results."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sources:
        raise ValueError("Each evaluation query needs a relevant source")

    top_sources = set(retrieved_sources[:k])
    return len(top_sources & relevant_sources) / len(relevant_sources)