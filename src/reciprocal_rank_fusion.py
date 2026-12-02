"""Combine ranked chunk lists using Reciprocal Rank Fusion."""

from ingest_corpus import ChunkRecord


def reciprocal_rank_fusion(
    ranked_lists: list[list[ChunkRecord]],
    rrf_constant: int = 60,
) -> list[tuple[ChunkRecord, float]]:
    """Fuse rankings, giving chunks a score based on their rank in each list.

    Each chunk contributes at most once per ranked list. Ranks start at 1;
    a smaller rank (closer to the top) contributes a larger score.
    """
    if rrf_constant <= 0:
        raise ValueError("rrf_constant must be greater than zero")

    scores: dict[str, float] = {}
    records_by_id: dict[str, ChunkRecord] = {}

    for ranked_list in ranked_lists:
        seen_in_list = set()

        for rank, record in enumerate(ranked_list, start=1):
            if record.chunk_id in seen_in_list:
                continue

            seen_in_list.add(record.chunk_id)
            records_by_id[record.chunk_id] = record
            scores[record.chunk_id] = scores.get(record.chunk_id, 0.0) + (
                1 / (rrf_constant + rank)
            )

    fused_results = [
        (records_by_id[chunk_id], score)
        for chunk_id, score in scores.items()
    ]
    return sorted(fused_results, key=lambda result: result[1], reverse=True)