"""Format retrieved passages as labeled evidence for answer generation."""

from ingest_corpus import ChunkRecord


def build_context(chunks: list[ChunkRecord], max_chunks: int = 3) -> str:
    """Format the top unique chunks with citation labels.

    Args:
        chunks: Retrieved chunks ordered from most to least relevant.
        max_chunks: Maximum number of chunks to include.

    Returns:
        Passage text labeled with its chunk ID and source filename.

    Raises:
        ValueError: If no chunks are provided or max_chunks is not positive.
    """
    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than zero")
    if not chunks:
        raise ValueError("At least one retrieved chunk is required")

    passages = []
    seen_chunk_ids = set()

    for chunk in chunks:
        # A duplicate should not take up space in the answer context.
        if chunk.chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk.chunk_id)
        passages.append(
            f"[{chunk.chunk_id}] Source: {chunk.source}\n{chunk.text}"
        )

        if len(passages) == max_chunks:
            break

    return "\n\n".join(passages)