"""Load a local document and inspect sentence-aware text chunks."""

import re


def chunk_text(
    text: str,
    chunk_size: int,
    overlap_sentences: int,
) -> list[str]:
    """Group complete sentences into chunks, optionally sharing sentences.

    Args:
        text: The document text to split.
        chunk_size: Maximum number of characters per chunk.
        overlap_sentences: Number of trailing sentences to share with the next
            chunk.

    Returns:
        Chunks in their original order. Each chunk is at most chunk_size
        characters long.

    Raises:
        ValueError: If the settings are invalid or a sentence exceeds the limit.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative")

    # This simple rule splits at punctuation followed by whitespace.
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]

    chunks = []
    current_sentences = []

    for sentence in sentences:
        if len(sentence) > chunk_size:
            raise ValueError(
                "A sentence is longer than chunk_size; "
                "it needs a different splitting strategy."
            )

        proposed_chunk = " ".join(current_sentences + [sentence])

        if current_sentences and len(proposed_chunk) > chunk_size:
            chunks.append(" ".join(current_sentences))

            # Carry complete trailing sentences forward as context.
            if overlap_sentences:
                current_sentences = current_sentences[-overlap_sentences:]
            else:
                current_sentences = []

            # Drop overlap sentences if they leave no room for the new sentence.
            while (
                current_sentences
                and len(" ".join(current_sentences + [sentence])) > chunk_size
            ):
                current_sentences.pop(0)

        current_sentences.append(sentence)

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks