"""Tests for sentence-aware text chunking."""

import unittest

from chunking import chunk_text


class ChunkTextTests(unittest.TestCase):
    """Check chunk boundaries, overlap, and invalid input."""

    def test_keeps_sentences_and_overlaps_by_one_sentence(self) -> None:
        text = "A red fox runs. It jumps high. A blue bird flies."

        chunks = chunk_text(text, chunk_size=36, overlap_sentences=1)

        self.assertEqual(
            chunks,
            [
                "A red fox runs. It jumps high.",
                "It jumps high. A blue bird flies.",
            ],
        )
        self.assertTrue(all(len(chunk) <= 36 for chunk in chunks))

    def test_empty_text_returns_no_chunks(self) -> None:
        self.assertEqual(chunk_text("", chunk_size=36, overlap_sentences=1), [])

    def test_rejects_sentence_longer_than_chunk_size(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("This sentence is too long.", chunk_size=5, overlap_sentences=0)

    def test_rejects_negative_overlap(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("A sentence.", chunk_size=36, overlap_sentences=-1)


if __name__ == "__main__":
    unittest.main()