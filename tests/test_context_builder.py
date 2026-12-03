"""Tests for formatting retrieved chunks as answer context."""

import unittest

from context_builder import build_context
from ingest_corpus import ChunkRecord


class BuildContextTests(unittest.TestCase):
    """Check that context preserves source labels and retrieval order."""

    def test_formats_chunk_ids_sources_and_text(self) -> None:
        chunk = ChunkRecord("notes-001", "notes.txt", "Example passage.")

        context = build_context([chunk])

        self.assertEqual(
            context,
            "[notes-001] Source: notes.txt\nExample passage.",
        )

    def test_limits_to_unique_chunks_in_rank_order(self) -> None:
        first = ChunkRecord("a-001", "a.txt", "First.")
        second = ChunkRecord("b-001", "b.txt", "Second.")

        context = build_context([first, first, second], max_chunks=2)

        self.assertIn("[a-001]", context)
        self.assertIn("[b-001]", context)
        self.assertEqual(context.count("[a-001]"), 1)
        self.assertLess(context.index("[a-001]"), context.index("[b-001]"))

    def test_rejects_empty_input_and_invalid_limit(self) -> None:
        with self.assertRaises(ValueError):
            build_context([])

        with self.assertRaises(ValueError):
            build_context(
                [ChunkRecord("a-001", "a.txt", "Text.")],
                max_chunks=0,
            )


if __name__ == "__main__":
    unittest.main()