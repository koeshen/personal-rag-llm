"""Tests for Reciprocal Rank Fusion."""

import unittest

from ingest_corpus import ChunkRecord
from reciprocal_rank_fusion import reciprocal_rank_fusion


class ReciprocalRankFusionTests(unittest.TestCase):
    """Check that multiple rankings are fused consistently."""

    def test_rewards_a_chunk_ranked_first_by_both_retrievers(self) -> None:
        chunk_a = ChunkRecord("a-001", "a.txt", "Chunk A")
        chunk_b = ChunkRecord("b-001", "b.txt", "Chunk B")
        chunk_c = ChunkRecord("c-001", "c.txt", "Chunk C")

        fused = reciprocal_rank_fusion(
            [
                [chunk_a, chunk_b, chunk_c],
                [chunk_a, chunk_c, chunk_b],
            ]
        )

        self.assertEqual(fused[0][0].chunk_id, "a-001")
        self.assertAlmostEqual(fused[0][1], 2 / 61)

    def test_counts_a_chunk_only_once_per_ranking(self) -> None:
        chunk_a = ChunkRecord("a-001", "a.txt", "Chunk A")
        chunk_b = ChunkRecord("b-001", "b.txt", "Chunk B")

        fused = reciprocal_rank_fusion([[chunk_a, chunk_a, chunk_b]])

        chunk_ids = [record.chunk_id for record, _ in fused]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))

    def test_rejects_nonpositive_rrf_constant(self) -> None:
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([], rrf_constant=0)


if __name__ == "__main__":
    unittest.main()