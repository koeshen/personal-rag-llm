"""Tests for checking citation IDs against evidence labels."""

import unittest

from citation_checks import citations_reference_context


class CitationCheckTests(unittest.TestCase):
    """Check that answers reference chunk IDs included in their evidence."""

    def test_accepts_citations_present_in_context(self) -> None:
        context = "[embeddings-001] Evidence one.\n[embeddings-002] Evidence two."
        answer = "A claim [embeddings-001] and another [embeddings-002]."

        self.assertTrue(citations_reference_context(answer, context))

    def test_rejects_unknown_or_missing_citations(self) -> None:
        context = "[embeddings-001] Evidence."
        unknown_id_answer = "A claim [invented-999]."
        uncited_answer = "A claim without a citation."

        self.assertFalse(citations_reference_context(unknown_id_answer, context))
        self.assertFalse(citations_reference_context(uncited_answer, context))


if __name__ == "__main__":
    unittest.main()