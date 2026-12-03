"""Tests for preparing prompts for local answer generation."""

import unittest

from ollama_generation import build_messages


class BuildMessagesTests(unittest.TestCase):
    """Check that prompts include the question and evidence instructions."""

    def test_includes_question_context_and_citation_guidance(self) -> None:
        messages = build_messages(
            "What is an embedding?",
            "[embeddings-001] Text becomes a numerical vector.",
        )

        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("exact chunk ID", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("What is an embedding?", messages[1]["content"])
        self.assertIn("[embeddings-001]", messages[1]["content"])

    def test_rejects_empty_question_or_context(self) -> None:
        with self.assertRaises(ValueError):
            build_messages("", "Some evidence.")

        with self.assertRaises(ValueError):
            build_messages("A question?", "  ")


if __name__ == "__main__":
    unittest.main()