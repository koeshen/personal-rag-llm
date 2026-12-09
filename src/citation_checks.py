"""Small checks for citation labels in generated answers."""

import re


def extract_citation_ids(text: str) -> set[str]:
    """Find bracketed chunk-style IDs in text, such as [embeddings-001]."""
    return set(re.findall(r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]", text))


def citations_reference_context(answer: str, context: str) -> bool:
    """Check that the answer cites IDs present in the supplied context.

    This checks citation labels only. It does not verify that a cited passage
    supports the factual claim.
    """
    answer_ids = extract_citation_ids(answer)
    context_ids = extract_citation_ids(context)

    # Answers without citations should not pass this citation check.
    return bool(answer_ids) and answer_ids.issubset(context_ids)