"""Run simple answerability and citation checks on generation cases."""

import json
from pathlib import Path

from citation_checks import citations_reference_context
from context_builder import build_context
from ingest_corpus import load_chunks
from ollama_generation import generate_answer


ABSTENTION_TEXT = "I don't know based on the provided sources"


def main() -> None:
    """Generate answers for labeled cases and print simple quality checks."""
    project_root = Path(__file__).resolve().parents[1]
    cases_path = project_root / "data" / "evaluation" / "generation_cases.json"

    with cases_path.open(encoding="utf-8") as file:
        cases = json.load(file)

    if not cases:
        raise ValueError(f"No generation cases found in {cases_path}")

    records = load_chunks(project_root / "data" / "demo")

    for case in cases:
        query = case["query"]
        expected_answerable = case["answerable"]
        relevant_sources = set(case["relevant_sources"])

        if expected_answerable:
            # Use labeled relevant passages to focus this test on generation.
            evidence_records = [
                record for record in records
                if record.source in relevant_sources
            ]
            if not evidence_records:
                raise ValueError(
                    f"No demo passages found for case {case['id']}"
                )
        else:
            # The full demo corpus has no passage with the exact model weight.
            evidence_records = records

        context = build_context(evidence_records, max_chunks=3)
        answer = generate_answer(query, context)

        citations_valid = citations_reference_context(answer, context)
        abstained = ABSTENTION_TEXT in answer.casefold()

        print(f"\nCase: {case['id']}")
        print(f"Question: {query}")
        print(f"Expected answerable: {expected_answerable}")
        print(f"Citations reference supplied evidence: {citations_valid}")
        if not expected_answerable:
            print(f"Abstention observed: {abstained}")
        print(f"Answer: {answer}")


if __name__ == "__main__":
    main()