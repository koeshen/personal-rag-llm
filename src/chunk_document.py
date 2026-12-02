"""Load a local document and display chunk sizes."""

from pathlib import Path

from chunking import chunk_text


def main() -> None:
    """Load the sample document and print chunk count and sizes."""
    project_root = Path(__file__).resolve().parents[1]
    document_path = project_root / "data" / "raw" / "notes.txt"
    text = document_path.read_text(encoding="utf-8")

    chunks = chunk_text(text, chunk_size=160, overlap_sentences=1)

    print(f"Created {len(chunks)} chunks")
    for index, chunk in enumerate(chunks, start=1):
        print(f"Chunk {index}: {len(chunk)} characters")


if __name__ == "__main__":
    main()