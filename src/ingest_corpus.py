"""Load demo text documents and create chunks with source metadata."""

from dataclasses import dataclass
from pathlib import Path

from chunking import chunk_text


@dataclass(frozen=True)
class ChunkRecord:
    """A text chunk and the metadata needed to identify its source."""

    chunk_id: str
    source: str
    text: str


def load_chunks(document_dir: Path) -> list[ChunkRecord]:
    """Load sorted text files and return their sentence-aware chunks.

    Each chunk gets an ID based on its filename and position. The source
    filename will help us trace retrieved text back to its document later.
    """
    text_files = sorted(document_dir.glob("*.txt"))
    if not text_files:
        raise FileNotFoundError(f"No .txt documents found in {document_dir}")

    records = []

    for file_path in text_files:
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text, chunk_size=160, overlap_sentences=1)

        for index, chunk in enumerate(chunks, start=1):
            records.append(
                ChunkRecord(
                    chunk_id=f"{file_path.stem}-{index:03d}",
                    source=file_path.name,
                    text=chunk,
                )
            )

    return records


def main() -> None:
    """Load the demo corpus and display chunk metadata, not document text."""
    project_root = Path(__file__).resolve().parents[1]
    document_dir = project_root / "data" / "demo"
    records = load_chunks(document_dir)

    sources = sorted({record.source for record in records})
    print(f"Loaded {len(sources)} documents and created {len(records)} chunks")

    for record in records:
        print(
            f"{record.chunk_id} | {record.source} | "
            f"{len(record.text)} characters"
        )


if __name__ == "__main__":
    main()