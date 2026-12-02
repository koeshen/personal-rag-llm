from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
document_path = project_root / "data" / "raw" / "notes.txt"

text = document_path.read_text(encoding="utf-8")

print(f"Loaded: {document_path.name}")
print(f"Character count: {len(text)}")
print("Content:")
print(text)