from pathlib import Path

from sentence_transformers import SentenceTransformer

from app.ingest.chunker_semantic import chunk_semantic
from app.ingest.cleaner_semantic import clean_text

# Select one document for testing
file_path = Path("corpus/tutorial/handling-errors.md")

# Load and clean the document
raw_text = file_path.read_text(encoding="utf-8")
cleaned_text = clean_text(raw_text)

# Load the same embedding model used by the project
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Generate semantic chunks
chunks = chunk_semantic(
    cleaned_text,
    model=model,
    similarity_threshold=0.5,
    min_words=50,
    max_words=300,
)

# Display the results
print(f"Document: {file_path}")
print(f"Total chunks generated: {len(chunks)}")

for index, chunk in enumerate(chunks, start=1):
    word_count = len(chunk.split())

    print(f"\n{'=' * 80}")
    print(f"CHUNK {index} | Words: {word_count}")
    print(f"{'=' * 80}")
    print(chunk)
