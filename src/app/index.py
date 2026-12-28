
# from pathlib import Path
# from xml.parsers.expat import model
# import chromadb
# from sentence_transformers import SentenceTransformer
# from app.ingest.chunker import chunk_semantic
# from app.ingest.models import Chunk
# # from app.ingest.chunker import chunk_words
# from app.ingest.cleaner import clean_text
# # from app.ingest.models import Chunk, Settings
# from app.ingest.reader import load_text_files

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.ingest.chunker_semantic import chunk_semantic
from app.ingest.cleaner_semantic import clean_text
from app.ingest.models import Chunk
from app.ingest.reader import load_text_files

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "corpus"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Embedding and database configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "fastapi_docs"


def create_chunks(model: SentenceTransformer) -> list[Chunk]:
    """Read, clean and split the documentation into semantic chunks."""

    chunks = []

    documents = load_text_files(CORPUS_DIR)

    for source, raw_text in documents:

        # Convert absolute file paths into relative paths.
        source_name = Path(source).relative_to(CORPUS_DIR).as_posix()

        # Clean the documentation text.
        cleaned_text = clean_text(raw_text)

        # Split the cleaned text into semantic chunks.
        text_chunks = chunk_semantic(
            cleaned_text,
            model=model,
            similarity_threshold=0.5,
            min_words=50,
            max_words=300,
        )

        # Create a Chunk object for every text chunk.
        for position, text in enumerate(text_chunks):
            chunk = Chunk(
                id=f"{source_name}#{position}",
                source=source_name,
                position=position,
                text=text,
                word_count=len(text.split()),
            )

            chunks.append(chunk)

    return chunks


def build_index() -> None:
    """Generate embeddings and store documentation chunks in ChromaDB."""

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Creating semantic documentation chunks...")
    chunks = create_chunks(model)

    print(f"Created {len(chunks)} chunks.")

    if not chunks:
        raise ValueError("No documentation chunks were created. Check the corpus.")

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Remove the existing collection to avoid retaining outdated chunks.
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception as exc:
        if "does not exist" not in str(exc).lower():
            raise

    # Create a fresh collection with the embedding model recorded.
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"embedding_model": EMBEDDING_MODEL},
    )

    print("Generating embeddings and storing chunks...")

    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]

        texts = [chunk.text for chunk in batch]

        embeddings = model.encode(
            texts,
            show_progress_bar=False,
        ).tolist()

        collection.add(
            ids=[chunk.id for chunk in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk.source,
                    "position": chunk.position,
                    "word_count": chunk.word_count,
                }
                for chunk in batch
            ],
        )

        indexed_count = min(start + batch_size, len(chunks))
        print(f"Indexed {indexed_count}/{len(chunks)} chunks.")

    print("\nIndexing completed successfully!")
    print(f"Total stored chunks: {collection.count()}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Database location: {CHROMA_DIR}")


if __name__ == "__main__":
    build_index()
