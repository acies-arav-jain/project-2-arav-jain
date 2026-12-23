
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "fastapi_docs"


class Retriever:
    """Retrieve relevant documentation chunks from ChromaDB."""

    def __init__(self) -> None:
        # Connect to the existing vector database.
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))

        self.collection = client.get_or_create_collection(
            name=COLLECTION_NAME
        )

        if self.collection.count() == 0:
            raise RuntimeError(
                "The ChromaDB collection is empty. "
                "Run the indexing script first."
            )

        # Check that indexing and retrieval use the same model.
        stored_model = (self.collection.metadata or {}).get(
            "embedding_model"
        )

        if stored_model != EMBEDDING_MODEL:
            raise ValueError(
                f"Embedding model mismatch: index uses {stored_model}, "
                f"but retrieval expects {EMBEDDING_MODEL}."
            )

        # Load the embedding model once when the Retriever is created.
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return the top-k documentation chunks for a question."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Convert the question into an embedding.
        question_embedding = self.model.encode(
            [question]
        )[0].tolist()

        # Retrieve the closest document vectors.
        results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved_chunks = []

        for chunk_id, document, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            strict=True,
        ):
            retrieved_chunks.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "source": metadata["source"],
                    "position": metadata["position"],
                    "score": distance,
                }
            )

        return retrieved_chunks
