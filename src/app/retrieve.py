"""Hybrid retrieval using ChromaDB vector search and BM25 keyword search."""

import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "fastapi_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# RRF constant. A higher value reduces the influence of rank differences.
RRF_K = 60

# Retrieve more candidates from each method before combining their rankings.
CANDIDATE_MULTIPLIER = 4


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens while preserving technical terms."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class Retriever:
    """Retrieve relevant document chunks using hybrid search."""

    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))

        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

        if self.collection.count() == 0:
            raise ValueError("The ChromaDB collection is empty. Run the indexing script first.")

        collection_metadata = self.collection.metadata or {}

        indexed_model = collection_metadata.get("embedding_model")

        if indexed_model and indexed_model != EMBEDDING_MODEL:
            raise ValueError(
                f"Embedding model mismatch: index uses {indexed_model}, "
                f"but retrieval uses {EMBEDDING_MODEL}."
            )

        self.model = SentenceTransformer(EMBEDDING_MODEL)

        # Load all indexed chunks to build the BM25 keyword index.
        stored_chunks = self.collection.get(include=["documents", "metadatas"])

        self.document_ids = stored_chunks["ids"]
        self.documents = stored_chunks["documents"]
        self.metadatas = stored_chunks["metadatas"]

        if not self.documents:
            raise ValueError("No documents were found in the collection.")

        tokenized_documents = [tokenize(document or "") for document in self.documents]

        self.bm25 = BM25Okapi(tokenized_documents)

        # Map document IDs to their positions in the BM25 corpus.
        self.id_to_index = {doc_id: index for index, doc_id in enumerate(self.document_ids)}

    def retrieve(self, question: str, top_k: int = 5) -> list[dict]:
        """Retrieve and rank chunks using vector search and BM25."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        total_documents = len(self.documents)

        candidate_k = min(
            top_k * CANDIDATE_MULTIPLIER,
            total_documents,
        )

        # --------------------------------------------------
        # 1. Vector search using ChromaDB
        # --------------------------------------------------

        query_embedding = self.model.encode(
            question,
            convert_to_numpy=True,
        ).tolist()

        vector_results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )

        vector_ids = vector_results["ids"][0]
        vector_distances = vector_results["distances"][0]

        # --------------------------------------------------
        # 2. Keyword search using BM25
        # --------------------------------------------------

        tokenized_question = tokenize(question)

        bm25_scores = self.bm25.get_scores(tokenized_question)

        bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda index: bm25_scores[index],
            reverse=True,
        )[:candidate_k]

        bm25_ids = [self.document_ids[index] for index in bm25_indices]

        # --------------------------------------------------
        # 3. Reciprocal Rank Fusion
        # --------------------------------------------------

        fused_scores: dict[str, float] = {}

        # Add vector search rankings.
        for rank, doc_id in enumerate(vector_ids, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)

        # Add BM25 rankings.
        for rank, doc_id in enumerate(bm25_ids, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)

        # Sort by combined RRF score.
        ranked_ids = sorted(
            fused_scores,
            key=lambda doc_id: fused_scores[doc_id],
            reverse=True,
        )[:top_k]

        # --------------------------------------------------
        # 4. Return results in the existing format
        # --------------------------------------------------

        vector_distance_map = dict(zip(vector_ids, vector_distances, strict=True))

        results = []

        for doc_id in ranked_ids:
            index = self.id_to_index[doc_id]
            metadata = self.metadatas[index] or {}

            results.append(
                {
                    "id": doc_id,
                    "text": self.documents[index],
                    "source": metadata.get("source", ""),
                    "position": metadata.get("position", 0),
                    "score": fused_scores[doc_id],
                    "vector_distance": vector_distance_map.get(doc_id),
                }
            )

        return results
