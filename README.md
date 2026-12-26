# gai-project-template

## Problem

FastAPI's documentation is extensive, and finding a precise answer can take time. This project provides a question-answering API over the documentation corpus. It retrieves relevant passages, answers with citations to the source chunks, and abstains when the supplied documentation does not support an answer.

## Design

- **Ingestion:** Markdown and text files under `corpus/` are cleaned, split into overlapping word chunks, embedded with `all-MiniLM-L6-v2`, and stored in a local ChromaDB index.
- **Retrieval:** A question is embedded with the same model and matched against the indexed chunks.
- **Answering:** Retrieved passages are sent as context to the configured LLM. The assistant is instructed to answer only from that context, cite chunk IDs, and say when the context is insufficient.
- **API:** FastAPI exposes `POST /ask`, accepting a question and optional `top_k` value and returning an answer, source chunks, and whether it answered.
- **Evaluation:** The evaluation runner measures retrieval Recall@5 and MRR, generates answers for the evaluation set, and writes an Excel report for reviewing answer faithfulness and correctness.

```mermaid
%%{init: {"theme": "neutral"}}%%
flowchart TD
    subgraph Indexing
        Docs["Corpus files"] --> Clean["Clean and chunk"]
        Clean --> Embed["Embed chunks"]
        Embed --> DB[("ChromaDB index")]
    end

    subgraph Answering
        User["Question and top_k"] --> API["FastAPI /ask"]
        API --> Query["Embed question"]
        Query --> Search["Retrieve top-k chunks"]
        DB --> Search
        Search --> Prompt["Build prompt with context"]
        API --> Prompt
        Prompt --> LLM["Generate grounded answer"]
        LLM --> Result["Citations or abstention"]
        Result --> User
    end
```

## Trade-offs

#### Baseline: Vector Search

**What was implemented:** The initial RAG application used vector-based retrieval with Sentence Transformers (`<span>all-MiniLM-L6-v2</span>`) to convert document chunks and user questions into numerical embeddings. The embeddings were stored in a persistent ChromaDB collection. When a user submitted a question, the system generated its embedding and retrieved the top 5 most similar document chunks using vector similarity.

The retrieved chunks were passed to the LLM, which generated an answer based only on the provided documentation and included source citations. If the documentation did not contain sufficient information, the system was instructed to abstain rather than generate an unsupported answer.

**Why:** Vector search allows the system to identify relevant documentation based on semantic similarity rather than relying solely on exact keyword matches. This enables users to ask questions in different ways while still retrieving conceptually relevant content.

**Baseline evaluation:** The initial retrieval implementation achieved:

* **Recall@5:** 64.00%
* **MRR:** 0.5147
* **Abstention rate:** 100%

These results established the baseline against which subsequent retrieval improvements, including hybrid search, could be measured.

#### Improvement 1: Hybrid Search (Vector Search + BM25)

**What changed:** Replaced the original vector-only retrieval approach with hybrid search, combining semantic search using ChromaDB and Sentence Transformers with keyword-based search using BM25. The results from both retrieval methods are combined using Reciprocal Rank Fusion (RRF), and the top 5 chunks are passed to the LLM.

**Why:** Vector search is effective at identifying semantically similar content but can sometimes miss exact technical terms, function names, parameter names, and library names. BM25 helps address this limitation by matching keywords directly. Combining both approaches aims to improve the relevance and ranking of retrieved chunks.

**Expected impact:** Improved Recall@5 and MRR, resulting in a greater likelihood that the correct documentation reaches the LLM and supports accurate answers.

## Results

#### Baseline Results

| Evaluation Run | Recall@5 |     MRR | Abstention Rate | Faithfulness | Correctness |
| -------------- | -------: | ------: | --------------: | -----------: | ----------: |
| Baseline       |      64% |  0.5147 |            100% |          80% |       87.5% |
| Improvement 1  |      72% |  0.6039 |            100% |         100% |         96% |
| Improvement 2  |  Pending | Pending |         Pending |      Pending |     Pending |

## How to run

1. Install the project and its development and RAG dependencies:

   ```powershell
   uv sync --group dev --group p2
   ```
2. Create `.env` from `.env.example`. Ensure `API_KEY` is set, then configure `LLM_API_KEY` and `LLM_MODEL` for the LLM provider.

   ```powershell
   Copy-Item .env.example .env
   ```
3. Build the documentation index. This replaces the existing `fastapi_docs` collection in `chroma_db/`:

   ```powershell
   uv run python -m app.index
   ```
4. Start the API and open `http://127.0.0.1:8000/docs` to try `POST /ask`:

   ```powershell
   uv run uvicorn app.main:app --reload
   ```
5. To run the evaluation and generate `evals/rag_evaluation_results.xlsx`:

   ```powershell
   uv run python -m app.evals.run
   ```

Run tests and lint checks with:

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
