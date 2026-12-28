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

#### Iteration 1: Hybrid Search (Vector Search + BM25)

**What changed:** Replaced the original vector-only retrieval approach with hybrid search, combining semantic search using ChromaDB and Sentence Transformers with keyword-based search using BM25. The results from both retrieval methods are combined using Reciprocal Rank Fusion (RRF), and the top 5 chunks are passed to the LLM.

**Why:** Vector search is effective at identifying semantically similar content but can sometimes miss exact technical terms, function names, parameter names, and library names. BM25 helps address this limitation by matching keywords directly. Combining both approaches aims to improve the relevance and ranking of retrieved chunks.

**Expected impact:** Improved Recall@5 and MRR, resulting in a greater likelihood that the correct documentation reaches the LLM and supports accurate answers.

#### Iteration 2: Semantic Chunking

The second retrieval improvement introduces semantic chunking as an alternative to the original fixed-size word chunking approach.

The original chunking strategy divides documents based primarily on a predefined word count. Although straightforward, this can separate related sentences or paragraphs and may combine unrelated content within the same chunk.

Semantic chunking attempts to preserve related content by using sentence embeddings to identify changes in meaning.

Two separate files were introduced to keep the original implementation available for comparison:

- `cleaner_semantic.py`: Prepares documentation specifically for semantic chunking.
- `chunker_semantic.py`: Implements the semantic chunking algorithm.

**1. Semantic document cleaning**

The semantic cleaner introduces several changes to the original document-cleaning process:

- Preserves fenced code blocks so that code examples and their formatting remain intact.
- Removes FastAPI documentation snippet-reference markers that do not contribute useful information to retrieval.
- Removes `///` directive lines while retaining the explanatory content between directives.
- Removes Markdown heading anchors while retaining the heading text.
- Removes emojis from prose.
- Normalizes unnecessary spaces and tabs.
- Preserves individual Markdown list items rather than merging consecutive items into a single block.
- Reduces excessive blank lines.

**Reasoning:** Documentation contains more than ordinary prose. It includes headings, lists, code examples and documentation-specific directives. Cleaning these elements carefully helps ensure that the semantic chunker works with meaningful content without unnecessarily damaging code examples or document structure.

**2. Semantic chunk generation**

The semantic chunker follows these steps:

1. Extracts meaningful units from the cleaned document, including sentences, paragraphs and fenced code blocks.
2. Tracks the current Markdown heading to retain section context.
3. Generates normalized sentence embeddings using the same Sentence Transformer model used by the indexing pipeline.
4. Calculates cosine similarity between consecutive units.
5. Groups semantically related units into chunks.
6. Starts a new chunk when the similarity between adjacent units falls below the configured threshold and the minimum chunk size has been reached, or when adding another unit would exceed the maximum chunk size.

The current configuration uses:

| Parameter            |            Value |
| -------------------- | ---------------: |
| Similarity threshold |              0.5 |
| Minimum chunk size   |         50 words |
| Maximum chunk size   |        300 words |
| Embedding model      | all-MiniLM-L6-v2 |

The chunker also preserves heading context at the beginning of chunks and keeps individual long sentences or code blocks intact, even if they exceed the maximum word limit.

**Reasoning:** The objective is to create chunks that contain related information rather than relying exclusively on fixed word boundaries. The similarity threshold controls how much semantic similarity is required to keep consecutive units together. Minimum and maximum word limits help prevent excessively small or large chunks.

No overlap is currently used in semantic chunking. This keeps the implementation simpler, although it may mean that some contextual information near chunk boundaries is not repeated.

**3. Semantic indexing**

The indexing pipeline was updated to use `cleaner_semantic.py` and `chunker_semantic.py`.

The semantic chunks are embedded using `all-MiniLM-L6-v2` and stored in the existing persistent ChromaDB collection, along with their document metadata.

The semantic indexing run generated and stored **1,982 chunks** successfully.

Indexing remains a separate command from serving. This avoids re-embedding the documentation corpus every time the API starts.

**4. Evaluation runner updates**

The evaluation runner was updated to use `cleaner_semantic.py` when checking whether retrieved chunks contain the expected evidence.

Both the expected evidence and retrieved chunk text are cleaned using the same semantic cleaner before matching.

The evaluation output is saved separately as:

`evals/rag_evaluation_semantic_chunking.xlsx`

This prevents the semantic chunking evaluation from overwriting results from previous experiments.

The evaluation logic and metrics remain unchanged, allowing the semantic chunking experiment to be compared against the original baseline using the same evaluation dataset.

## Trade-offs

**Semantic chunking versus fixed-size chunking**

Semantic chunking attempts to preserve meaningful relationships between sentences and paragraphs, whereas fixed-size chunking is simpler and more predictable.

The semantic approach requires additional embedding computations during indexing and introduces parameters such as similarity threshold, minimum chunk size and maximum chunk size.

The choice of a similarity threshold also affects chunk boundaries. A threshold that is too high can produce many small chunks, while a threshold that is too low can combine unrelated content.

**Preserving document structure**

The semantic cleaner retains useful Markdown structure, headings, lists and code examples while removing documentation-specific markers that do not contribute to retrieval.

This requires more specialised cleaning logic than the original cleaner, but helps preserve the context needed for answering technical documentation questions.

**No chunk overlap**

Semantic chunks currently do not use overlap. This avoids duplicating content across chunks, but information that depends on context immediately before or after a chunk boundary may be harder to retrieve.

**Evaluation consistency**

The original evaluation dataset is reused rather than creating a new dataset for semantic chunking. This ensures that the before-and-after retrieval metrics are measured against the same questions and evidence.

The same embedding model is also used for indexing and querying to ensure that document and query vectors are comparable.

## Results

#### Baseline Results

| Evaluation Run | Recall@5 |    MRR | Abstention Rate | Faithfulness | Correctness |
| -------------- | -------: | -----: | --------------: | -----------: | ----------: |
| Baseline       |      64% | 0.5147 |            100% |          80% |       87.5% |
| Iteration 1   |      72% | 0.6039 |            100% |         100% |         96% |
| Iteration 2   |      60% | 0.4113 |            100% |          80% |         84% |

## Recommendation

Use **Iteration 1: Hybrid Search (Vector Search + BM25)** for this project. It has the highest Recall@5 (72%) and MRR (0.6039), and the strongest faithfulness (100%) and correctness (96%) in the results table. All three approaches have a 100% abstention rate. Iteration 2 scores below both the baseline and Iteration 1 on the other reported metrics, so it is not the recommended choice based on these results.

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
