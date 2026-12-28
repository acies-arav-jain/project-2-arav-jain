import numpy as np
import pytest

from app.ingest.chunker_semantic import chunk_semantic


class FakeEmbeddingModel:
    def __init__(self, embeddings: list[list[float]] | None = None):
        self.embeddings = embeddings
        self.inputs: list[str] | None = None
        self.options: dict | None = None

    def encode(self, texts: list[str], **options: object) -> np.ndarray:
        self.inputs = texts
        self.options = options
        if self.embeddings is None:
            return np.ones((len(texts), 2))
        return np.asarray(self.embeddings[: len(texts)], dtype=float)


def test_chunk_semantic_includes_heading_context():
    model = FakeEmbeddingModel()

    chunks = chunk_semantic(
        "# Overview\nFirst sentence. Second sentence.",
        model,
        min_words=0,
        max_words=100,
    )

    assert chunks == ["Overview\n\nFirst sentence.\n\nSecond sentence."]
    assert model.inputs == ["Overview First sentence.", "Overview Second sentence."]
    assert model.options == {
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }


def test_chunk_semantic_splits_when_adjacent_units_are_dissimilar():
    model = FakeEmbeddingModel([[1, 0], [0, 1]])

    chunks = chunk_semantic(
        "First topic. Second topic.",
        model,
        similarity_threshold=0.5,
        min_words=0,
        max_words=100,
    )

    assert chunks == ["First topic.", "Second topic."]


def test_chunk_semantic_splits_when_maximum_size_would_be_exceeded():
    chunks = chunk_semantic(
        "One two three. Four five six.",
        FakeEmbeddingModel(),
        min_words=0,
        max_words=5,
    )

    assert chunks == ["One two three.", "Four five six."]


def test_chunk_semantic_keeps_fenced_code_as_one_unit():
    code = "```python\nfirst = 1. second = 2.\n```"

    chunks = chunk_semantic(
        f"# Example\n{code}",
        FakeEmbeddingModel(),
        min_words=0,
        max_words=1,
    )

    assert chunks == [f"Example\n\n{code}"]


def test_chunk_semantic_returns_empty_for_empty_text_without_encoding():
    model = FakeEmbeddingModel()

    assert chunk_semantic("", model) == []
    assert model.inputs is None


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"similarity_threshold": -0.1}, "Similarity threshold"),
        ({"similarity_threshold": 1.1}, "Similarity threshold"),
        ({"min_words": -1}, "Minimum chunk size"),
        ({"max_words": 0}, "Maximum chunk size"),
        ({"min_words": 2, "max_words": 1}, "Minimum chunk size"),
    ],
)
def test_chunk_semantic_rejects_invalid_options(options: dict, message: str):
    with pytest.raises(ValueError, match=message):
        chunk_semantic("Some text.", FakeEmbeddingModel(), **options)
