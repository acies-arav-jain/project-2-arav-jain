import json
from types import SimpleNamespace

from app import answer as answer_module
from app.answer import AnswerGenerator


def test_answer_question(monkeypatch):
    """Test answer generation without calling the real LLM or retriever."""

    # Arrange: provide a sample retrieved documentation chunk.
    fake_chunks = [
        {
            "id": "tutorial/handling-errors.md#0",
            "source": "tutorial/handling-errors.md",
            "text": "You can return an HTTP 404 error using HTTPException.",
            "score": 0.95,
        }
    ]

    class FakeRetriever:
        def retrieve(self, question: str, top_k: int = 5):
            return fake_chunks

    # Provide a simulated LLM response.
    fake_response = SimpleNamespace(
        text=json.dumps(
            {
                "status": "answered",
                "answer": (
                    "You can return a 404 error by raising "
                    "an HTTPException with status_code=404 "
                    "[tutorial/handling-errors.md#0]."
                ),
            }
        )
    )

    # Replace the real dependencies with our fake implementations.
    monkeypatch.setattr(answer_module, "Retriever", FakeRetriever)
    monkeypatch.setattr(
        answer_module,
        "complete",
        lambda **kwargs: fake_response,
    )

    # Act: generate an answer.
    generator = AnswerGenerator()
    result = generator.answer_question("How do I return a 404 error to the client?")

    # Assert: verify the returned response.
    assert isinstance(result["answer"], str)
    assert isinstance(result["sources"], list)
    assert isinstance(result["answered"], bool)

    assert result["answered"] is True
    assert len(result["sources"]) == 1
    assert result["sources"][0]["id"] == "tutorial/handling-errors.md#0"
