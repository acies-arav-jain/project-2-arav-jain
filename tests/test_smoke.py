from types import SimpleNamespace

from fastapi.testclient import TestClient

import app.main as main_module
from app.config import Settings


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("APP_ENV", "test")

    settings = Settings(_env_file=None)

    assert settings.app_env == "test"
    assert settings.api_key.get_secret_value() == "test-key"


class FakeAnswerGenerator:
    """Provide a predictable answer without calling the LLM."""

    def answer_question(self, question: str, top_k: int = 5):
        return {
            "answer": "This is a test answer.",
            "sources": [],
            "answered": True,
        }


def test_ask_endpoint(monkeypatch):
    # Avoid loading real application settings.
    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: SimpleNamespace(
            log_level="INFO",
            app_env="test",
        ),
    )

    # Avoid making actual retrieval and LLM calls.
    monkeypatch.setattr(
        main_module,
        "AnswerGenerator",
        FakeAnswerGenerator,
    )

    with TestClient(main_module.app) as client:
        response = client.post(
            "/ask",
            json={
                "question": "What is FastAPI?",
                "top_k": 5,
            },
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "This is a test answer."
    assert response.json()["answered"] is True
