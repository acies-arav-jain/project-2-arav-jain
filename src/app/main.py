
"""FastAPI application for the documentation Q&A assistant."""

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.answer import AnswerGenerator
from app.config import get_settings


logger = logging.getLogger(__name__)

# Create the answer generator when the application starts.
answer_generator: AnswerGenerator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise application resources on startup."""
    global answer_generator

    settings = get_settings()
    logging.basicConfig(level=settings.log_level)

    logger.info("Starting application (env=%s)", settings.app_env)

    answer_generator = AnswerGenerator()

    yield

    logger.info("Shutting down application")


app = FastAPI(
    title="FastAPI Documentation Q&A Assistant",
    description="A RAG-based question-answering API over FastAPI documentation.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    """Request model for the /ask endpoint."""

    question: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0)


class Source(BaseModel):
    """A documentation chunk used to generate the answer."""

    id: str
    source: str
    score: float


class AskResponse(BaseModel):
    """Response model for the /ask endpoint."""

    answer: str
    sources: list[Source]
    answered: bool


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict[str, Any]:
    """Retrieve documentation and generate an answer."""

    if answer_generator is None:
        raise HTTPException(
            status_code=503,
            detail="Answer generator is not available.",
        )

    try:
        return answer_generator.answer_question(
            question=request.question,
            top_k=request.top_k,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Error while answering question")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the answer.",
        ) from exc
