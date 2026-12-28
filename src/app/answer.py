"""Generate answers grounded in retrieved FastAPI documentation."""

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, model_validator

from app.llm import complete
from app.retrieve import Retriever

REFUSAL_ANSWER = "I don't know based on the provided documentation."


class LLMAnswer(BaseModel):
    """Validate the structured response returned by the LLM."""

    status: Literal["answered", "abstained"]
    answer: str

    @model_validator(mode="after")
    def validate_answer(self) -> "LLMAnswer":
        """Ensure the status and answer are consistent."""

        if not self.answer.strip():
            raise ValueError("The answer cannot be empty.")

        if self.status == "abstained":
            if self.answer.strip() != REFUSAL_ANSWER:
                raise ValueError("An abstained response must use the exact refusal message.")

        elif self.answer.strip() == REFUSAL_ANSWER:
            raise ValueError("An answered response cannot contain only the refusal message.")

        return self


SYSTEM_PROMPT = f"""
You are a helpful assistant that answers questions about FastAPI.

Follow these rules carefully:

1. Answer using only the documentation provided in the context.
2. Do not use outside knowledge or make up information.
3. Cite the documentation chunks you use by including their exact IDs
   in square brackets. For example: [tutorial/handling-errors.md#0].
4. You may cite multiple chunks when necessary.
5. If the documentation does not contain enough information to answer
   the question, you must abstain.
6. When you abstain, use this exact answer:
   "{REFUSAL_ANSWER}"

You MUST return a valid JSON object with exactly these two fields:

{{
    "status": "answered" or "abstained",
    "answer": "Your answer or the exact refusal message"
}}

Do not include Markdown code fences or any additional text outside the JSON.
"""


class AnswerGenerator:
    """Retrieve documentation and generate a grounded answer."""

    def __init__(self) -> None:
        self.retriever = Retriever()

    def answer_question(self, question: str, top_k: int = 5) -> dict[str, Any]:
        """Answer a question using retrieved documentation."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        # Step 1: Retrieve relevant documentation chunks.
        retrieved_chunks = self.retriever.retrieve(
            question=question,
            top_k=top_k,
        )

        if not retrieved_chunks:
            return {
                "answer": REFUSAL_ANSWER,
                "sources": [],
                "answered": False,
            }

        # Step 2: Build the context from retrieved chunks.
        context = "\n\n".join(
            f"Chunk ID: {chunk['id']}\nSource: {chunk['source']}\nDocumentation:\n{chunk['text']}"
            for chunk in retrieved_chunks
        )

        # Step 3: Build the prompt.
        prompt = f"""
Use the documentation context below to answer the question.

DOCUMENTATION CONTEXT:
{context}

QUESTION:
{question}

Return your response using the exact JSON structure specified
in the system instructions.
"""

        # Step 4: Generate the structured answer using the LLM.
        response = complete(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            max_tokens=512,
        )

        # Step 5: Parse and validate the LLM response.
        answer_text = response.text.strip()

        # Remove code fences if the LLM unexpectedly includes them.
        answer_text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            answer_text,
            flags=re.IGNORECASE,
        ).strip()

        try:
            parsed_response = LLMAnswer.model_validate(json.loads(answer_text))
        except (json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError("The LLM returned an invalid structured response.") from exc

        # Step 6: Determine whether the question was answered.
        answered = parsed_response.status == "answered"

        # Step 7: Return the answer and retrieved source details.
        if answered:
            sources = [
                {
                    "id": chunk["id"],
                    "source": chunk["source"],
                    "score": chunk["score"],
                }
                for chunk in retrieved_chunks
            ]
        else:
            sources = []

        return {
            "answer": parsed_response.answer,
            "sources": sources,
            "answered": answered,
        }
