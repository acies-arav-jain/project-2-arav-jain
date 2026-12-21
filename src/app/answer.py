
"""Generate answers grounded in retrieved FastAPI documentation."""

from typing import Any

from app.llm import complete
from app.retrieve import Retriever


SYSTEM_PROMPT = """
You are a helpful assistant that answers questions about FastAPI.

Follow these rules carefully:
1. Answer using only the documentation provided in the context.
2. Do not use outside knowledge or make up information.
3. Cite the documentation chunks you use by including their exact IDs
   in square brackets. For example: [tutorial/handling-errors.md#0].
4. You may cite multiple chunks when necessary.
5. If the context does not contain enough information to answer the
   question, respond exactly:
   "I don't know based on the provided documentation."
6. Do not guess or invent citations.
"""


class AnswerGenerator:
    """Retrieve documentation and generate a grounded answer."""

    def __init__(self) -> None:
        self.retriever = Retriever()

    def answer_question(
        self, question: str, top_k: int = 5
    ) -> dict[str, Any]:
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
                "answer": "I don't know based on the provided documentation.",
                "sources": [],
                "answered": False,
            }

        # Step 2: Build the context from retrieved chunks.
        context = "\n\n".join(
            f"Chunk ID: {chunk['id']}\n"
            f"Source: {chunk['source']}\n"
            f"Documentation:\n{chunk['text']}"
            for chunk in retrieved_chunks
        )

        # Step 3: Build the prompt.
        prompt = f"""
Use the documentation context below to answer the question.

DOCUMENTATION CONTEXT:
{context}

QUESTION:
{question}

Remember to cite the exact chunk IDs used in your answer.
"""

        # Step 4: Generate the answer using the LLM.
        response = complete(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            max_tokens=512,
        )

        answer_text = response.text.strip()

        # Step 5: Determine whether the question was answered.
        unanswered_text = (
            "I don't know based on the provided documentation."
        )
        answered = unanswered_text.lower() not in answer_text.lower()

        # Step 6: Return the answer and retrieved source details.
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
            "answer": answer_text,
            "sources": sources,
            "answered": answered,
        }
