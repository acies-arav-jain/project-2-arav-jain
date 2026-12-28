import json
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment

from app.answer import AnswerGenerator
from app.ingest.cleaner_semantic import clean_text
from app.retrieve import Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CORPUS_DIR = PROJECT_ROOT / "corpus"
EVAL_FILE = PROJECT_ROOT / "evals" / "rag_eval_set.jsonl"
EXCEL_FILE = PROJECT_ROOT / "evals" / "rag_evaluation_semantic_chunking.xlsx"

TOP_K = 5


def load_eval_questions() -> list[dict[str, Any]]:
    """Load evaluation questions from the JSONL file."""
    questions = []

    with EVAL_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

    return questions


def normalize_source_path(source: str) -> str | None:
    """Convert retrieved source paths to corpus-relative paths."""
    source_path = Path(source)

    if source_path.is_absolute():
        try:
            return source_path.resolve().relative_to(
                CORPUS_DIR.resolve()
            ).as_posix()
        except ValueError:
            return None

    normalized = source_path.as_posix()

    if normalized.startswith("corpus/"):
        normalized = normalized.removeprefix("corpus/")

    return normalized


def is_relevant(
    chunk: dict[str, Any],
    question: dict[str, Any],
) -> bool:
    """Check whether a retrieved chunk matches the expected evidence."""
    retrieved_source = normalize_source_path(chunk["source"])

    if retrieved_source != question["source_file"]:
        return False

    # Apply the same cleaner used during semantic indexing
    # to both the expected evidence and the retrieved chunk.
    evidence = clean_text(question["evidence"])
    chunk_text = clean_text(chunk["text"])

    return evidence in chunk_text


def evaluate_retrieval(
    questions: list[dict[str, Any]],
    retriever: Retriever,
) -> dict[str, float]:
    """Calculate Recall@5 and MRR and display retrieval failures."""

    answerable_questions = [
        question
        for question in questions
        if question["answerable"]
    ]

    if not answerable_questions:
        raise ValueError("No answerable questions found.")

    recall_hits = 0
    reciprocal_rank_total = 0.0
    failures = []

    for question in answerable_questions:
        retrieved_chunks = retriever.retrieve(
            question["question"],
            top_k=TOP_K,
        )

        first_relevant_rank = None

        for rank, chunk in enumerate(retrieved_chunks, start=1):
            if is_relevant(chunk, question):
                first_relevant_rank = rank
                break

        if first_relevant_rank is not None:
            recall_hits += 1
            reciprocal_rank_total += 1 / first_relevant_rank
        else:
            failures.append({
                "id": question["id"],
                "question": question["question"],
                "expected_source": question["source_file"],
                "retrieved_sources": [
                    normalize_source_path(chunk["source"])
                    for chunk in retrieved_chunks
                ],
            })

    total = len(answerable_questions)

    recall_at_5 = recall_hits / total
    mrr = reciprocal_rank_total / total

    unanswerable_count = len(questions) - total

    print("\n========== RETRIEVAL EVALUATION ==========")
    print(f"Total questions:        {len(questions)}")
    print(f"Answerable questions:   {total}")
    print(f"Unanswerable questions: {unanswerable_count}")
    print(f"Top K:                  {TOP_K}")

    print("\n========== RETRIEVAL METRICS ==========")
    print(f"Recall@5: {recall_at_5:.4f} ({recall_at_5:.2%})")
    print(f"MRR:      {mrr:.4f}")

    print("\n========== RETRIEVAL FAILURES ==========")

    if not failures:
        print("No retrieval failures!")
    else:
        for failure in failures:
            print(f"\nID: {failure['id']}")
            print(f"Question: {failure['question']}")
            print(f"Expected source: {failure['expected_source']}")
            print(
                "Retrieved sources: "
                f"{', '.join(str(s) for s in failure['retrieved_sources'])}"
            )

    print("\n=========================================")

    return {
        "recall_at_5": recall_at_5,
        "mrr": mrr,
    }


def generate_answers(
    questions: list[dict[str, Any]],
    answer_generator: AnswerGenerator,
) -> list[dict[str, Any]]:
    """Generate answers for all evaluation questions."""

    results = []

    print("\n========== ANSWER GENERATION ==========")

    for index, question in enumerate(questions, start=1):
        print(
            f"Generating answer {index}/{len(questions)}: "
            f"{question['id']}"
        )

        answer_result = answer_generator.answer_question(
            question=question["question"],
            top_k=TOP_K,
        )

        results.append({
            **question,
            "generated_answer": answer_result["answer"],
            "sources": answer_result["sources"],
            "answered": answer_result["answered"],
        })

    print("\nAnswer generation completed.")

    return results


def format_sources(sources: list[dict[str, Any]]) -> str:
    """Convert source dictionaries into readable text."""

    return "; ".join(
        f"{source['id']} ({source['source']})"
        for source in sources
    )


def create_excel_report(
    results: list[dict[str, Any]],
    retrieval_metrics: dict[str, float],
) -> None:
    """Create one Excel workbook with separate evaluation sheets."""

    answerable_rows = []
    unanswerable_rows = []

    for result in results:
        if result["answerable"]:
            answerable_rows.append({
                "ID": result["id"],
                "Question": result["question"],
                "Expected Answer": result["expected_answer"],
                "Generated Answer": result["generated_answer"],
                "Cited Sources": format_sources(result["sources"]),
                "Faithful? (1/0)": None,
                "Correct? (1/0)": None,
                "Comments": "",
            })

        else:
            correctly_abstained = not result["answered"]

            unanswerable_rows.append({
                "ID": result["id"],
                "Question": result["question"],
                "Generated Answer": result["generated_answer"],
                "Answered?": result["answered"],
                "Correctly Abstained? (1/0)": int(correctly_abstained),
                "Comments": "",
            })

    answerable_df = pd.DataFrame(answerable_rows)
    unanswerable_df = pd.DataFrame(unanswerable_rows)

    answerable_count = len(answerable_df)
    unanswerable_count = len(unanswerable_df)

    # Calculate abstention rate.
    if unanswerable_count:
        abstention_rate = (
            unanswerable_df["Correctly Abstained? (1/0)"].mean()
        )
    else:
        abstention_rate = 0.0

    # Excel formulas calculate faithfulness and correctness
    # after you manually enter 1 or 0 in the answerable sheet.
    if answerable_count:
        faithfulness_formula = (
            f"=IFERROR(AVERAGE("
            f"'Answerable Questions'!F2:F{answerable_count + 1}),0)"
        )

        correctness_formula = (
            f"=IFERROR(AVERAGE("
            f"'Answerable Questions'!G2:G{answerable_count + 1}),0)"
        )
    else:
        faithfulness_formula = 0
        correctness_formula = 0

    summary_df = pd.DataFrame({
        "Metric": [
            "Total Questions",
            "Answerable Questions",
            "Unanswerable Questions",
            "Recall@5",
            "MRR",
            "Abstention Rate",
            "Faithfulness",
            "Correctness",
        ],
        "Value": [
            len(results),
            answerable_count,
            unanswerable_count,
            retrieval_metrics["recall_at_5"],
            retrieval_metrics["mrr"],
            abstention_rate,
            faithfulness_formula,
            correctness_formula,
        ],
    })

    # Export all three DataFrames into one Excel workbook.
    with pd.ExcelWriter(
        EXCEL_FILE,
        engine="openpyxl",
    ) as writer:

        answerable_df.to_excel(
            writer,
            sheet_name="Answerable Questions",
            index=False,
        )

        unanswerable_df.to_excel(
            writer,
            sheet_name="Unanswerable Questions",
            index=False,
        )

        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False,
        )

        # Format the worksheets for easier reading.
        for worksheet in writer.sheets.values():
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions

            for column_cells in worksheet.columns:
                column_letter = column_cells[0].column_letter

                max_length = max(
                    len(str(cell.value or ""))
                    for cell in column_cells
                )

                worksheet.column_dimensions[column_letter].width = min(
                    max_length + 3,
                    60,
                )

            # Wrap long answers and questions.
            for row in worksheet.iter_rows():
                for cell in row:
                    cell.alignment = Alignment(
                        wrap_text=True,
                        vertical="top",
                    )

        # Format percentage metrics in the Summary sheet.
        summary_sheet = writer.sheets["Summary"]

        for row_number in [5, 7, 8, 9]:
            summary_sheet[f"B{row_number}"].number_format = "0.00%"

    print("\n========== EXCEL REPORT ==========")
    print(f"Report saved successfully: {EXCEL_FILE}")
    print("Sheets created:")
    print("1. Answerable Questions")
    print("2. Unanswerable Questions")
    print("3. Summary")
    print("==================================")


def main() -> None:
    questions = load_eval_questions()

    # Step 1: Evaluate retrieval.
    retriever = Retriever()
    retrieval_metrics = evaluate_retrieval(questions, retriever)

    # Step 2: Generate answers for all questions.
    answer_generator = AnswerGenerator()
    results = generate_answers(questions, answer_generator)

    # Step 3: Create the Excel report.
    create_excel_report(results, retrieval_metrics)


if __name__ == "__main__":
    main()
