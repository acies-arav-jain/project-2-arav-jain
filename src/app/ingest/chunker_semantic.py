
import re
from typing import Any


def chunk_words(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Create fixed-size word chunks (kept for the original baseline)."""
    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")
    if overlap >= size:
        raise ValueError("Overlap must be smaller than chunk size.")

    words = text.split()
    chunks: list[str] = []
    step = size - overlap

    for start in range(0, len(words), step):
        end = start + size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break

    return chunks


def _split_sentences(text: str) -> list[str]:
    """Split prose into sentences."""
    parts = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9`])",
        text,
    )
    return [part.strip() for part in parts if part.strip()]


def _extract_units(text: str) -> list[tuple[str, str]]:
    """Extract sentence and code-block units with separate heading context."""
    units: list[tuple[str, str]] = []
    current_heading = ""
    paragraph_lines: list[str] = []
    code_lines: list[str] = []
    in_code_block = False
    fence_character = None
    fence_length = 0

    def flush_paragraph() -> None:
        """Convert paragraph text into sentence units."""
        if not paragraph_lines:
            return

        paragraph = " ".join(
            line.strip() for line in paragraph_lines if line.strip()
        )

        for sentence in _split_sentences(paragraph):
            # Store the heading separately so it can be included once per chunk.
            units.append((sentence, current_heading))

        paragraph_lines.clear()

    for line in text.splitlines():
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)

        if in_code_block:
            code_lines.append(line)

            close_match = re.match(
                rf"^\s*{re.escape(fence_character)}"
                rf"{{{fence_length},}}\s*$",
                line,
            )

            if close_match:
                code = "\n".join(code_lines)
                units.append((code, current_heading))
                code_lines = []
                in_code_block = False
                fence_character = None
                fence_length = 0

            continue

        if fence_match:
            flush_paragraph()

            fence = fence_match.group(1)
            fence_character = fence[0]
            fence_length = len(fence)
            code_lines = [line]
            in_code_block = True
            continue

        heading_match = re.match(
            r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$",
            line,
        )

        if heading_match:
            flush_paragraph()
            current_heading = heading_match.group(1).strip()
            continue

        if not line.strip():
            flush_paragraph()
            continue

        paragraph_lines.append(line)

    flush_paragraph()

    # Preserve an unterminated code block.
    if code_lines:
        units.append(("\n".join(code_lines), current_heading))

    return units


def chunk_semantic(
    text: str,
    model: Any,
    similarity_threshold: float = 0.5,
    min_words: int = 50,
    max_words: int = 300,
) -> list[str]:
    """Create semantic chunks using cosine similarity between adjacent text units.

    `model` should be the same SentenceTransformer model used by the indexing
    pipeline. Heading context is included in embedding inputs and once in each
    returned chunk where that heading applies.
    """
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1.")
    if min_words < 0:
        raise ValueError("Minimum chunk size cannot be negative.")
    if max_words <= 0:
        raise ValueError("Maximum chunk size must be greater than zero.")
    if min_words > max_words:
        raise ValueError("Minimum chunk size cannot exceed maximum chunk size.")

    units = _extract_units(text)
    if not units:
        return []

    embedding_inputs = [
        f"{heading} {display_text}".strip()
        for display_text, heading in units
    ]

    embeddings = model.encode(
        embedding_inputs,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    # Normalized embeddings allow cosine similarity to be calculated with a dot product.
    similarities = [
        float(embeddings[index] @ embeddings[index + 1])
        for index in range(len(units) - 1)
    ]

    chunks: list[str] = []
    current_units: list[str] = []
    current_words = 0
    current_heading = ""

    for index, (display_text, heading) in enumerate(units):
        unit_words = len(display_text.split())

        if current_units:
            similarity = similarities[index - 1]
            should_split_for_topic = (
                similarity < similarity_threshold
                and current_words >= min_words
            )
            should_split_for_size = current_words + unit_words > max_words

            if should_split_for_topic or should_split_for_size:
                chunks.append("\n\n".join(current_units))
                current_units = []
                current_words = 0
                current_heading = ""

        # Add the heading only once when it changes within the current chunk.
        if heading and heading != current_heading:
            current_units.append(heading)
            current_heading = heading

        # Keep a single long sentence or code block intact.
        # An individual chunk can exceed max_words if one indivisible unit
        # is itself longer than the limit.
        current_units.append(display_text)
        current_words += unit_words

    if current_units:
        chunks.append("\n\n".join(current_units))

    return chunks
