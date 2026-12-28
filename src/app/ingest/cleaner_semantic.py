import re


def _remove_emoji(text: str) -> str:
    """Remove emoji characters from prose without modifying code blocks."""
    emoji_pattern = re.compile(
        "["
        "\U0001f1e0-\U0001f1ff"
        "\U0001f300-\U0001f5ff"
        "\U0001f600-\U0001f64f"
        "\U0001f680-\U0001f6ff"
        "\U0001f700-\U0001f77f"
        "\U0001f780-\U0001f7ff"
        "\U0001f800-\U0001f8ff"
        "\U0001f900-\U0001f9ff"
        "\U0001fa00-\U0001faff"
        "\u2600-\u26ff"
        "\u2700-\u27bf"
        "]+",
        flags=re.UNICODE,
    )

    text = emoji_pattern.sub("", text)
    text = text.replace("\ufe0f", "").replace("\u200d", "")

    return text


def clean_text(text: str) -> str:
    """
    Clean FastAPI Markdown documentation while preserving its structure.

    - Preserve headings and remove their anchor identifiers.
    - Remove FastAPI documentation directives and snippet references.
    - Preserve individual Markdown list items.
    - Preserve fenced code blocks exactly.
    - Remove emoji from prose only.
    - Normalize whitespace outside code blocks.
    - Reduce excessive blank lines.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    lines = text.splitlines()
    cleaned_lines: list[str] = []

    in_code_block = False
    fence_character = ""
    fence_length = 0

    for line in lines:
        # Preserve everything inside fenced code blocks exactly.
        if in_code_block:
            cleaned_lines.append(line)

            closing_fence = re.match(
                r"^\s*(`{3,}|~{3,})\s*$",
                line,
            )

            if closing_fence:
                marker = closing_fence.group(1)

                if marker[0] == fence_character and len(marker) >= fence_length:
                    in_code_block = False
                    fence_character = ""
                    fence_length = 0

            continue

        # Detect the beginning of a fenced code block.
        opening_fence = re.match(
            r"^\s*(`{3,}|~{3,})",
            line,
        )

        if opening_fence:
            marker = opening_fence.group(1)

            in_code_block = True
            fence_character = marker[0]
            fence_length = len(marker)

            cleaned_lines.append(line)
            continue

        # Remove FastAPI documentation snippet references.
        # Example: {* ../../docs_src/handling_errors/tutorial001.py hl[1] *}
        if re.match(r"^\s*\{\*.*?\*\}\s*$", line):
            continue

        # Remove FastAPI documentation directive markers.
        # Examples: /// tip, /// warning, /// note | Technical Details
        # The explanatory content inside these blocks is retained.
        if re.match(r"^\s*///(?:\s+.*)?$", line):
            continue

        # Remove Markdown heading anchors while retaining heading text.
        # Example: ## Handling Errors { #handling-errors }
        line = re.sub(
            r"\s*\{\s*#[^}]+\}",
            "",
            line,
        )

        # Remove emoji from prose.
        line = _remove_emoji(line)

        # Normalize whitespace outside code blocks.
        leading_whitespace = len(line) - len(line.lstrip())
        content = line.strip()

        if not content:
            # Avoid accumulating excessive blank lines.
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Preserve individual Markdown list items.
        # Add a blank line between items so the semantic chunker
        # can identify them as separate units.
        is_list_item = bool(
            re.match(
                r"^(?:[-*+]|\d+[.)])\s+",
                content,
            )
        )

        if is_list_item and cleaned_lines and cleaned_lines[-1] != "":
            previous_line = cleaned_lines[-1].strip()

            previous_is_list_item = bool(
                re.match(
                    r"^(?:[-*+]|\d+[.)])\s+",
                    previous_line,
                )
            )

            if previous_is_list_item:
                cleaned_lines.append("")

        # Normalize repeated spaces and tabs without changing
        # the indentation of Markdown list items.
        content = re.sub(r"[ \t]+", " ", content)

        if is_list_item:
            content = (" " * leading_whitespace) + content

        cleaned_lines.append(content)

    # Preserve an unterminated code block rather than modifying it.
    # Its contents have already been copied without normalization.

    # Remove blank lines at the beginning and end of the document.
    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)
