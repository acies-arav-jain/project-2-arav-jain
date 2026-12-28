from app.ingest.cleaner_semantic import clean_text


def test_clean_text_normalizes_prose_and_removes_emoji():
    text = "# Guide   \n\nA   👋 sentence.\n\n\nAnother   sentence.  "

    assert clean_text(text) == "# Guide\n\nA sentence.\n\nAnother sentence."


def test_clean_text_preserves_fenced_code_contents():
    text = "Example:\n```python\n\tprint('  keep 👋')\n```"

    assert clean_text(text) == "Example:\n```python\n\tprint('  keep 👋')\n```"


def test_clean_text_supports_tilde_fences():
    text = "~~~text\n  keep   spacing 👋\n~~~"

    assert clean_text(text) == "~~~text\n  keep   spacing 👋\n~~~"
