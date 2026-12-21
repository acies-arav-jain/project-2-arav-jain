
from app.answer import AnswerGenerator


def test_answer_question():
    generator = AnswerGenerator()

    result = generator.answer_question(
        "How do I return a 404 error to the client?"
    )

    print("\nGenerated answer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(source)

    print("\nAnswered:", result["answered"])

    assert isinstance(result["answer"], str)
    assert isinstance(result["sources"], list)
    assert isinstance(result["answered"], bool)
