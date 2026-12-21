
from app.retrieve import Retriever

retriever = Retriever()

question = "How do I return a 404 error to the client?"

results = retriever.retrieve(question, top_k=5)

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print(f"Chunk ID: {result['id']}")
    print(f"Source: {result['source']}")
    print(f"Distance: {result['score']}")
    print(f"Text: {result['text'][:500]}")
