from agent.rag.retrieval import TfidfRetriever

retriever = TfidfRetriever(docs_dir="docs")

query = "return window for unopened Beverages"
results = retriever.retrieve(query, k=3)

for r in results:
    print("ID:", r["chunk_id"])
    print("Source:", r["source"])
    print("Score:", r["score"])
    print("Text:", r["text"])
    print("-" * 40)
