from embedding import EmbeddingModel
from store import VectorStore


def query_store(question: str,pdf_id:int, backend="memory"):

    embedder = EmbeddingModel()
    store = VectorStore(backend=backend)

    if backend == "memory":
        store.load(pdf_id)

    q_emb = embedder.embed_query(question)
    results = store.search(q_emb, top_k=5, pdf_id=pdf_id)

    return results


if __name__ == "__main__":
    question = "What is a theory of automata"
    results = query_store(question,backend="pgvector",pdf_id=11)
    for r in results:
        print("\n--- RESULT ---")
        print(r)