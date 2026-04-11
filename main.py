import os
from utils import open_read_pdf
from chunking import Chunking
from embedding import EmbeddingModel
from store import VectorStore
from models import Document
from init_db import init_pgvector

def prepare_store(store, pdf_path, embedder, store_path="vector_store"):

    # -----------------------------
    # MEMORY (FAISS)
    # -----------------------------
    if store.backend == "memory":

        if os.path.exists(store_path):
            print("🔁 Loading FAISS index...")
            store.load(store_path)
            return

        print("⚡ Building FAISS index...")

        pages_and_text = open_read_pdf(pdf_path)
        chunks = Chunking("recursive", pages_and_text).chunk()

        texts = [c["content"] for c in chunks]
        embeddings = embedder.embed_documents(texts)

        store.add(embeddings, chunks)
        store.save(store_path)

    # -----------------------------
    # POSTGRES (PGVECTOR)
    # -----------------------------
    elif store.backend == "pgvector":

        session = store.Session()

        try:
            exists = session.query(Document).filter_by(source=pdf_path).first()

            if exists:
                print("🔁 Using existing DB data...")
                return

            print("⚡ Inserting into Postgres...")

            pages_and_text = open_read_pdf(pdf_path)
            chunks = Chunking("recursive", pages_and_text).chunk()

            texts = [c["content"] for c in chunks]
            embeddings = embedder.embed_documents(texts)

            # ✅ attach source
            for c in chunks:
                c["source"] = pdf_path

            store.add(embeddings, chunks)
            store.create_index()

        finally:
            session.close()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    init_pgvector()

    pdf_path = "test2.pdf"
    embedder = EmbeddingModel()

    # ✅ Choose backend
    store = VectorStore(backend="pgvector", index_type="hnsw")
    # store = VectorStore(backend="pgvector", index_type="hnsw")

    prepare_store(store, pdf_path, embedder)

    # -----------------------------
    # QUERY
    # -----------------------------
    query = "What is automata theory?"
    q_emb = embedder.embed_query(query)

    results = store.search(q_emb)
    print(results)