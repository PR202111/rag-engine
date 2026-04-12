from utils import open_read_pdf
from chunking import Chunking
from embedding import EmbeddingModel
from store import VectorStore
from init_db import init_pgvector

"""
chunking Stratergies --
        "fixed"
        "semantic"
        "recursive"
        "sentence-chunking"
        "hybrid-semantic"

"""          
                
def ingest(pdf_path: str,name:str, backend="memory",index = "flat",chunking_stratergy:str="recursive"):
    embedder = EmbeddingModel()

    store = VectorStore(backend=backend)

    print("Loading PDF...")
    pages = open_read_pdf(pdf_path)

    print("Chunking...")
    chunks = Chunking(chunking_stratergy, pages).chunk()

    texts = [c["content"] for c in chunks]

    print("Embedding...")
    embeddings = embedder.embed_documents(texts)

    print("Storing...")
    store.create_pdf(name)
    store.add(embeddings, chunks)

    """
        index_type:
            - "hnsw"    → best performance (recommended)
            - "ivfflat" → good balance
            - "flat"    → exact search (slow, but safe default)
    """
    if backend == "pgvector":
        store.create_index(index_type=index)

    else:
        store.save()

    print("Done ingestion")


if __name__ == "__main__":
    init_pgvector()

    ingest("test2.pdf","test2_pg.pdf", backend="pgvector")
    ingest("test2.pdf","test2_mem.pdf", backend="memory")