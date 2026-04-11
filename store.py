import numpy as np
import faiss
from sqlalchemy import select, text
from database import SessionLocal, engine
from models import Document
import pickle
import os
import faiss

class VectorStore:
    def __init__(self, backend="memory", dim=384, index_type="flat"):
        self.backend = backend
        self.dim = dim
        self.index_type = index_type

        if backend == "memory":
            self._init_faiss()

        elif backend == "pgvector":
            self.Session = SessionLocal

        else:
            raise ValueError("Invalid backend")

    # -----------------------------
    # FAISS INIT
    # -----------------------------
    def _init_faiss(self):
        if self.index_type == "flat":
            self.index = faiss.IndexFlatL2(self.dim)

        elif self.index_type == "ivf" or self.index_type == "hnsw":
            raise ValueError("HNSW not stable on this setup. Use 'flat' or 'ivf'")
            
        else:
            raise ValueError("Invalid index type")

        self.metadata = []
        self.is_trained = False

    # -----------------------------
    # ADD
    # -----------------------------
    def add(self, embeddings, metadata_list):
        if self.backend == "memory":
            self._add_faiss(embeddings, metadata_list)
        else:
            self._add_pgvector(embeddings, metadata_list)

    def _add_faiss(self, embeddings, metadata_list):
        embeddings = np.array(embeddings).astype("float32")

        # normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        if hasattr(self.index, "train") and not self.is_trained:
            self.index.train(embeddings)
            self.is_trained = True

        self.index.add(embeddings)
        self.metadata.extend(metadata_list)

    def _add_pgvector(self, embeddings, metadata_list):
        session = self.Session()

        try:
            docs = [
                Document(
                    content=meta["content"],
                    embedding=emb.tolist(),
                    meta=meta,
                    source=meta.get("source")  # ✅ important
                )
                for emb, meta in zip(embeddings, metadata_list)
            ]

            session.add_all(docs)
            session.commit()

        except Exception as e:
            session.rollback()
            raise e

        finally:
            session.close()

    # -----------------------------
    # SEARCH
    # -----------------------------
    def search(self, query_embedding, top_k=5):
        if self.backend == "memory":
            return self._search_faiss(query_embedding, top_k)
        else:
            return self._search_pgvector(query_embedding, top_k)

    # FAISS SEARCH
    def _search_faiss(self, query_embedding, top_k):
        query = np.array([query_embedding]).astype("float32")

        # normalize query
        faiss.normalize_L2(query)

        distances, indices = self.index.search(query, top_k)

        return [
            {
                "score": float(1 - distances[0][i]),
                "data": self.metadata[idx]
            }
            for i, idx in enumerate(indices[0])
            if idx != -1
        ]

    # PGVECTOR SEARCH (FIXED)
    def _search_pgvector(self, query_embedding, top_k):
        session = self.Session()

        try:
            # normalize query for cosine similarity
            query = np.array(query_embedding).astype("float32")
            faiss.normalize_L2(query.reshape(1, -1))
            query = query.tolist()

            distance = Document.embedding.cosine_distance(query)

            stmt = (
                select(
                    Document.id,
                    Document.content,
                    Document.meta,
                    distance.label("distance")
                )
                .order_by(distance)
                .limit(top_k)
            )

            results = session.execute(stmt).fetchall()

            return [
                {
                    "id": r.id,
                    "content": r.content,
                    "meta": r.meta,
                    "score": float(1 - r.distance)
                }
                for r in results
            ]

        finally:
            session.close()

    # -----------------------------
    # INDEX (PGVECTOR)
    # -----------------------------
    def create_index(self):
        if self.backend != "pgvector":
            return

        with engine.connect() as conn:

            if self.index_type == "hnsw":
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS documents_embedding_idx
                    ON documents
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                """))

            elif self.index_type == "ivfflat":
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS documents_embedding_idx
                    ON documents
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                """))

            conn.execute(text("ANALYZE documents;"))

        # -----------------------------
    # SAVE (FAISS)
    # -----------------------------
    def save(self, path="vector_store"):
        if self.backend != "memory":
            return

        os.makedirs(path, exist_ok=True)

        faiss.write_index(self.index, f"{path}/index.faiss")

        with open(f"{path}/metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)


    # -----------------------------
    # LOAD (FAISS)
    # -----------------------------
    def load(self, path="vector_store"):
        if self.backend != "memory":
            return

        self.index = faiss.read_index(f"{path}/index.faiss")

        with open(f"{path}/metadata.pkl", "rb") as f:
            self.metadata = pickle.load(f)