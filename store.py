import numpy as np
import faiss
import pickle
import os
from sqlalchemy import text
from database import SessionLocal, engine
from models import Document, PDF
import shutil
from sqlalchemy import asc
from config import settings

VECTOR_STORE_DIR = "VectorStore"


class VectorStore:
    def __init__(self, backend="memory", dim=settings.model_dim):
        self.backend = backend
        self.dim = dim
        self.pdf_id = None

        if backend == "memory":
            self._init_faiss()
        elif backend == "pgvector":
            pass
        else:
            raise ValueError("Invalid backend")
        
        self.Session = SessionLocal


    def _init_faiss(self):
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []


    def create_pdf(self, name, meta=None):
        session = self.Session()

        pdf = PDF(name=name,backend = self.backend ,meta=meta or {})
        session.add(pdf)
        session.commit()
        session.refresh(pdf)
        session.close()

        self.pdf_id = pdf.id

        return pdf.id


    def add(self, embeddings, metadata_list):

        if self.backend == "memory":
            self._add_faiss(embeddings, metadata_list)

        else:
            if self.pdf_id is None:
                raise ValueError("pdf_id required for pgvector")

            self._add_pgvector(embeddings, metadata_list)


    def _add_faiss(self, embeddings, metadata_list):

        embeddings = np.array(embeddings).astype("float32")
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)

        # enforce consistent schema
        for meta in metadata_list:
            meta.setdefault("chunk_id", None)
            meta.setdefault("page", None)
            meta.setdefault("content", None)

        self.metadata.extend(metadata_list)


    def _add_pgvector(self, embeddings, metadata_list):

        session = self.Session()

        try:
            docs = []

            for emb, meta in zip(embeddings, metadata_list):

                docs.append(
                    Document(
                        pdf_id=self.pdf_id,
                        content=meta["content"],
                        embedding=emb.tolist(),
                        meta=meta
                    )
                )

            session.add_all(docs)
            session.commit()

        except Exception:
            session.rollback()
            raise

        finally:
            session.close()


    def search(self, query_embedding,pdf_id:int,top_k=5):

        if self.backend == "memory":
            return self._search_faiss(query_embedding, top_k)
        else:
            if pdf_id is None:
                    raise ValueError("pdf_id required for pgvector")
            return self._search_pgvector(query_embedding, top_k, pdf_id)


    
    def _search_faiss(self, query_embedding, top_k):

        if self.index.ntotal == 0:
            return []

        query = np.array([query_embedding]).astype("float32")
        faiss.normalize_L2(query)

        scores, indices = self.index.search(query, top_k)

        results = []

        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue

            meta = self.metadata[idx]

            results.append({
                "score": float(scores[0][i]),  # already cosine similarity
                "pdf_id": meta.get("pdf_id"),
                "meta": meta
            })

        return results


    def _search_pgvector(self, query_embedding, top_k, pdf_id):

        session = self.Session()

        try:
            query_embedding = list(query_embedding)

            query = session.query(
                Document,
                Document.embedding.cosine_distance(query_embedding).label("distance")
            )

            if pdf_id is not None:
                query = query.filter(Document.pdf_id == pdf_id)

            results = query.order_by(asc("distance")).limit(top_k).all()

            return [
                {
                    "id": doc.id,
                    "pdf_id": doc.pdf_id,
                    "score": float(1 - distance),
                    "meta": doc.meta
                }
                for doc, distance in results
            ]

        finally:
            session.close()


    def save(self):

        if self.backend != "memory":
            return
        name = f"pdf_ID{self.pdf_id}"

        path = f"{VECTOR_STORE_DIR}/{name}"
        os.makedirs(path, exist_ok=True)

        faiss.write_index(self.index, f"{path}/index.faiss")

        with open(f"{path}/metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)


    def load(self, pdf_id:int):

        if self.backend != "memory":
            return
        
        name = f"pdf_ID{pdf_id}"
        path = f"{VECTOR_STORE_DIR}/{name}"

        self.index = faiss.read_index(f"{path}/index.faiss")

        with open(f"{path}/metadata.pkl", "rb") as f:
            self.metadata = pickle.load(f)



    def delete_pdf(self, pdf_id:int):
        """
        Deletes PDF from both PGVector and FAISS.
        """

        if pdf_id is None:
                raise ValueError("No Pdf_ID passed")
        session = self.Session()

        if self.backend == "pgvector":
            

            try:
                doc_deleted = session.query(Document).filter(
                    Document.pdf_id == pdf_id
                ).delete()

                pdf_deleted = session.query(PDF).filter(
                    PDF.id == pdf_id
                ).delete()

                session.commit()

                if pdf_deleted == 0:
                    raise ValueError(f"No PDF found with id={pdf_id}")

                return {
                    "deleted_docs": doc_deleted,
                    "deleted_pdf": pdf_id
                }

            finally:
                session.close()


        else:
            pdf_deleted = session.query(PDF).filter(
                    PDF.id == pdf_id
                ).delete()

            session.commit()
            name = f"pdf_ID{pdf_id}"
            path = f"{VECTOR_STORE_DIR}/{name}"

            if not os.path.exists(path):
                raise ValueError(f"No local PDF store found: {name}")

            # delete entire folder
            shutil.rmtree(path)

            return {
                "deleted_local_store": name
            }


    def create_index(self, index_type="flat"):
        """
        index_type:
            - "hnsw"    → best performance (recommended)
            - "ivfflat" → good balance
            - "flat"    → exact search (slow, but safe default)
        """

        if self.backend != "pgvector":
            return

        with engine.connect() as conn:


            if index_type == "hnsw":
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS documents_embedding_hnsw_idx
                    ON documents
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                """))


            elif index_type == "ivfflat":
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS documents_embedding_ivf_idx
                    ON documents
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                """))

            
            elif index_type == "flat":
                pass

            else:
                raise ValueError("Invalid index_type: choose hnsw | ivfflat | flat")

            # always analyze
            conn.execute(text("ANALYZE documents;"))
        

        