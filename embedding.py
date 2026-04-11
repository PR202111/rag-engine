from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingModel:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts, batch_size=64):
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            emb = self.model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            all_embeddings.append(emb)

        return np.vstack(all_embeddings)

    def embed_query(self, query):
        return self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]